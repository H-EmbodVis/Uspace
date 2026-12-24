"""Dump uspace predicted w2c camera poses for the G2VLM relpose-distance (video pose)
benchmark: Sintel / TUM-dynamics, scored with ATE + RPE-trans + RPE-rot (paper Tab. 1 / supplementary video pose;
ScanNet video pose is dumped by eval/geometry/infer_suite.py). Driver: scripts/eval_geometry.sh videopose.
Also the source of build_item / build_collator / cam9_to_w2c used by infer_videodepth.py, infer_suite.py and
semantic/engine.py.

WHY decouple: like relpose/eval_angle.py, the harness's relpose/eval_dist.py calls the
model INLINE (`infer_cameras_c2w`). The patched eval_dist.py instead loads per-sequence
w2c poses from disk when RELPOSE_PRED_ROOT is set (g2vlm_overlay/README.md), so this
script runs the uspace model and the scorer never imports it.

Protocol (harness configs/{data,evaluation}/relpose-distance.yaml + relpose/eval_dist.py):
  - Frames: EVERY image of the sequence, list_imgs_a_sequence(...)[::pose_eval_stride]
    (stride 1), i.e. sorted file names = temporal order:
      sintel     14 seqs, final pass, 20-50 frames each (643 in total);
      tum        8 fr3 sitting/walking seqs, rgb_90 = first 90 of every 3rd rgb<->gt
                 association (datasets/preprocess/prepare_tum.py), 90 frames each;
      scannetv2  scene0707_00..0806_00, color_90 = frames 0,3,..,267 (needs the
                 test-scene .sens decoded, eval/geometry/prepare_scannet.py).
  - This dumper feeds ALL frames of a sequence in ONE forward, in that order: the
    protocol is a video, and a streaming model has to see it causally in time order.
    At max_pixels 262144 that is ~21.4k tokens for a 90-frame TUM sequence (640x480) and
    ~12.2k for a 50-frame Sintel one (1024x436); training windows are 32 frames (~7.6k).
  - Scoring (evo 1.31): pred c2w -> TUM trajectory with the GT timestamps; ATE = RMSE of
    camera centers after Sim3 Umeyama alignment; RPE-trans / RPE-rot(deg) = RMSE over
    consecutive-frame pairs (delta 1) after the same Sim3 alignment; mean over sequences.
    Sequences whose alignment is degenerate are skipped by the harness (n_skipped).

Output: <out_root>/<model>/<dataset>/<seq>.npy, (N,4,4) float64 w2c, row i = i-th
listed image (same convention as infer_relpose_co3d.py), plus <dataset>/_meta.json.
Units: raw camera_pred translations. They share one unit within the forward (traj- or
anchor-normalized) and both metrics are Sim3-aligned, so no metric conversion is applied.

--oracle gt | noisy_gt | identity: no model. gt / noisy_gt write the GT poses, anchored to
frame 0 and scaled like the training labels, through the same pose-encoding round trip as
the model path: sanity check of the decoupled scoring path (gt -> ATE/RPE ~ 0; noisy_gt with
1 deg rotation noise -> RPE-rot ~ 1.4 deg). identity writes one camera for every frame; its
camera centers coincide, so the harness skips every sequence as a degenerate Sim3 alignment
(n_seqs 0, averages 0.0): checks the skip path and the summary's n column.

Run from anywhere (paths in the harness configs are resolved under --recons_root):
  python3 $USPACE_ROOT/scene_recon/bench/infer_relpose_distance.py \
      --ckpt /path/to/camera_head.pt --recons_root $G2VLM_RECONS_ROOT \
      --datasets sintel,tum --model_name uspace [--limit_seqs 1] [--overwrite]
"""
import argparse
import datetime
import importlib.util
import inspect
import json
import os
import os.path as osp
import sys
import time

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
# uspace layout: this file lives in <uspace>/scene_recon/bench/. The repo root holds
# `model`; eval_scene_recon / dataset_scene_recon live in <uspace>/scene_recon.
USPACE_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SCENE_RECON_DIR = os.path.join(USPACE_ROOT, "scene_recon")
sys.path.insert(0, USPACE_ROOT)
sys.path.insert(0, SCENE_RECON_DIR)

from eval_scene_recon import load_model, to_cuda  # noqa: E402
from dataset_scene_recon import SceneReconCollator, DEFAULT_PROMPT, DEFAULT_SOLUTION  # noqa: E402
from model.vggt_imports.pose_enc import (  # noqa: E402
    extri_intri_to_pose_encoding, pose_encoding_to_extri_intri)

# Collator kwargs that only exist in v10 code (anchor-mode label normalization); they are
# copied from the checkpoint config when the collator accepts them (camera_pred itself
# does not depend on them, but an anchor-mode forward expects the anchor fields).
ANCHOR_COLLATOR_KEYS = ("geom_norm", "anchor_stat", "anchor_max_range_m", "anchor_min_valid")


# ------------------------------ harness side ------------------------------
def load_harness_module(recons_root, relpath, name):
    """Import one harness file by path. Putting the recons root on sys.path would let its
    `datasets/` package shadow HuggingFace `datasets` inside transformers."""
    spec = importlib.util.spec_from_file_location(name, osp.join(recons_root, relpath))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_protocol(recons_root):
    """(data config node with ${data.*} interpolations resolvable, pose_eval_stride)."""
    data_cfg = OmegaConf.load(osp.join(recons_root, "configs/data/relpose-distance.yaml"))
    eval_cfg = OmegaConf.load(osp.join(recons_root, "configs/evaluation/relpose-distance.yaml"))
    root = OmegaConf.create({"data": data_cfg})
    return root.data, int(eval_cfg.get("pose_eval_stride", 1))


def list_sequences(files_mod, dinfo, stride):
    """[(seq, filelist)] exactly as relpose/eval_dist.py iterates them (cwd = recons root)."""
    return [(seq, files_mod.list_imgs_a_sequence(dinfo, seq)[::stride])
            for seq in files_mod.get_all_sequences(dinfo)]


def _quat_xyzw_to_mat(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def read_gt_w2c(dinfo, seq, stride):
    """GT world->camera (n,4,4) for the frames load_traj() keeps (relpose/evo_utils.py):
    sintel .cam extrinsics (already w2c), TUM `t tx ty tz qx qy qz qw` c2w, replica rows
    of 12/16 c2w values (ScanNet pose_90.txt); all subsampled [::stride]."""
    path = dinfo.anno.path.format(seq=seq)
    fmt = dinfo.anno.format
    mats = []
    if fmt == "sintel":
        for fn in sorted(x for x in os.listdir(path) if x.endswith(".cam")):
            with open(osp.join(path, fn), "rb") as f:
                assert np.fromfile(f, dtype=np.float32, count=1)[0] == 202021.25, fn
                np.fromfile(f, dtype="float64", count=9)  # intrinsics, unused
                w2c = np.eye(4)
                w2c[:3] = np.fromfile(f, dtype="float64", count=12).reshape(3, 4)
            mats.append(w2c)
    elif fmt == "tum":
        with open(path) as f:
            rows = [l.split() for l in f if l.strip() and not l.startswith("#")]
        for r in rows:
            v = np.array([float(x) for x in r[1:8]])
            c2w = np.eye(4)
            c2w[:3, :3] = _quat_xyzw_to_mat(v[3:7])
            c2w[:3, 3] = v[:3]
            mats.append(np.linalg.inv(c2w))
    elif fmt == "replica":
        for r in np.atleast_2d(np.loadtxt(path)):
            c2w = np.eye(4)
            c2w[:3] = r[:12].reshape(3, 4)
            mats.append(np.linalg.inv(c2w))
    else:
        raise NotImplementedError(f"anno format {fmt}")
    return np.stack(mats)[::stride]


# ------------------------------- model side -------------------------------
def cam9_to_w2c(cam9):
    """(1,S,9) absT_quaR_FoV pose encoding -> (S,4,4) float64 w2c. Same decode as
    infer_relpose_co3d.py, but in fp32 (a bf16 quat_to_mat would add ~0.5 deg of error).
    image_size_hw only affects the (unused) intrinsics."""
    extr, _ = pose_encoding_to_extri_intri(cam9.float(), image_size_hw=(512, 512))
    extr = extr[0].cpu().numpy().astype(np.float64)  # (S,3,4) w2c
    w2c = np.tile(np.eye(4, dtype=np.float64)[None], (extr.shape[0], 1, 1))
    w2c[:, :3, :] = extr
    return w2c


def build_item(pil_imgs):
    """Minimal N-frame scene item; GT-label fields are dummies (we only read pose)."""
    W, H = pil_imgs[0].size
    n = len(pil_imgs)
    dummy_depth = np.ones((H, W), dtype=np.float32)
    dummy_extr = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=np.float64)
    dummy_intr = np.array([[W, 0, W / 2.0], [0, W, H / 2.0], [0, 0, 1]], dtype=np.float64)
    return {
        "scene": "infer",
        "images": list(pil_imgs),
        "depth_maps": [dummy_depth] * n,
        "extrinsics": [dummy_extr] * n,
        "intrinsics": [dummy_intr] * n,
        "source": "g2vlm",
        "source_id": 0,
        "prompt": DEFAULT_PROMPT,
        "solution": DEFAULT_SOLUTION,
    }


def build_collator(proc, model, max_pixels):
    """Same collator as the other bench dumpers; in anchor mode also hand it the
    checkpoint's anchor settings (only when this code version accepts them)."""
    kw = {}
    if getattr(model.config, "geom_norm", "traj") != "traj":
        accepted = inspect.signature(SceneReconCollator.__init__).parameters
        kw = {k: getattr(model.config, k) for k in ANCHOR_COLLATOR_KEYS
              if k in accepted and hasattr(model.config, k)}
    if getattr(model.config, "geom_video_rep2", False):   # rep2 geometry checkpoints (eval_scene_recon.load_model)
        kw["video_rep2"] = True
    coll = SceneReconCollator(proc, camera_token_id=model.config.camera_token_id,
                              with_text_reply=False, max_pixels=max_pixels, **kw)
    return coll


def forward_video(model, collator, filelist):
    """One forward over all frames, fed in list (= temporal) order. Returns (out, n_visual_tokens)."""
    pil_imgs = [Image.open(f).convert("RGB") for f in filelist]
    collated = collator([build_item(pil_imgs)])
    n_tok = int(collated["input_ids"].shape[1])
    mi = to_cuda(collated)
    with torch.no_grad():
        out = model(**mi)
    return out, n_tok


def oracle_w2c(gt_w2c, noisy, rng, noise_rot_deg, noise_trans):
    """GT expressed like the training labels (frame 0 = identity, translations divided by
    the mean camera-center distance), round-tripped through the 9-D pose encoding."""
    anchored = gt_w2c @ np.linalg.inv(gt_w2c[0])[None]  # cam_i <- cam_0
    centers = -np.einsum("nji,nj->ni", anchored[:, :3, :3], anchored[:, :3, 3])
    anchored[:, :3, 3] /= max(float(np.linalg.norm(centers, axis=1).mean()), 1e-3)
    if noisy:  # frame 0 stays exact, like the model's anchor frame
        for k in range(1, len(anchored)):
            axis = rng.normal(size=3)
            ang = np.deg2rad(rng.normal(0.0, noise_rot_deg))
            kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            kx /= np.linalg.norm(axis)
            dR = np.eye(3) + np.sin(ang) * kx + (1 - np.cos(ang)) * (kx @ kx)
            anchored[k, :3, :3] = dR @ anchored[k, :3, :3]
            anchored[k, :3, 3] += rng.normal(0.0, noise_trans, size=3)
    n = len(anchored)
    extr = torch.from_numpy(anchored[None, :, :3, :]).float()
    intr = torch.tensor([[512.0, 0, 256.0], [0, 512.0, 256.0], [0, 0, 1]]).expand(1, n, 3, 3)
    cam9 = extri_intri_to_pose_encoding(extr, intr, image_size_hw=(512, 512))
    return cam9_to_w2c(cam9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="", help="camera_head_*.pt (not needed with --oracle)")
    ap.add_argument("--recons_root", required=True,
                    help="G2VLM/eval_code/recons dir (holds configs/ + datas/ symlinks)")
    ap.add_argument("--datasets", default="sintel,tum",
                    help="comma-separated keys of configs/data/relpose-distance.yaml")
    ap.add_argument("--model_name", required=True,
                    help="output subdir <out_root>/<model_name>/ (= eval_models entry)")
    ap.add_argument("--out_root", default="",
                    help="default <recons_root>/outputs/relpose_pred (= RELPOSE_PRED_ROOT)")
    ap.add_argument("--max_pixels", type=int, default=262144)
    ap.add_argument("--limit_seqs", type=int, default=0, help=">0: cap seqs per dataset (smoke)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--oracle", choices=["gt", "noisy_gt", "identity"], default=None,
                    help="write GT-derived (or identity) poses instead of running a model "
                         "(scoring sanity check)")
    ap.add_argument("--noise_rot_deg", type=float, default=1.0, help="noisy_gt: per-frame rotation std")
    ap.add_argument("--noise_trans", type=float, default=0.05,
                    help="noisy_gt: per-axis translation std, in units of the mean camera distance")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not args.oracle and not args.ckpt:
        ap.error("--ckpt is required unless --oracle is given")

    # Dataset yaml paths (data/...) are relative to the recons root; chdir so they
    # resolve exactly like the hydra evals do (their work_dir == cwd).
    args.recons_root = osp.abspath(args.recons_root)
    args.ckpt = osp.abspath(args.ckpt) if args.ckpt else ""
    out_root = osp.abspath(args.out_root) if args.out_root else osp.join(
        args.recons_root, "outputs", "relpose_pred")
    os.chdir(args.recons_root)
    files_mod = load_harness_module(args.recons_root, "utils/files.py", "g2vlm_utils_files")
    data_cfg, stride = load_protocol(args.recons_root)

    model = collator = None
    if not args.oracle:
        proc, model, _ = load_model(args.ckpt)
        collator = build_collator(proc, model, args.max_pixels)
        print(f"[load] geom_norm={getattr(model.config, 'geom_norm', 'traj')} max_pixels={args.max_pixels}")
    rng = np.random.default_rng(args.seed)

    n_fail = 0
    for dataset_name in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        if dataset_name not in data_cfg:
            raise ValueError(f"{dataset_name} not in configs/data/relpose-distance.yaml")
        dinfo = data_cfg[dataset_name]
        try:
            seqs = list_sequences(files_mod, dinfo, stride)
        except FileNotFoundError:  # ls_all_seqs = a root dir that does not exist (scannetv2)
            seqs = []
        if not seqs:
            raise FileNotFoundError(f"{dataset_name}: no sequences under {dinfo.root_path} "
                                    f"(missing datas/ link? see g2vlm_overlay/README.md)")
        if args.limit_seqs > 0:
            seqs = seqs[: args.limit_seqs]
        out_dir = osp.join(out_root, args.model_name, dataset_name)
        os.makedirs(out_dir, exist_ok=True)
        meta_path = osp.join(out_dir, "_meta.json")
        meta = {}
        if osp.exists(meta_path) and not args.overwrite:
            with open(meta_path) as f:
                meta = json.load(f)
        meta.update({
            "model_name": args.model_name, "dataset": dataset_name,
            "ckpt": args.ckpt or None, "oracle": args.oracle,
            "geom_norm": getattr(model.config, "geom_norm", "traj") if model is not None else None,
            "protocol": "all listed frames in one forward, sorted-file-name (temporal) order",
            "pose_eval_stride": stride, "max_pixels": args.max_pixels,
            "resample_env": {k: os.environ.get(k) for k in
                             ("SCENE_RECON_IMAGE_RESAMPLE", "SCENE_RECON_DEPTH_INTERP")},
        })
        meta.setdefault("seqs", {})

        for seq, filelist in seqs:
            out_path = osp.join(out_dir, f"{seq.replace('/', '-')}.npy")
            if not args.overwrite and osp.exists(out_path):
                print(f"[skip] {dataset_name}/{seq} (exists)")
                continue
            n = len(filelist)
            gt_w2c = read_gt_w2c(dinfo, seq, stride)
            if n < 2 or len(gt_w2c) != n:
                # eval_dist only copies the GT timestamps when the counts match; otherwise
                # it would pair frames by timestamp value (off by one on Sintel)
                print(f"[FAIL] {dataset_name}/{seq}: {n} images vs {len(gt_w2c)} GT poses, not written")
                n_fail += 1
                continue
            t0 = time.time()
            if args.oracle == "identity":
                w2c, n_tok = np.tile(np.eye(4)[None], (n, 1, 1)), 0
            elif args.oracle:
                w2c, n_tok = oracle_w2c(gt_w2c, args.oracle == "noisy_gt", rng,
                                        args.noise_rot_deg, args.noise_trans), 0
            else:
                out, n_tok = forward_video(model, collator, filelist)
                w2c = cam9_to_w2c(out.camera_pred[0:1])
                del out
                torch.cuda.empty_cache()
            dt = time.time() - t0
            if w2c.shape != (n, 4, 4) or not np.isfinite(w2c).all():
                print(f"[FAIL] {dataset_name}/{seq}: pred {w2c.shape} for {n} frames "
                      f"(finite={np.isfinite(w2c).all()}), not written")
                n_fail += 1
                continue
            np.save(out_path, w2c)
            meta["seqs"][seq] = {"frames": n, "tokens": n_tok, "seconds": round(dt, 3)}
            print(f"[done] {dataset_name}/{seq}: {n} frames, {n_tok} tokens, {dt:.1f}s -> "
                  f"{osp.relpath(out_path, out_root)}")

        meta["updated"] = datetime.datetime.now().isoformat(timespec="seconds")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=1)
        print(f"[summary] {dataset_name}: {len(meta['seqs'])} sequences in {out_dir}")

    if n_fail:
        print(f"[summary] {n_fail} sequences FAILED (not written; the scorer will stop on them)")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
