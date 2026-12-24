"""Uspace camera poses for Co3Dv2 relative pose (helpers + a harness-layout dumper).

eval/geometry/infer_suite.py (task co3d51, the paper numbers) imports load_model / make_collator / _build_item /
to_cuda / pose_encoding_to_extri_intri from here. The pose of every view is the (4, 4) w2c whose top rows come from
pose_encoding_to_extri_intri (decoded in fp32: a bf16 decode gives non-orthonormal rotations) and whose last row is
[0, 0, 0, 1], the format of the harness interfaces (infer_cameras_w2c). The relative-pose metric (rotation and
translation-direction angle per view pair) is scale-free, so the translation scale does not matter.

The main() below dumps the harness's own 10-category Co3Dv2 run (seq-id map
datasets/seq-id-maps/CO3Dv2_relpose_seq-id-map_seed42.json, scored by the overlay's relpose/eval_angle.py with
RELPOSE_PRED_ROOT); it is NOT the paper protocol, which uses all 51 categories (eval/geometry/score_co3d51.py).
Views are fed in the seq-id-map order (dataset.get_data(sequence_name, ids)), the same order as the GT extrinsics.

  python scene_recon/run_qwen35.py scene_recon/bench/infer_relpose_co3d.py --ckpt <ckpt>/camera_head.pt \
      --recons_root $G2VLM_RECONS_ROOT --model_name uspace [--limit_seqs 1]
"""
import argparse
import json
import os
import os.path as osp
import sys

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

from eval_scene_recon import load_model, make_collator, to_cuda  # noqa: E402
from dataset_scene_recon import DEFAULT_PROMPT, DEFAULT_SOLUTION  # noqa: E402
from model.vggt_imports.pose_enc import pose_encoding_to_extri_intri  # noqa: E402


def _build_item(pil_imgs):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--recons_root", required=True)
    ap.add_argument("--dataset", default="CO3Dv2")
    ap.add_argument("--model_name", default="uspace")
    ap.add_argument("--max_pixels", type=int, default=262144)
    ap.add_argument("--limit_seqs", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--temporal_order", action="store_true",
                    help="feed frames sorted by frame id (video order) and un-permute preds back to "
                         "seq-id-map order; the pairwise metric is unchanged. Diagnostic for streaming "
                         "models, which the default random-order CO3D protocol puts out of distribution.")
    args = ap.parse_args()

    args.recons_root = osp.abspath(args.recons_root)
    os.chdir(args.recons_root)
    sys.path.insert(0, args.recons_root)  # so `datasets.*` import

    seed = int(os.environ.get("RELPOSE_SEED", "42"))
    data_cfg = OmegaConf.load(osp.join(args.recons_root, "configs/data/relpose-angular.yaml"))
    # inject `seed` so the ${seed} interpolation in seq_id_map resolves
    OmegaConf.update(data_cfg, "seed", seed, force_add=True)
    dinfo = data_cfg[args.dataset]
    dataset = __import__("hydra").utils.instantiate(dinfo.cfg)
    seq_id_map_path = str(dinfo.seq_id_map)
    with open(seq_id_map_path, "r") as f:
        seq_id_map = json.load(f)

    out_dir = osp.join(args.recons_root, "outputs", "relpose_pred", args.model_name, args.dataset)
    os.makedirs(out_dir, exist_ok=True)

    proc, model, has_depth = load_model(args.ckpt)
    collator = make_collator(proc, model.config, args.max_pixels)

    seqs = list(seq_id_map.items())
    if args.limit_seqs > 0:
        seqs = seqs[: args.limit_seqs]

    n_done = 0
    for seq_name, ids in seqs:
        out_path = osp.join(out_dir, f"{seq_name.replace('/', '-')}.npy")
        if not args.overwrite and osp.exists(out_path):
            print(f"[skip] {seq_name} (exists)")
            continue
        batch = dataset.get_data(sequence_name=seq_name, ids=ids)
        filelist = batch["image_paths"]

        order = np.argsort(ids, kind="stable") if args.temporal_order else np.arange(len(ids))
        pil_imgs = [Image.open(filelist[k]).convert("RGB") for k in order]
        collated = collator([_build_item(pil_imgs)])
        mi = to_cuda(collated)
        with torch.no_grad():
            out = model(**mi)

        # predicted pose encoding (1,S,9) -> w2c extrinsics (S,3,4); intrinsics unused.
        cam9 = out.camera_pred[0:1].float()  # (1,S,9); fp32 decode (see the module docstring)
        # image_size_hw only affects intrinsics; poses are size-invariant. Use a
        # nominal square; relpose metric never touches intrinsics.
        extr, _ = pose_encoding_to_extri_intri(cam9, image_size_hw=(512, 512))
        extr = extr[0].float().cpu().numpy()  # (S,3,4) w2c
        S = extr.shape[0]
        w2c = np.tile(np.eye(4, dtype=np.float64)[None], (S, 1, 1))  # (S,4,4)
        w2c[:, :3, :] = extr
        if args.temporal_order:  # pred i belongs to original index order[i]
            unperm = np.empty_like(w2c)
            unperm[order] = w2c
            w2c = unperm
        assert S == len(ids), f"{S} preds vs {len(ids)} ids for {seq_name}"
        np.save(out_path, w2c.astype(np.float64))
        n_done += 1
        print(f"[done] {seq_name}: {w2c.shape} -> {osp.relpath(out_path, args.recons_root)}")

    print(f"[summary] dumped {n_done} sequences to {osp.relpath(out_dir, args.recons_root)}")


if __name__ == "__main__":
    main()
