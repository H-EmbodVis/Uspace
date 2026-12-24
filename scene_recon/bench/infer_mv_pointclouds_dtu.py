"""Uspace multi-view point maps in the G2VLM harness mv_recon layout (helpers + a dumper).

eval/geometry/mv_predpose.py (paper Tab. 1 "Point map": predicted cameras + depth, causal scale) imports
load_model / make_collator / _build_item / to_cuda / to_metric / v10_cfg / pose_encoding_to_extri_intri from here.

The main() below is a diagnostic variant, not used for the paper: depth of ONE forward over the sampled views
(offline metric depth of eval_scene_recon.to_metric, scale of the last frame), resized to the GT image size and
unprojected into the dataset's GT cameras after a per-sequence median scale (depth quality with known cameras);
--predpose instead unprojects with the predicted cameras and the offline scale. Output:
<recons_root>/outputs/mv_recon_pred/<model>/<dataset>/<key>.npy, scored with the overlay's mv_recon/eval.py
(MV_RECON_PRED_ROOT).

  python scene_recon/run_qwen35.py scene_recon/bench/infer_mv_pointclouds_dtu.py --ckpt <ckpt>/camera_head.pt \
      --recons_root $G2VLM_RECONS_ROOT --dataset ETH3D --model_name uspace [--limit_seqs 1] [--predpose]
"""
import argparse
import json
import os
import os.path as osp
import sys

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
# uspace layout: this file lives in <uspace>/scene_recon/bench/. The repo root holds
# `model`; eval_scene_recon / dataset_scene_recon live in <uspace>/scene_recon.
USPACE_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SCENE_RECON_DIR = os.path.join(USPACE_ROOT, "scene_recon")
sys.path.insert(0, USPACE_ROOT)
sys.path.insert(0, SCENE_RECON_DIR)

from eval_scene_recon import load_model, make_collator, to_cuda, to_metric, v10_cfg  # noqa: E402
from dataset_scene_recon import DEFAULT_PROMPT, DEFAULT_SOLUTION  # noqa: E402
from model.vggt_imports.pose_enc import pose_encoding_to_extri_intri  # noqa: E402


def _build_item(pil_imgs):
    """Minimal N-frame scene item; GT-label fields are dummies (we only read depth)."""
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
    ap.add_argument("--dataset", default="DTU")
    ap.add_argument("--model_name", default="uspace")
    ap.add_argument("--max_pixels", type=int, default=262144)
    ap.add_argument("--limit_seqs", type=int, default=0)
    ap.add_argument("--predpose", action="store_true",
                    help="also unproject with the predicted pose+scale (diagnostic)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    args.recons_root = osp.abspath(args.recons_root)
    os.chdir(args.recons_root)
    sys.path.insert(0, args.recons_root)  # so `datasets.*` / `models.vggt.*` import
    from models.vggt.utils.geometry import unproject_depth_map_to_point_map  # noqa: E402

    mv_cfg = OmegaConf.load(osp.join(args.recons_root, "configs/data/mv_recon.yaml"))
    dinfo = mv_cfg[args.dataset]
    # load_img_size comes from the evaluation config (512); pass it into the dataset
    dataset = __import__("hydra").utils.instantiate(
        OmegaConf.merge(dinfo.cfg, {"load_img_size": 512}))
    with open(dinfo.seq_id_map, "r") as f:
        seq_id_map = json.load(f)

    model_tag = f"{args.model_name}_predpose" if args.predpose else args.model_name
    out_dir = osp.join(args.recons_root, "outputs", "mv_recon_pred", model_tag, args.dataset)
    os.makedirs(out_dir, exist_ok=True)

    proc, model, has_depth = load_model(args.ckpt)
    if not has_depth:
        print("[warn] ckpt has no depth_head — using BASE head")
    collator = make_collator(proc, model.config, args.max_pixels)
    cfg = v10_cfg(model.config)
    anchor = cfg["geom_norm"] == "anchor"
    print(f"[units] geom_norm={cfg['geom_norm']}: "
          + ("offline: depth = pred / sig_hat_gtfree * s_last, predpose t x s_last" if anchor
             else "raw metric depth; predpose t x camera_scale_pred"))

    seqs = list(seq_id_map.items())
    if args.limit_seqs > 0:
        seqs = seqs[: args.limit_seqs]

    for seq_name, ids in seqs:
        out_path = osp.join(out_dir, f"{seq_name.replace('/', '-')}.npy")
        if not args.overwrite and osp.exists(out_path):
            print(f"[skip] {seq_name} (exists)")
            continue
        data = dataset.get_data(sequence_name=seq_name, ids=ids)
        filelist = data["image_paths"]
        gt_pts = data["pointclouds"]              # (N,H,W,3) GT world frame
        data_h, data_w = data["images"].shape[-2:]
        gt_extr = np.asarray(data["extrs"])       # (N,3,4) world->cam @ load_img_size
        gt_intr = np.asarray(data["intrs"])       # (N,3,3) @ load_img_size
        gt_depth = np.asarray(data["depths"])     # (N,H,W) GT metric depth @ load_img_size

        # whole window, one forward -> per-frame metric depth
        pil_imgs = [Image.open(p).convert("RGB") for p in filelist]
        batch = collator([_build_item(pil_imgs)])
        mi = to_cuda(batch)
        with torch.no_grad():
            out = model(**mi)
        # resize each predicted depth to GT (data_h, data_w)
        depth_list = out.depth_pred
        scale = 1.0  # translation multiplier for --predpose (same unit as depth_list)
        if anchor:
            mo = to_metric(out, mi, cfg, "offline", 0)
            if mo["depth"] is not None:
                depth_list, scale = mo["depth"], float(mo["s"][0])
            else:  # no scale output: depth and t both stay in the self-normalised unit
                depth_list, scale = mo["depth_norm"], 1.0
        elif getattr(out, "camera_scale_pred", None) is not None:
            scale = float(out.camera_scale_pred[0].float().cpu())
        depth_stack = np.zeros((len(filelist), data_h, data_w), dtype=np.float32)
        for i, dp in enumerate(depth_list):
            d = dp.float()[None, None]  # (1,1,h,w)
            d = F.interpolate(d, size=(data_h, data_w), mode="bilinear", align_corners=True)
            depth_stack[i] = d[0, 0].cpu().numpy()

        # the predicted depth is METRIC METERS, but DTU GT cameras/depth live in DTU's
        # own (scanner) units (~hundreds). Unprojecting meter-depth into DTU-scale
        # cameras breaks multi-view consistency (per-view point clouds sit at
        # meter scale while camera baselines are ~100x larger), and a single
        # global Sim3 in the eval cannot repair a per-view depth/baseline mismatch.
        # So for the GT-camera variant, median-scale pred depth to GT depth units
        # per sequence (standard scale-invariant depth treatment) before unproject.
        if not args.predpose:
            m_pred = np.median(depth_stack[gt_depth > 1e-4])
            m_gt = np.median(gt_depth[gt_depth > 1e-4])
            if m_pred > 1e-6:
                depth_stack = depth_stack * (m_gt / m_pred)

        if args.predpose:
            # predicted pose+scale -> w2c extrinsics + K at (data_h,data_w)
            cam9 = out.camera_pred[0:1].float()  # (1,S,9); fp32 decode (bf16 R is not orthonormal)
            extr, intr = pose_encoding_to_extri_intri(cam9, image_size_hw=(data_h, data_w))
            extr = extr[0].float().cpu().numpy()  # (S,3,4) w2c
            intr = intr[0].float().cpu().numpy()  # (S,3,3)
            extr = extr.copy()
            extr[:, :, 3] *= scale  # de-normalize translations (same unit as the depth)
            pred_pts = unproject_depth_map_to_point_map(depth_stack[..., None], extr, intr)
        else:
            pred_pts = unproject_depth_map_to_point_map(depth_stack[..., None], gt_extr, gt_intr)

        assert pred_pts.shape == gt_pts.shape, f"{pred_pts.shape} vs GT {gt_pts.shape}"
        np.save(out_path, pred_pts.astype(np.float32))
        print(f"[done] {seq_name}: {pred_pts.shape} -> {osp.relpath(out_path, args.recons_root)}")


if __name__ == "__main__":
    main()
