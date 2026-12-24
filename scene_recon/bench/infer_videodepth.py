"""Dump uspace per-frame depth for the G2VLM videodepth benchmark. The paper numbers (Sintel / KITTI / ScanNet) are
dumped by eval/geometry/infer_suite.py, which imports load_model / build_collator / forward_video / depth_frames
from here (one causal forward per sequence, depth_units "causal").

The harness's videodepth/eval.py is already decoupled (like monodepth): it globs
  outputs/videodepth/<model>/<dataset>/<seq>/*.npy      (sorted = GT order)
  outputs/videodepth/<model>/<dataset>/<seq>/_time.json {"time": s, "frames": N}
so no harness patch is needed; this script only writes those files.

Protocol (configs/evaluation/videodepth.yaml + utils/depth.py):
  - frames: all images of the 14 Sintel sequences (final pass, 20-50 frames), fed in ONE
    forward in sorted-file-name (temporal) order, exactly as infer_relpose_distance.py;
  - eval: pred cv2-resized (bicubic) to GT size; GT valid = 0 < d < 70; ONE alignment per
    SEQUENCE over all its frames (align=scale&shift: LAD scale+shift fit; align=scale:
    IRLS scale), pred clipped to <= 70; AbsRel, delta<1.25 etc. averaged over sequences
    weighted by valid-pixel count. Per-sequence alignment makes it a test of the
    temporal consistency of the depth scale. The harness scores Sintel on the GPU
    (utils/depth.py: use_gpu True), so the scoring step needs CUDA as monodepth does.
Units (--depth_units, recorded in <dataset>/_meta.json):
  raw    `depth_pred` as returned (traj ckpts: meters; anchor ckpts: the depth head's own
         units, one free factor per window);
  norm   anchor ckpts: depth_pred / sig_hat (self-normalized, ~sigma0 units; sig_hat = the
         GT-free frame-0 statistic of eval_scene_recon.gtfree_sig_hat — the forward's own
         depth_sig_hat is computed over the dummy item's mask, i.e. not the training
         definition; a per-sequence fit removes either factor anyway);
  causal anchor + mlp_frame ckpts: norm x s_t, s_t = exp(clamp(camera_log_scale_frames[t]))
         per frame (eval_scene_recon.to_metric "causal": the metric depth a streaming user gets);
  auto   (default) causal when the forward returns depth_sig_hat and per-frame log scales,
         else raw. traj ckpts -> raw meters, anchor ckpts -> causal metric, so both arms are
         scored on their deployed metric output; the per-sequence fit then removes one
         global factor and what is left is the frame-to-frame scale drift.

--oracle gt: no model; writes 2.5 x GT depth (sanity check of the scoring path).

  python3 $USPACE_ROOT/scene_recon/bench/infer_videodepth.py --ckpt /path/to/camera_head.pt \
      --recons_root $G2VLM_RECONS_ROOT --datasets sintel --model_name uspace
"""
import argparse
import json
import os
import os.path as osp
import sys
import time

import numpy as np
import torch
from omegaconf import OmegaConf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from infer_relpose_distance import (  # noqa: E402  (also puts uspace on sys.path)
    build_collator, forward_video, load_harness_module, load_model)


def depth_frames(out, n, units, cfg=None):
    """(list of n (H,W) fp32 arrays of sample 0, resolved units); see --depth_units.
    cfg: eval_scene_recon.v10_cfg of the model (anchor statistic / cap of the GT-free
    normalizer); None = the forward's depth_sig_hat."""
    raw = [d.float().cpu() for d in out.depth_pred[:n]]
    sig = getattr(out, "depth_sig_hat", None)
    log_s = getattr(out, "camera_log_scale_frames", None)
    if units == "auto":
        units = "causal" if sig is not None and log_s is not None else "raw"
    if units == "raw":
        return [d.numpy() for d in raw], units
    if sig is None:
        raise ValueError(f"--depth_units {units}: the forward returned no depth_sig_hat (traj checkpoint)")
    if cfg is not None:
        from eval_scene_recon import gtfree_sig_hat  # noqa: E402
        s0 = float(log_s[0, 0].float().clamp(-10, 10).exp()) if log_s is not None else None
        cam = getattr(out, "camera_pred", None)
        fov = cam[0, 0, 7:9].float().tolist() if cam is not None else None
        sig0, _ = gtfree_sig_hat(raw[0], cfg["anchor_stat"], cap=cfg["anchor_max_range_m"], s0=s0, fov=fov)
    else:
        sig0 = float(sig[0]) if torch.isfinite(sig[0]) else None
    if sig0 is None:
        raise ValueError(f"--depth_units {units}: no finite frame-0 normalizer")
    norm = [d / float(sig0) for d in raw]
    if units == "norm":
        return [d.numpy() for d in norm], units
    if log_s is None:
        raise ValueError("--depth_units causal: no camera_log_scale_frames (scale_head_type != mlp_frame)")
    s = torch.exp(log_s[0, :n].float().clamp(-10, 10)).cpu()  # same clamp as camera_scale_pred
    return [(d * s[k]).numpy() for k, d in enumerate(norm)], units


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="", help="camera_head_*.pt (not needed with --oracle)")
    ap.add_argument("--recons_root", required=True,
                    help="G2VLM/eval_code/recons dir (holds configs/ + datas/ symlinks)")
    ap.add_argument("--datasets", default="sintel", help="comma-separated keys of configs/data/depth.yaml")
    ap.add_argument("--model_name", required=True, help="output subdir under outputs/videodepth/")
    ap.add_argument("--out_root", default="", help="default <recons_root>/outputs/videodepth")
    ap.add_argument("--max_pixels", type=int, default=262144)
    ap.add_argument("--limit_seqs", type=int, default=0, help=">0: cap seqs per dataset (smoke)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--depth_units", choices=["auto", "raw", "norm", "causal"], default="auto",
                    help="which depth to write (module docstring); auto = causal metric for "
                         "anchor ckpts, raw meters for traj ckpts")
    ap.add_argument("--oracle", choices=["gt"], default=None,
                    help="write 2.5 x GT depth instead of running a model (scoring sanity check)")
    args = ap.parse_args()
    if not args.oracle and not args.ckpt:
        ap.error("--ckpt is required unless --oracle is given")

    args.recons_root = osp.abspath(args.recons_root)
    args.ckpt = osp.abspath(args.ckpt) if args.ckpt else ""
    out_root = osp.abspath(args.out_root) if args.out_root else osp.join(
        args.recons_root, "outputs", "videodepth")
    os.chdir(args.recons_root)  # dataset yaml paths are relative to the recons root
    files_mod = load_harness_module(args.recons_root, "utils/files.py", "g2vlm_utils_files")
    data_cfg = OmegaConf.create(
        {"data": OmegaConf.load(osp.join(args.recons_root, "configs/data/depth.yaml"))}).data

    model = collator = depth_mod = cfg = None
    if args.oracle:
        depth_mod = load_harness_module(args.recons_root, "utils/depth.py", "g2vlm_utils_depth")
    else:
        proc, model, has_depth = load_model(args.ckpt)
        if not has_depth:
            print("[warn] ckpt carries no depth_head — depth uses BASE head (untrained on this data)")
        collator = build_collator(proc, model, args.max_pixels)
        from eval_scene_recon import v10_cfg  # noqa: E402  (uspace is on sys.path via infer_relpose_distance)
        cfg = v10_cfg(model.config)

    n_fail = 0
    for dataset_name in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        if dataset_name not in data_cfg or data_cfg[dataset_name].get("type") != "video":
            raise ValueError(f"{dataset_name}: not a video dataset in configs/data/depth.yaml")
        dinfo = data_cfg[dataset_name]
        seqs = files_mod.get_all_sequences(dinfo)
        if args.limit_seqs > 0:
            seqs = seqs[: args.limit_seqs]
        # dataset-level record (the scorer only globs <seq>/*.npy, so this is not read)
        meta_path = osp.join(out_root, args.model_name, dataset_name, "_meta.json")
        meta = {}
        if osp.exists(meta_path) and not args.overwrite:
            with open(meta_path) as f:
                meta = json.load(f)
        meta.update({"model_name": args.model_name, "dataset": dataset_name,
                     "ckpt": args.ckpt or None, "oracle": args.oracle,
                     "geom_norm": getattr(model.config, "geom_norm", "traj") if model is not None else None,
                     "depth_units_arg": args.depth_units, "max_pixels": args.max_pixels,
                     "resample_env": {k: os.environ.get(k) for k in
                                      ("SCENE_RECON_IMAGE_RESAMPLE", "SCENE_RECON_DEPTH_INTERP")}})
        meta.setdefault("seqs", {})
        for seq in seqs:
            filelist = files_mod.list_imgs_a_sequence(dinfo, seq)
            n_gt = len(files_mod.list_depths_a_sequence(dinfo, seq))
            save_dir = osp.join(out_root, args.model_name, dataset_name, seq)
            if not args.overwrite and osp.exists(osp.join(save_dir, "_time.json")):
                print(f"[skip] {dataset_name}/{seq} (exists)")
                continue
            if not filelist or len(filelist) != n_gt:
                print(f"[FAIL] {dataset_name}/{seq}: {len(filelist)} images vs {n_gt} GT depths")
                n_fail += 1
                continue
            t0 = time.time()
            if args.oracle:
                depths = [2.5 * depth_mod.EVAL_DEPTH_METADATA[dataset_name]["depth_read_func"](p)
                          for p in files_mod.list_depths_a_sequence(dinfo, seq)]
                units = "oracle_gt_x2.5"
            else:
                out, _ = forward_video(model, collator, filelist)
                try:
                    depths, units = depth_frames(out, len(out.depth_pred), args.depth_units, cfg)
                except ValueError as e:
                    print(f"[FAIL] {dataset_name}/{seq}: {e}")
                    n_fail += 1
                    continue
                finally:
                    del out
                    torch.cuda.empty_cache()
            dt = time.time() - t0
            if len(depths) != len(filelist) or not all(np.isfinite(d).all() for d in depths):
                print(f"[FAIL] {dataset_name}/{seq}: {len(depths)} finite depth maps expected {len(filelist)}")
                n_fail += 1
                continue
            os.makedirs(save_dir, exist_ok=True)
            for i, d in enumerate(depths):  # same names as videodepth/utils.py::save_depth_maps
                np.save(osp.join(save_dir, f"frame_{i:04d}.npy"), d.astype(np.float32))
            with open(osp.join(save_dir, "_time.json"), "w") as f:  # written last = completion marker
                json.dump({"time": dt, "frames": len(filelist)}, f, indent=4)
            meta["seqs"][seq] = {"frames": len(depths), "units": units, "seconds": round(dt, 3)}
            print(f"[done] {dataset_name}/{seq}: {len(depths)} frames {depths[0].shape} ({units}), {dt:.1f}s")

        meta["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        os.makedirs(osp.dirname(meta_path), exist_ok=True)
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=1)

    if n_fail:
        print(f"[summary] {n_fail} sequences FAILED (not written; the scorer will stop on them)")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
