"""Uspace monocular depth on the G2VLM harness benchmarks (paper Tab. 1 "Monocular depth": Sintel, NYU-v2).

Every image is one single-frame forward (the image is its own one-frame stream). The dump is the model's causal metric
depth (eval_scene_recon.to_metric: the self-normalised prediction divided by the GT-free frame-0 statistic and
multiplied by the predicted scale of that frame); the harness score fits a per-image scale anyway, so only the shape
of the depth map matters.

The harness monodepth/eval.py is decoupled from the model: it globs <output_dir>/<model>/<dataset>/[<seq>/]*.npy,
pairs prediction and GT by sort order, resizes the prediction to the GT size and fits a per-image scale (IRLS). This
script iterates the images exactly as the harness does (its dataset config + get_all_sequences / list_imgs_a_sequence)
and writes one 2-D float32 .npy per GT image:
  <out_root>/<model>/<dataset>/<seq>/<stem>.npy    (video datasets, e.g. sintel)
  <out_root>/<model>/nyu-v2/<stem>.npy             (image datasets)

  python scene_recon/run_qwen35.py scene_recon/bench/infer_monodepth_g2vlm.py --ckpt <ckpt>/camera_head.pt \
      --recons_root $G2VLM_RECONS_ROOT --datasets sintel,nyu-v2 --model_name uspace --out_root outputs/geometry/monodepth \
      [--limit_seqs 1] [--limit_imgs 5]
(driver: scripts/eval_geometry.sh mono)
"""
import argparse
import glob
import os
import os.path as osp
import sys

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
try:
    from tqdm import tqdm
except ImportError:  # progress bars are optional
    def tqdm(iterable, **kwargs):
        return iterable

HERE = os.path.dirname(os.path.abspath(__file__))
# uspace layout: this file lives in <uspace>/scene_recon/bench/. The repo root holds
# `model`; eval_scene_recon / dataset_scene_recon live in <uspace>/scene_recon.
USPACE_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SCENE_RECON_DIR = os.path.join(USPACE_ROOT, "scene_recon")
sys.path.insert(0, USPACE_ROOT)
sys.path.insert(0, SCENE_RECON_DIR)

# Uspace inference plumbing.
from eval_scene_recon import load_model, make_collator, to_cuda, to_metric, v10_cfg  # noqa: E402
from dataset_scene_recon import DEFAULT_PROMPT, DEFAULT_SOLUTION  # noqa: E402


def _seq_list(dcfg):
    """Mirror utils.files.get_all_sequences: sorted seq dir names, or None for mono."""
    dtype = dcfg.get("type", "video")
    if dtype == "mono":
        return [None]
    ls = dcfg.ls_all_seqs
    if isinstance(ls, str):
        seqs = [d for d in os.listdir(ls) if osp.isdir(osp.join(ls, d))]
    else:
        seqs = list(ls)
    return sorted(seqs)


def _imgs_a_seq(dcfg, seq):
    """Mirror utils.files.list_imgs_a_sequence, but resolve the img.path template
    manually. The yaml uses OmegaConf interpolation `${data.<ds>.root_path}` that
    only resolves under the full hydra composition; loaded standalone it would be
    dangling, so we substitute root_path -> img.path ourselves. img.path is e.g.
    "${data.sintel.root_path}/final/{seq}" — take the tail after root_path."""
    root = dcfg.root_path
    raw = OmegaConf.to_container(dcfg, resolve=False)
    tmpl = raw["img"]["path"]  # unresolved, contains ${...} prefix + tail
    tail = tmpl.split("}", 1)[1] if "}" in tmpl else tmpl  # "/final/{seq}"
    subdir = (root + tail).format(seq=seq)
    return sorted(glob.glob(f"{subdir}/*.{dcfg.img.ext}"))


def _build_item(pil_img):
    """Minimal single-frame SceneReconDataset item for pure inference.

    Only `images`/`prompt` drive the forward's depth head; the GT-label fields
    (depth_maps / extrinsics / intrinsics) are consumed by the collator solely
    to build training labels we discard, so identity/dummy values of the right
    shape are fine (depth head predicts regardless in eval mode)."""
    W, H = pil_img.size
    dummy_depth = np.ones((H, W), dtype=np.float32)
    dummy_extr = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=np.float64)  # (3,4)
    dummy_intr = np.array([[W, 0, W / 2.0], [0, W, H / 2.0], [0, 0, 1]], dtype=np.float64)  # (3,3)
    return {
        "scene": "infer",
        "images": [pil_img],
        "depth_maps": [dummy_depth],
        "extrinsics": [dummy_extr],
        "intrinsics": [dummy_intr],
        "source": "g2vlm",
        "source_id": 0,
        "prompt": DEFAULT_PROMPT,
        "solution": DEFAULT_SOLUTION,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="<checkpoint>/camera_head.pt")
    ap.add_argument("--recons_root", required=True,
                    help="G2VLM/eval_code/recons dir (holds configs/ + datas/ symlinks)")
    ap.add_argument("--datasets", default="sintel,nyu-v2",
                    help="comma-separated keys present in configs/data/depth.yaml")
    ap.add_argument("--model_name", default="uspace",
                    help="output subdir under outputs/monodepth/<model_name>/")
    ap.add_argument("--max_pixels", type=int, default=262144)
    ap.add_argument("--limit_seqs", type=int, default=0, help=">0: cap seqs (smoke)")
    ap.add_argument("--limit_imgs", type=int, default=0, help=">0: cap imgs/seq (smoke)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--out_root", default="",
                    help="prediction root (default <recons_root>/outputs/monodepth); dumps go to <out_root>/<model_name>/")
    args = ap.parse_args()
    args.out_root = osp.abspath(args.out_root) if args.out_root else ""
    args.ckpt = osp.abspath(args.ckpt)

    # Dataset yaml paths (datas/...) are relative to the recons root; chdir so
    # they resolve exactly like the hydra evals do (their work_dir == cwd).
    args.recons_root = osp.abspath(args.recons_root)
    os.chdir(args.recons_root)
    depth_cfg = OmegaConf.load(osp.join(args.recons_root, "configs/data/depth.yaml"))
    out_root = osp.join(args.out_root if args.out_root else osp.join(args.recons_root, "outputs", "monodepth"),
                        args.model_name)

    proc, model, has_depth = load_model(args.ckpt)
    if not has_depth:
        print("[warn] ckpt carries no depth_head — depth uses BASE head (untrained on this data)")
    collator = make_collator(proc, model.config, args.max_pixels)
    cfg = v10_cfg(model.config)
    anchor = cfg["geom_norm"] == "anchor"
    print(f"[units] geom_norm={cfg['geom_norm']}: "
          + ("causal metric depth = pred / sig_hat_gtfree * exp(log_s_0)" if anchor
             else "raw depth prediction (meters)"))
    warned = False

    for dataset_name in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        if dataset_name not in depth_cfg:
            raise ValueError(f"{dataset_name} not in configs/data/depth.yaml")
        dcfg = depth_cfg[dataset_name]
        seqs = _seq_list(dcfg)
        if args.limit_seqs > 0:
            seqs = seqs[: args.limit_seqs]
        for seq in seqs:
            filelist = _imgs_a_seq(dcfg, seq)
            if args.limit_imgs > 0:
                filelist = filelist[: args.limit_imgs]
            save_dir = osp.join(out_root, dataset_name, seq) if seq is not None else osp.join(out_root, dataset_name)
            os.makedirs(save_dir, exist_ok=True)
            desc = f"{dataset_name}/{seq}" if seq else dataset_name
            for f in tqdm(filelist, desc=desc):
                stem = osp.splitext(osp.basename(f))[0]
                npy_path = osp.join(save_dir, f"{stem}.npy")
                if not args.overwrite and osp.exists(npy_path):
                    continue
                pil = Image.open(f).convert("RGB")
                batch = collator([_build_item(pil)])
                mi = to_cuda(batch)
                with torch.no_grad():
                    out = model(**mi)
                if anchor:
                    m = to_metric(out, mi, cfg, "causal", 0)
                    if m["depth"] is None and not warned:
                        print("[warn] anchor ckpt without a scale output: dumping the "
                              "self-normalised depth (pred / depth_sig_hat)")
                        warned = True
                    d = m["depth"] if m["depth"] is not None else m["depth_norm"]
                    depth = d[0].float().cpu().numpy()  # (H_f, W_f) causal metric depth
                else:
                    depth = out.depth_pred[0].float().cpu().numpy()  # (H_f, W_f) metric meters
                np.save(npy_path, depth)
            print(f"[done] {desc}: {len(filelist)} imgs -> {osp.relpath(save_dir, args.recons_root)}")


if __name__ == "__main__":
    main()
