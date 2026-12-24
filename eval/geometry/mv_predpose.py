"""Uspace native point maps on ETH3D and 7-Scenes (paper Tab. 1 "Point map" columns): predicted cameras and
predicted depth only, no ground truth at inference.

Per sequence, the harness views (manifests/mv.json; ETH3D keyframe every 5 images, 7-Scenes dense every 40, same
views and order as the harness get_data) go through ONE forward. Depth is resized to the GT image size (bilinear,
align_corners=True), cameras are decoded in fp32 at that size (pose_encoding_to_extri_intri), and the point map is
the harness unproject_depth_map_to_point_map. Scale convention "causal" (the paper numbers): frame t uses its own
predicted scale s_t for its depth (depth_norm_t x s_t) and its translation (t_norm_t x s_t), so the point map of
frame t depends only on frames <= t. "offline" (s of the last frame for every frame) is available as a diagnostic.

  python scene_recon/run_qwen35.py eval/geometry/mv_predpose.py --ckpt <ckpt>/camera_head.pt \
      --out_root outputs/geometry/mv_recon_pred --name uspace [--datasets ETH3D,7scenes-dense] [--limit 1]

Writes <out_root>/<name>_predpose_causal/<dataset>/<key>.npy, (N, H, W, 3) float32, the MV_RECON_PRED_ROOT layout
read by the harness mv_recon/eval.py (Umeyama Sim(3) + ICP, Acc / Comp; scripts/eval_geometry.sh pointmap runs it
through run_harness.py).
"""
import argparse
import importlib.util
import json
import os
import os.path as osp
import sys

os.environ.setdefault("SCENE_RECON_IMAGE_RESAMPLE", "bicubic")
os.environ.setdefault("SCENE_RECON_DEPTH_INTERP", "bilinear")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

HERE = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, HERE)
import geo_common as C  # noqa: E402

SUFFIX = {"offline": "_predpose_chk", "causal": "_predpose_causal"}


def load_by_path(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out_root", required=True, help="prediction root (= MV_RECON_PRED_ROOT for scoring)")
    ap.add_argument("--name", default="uspace")
    ap.add_argument("--recons_root", default=None, help="G2VLM harness (default $G2VLM_RECONS_ROOT)")
    ap.add_argument("--data_root", default=None, help="benchmark data root (default $USPACE_GEO_DATA or <recons>/datas)")
    ap.add_argument("--datasets", default="ETH3D,7scenes-dense")
    ap.add_argument("--modes", default="causal", help="comma list of causal (paper) / offline (diagnostic)")
    ap.add_argument("--max_pixels", type=int, default=262144)
    ap.add_argument("--limit", type=int, default=0, help=">0: first N sequences per dataset (smoke test)")
    args = ap.parse_args()
    recons = C.recons_root(args.recons_root)
    root = C.data_root(args.data_root, recons)
    out_root = osp.abspath(args.out_root)
    modes = [x for x in args.modes.split(",") if x]
    assert all(x in SUFFIX for x in modes), modes
    dmp = load_by_path(osp.join(C.REPO, "scene_recon/bench/infer_mv_pointclouds_dtu.py"), "uspace_mv_dumper")
    geo = load_by_path(osp.join(recons, "models/vggt/utils/geometry.py"), "g2vlm_vggt_geometry")
    proc, model, _ = dmp.load_model(osp.abspath(args.ckpt))
    collator = dmp.make_collator(proc, model.config, args.max_pixels)
    cfg = dmp.v10_cfg(model.config)
    assert cfg["geom_norm"] == "anchor", cfg
    man = C.mv_manifest(root)
    os.makedirs(out_root, exist_ok=True)
    scales = open(osp.join(out_root, f"predpose_scales_{args.name}.jsonl"), "a")
    for ds in args.datasets.split(","):
        items = man[ds]["items"][: args.limit] if args.limit else man[ds]["items"]
        for it in items:
            H, W = it["data_hw"]
            pil = [Image.open(p).convert("RGB") for p in it["imgs"]]
            mi = dmp.to_cuda(collator([dmp._build_item(pil)]))
            with torch.no_grad():
                out = model(**mi)
            cam9 = out.camera_pred[0:1].float()
            extr0, intr = dmp.pose_encoding_to_extri_intri(cam9, image_size_hw=(H, W))
            extr0 = extr0[0].float().cpu().numpy()
            intr = intr[0].float().cpu().numpy()
            rec = {"ds": ds, "seq": it["seq"], "n": len(pil)}
            for mode in modes:
                mo = dmp.to_metric(out, mi, cfg, mode, 0)
                if mo["depth"] is None or mo["s"] is None:
                    raise RuntimeError(f"{mode}: no metric output ({mo['label']})")
                dstack = np.zeros((len(pil), H, W), dtype=np.float32)
                for i, dp in enumerate(mo["depth"]):
                    d = F.interpolate(dp.float()[None, None], size=(H, W), mode="bilinear", align_corners=True)
                    dstack[i] = d[0, 0].cpu().numpy()
                s = mo["s"].float().cpu().numpy()
                extr = extr0.copy()
                if mode == "offline":
                    extr[:, :, 3] *= float(s[0])        # one scale (last frame) for every frame
                else:
                    extr[:, :, 3] *= s[:, None]          # frame t: its own s_t
                pts = geo.unproject_depth_map_to_point_map(dstack[..., None], extr, intr)
                assert list(pts.shape) == it["gt_pts_shape"], (pts.shape, it["gt_pts_shape"])
                p = osp.join(out_root, args.name + SUFFIX[mode], ds, f"{it['key']}.npy")
                os.makedirs(osp.dirname(p), exist_ok=True)
                np.save(p, pts.astype(np.float32))
                rec[mode] = {"s": s.tolist(), "sig_hat": mo["sig_hat"], "label": mo["label"]}
            scales.write(json.dumps(rec) + "\n")
            scales.flush()
            print(f"[done] {ds}/{it['seq']}: {len(pil)} views", flush=True)
            del out
            torch.cuda.empty_cache()
    scales.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
