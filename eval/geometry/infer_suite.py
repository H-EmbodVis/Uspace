"""Uspace geometry inference for the paper benchmarks that are not run inside the G2VLM harness dumpers:

  co3d51   Co3Dv2 camera pose, all 51 categories (2,508 test sequences), frozen seed-42 map of 10 randomly ordered
           views per sequence (manifests/co3d51.json); one forward per sequence, 512 px, w2c of every view
  sintel   video depth, 14 sequences / 643 frames, every frame in temporal order, one causal forward per sequence
  kitti    video depth, 13 drives / 1,269 frames (MonST3R KITTI preprocessing), as sintel
  scannet  video depth + video pose, 100 ScanNet-v2 test scenes x 90 frames, one causal forward per sequence

The model sees the frames causally (streaming attention); depth of frame t uses the per-frame scale predicted at
frame t ("causal" depth units). Must be launched through scene_recon/run_qwen35.py (Qwen3.5 class swap):

  python scene_recon/run_qwen35.py eval/geometry/infer_suite.py --ckpt <ckpt>/camera_head.pt --task co3d51 \
      --name uspace_4b --out_dir outputs/geometry [--data_root <datas>] [--shard 0/1] [--limit 2]

Outputs (resumable; existing predictions are kept):
  <out_dir>/relpose_pred/<name>/CO3Dv2/<seq>.npy                (10, 4, 4) w2c          -> score_co3d51.py
  <out_dir>/videodepth/<name>/<dataset>/<seq>/frame_XXXX.npy     per-frame depth          -> score_video_depth.py
  <out_dir>/scannet_poses/<name>/scannetv2/<seq>.npy             (90, 4, 4) w2c          -> score_scannet_pose.py
"""
import argparse
import importlib.util
import json
import os
import os.path as osp
import sys
import time

os.environ.setdefault("SCENE_RECON_IMAGE_RESAMPLE", "bicubic")
os.environ.setdefault("SCENE_RECON_DEPTH_INTERP", "bilinear")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

HERE = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, HERE)
import geo_common as C  # noqa: E402

BENCH = osp.join(C.REPO, "scene_recon", "bench")
sys.path[:0] = [C.REPO, osp.join(C.REPO, "scene_recon"), BENCH]
MAX_PIXELS = 262144


def load(path, mod):
    spec = importlib.util.spec_from_file_location(mod, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def save_npy(p, arr):
    tmp = p + ".tmp"
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, p)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True, help="<checkpoint>/camera_head.pt")
    ap.add_argument("--task", required=True, choices=["co3d51", "sintel", "kitti", "scannet"])
    ap.add_argument("--name", default="uspace", help="model name (output sub-directory)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--data_root", default=None, help="benchmark data root (default $USPACE_GEO_DATA or <recons>/datas)")
    ap.add_argument("--recons_root", default=None, help="G2VLM harness (default $G2VLM_RECONS_ROOT)")
    ap.add_argument("--shard", default="0/1", help="k/n: this process runs sequences i with i %% n == k")
    ap.add_argument("--limit", type=int, default=0, help=">0: first N sequences only (smoke test)")
    a = ap.parse_args()
    root = C.data_root(a.data_root, a.recons_root)
    out = osp.abspath(a.out_dir)
    print("RUNTIME torch", torch.__version__, "| task", a.task, "| data", root, "| out", out, flush=True)

    if a.task == "co3d51":
        dmp = load(osp.join(BENCH, "infer_relpose_co3d.py"), "uspace_co3d_dumper")
        proc, model, _ = dmp.load_model(a.ckpt)
        collator = dmp.make_collator(proc, model.config, MAX_PIXELS)
        items = C.co3d51_items(root)
        items = C.shard(items[: a.limit] if a.limit else items, a.shard)
        d = osp.join(out, "relpose_pred", a.name, "CO3Dv2")
        os.makedirs(d, exist_ok=True)
        for i, it in enumerate(items):
            p = osp.join(d, it["seq"] + ".npy")
            if osp.exists(p):
                z = np.load(p)
                assert z.shape == (10, 4, 4) and np.isfinite(z).all(), p
                continue
            pil = []
            for f in it["imgs"]:
                with Image.open(f) as im:
                    pil.append(im.convert("RGB"))
            mi = dmp.to_cuda(collator([dmp._build_item(pil)]))
            with torch.no_grad():
                result = model(**mi)
            ext, _ = dmp.pose_encoding_to_extri_intri(result.camera_pred[0:1].float(), image_size_hw=(512, 512))
            arr = np.tile(np.eye(4, dtype=np.float64)[None], (len(pil), 1, 1))
            arr[:, :3, :] = ext[0].float().cpu().numpy()
            assert arr.shape == (10, 4, 4) and np.isfinite(arr).all()
            save_npy(p, arr)
            if (i + 1) % 100 == 0 or i < 2:
                print(time.strftime("%H:%M:%S"), "CO3D51", i + 1, "/", len(items), flush=True)
        print("COMPLETE co3d51", len(items), flush=True)
        return 0

    m = load(osp.join(BENCH, "infer_videodepth.py"), "uspace_video_depth_module")
    proc, model, has_depth = m.load_model(a.ckpt)
    assert has_depth, "checkpoint has no depth head"
    coll = m.build_collator(proc, model, MAX_PIXELS)
    from eval_scene_recon import v10_cfg
    cfg = v10_cfg(model.config)

    if a.task in ("sintel", "kitti"):
        items = C.video_items(a.task, root)
        items = C.shard(items[: a.limit] if a.limit else items, a.shard)
        for it in items:
            dest = osp.join(out, "videodepth", a.name, a.task, it["seq"])
            if osp.exists(osp.join(dest, "_time.json")):
                continue
            start = time.time()
            o, _ = m.forward_video(model, coll, it["imgs"])
            depths, units = m.depth_frames(o, len(it["imgs"]), "causal", cfg)
            assert len(depths) == it["n_frames"] and all(np.isfinite(x).all() for x in depths)
            os.makedirs(dest, exist_ok=True)
            for i, dep in enumerate(depths):
                np.save(osp.join(dest, f"frame_{i:04d}.npy"), dep.astype(np.float32))
            sec = time.time() - start
            with open(osp.join(dest, "_time.json"), "w") as f:
                json.dump(dict(time=float(sec), frames=len(depths)), f)
            print(time.strftime("%H:%M:%S"), "VDEPTH", a.task, it["seq"], len(depths), round(sec, 2), flush=True)
            del o, depths
            torch.cuda.empty_cache()
        print("COMPLETE", a.task, len(items), flush=True)
        return 0

    # scannet: one causal forward per sequence -> per-frame depth + w2c poses
    from infer_relpose_distance import cam9_to_w2c
    items = C.scannet_items(root)
    items = C.shard(items[: a.limit] if a.limit else items, a.shard)
    for it in items:
        dest = osp.join(out, "videodepth", a.name, "scannetv2", it["seq"])
        pose_f = osp.join(out, "scannet_poses", a.name, "scannetv2", it["seq"] + ".npy")
        if osp.exists(osp.join(dest, "_time.json")) and osp.exists(pose_f):
            continue
        n = it["n_frames"]
        start = time.time()
        o, ntok = m.forward_video(model, coll, it["imgs"])
        depths, units = m.depth_frames(o, n, "causal", cfg)
        w = cam9_to_w2c(o.camera_pred[0:1])
        assert len(depths) == n and all(np.isfinite(x).all() for x in depths)
        assert w.shape == (n, 4, 4) and np.isfinite(w).all()
        os.makedirs(dest, exist_ok=True)
        for i, dep in enumerate(depths):
            np.save(osp.join(dest, f"frame_{i:04d}.npy"), dep.astype(np.float32))
        os.makedirs(osp.dirname(pose_f), exist_ok=True)
        np.save(pose_f, w)
        sec = time.time() - start
        with open(osp.join(dest, "_time.json"), "w") as f:
            json.dump(dict(time=float(sec), frames=n), f)
        print(time.strftime("%H:%M:%S"), "SCANNET", it["seq"], n, ntok, round(sec, 2), flush=True)
        del o, depths
        torch.cuda.empty_cache()
    print("COMPLETE scannet", len(items), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
