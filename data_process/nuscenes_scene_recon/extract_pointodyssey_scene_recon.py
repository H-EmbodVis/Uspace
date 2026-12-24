#!/usr/bin/env python
"""
Extract a multi-frame reconstruction list from PointOdyssey (Zheng et al., ICCV'23; synthetic long dynamic
sequences, humans/animals/objects, Blender render 960x540), emitting the scene_recon.jsonl schema. data
expansion.

Layout (data/PointOdyssey/extracted/<split>/<scene>/, untarred without normals/ and masks/):
    rgbs/rgb_NNNNN.jpg  depths/depth_NNNNN.png  anno.npz {intrinsics (N,3,3), extrinsics (N,4,4) world->cam, trajs...}
KEY DESIGN:
  * Frames are referenced IN PLACE (no repacking): image = rgbs/*.jpg, depth = uint16 PNG with depth_scale 65.535,
    i.e. meters = raw / 65535 * 1000 (the official PointOdyssey decode); the loader divides raw by depth_scale.
  * POSE: anno extrinsics are stored in reduced precision; R is re-orthonormalised (SVD), t kept. w2c (3,4).
  * FRAMES = every `stride`-th frame (default 3 = 0.1 s at 30 fps, like DynReplica); one record per scene.
  * is_metric True (scenes are built at real-world scale; checked by Q0 reprojection consistency, not assumed).
Usage:
    python extract_pointodyssey_scene_recon.py --po_root data/PointOdyssey/extracted --split train \
        --out data_process/nuscenes_scene_recon/pointodyssey_split/scene_recon_pointodyssey_train.jsonl
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

PROMPT = ("These are consecutive frames from a camera moving through a scene with moving people, animals or "
          "objects. Estimate the metric depth of every pixel and the camera pose of each frame.")
SOLUTION = "OK, I will reconstruct the scene from these frames."
DEPTH_SCALE = 65.535


def _orth(R):
    u, _, vt = np.linalg.svd(R)
    Rn = u @ vt
    if np.linalg.det(Rn) < 0:
        u[:, -1] *= -1
        Rn = u @ vt
    return Rn


def build(args):
    scene_dir, split, stride, min_frames = args
    scene = os.path.basename(scene_dir)
    try:
        z = np.load(os.path.join(scene_dir, "anno.npz"))
        K, E = z["intrinsics"].astype(np.float64), z["extrinsics"].astype(np.float64)
    except Exception as e:  # noqa: BLE001
        return scene, f"anno-error:{type(e).__name__}", None
    rgbs = set(os.listdir(os.path.join(scene_dir, "rgbs")))
    deps = set(os.listdir(os.path.join(scene_dir, "depths")))
    n = min(len(K), len(E))
    frames = []
    for i in range(0, n, stride):
        im, dp = f"rgb_{i:05d}.jpg", f"depth_{i:05d}.png"
        if im not in rgbs or dp not in deps:
            continue
        e = E[i]
        if not np.isfinite(e).all() or not np.isfinite(K[i]).all():
            continue
        w2c = np.concatenate([_orth(e[:3, :3]), e[:3, 3:4]], 1)
        k = K[i]
        frames.append({
            "image": os.path.join(scene_dir, "rgbs", im),
            "depth_path": os.path.join(scene_dir, "depths", dp),
            "depth_scale": DEPTH_SCALE,
            "width": 960, "height": 540,
            "intrinsics": [round(float(k[0, 0]), 4), round(float(k[1, 1]), 4), round(float(k[0, 2]), 4),
                           round(float(k[1, 2]), 4)],
            "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2c],
            "frame": f"{i:05d}",
        })
    if len(frames) < min_frames:
        return scene, "too-few-frames", None
    rec = {"scene": f"pointodyssey_{split}_{scene}", "source": "pointodyssey", "num_frames": len(frames),
           "is_metric": True, "split": split, "prompt": PROMPT, "solution": SOLUTION, "frames": frames}
    return scene, "ok", rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--po_root", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--min_frames", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=16)
    a = ap.parse_args()
    root = os.path.join(os.path.abspath(a.po_root), a.split)
    scenes = sorted(os.path.join(root, d) for d in os.listdir(root)
                    if os.path.isdir(os.path.join(root, d)) and os.path.exists(os.path.join(root, d, "anno.npz")))
    print(f"[po] {len(scenes)} scenes under {root}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    stats, nf = {}, 0
    tmp = a.out + ".tmp"
    with ProcessPoolExecutor(a.num_workers) as ex, open(tmp, "w") as f:
        for scene, st, rec in ex.map(build, [(s, a.split, a.stride, a.min_frames) for s in scenes]):
            stats[st.split(":")[0]] = stats.get(st.split(":")[0], 0) + 1
            if rec:
                nf += rec["num_frames"]
                f.write(json.dumps(rec) + "\n")
            else:
                print(f"[po] skip {scene}: {st}", flush=True)
    os.replace(tmp, a.out)
    print(f"[po] DONE {stats} frames={nf} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
