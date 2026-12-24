#!/usr/bin/env python
"""
Extract a scene_recon list from Virtual KITTI 2 (Cabon et al. 2020; Unity re-creation of 5 KITTI drives x 10
weather / camera variations x stereo cameras, 1242x375, dense metric depth), data expansion.

KEY DESIGN:
  * Scene20 is EXCLUDED: it re-creates KITTI raw 2011_10_03_drive_0047, one of our KITTI eval drives (colleague's
    dataset inventory). Scene01/02/06/18 are used.
  * Untars only rgb/, depth/ and textgt/ into <out_root> (flow / segmentation tars are not needed).
  * Depth: uint16 PNG in cm; the sky is 65535 (655.35 m), which passes the 1 km sanitize ceiling, so we rewrite each
    frame to depth_clean/ with raw >= 65000 -> 0 and use depth_scale 100.
  * textgt: extrinsic.txt rows "frame cameraID r11 r12 r13 t1 r21 r22 r23 t2 r31 r32 r33 t3 0 0 0 1" (world->camera),
    intrinsic.txt rows "frame cameraID fx fy cx cy".
  * Records: per (scene, variation, camera), every `stride`-th frame, chunks of <= `chunk` frames.
"""
import argparse
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

SCENES = ["Scene01", "Scene02", "Scene06", "Scene18"]  # Scene20 = KITTI drive_0047 (eval) -> excluded
PROMPT = ("These are consecutive frames from a camera on a car driving through a street. Estimate the metric depth "
          "of every pixel and the camera pose of each frame.")
SOLUTION = "OK, I will reconstruct the scene from these frames."


def _orth(R):
    u, _, vt = np.linalg.svd(R)
    Rn = u @ vt
    if np.linalg.det(Rn) < 0:
        u[:, -1] *= -1
        Rn = u @ vt
    return Rn


def untar(raw, out_root):
    mark = os.path.join(out_root, ".untar_ok")
    if os.path.exists(mark):
        return
    os.makedirs(out_root, exist_ok=True)
    for t in ["vkitti_2.0.3_rgb.tar", "vkitti_2.0.3_depth.tar"]:
        subprocess.run(["tar", "xf", os.path.join(raw, t), "-C", out_root, "--wildcards"] + [f"{s}/*" for s in SCENES],
                       check=True)
    subprocess.run(["tar", "xzf", os.path.join(raw, "vkitti_2.0.3_textgt.tar.gz"), "-C", out_root], check=True)
    open(mark, "w").close()


def build(args):
    root, scene, var, cam, stride, chunk, min_frames = args
    d = os.path.join(root, scene, var)
    ci = int(cam[-1])
    E, K = {}, {}
    for ln in open(os.path.join(d, "extrinsic.txt")).read().splitlines()[1:]:
        v = ln.split()
        if int(v[1]) == ci:
            E[int(v[0])] = np.array(v[2:], np.float64).reshape(4, 4)
    for ln in open(os.path.join(d, "intrinsic.txt")).read().splitlines()[1:]:
        v = ln.split()
        if int(v[1]) == ci:
            K[int(v[0])] = [float(x) for x in v[2:6]]
    rgb_dir, dep_dir = os.path.join(d, "frames", "rgb", cam), os.path.join(d, "frames", "depth", cam)
    out_dir = os.path.join(d, "frames", "depth_clean", cam)
    os.makedirs(out_dir, exist_ok=True)
    frames = []
    for f in sorted(E)[::stride]:
        img, dep = os.path.join(rgb_dir, f"rgb_{f:05d}.jpg"), os.path.join(dep_dir, f"depth_{f:05d}.png")
        if f not in K or not (os.path.exists(img) and os.path.exists(dep)):
            continue
        dc = os.path.join(out_dir, f"depth_{f:05d}.png")
        if not os.path.exists(dc):
            raw = cv2.imread(dep, cv2.IMREAD_UNCHANGED)
            if raw is None:
                continue
            raw[raw >= 65000] = 0
            cv2.imwrite(dc + ".tmp.png", raw)
            os.replace(dc + ".tmp.png", dc)
        e = E[f]
        if not np.isfinite(e).all():
            continue
        w2c = np.concatenate([_orth(e[:3, :3]), e[:3, 3:4]], 1)
        frames.append({"image": img, "depth_path": dc, "depth_scale": 100.0, "width": 1242, "height": 375,
                       "intrinsics": [round(x, 4) for x in K[f]],
                       "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2c], "frame": f"{f:05d}"})
    recs = []
    n_chunks = max(1, round(len(frames) / chunk))
    b = np.linspace(0, len(frames), n_chunks + 1).astype(int)
    for c in range(n_chunks):
        sub = frames[b[c]:b[c + 1]]
        if len(sub) >= min_frames:
            recs.append({"scene": f"vkitti2_{scene}_{var}_{cam}__c{c:02d}", "source": "vkitti2", "num_frames": len(sub),
                         "is_metric": True, "split": "train", "prompt": PROMPT, "solution": SOLUTION,
                         "vkitti_scene": scene, "variation": var, "camera": cam, "chunk": c, "frame_stride": stride,
                         "frames": sub})
    return f"{scene}/{var}/{cam}", recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=150)
    ap.add_argument("--min_frames", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=16)
    a = ap.parse_args()
    root = os.path.abspath(a.out_root)
    untar(os.path.abspath(a.raw), root)
    jobs = []
    for s in SCENES:
        for var in sorted(os.listdir(os.path.join(root, s))):
            if os.path.exists(os.path.join(root, s, var, "extrinsic.txt")):
                for cam in ("Camera_0", "Camera_1"):
                    jobs.append((root, s, var, cam, a.stride, a.chunk, a.min_frames))
    print(f"[vkitti2] {len(jobs)} sequences (Scene20 excluded)", flush=True)
    nr = nf = 0
    with ProcessPoolExecutor(a.num_workers) as ex, open(a.out + ".tmp", "w") as f:
        for name, recs in ex.map(build, jobs):
            for r in recs:
                f.write(json.dumps(r) + "\n")
                nr += 1
                nf += r["num_frames"]
    os.replace(a.out + ".tmp", a.out)
    print(f"[vkitti2] DONE records={nr} frames={nf} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
