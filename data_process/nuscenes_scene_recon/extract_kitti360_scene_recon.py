#!/usr/bin/env python
"""
Extract a scene_recon list from KITTI-360 (Liao et al. 2022; Karlsruhe 2013, 9 drives, rectified perspective cam 00
1408x376 + Velodyne HDL-64), data expansion. No overlap with our KITTI eval (2011 KITTI raw drives).

KEY DESIGN (conventions of the official kitti360scripts):
  * cam0 (rectified) -> world = poses.txt[frame] (IMU->world, 3x4) @ calib_cam_to_pose[image_00] @ inv(R_rect_00);
    only frames listed in poses.txt have a pose; extrinsics_w2c = its inverse.
  * Depth = Velodyne projected into the rectified cam 00: x_cam = R_rect_00 @ inv(cam_to_velo) @ x_velo,
    z > 0.5 m, P_rect_00 projection, nearest point per pixel (z-buffer), uint16 mm PNG (sparse, ~5% of pixels;
    scan with QS like nuScenes / Waymo). K = P_rect_00[:3, :3].
  * Untar only image_00/data_rect and velodyne_points/data per drive (zips stay in raw/).
  * Records: per drive, every `stride`-th posed frame, chunks of <= `chunk` frames.
"""
import argparse
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

PROMPT = ("These are consecutive frames from a camera on a car driving through a street. Estimate the metric depth "
          "of every pixel and the camera pose of each frame.")
SOLUTION = "OK, I will reconstruct the scene from these frames."
W, H = 1408, 376


def _rows(path):
    out = {}
    for ln in open(path):
        if ":" in ln:
            k, v = ln.split(":", 1)
            try:
                out[k.strip()] = np.array(v.split(), np.float64)
            except ValueError:
                pass
    return out


def calib(root):
    c = os.path.join(root, "calibration")
    p = _rows(os.path.join(c, "perspective.txt"))
    P = p["P_rect_00"].reshape(3, 4)
    Rr = np.eye(4); Rr[:3, :3] = p["R_rect_00"].reshape(3, 3)
    c2p = np.eye(4); c2p[:3] = _rows(os.path.join(c, "calib_cam_to_pose.txt"))["image_00"].reshape(3, 4)
    c2v = np.eye(4); c2v[:3] = np.loadtxt(os.path.join(c, "calib_cam_to_velo.txt")).reshape(3, 4)
    return P, Rr, c2p, c2v


def untar_drive(raw, out_root, drive):
    mark = os.path.join(out_root, drive, ".untar_ok")
    if os.path.exists(mark):
        return
    for part, pat in (("image_00", f"{drive}/image_00/data_rect/*"), ("velodyne", f"{drive}/velodyne_points/data/*")):
        subprocess.run(["unzip", "-q", "-o", os.path.join(raw, f"{drive}_{part}.zip"), pat, "-d", out_root], check=True)
    open(mark, "w").close()


def depth_frame(args):
    velo, out, P, T_v2r = args
    if os.path.exists(out):
        return True
    pts = np.fromfile(velo, np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
    X = (T_v2r[:3, :3] @ pts.T + T_v2r[:3, 3:4])
    X = X[:, X[2] > 0.5]
    uvw = P[:, :3] @ X + P[:, 3:4]
    u = np.floor(uvw[0] / uvw[2]).astype(np.int64)
    v = np.floor(uvw[1] / uvw[2]).astype(np.int64)
    z = X[2]
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z = u[ok], v[ok], z[ok]
    o = np.argsort(-z)  # far first, near overwrites
    d = np.zeros((H, W), np.float64)
    d[v[o], u[o]] = z[o]
    q = np.round(d * 1000.0)
    q[q > 65535] = 0
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cv2.imwrite(out + ".tmp.png", q.astype(np.uint16))
    os.replace(out + ".tmp.png", out)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=150)
    ap.add_argument("--min_frames", type=int, default=16)
    ap.add_argument("--drives", nargs="*", default=None)
    ap.add_argument("--num_workers", type=int, default=16)
    a = ap.parse_args()
    raw, root = os.path.abspath(a.raw), os.path.abspath(a.out_root)
    os.makedirs(root, exist_ok=True)
    for z in ("calibration.zip", "data_poses.zip"):
        subprocess.run(["unzip", "-q", "-o", os.path.join(raw, z), "-d", root], check=True)
    P, Rr, c2p, c2v = calib(root)
    T_v2r = Rr @ np.linalg.inv(c2v)
    drives = a.drives or sorted({f.split("_image_00")[0] for f in os.listdir(raw) if f.endswith("_image_00.zip")})
    nr = nf = 0
    with open(a.out + ".tmp", "w") as fo, ProcessPoolExecutor(a.num_workers) as ex:
        for drive in drives:
            untar_drive(raw, root, drive)
            poses = {}
            for ln in open(os.path.join(root, drive, "poses.txt")):
                v = ln.split()
                M = np.eye(4); M[:3] = np.array(v[1:13], np.float64).reshape(3, 4)
                poses[int(v[0])] = M
            fids = [f for f in sorted(poses) if
                    os.path.exists(os.path.join(root, drive, "image_00", "data_rect", f"{f:010d}.png")) and
                    os.path.exists(os.path.join(root, drive, "velodyne_points", "data", f"{f:010d}.bin"))][::a.stride]
            jobs = [(os.path.join(root, drive, "velodyne_points", "data", f"{f:010d}.bin"),
                     os.path.join(root, drive, "depth_velo_mm", f"{f:010d}.png"), P, T_v2r) for f in fids]
            list(ex.map(depth_frame, jobs, chunksize=16))
            frames = []
            for f in fids:
                c2w = poses[f] @ c2p @ np.linalg.inv(Rr)
                R = c2w[:3, :3]
                u_, s_, vt_ = np.linalg.svd(R)
                R = u_ @ vt_
                w2c = np.concatenate([R.T, (-R.T @ c2w[:3, 3])[:, None]], 1)
                frames.append({"image": os.path.join(root, drive, "image_00", "data_rect", f"{f:010d}.png"),
                               "depth_path": os.path.join(root, drive, "depth_velo_mm", f"{f:010d}.png"),
                               "depth_scale": 1000.0, "width": W, "height": H,
                               "intrinsics": [round(P[0, 0], 4), round(P[1, 1], 4), round(P[0, 2], 4), round(P[1, 2], 4)],
                               "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2c], "frame": f"{f:010d}"})
            n_chunks = max(1, round(len(frames) / a.chunk))
            b = np.linspace(0, len(frames), n_chunks + 1).astype(int)
            for c in range(n_chunks):
                sub = frames[b[c]:b[c + 1]]
                if len(sub) < a.min_frames:
                    continue
                fo.write(json.dumps({"scene": f"kitti360_{drive}__c{c:03d}", "source": "kitti360", "num_frames": len(sub),
                                     "is_metric": True, "split": "train", "prompt": PROMPT, "solution": SOLUTION,
                                     "drive": drive, "chunk": c, "frame_stride": a.stride, "frames": sub}) + "\n")
                nr += 1
                nf += len(sub)
            fo.flush()
            print(f"[kitti360] {drive}: {len(fids)} frames, total records {nr} frames {nf}", flush=True)
    os.replace(a.out + ".tmp", a.out)
    print(f"[kitti360] DONE records={nr} frames={nf} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
