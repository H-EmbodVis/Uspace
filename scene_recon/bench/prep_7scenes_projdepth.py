"""Generate 7Scenes `.depth.proj.png` (depth registered to the RGB sensor) for the
G2VLM mv_recon eval, which reads `.depth.proj.png` (not the raw `.depth.png`).

Reimplements datasets/preprocess/prepare_7scenes.py (skimage->imageio, TestSplit
only, explicit --root). Fixed factory calibration (depth sensor -> RGB sensor),
no external files needed. Writes `<root>/<scene>/seq-XX/frame-*.depth.proj.png`.

  python prep_7scenes_projdepth.py --root /path/to/7Scenes/prepared [--jobs 8]
"""
import argparse
import os
import os.path as osp
import warnings

import numpy as np
import imageio.v2 as iio
from joblib import Parallel, delayed

focal_length = 525.0     # RGB focal
d_focal_length = 585.0   # depth-sensor focal
img_w, img_h = 640, 480

# depth-sensor -> RGB-sensor extrinsic (factory calibration; same as upstream)
d_to_rgb = np.array([
    [9.9996518012567637e-01, 2.6765126468950343e-03, -7.9041012313000904e-03, -2.5558943178152542e-02],
    [-2.7409311281316700e-03, 9.9996302803027592e-01, -8.1504520778013286e-03, 1.0109636268061706e-04],
    [7.8819942130445332e-03, 8.1718328771890631e-03, 9.9993554558014031e-01, 2.0318321729487039e-03],
    [0, 0, 0, 1],
])


def _register_one(depthpath):
    outpath = depthpath.replace("depth.png", "depth.proj.png")
    depth = iio.imread(depthpath).astype(np.float32) / 1000.0  # mm -> m
    d_h, d_w = depth.shape

    eye = np.zeros((4, d_h, d_w))
    eye[0] = 0.5 + np.dstack([np.arange(0, d_w)] * d_h)[0].T
    eye[1] = 0.5 + np.dstack([np.arange(0, d_h)] * d_w)[0]
    eye = eye.reshape(4, -1)
    dflat = depth.reshape(-1)

    mask = (dflat > 0) & (dflat < 100)
    eye = eye[:, mask]
    dflat = dflat[mask]

    eye[0] -= d_w / 2
    eye[1] -= d_h / 2
    eye[0:2] /= d_focal_length
    eye[0] *= dflat
    eye[1] *= dflat
    eye[2] = dflat
    eye[3] = 1

    eye = np.matmul(d_to_rgb, eye)
    dproj = eye[2]
    eye[0] /= dproj
    eye[1] /= dproj
    eye[0:2] *= focal_length
    eye[0] += img_w / 2
    eye[1] += img_h / 2

    reg = np.ones((img_h, img_w), dtype=np.float32) * 2e3
    xs = np.round(eye[0]).astype(int)
    ys = np.round(eye[1]).astype(int)
    valid = (xs >= 0) & (ys >= 0) & (ys < d_h) & (xs < d_w)
    for x, y, d in zip(xs[valid], ys[valid], dproj[valid]):
        if d < reg[y, x]:
            reg[y, x] = d
    reg[reg > 1e3] = 0
    reg = (1000 * reg).astype(np.uint16)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        iio.imwrite(outpath, reg)


def _scene_frames(root, scene):
    with open(osp.join(root, scene, "TestSplit.txt")) as f:
        seqs = ["seq-" + s.strip()[len("sequence"):].zfill(2) for s in f if s.strip()]
    frames = []
    for seq in seqs:
        sd = osp.join(root, scene, seq)
        frames += [osp.join(sd, f) for f in os.listdir(sd) if f.endswith("depth.png")]
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    scenes = [d for d in ["chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs"]
              if osp.isdir(osp.join(args.root, d))]
    all_frames = []
    for s in scenes:
        all_frames += _scene_frames(args.root, s)
    if not args.overwrite:
        all_frames = [p for p in all_frames
                      if not osp.exists(p.replace("depth.png", "depth.proj.png"))]
    print(f"[7scenes-proj] {len(all_frames)} frames to register across {len(scenes)} scenes")
    Parallel(n_jobs=args.jobs, verbose=5)(delayed(_register_one)(p) for p in all_frames)
    print("[7scenes-proj] done")


if __name__ == "__main__":
    main()
