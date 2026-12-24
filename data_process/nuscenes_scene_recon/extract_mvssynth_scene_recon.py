#!/usr/bin/env python
"""
MVS-Synth (DeepMVS, GTA-V urban scenes; 120 sequences x 100 frames) -> uspace scene_recon npz + jsonl
(source "mvssynth").

Input: data/MVS-Synth/extracted/GTAV_540/<seq>/{images/NNNN.png, depths/NNNN.exr, poses/NNNN.json} (960x540,
extracted from the verified GTAV_540.tar.gz; README: depth = half-float EXR, sky / zero-disparity = inf;
pose json = {extrinsic: 4x4 world-to-camera with det(R) = -1, f_x, f_y, c_x, c_y}).

Conversion:
  * camera: the json extrinsic maps world points into an OpenCV camera frame (x right, y down, z forward) of a
    MIRRORED world (det -1). w2c = E @ diag(1, 1, -1) mirrors the world back to a right-handed frame; the camera
    frame, the intrinsics and every image / depth stay untouched, so projections are identical.
  * intrinsics: per frame (f_x, f_y, c_x, c_y) at 960x540, pixel-corner convention as given.
  * depth: planar z (reprojection inliers 0.98-0.99 at a 5-frame gap; euclidean-range reading 0.27-0.33).
    Units are the pose units, NOT metres: pedestrians measure ~15 units and the camera sits ~37 units above the
    road while a person's head is far below the horizon (camera ~2x person height) -> 1 unit ~ 0.10-0.12 m.
    So the source is NON-METRIC (is_metric False), stored in native units.
    inf (sky) / NaN / <= 0 -> 0; then the LingBot-Map MVS-Synth rule on the raw values: zero values above the
    frame's 98th percentile or above 1000. Half resolution (480x270, INTER_NEAREST), uint16, depth_scale 50.
  * RGB: PNG -> JPEG q95 at 960x540 (no resize: <= 1024 wide).
  * one record per sequence, frames in capture order; frames with < 10 % valid depth dropped.
  * split: 6 sequences first by sha1("mvssynth/<seq>") -> val; the rest train.

Usage: OPENCV_IO_ENABLE_OPENEXR=1 python3 -I extract_mvssynth_scene_recon.py [--seqs 0000 ...] [--num_workers 8]
       [--skip_existing] [--tag T]
"""
import os
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import argparse
import glob
import hashlib
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

cv2.setNumThreads(1)
MS = os.path.join(os.environ.get("USPACE_DATA_ROOT", "data"), "MVS-Synth")
SRC = f"{MS}/extracted/GTAV_540"
WORLD_FLIP = np.diag([1.0, 1.0, -1.0])
DSCALE, MAX_DEPTH, PCT = 50.0, 1000.0, 98.0  # native units (~0.1 m), see docstring
N_VAL = 6
PROMPT = ("These are consecutive frames from a camera moving through a city street scene. "
          "Estimate the depth of every pixel and the camera pose of each frame.")
SOLUTION = "OK, I will reconstruct the scene from these frames."


def save_npz(path, arrays):
    import zipfile
    with zipfile.ZipFile(path, "w", allowZip64=True) as zf:
        for k, a in arrays.items():
            zi = zipfile.ZipInfo(k + ".npy", date_time=(2026, 10, 19, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED if a.dtype == object else zipfile.ZIP_DEFLATED
            zi._compresslevel = 1
            with zf.open(zi, "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(a), allow_pickle=True)


def val_seqs(seqs):
    return set(sorted(seqs, key=lambda s: hashlib.sha1(f"mvssynth/{s}".encode()).hexdigest())[:N_VAL])


def clean_depth(d):
    d = np.asarray(d, np.float32)
    ok = np.isfinite(d) & (d > 0) & (d <= MAX_DEPTH)
    if ok.any():
        ok &= d <= np.percentile(d[ok], PCT)
    return np.where(ok, d, 0.0).astype(np.float32)


def build_seq(args):
    seq, out_dir, jpeg_q, split = args
    t0 = time.time()
    key = f"mvssynth_{seq}"
    npz_path = os.path.join(out_dir, f"{key}.npz")
    try:
        names = sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{SRC}/{seq}/images/*.png"))
        jpegs, depths, w2cs, Ks, kept, vfrac = [], [], [], [], [], []
        H = W = None
        for nm in names:
            ip, dp, pp = (f"{SRC}/{seq}/images/{nm}.png", f"{SRC}/{seq}/depths/{nm}.exr", f"{SRC}/{seq}/poses/{nm}.json")
            if not (os.path.exists(dp) and os.path.exists(pp)):
                continue
            im = cv2.imread(ip, cv2.IMREAD_COLOR)
            d = cv2.imread(dp, cv2.IMREAD_UNCHANGED)
            if im is None or d is None:
                continue
            if d.ndim == 3:
                d = d[..., 0]
            H, W = im.shape[:2]
            if d.shape != (H, W):
                continue
            c = json.load(open(pp))
            E = np.asarray(c["extrinsic"], np.float64)
            w2c = (E @ np.diag([1.0, 1.0, 1.0, 1.0]))[:3].copy()
            w2c[:, :3] = w2c[:, :3] @ WORLD_FLIP
            if not np.all(np.isfinite(w2c)) or np.linalg.det(w2c[:, :3]) < 0.99:
                continue
            dz = cv2.resize(clean_depth(d), (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
            vf = float((dz > 0).mean())
            if vf < 0.1:
                continue
            ok, enc = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
            if not ok:
                continue
            jpegs.append(enc.reshape(-1))
            depths.append(np.clip(np.round(dz * DSCALE), 0, 65535).astype(np.uint16))
            w2cs.append(w2c.astype(np.float32))
            Ks.append([float(c["f_x"]), float(c["f_y"]), float(c["c_x"]), float(c["c_y"])])
            kept.append(nm); vfrac.append(vf)
    except Exception as e:
        return seq, f"error:{type(e).__name__}:{e}:{traceback.format_exc()[-300:]}", None
    if len(kept) < 8:
        return seq, f"too-few-frames:{len(kept)}", None
    rgbo = np.empty(len(jpegs), dtype=object)
    for i, b in enumerate(jpegs):
        rgbo[i] = b
    os.makedirs(out_dir, exist_ok=True)
    tmp = npz_path + ".tmp.npz"
    save_npz(tmp, dict(rgb_jpeg=rgbo, depth_mm=np.stack(depths), w2c=np.stack(w2cs),
                       intrinsics=np.array(Ks, np.float32), depth_hw=np.array([H // 2, W // 2], np.int32),
                       frame_names=np.array(kept)))
    os.replace(tmp, npz_path)
    frames = [{"image": f"{npz_path}::rgb_jpeg::{i}", "depth_path": f"{npz_path}::depth_mm::{i}",
               "depth_scale": DSCALE, "width": W, "height": H, "intrinsics": [round(x, 3) for x in Ks[i]],
               "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2cs[i]], "frame": nm}
              for i, nm in enumerate(kept)]
    hfov = float(np.degrees(2 * np.arctan(W / 2 / np.median([k[0] for k in Ks]))))
    rec = {"scene": key, "source": "mvssynth", "num_frames": len(frames), "npz": npz_path, "is_metric": False,
           "split": split, "mvssynth_seq": seq, "hfov_deg": round(hfov, 2),
           "valid_frac_med": round(float(np.median(vfrac)), 3), "prompt": PROMPT, "solution": SOLUTION,
           "frames": frames}
    return seq, f"ok:{time.time() - t0:.0f}s", rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=f"{MS}/uspace_v13")
    ap.add_argument("--seqs", nargs="*", default=None)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--jpeg_quality", type=int, default=95)
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    seqs = sorted(os.path.basename(p) for p in glob.glob(f"{SRC}/[0-9][0-9][0-9][0-9]"))
    val = val_seqs(seqs)
    if a.seqs:
        seqs = [s for s in seqs if s in set(a.seqs)]
    if a.skip_existing:
        seqs = [s for s in seqs if not os.path.exists(os.path.join(a.out_dir, f"mvssynth_{s}.npz"))]
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f"scene_recon_mvssynth{a.tag}.jsonl")
    print(f"[mvssynth] {len(seqs)} sequences -> {out}; val = {sorted(val)}", flush=True)
    n_ok = n_fr = 0
    with open(out + ".partial", "w") as w, ProcessPoolExecutor(max_workers=a.num_workers) as ex:
        futs = [ex.submit(build_seq, (s, a.out_dir, a.jpeg_quality, "val" if s in val else "train")) for s in seqs]
        for k, fut in enumerate(as_completed(futs), 1):
            seq, st, rec = fut.result()
            if rec:
                n_ok += 1; n_fr += rec["num_frames"]
                w.write(json.dumps(rec) + "\n"); w.flush()
            print(f"[mvssynth] {k}/{len(futs)} {seq} {st} total {n_ok} recs {n_fr} frames", flush=True)
    os.replace(out + ".partial", out)
    print(f"[mvssynth] DONE {n_ok} records {n_fr} frames", flush=True)


if __name__ == "__main__":
    main()
