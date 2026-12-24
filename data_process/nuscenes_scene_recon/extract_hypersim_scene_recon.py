#!/usr/bin/env python
"""
Hypersim (Apple, photoreal synthetic indoor) -> uspace scene_recon npz + jsonl (source "hypersim").

Input (data/Hypersim/raw/<scene>/, downloaded per scene; data/Hypersim/meta/ = github ml-hypersim CSVs):
    images/scene_cam_XX_final_hdf5/frame.NNNN.color.hdf5           HDR linear RGB, 768x1024 float16
    images/scene_cam_XX_geometry_hdf5/frame.NNNN.depth_meters.hdf5  EUCLIDEAN distance to the camera centre (m)
    _detail/cam_XX/camera_keyframe_{positions,orientations}.hdf5    asset units; R_world_from_cam, OpenGL axes
    _detail/metadata_scene.csv                                       meters_per_asset_unit
    meta/metadata_camera_parameters.csv  per-scene M_cam_from_uv (non-standard "tilt-shift" projections)
    meta/metadata_images_split_scene_v1.csv  official split + included_in_public_release

Conversion:
  * camera: A = diag(1,-1,-1) @ M_cam_from_uv @ N (N: pixel-corner coords -> NDC uv, v up) maps a pixel to its
    OpenCV-frame ray. RQ: inv(A) = K R_c (K upper-triangular). If |skew/fx| > 1e-4 or the principal point is
    not exactly representable (always fine) the image is re-sampled to K_n = K without skew via the
    homography p_old ~ K K_n^-1 p_new (pure rotation-free re-projection, same centre); else K_n = K.
    The output camera frame is x_new = R_c x_old, so w2c = R_c @ w2c_cv.
  * depth: distance d along the ray is invariant -> planar z = d / ||K_n^-1 [u+.5, v+.5, 1]||, metres.
    NaN / Inf / <= 0 -> 0 (LingBot rule; Hypersim has no-geometry pixels as NaN). Stored uint16 mm full res.
  * RGB: official Hypersim tonemap (gamma 1/2.2, 90th-percentile brightness -> 0.8), JPEG q95, 1024x768.
  * frames: included_in_public_release and split in {train, val}; test frames never read. One record per
    (scene, camera) trajectory; split field = official split_partition_name.

Usage: PYTHONPATH=<h5py target> python3 extract_hypersim_scene_recon.py --out_dir <data>/Hypersim/uspace_v12 \
          --num_workers 8 [--scenes ai_001_001 ...] [--only_done] [--shard_id K --num_shards S] [--tag T]
"""
import argparse
import csv
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

cv2.setNumThreads(1)
H5 = os.path.join(os.environ.get("USPACE_DATA_ROOT", "data"), "Hypersim")
PROMPT = ("These are consecutive frames from a camera moving through an indoor scene. "
          "Estimate the metric depth of every pixel and the camera pose of each frame.")
SOLUTION = "OK, I will reconstruct the scene from these frames."


def save_npz(path, arrays):
    import zipfile
    with zipfile.ZipFile(path, "w", allowZip64=True) as zf:
        for k, a in arrays.items():
            zi = zipfile.ZipInfo(k + ".npy", date_time=(2026, 10, 18, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED if a.dtype == object else zipfile.ZIP_DEFLATED
            zi._compresslevel = 1
            with zf.open(zi, "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(a), allow_pickle=True)


def camera_from_M(M, W, H):
    import scipy.linalg as sl
    N = np.array([[2.0 / W, 0, -1.0], [0, -2.0 / H, 1.0], [0, 0, 1.0]])
    A = np.diag([1.0, -1.0, -1.0]) @ M @ N
    K, R = sl.rq(np.linalg.inv(A))
    D = np.diag(np.sign(np.diag(K)))
    K, R = K @ D, D @ R
    if np.linalg.det(R) < 0:
        raise ValueError("improper rotation")
    K = K / K[2, 2]
    return K, R


def tonemap(rgb):
    rgb = np.nan_to_num(rgb.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    br = 0.3 * rgb[..., 0] + 0.59 * rgb[..., 1] + 0.11 * rgb[..., 2]
    p90 = np.percentile(br, 90)
    scale = 0.0 if p90 < 1e-4 else np.power(0.8, 2.2) / p90
    return np.clip(np.power(np.maximum(scale * rgb, 0), 1.0 / 2.2), 0, 1)


def build_cam(args_tuple):
    (scene, cam, frames_split, cam_row, out_dir, jpeg_q) = args_tuple
    import h5py
    t0 = time.time()
    key = f"{scene}__{cam}"
    npz_path = os.path.join(out_dir, f"{key}.npz")
    try:
        R0 = os.path.join(H5, "raw", scene)
        mpu = None
        for r in csv.DictReader(open(os.path.join(R0, "_detail", "metadata_scene.csv"))):
            if r["parameter_name"] == "meters_per_asset_unit":
                mpu = float(r["parameter_value"])
        pos = h5py.File(os.path.join(R0, "_detail", cam, "camera_keyframe_positions.hdf5"), "r")["dataset"][:]
        ori = h5py.File(os.path.join(R0, "_detail", cam, "camera_keyframe_orientations.hdf5"), "r")["dataset"][:]
        W = int(float(cam_row["settings_output_img_width"])); H = int(float(cam_row["settings_output_img_height"]))
        M = np.array([[float(cam_row[f"M_cam_from_uv_{i}{j}"]) for j in range(3)] for i in range(3)])
        K, Rc = camera_from_M(M, W, H)
        skew = abs(K[0, 1] / K[0, 0])
        warp = skew > 1e-4
        Kn = K.copy(); Kn[0, 1] = 0.0
        if warp:
            f = 0.5 * (K[0, 0] + K[1, 1]); Kn[0, 0] = Kn[1, 1] = f
        # pixel-centre rays of the output camera
        u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        Kni = np.linalg.inv(Kn)
        rn = np.sqrt((Kni[0, 0] * u + Kni[0, 1] * v + Kni[0, 2]) ** 2 + (Kni[1, 1] * v + Kni[1, 2]) ** 2 + 1.0)
        if warp:
            Hm = K @ Kni  # new pixel (corner coords, +0.5 centres) -> old pixel
            P = np.stack([u, v, np.ones_like(u)], 0).reshape(3, -1)
            Q = Hm @ P
            mx = (Q[0] / Q[2] - 0.5).reshape(H, W).astype(np.float32)
            my = (Q[1] / Q[2] - 0.5).reshape(H, W).astype(np.float32)
        jpegs, depths, w2cs, names, vfrac = [], [], [], [], []
        for fid in sorted(frames_split):
            cf = os.path.join(R0, "images", f"scene_{cam}_final_hdf5", f"frame.{fid:04d}.color.hdf5")
            df = os.path.join(R0, "images", f"scene_{cam}_geometry_hdf5", f"frame.{fid:04d}.depth_meters.hdf5")
            if not (os.path.exists(cf) and os.path.exists(df)):
                continue
            rgb = tonemap(h5py.File(cf, "r")["dataset"][:])
            dist = h5py.File(df, "r")["dataset"][:].astype(np.float32)
            dist = np.where(np.isfinite(dist) & (dist > 0), dist, 0.0).astype(np.float32)
            if warp:
                rgb = cv2.remap(rgb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                dist = cv2.remap(dist, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            z = dist / rn
            vf = float((z > 0).mean())
            if vf < 0.1:
                continue
            c2w = np.eye(4)
            c2w[:3, :3] = ori[fid] @ np.diag([1.0, -1.0, -1.0])
            c2w[:3, 3] = pos[fid] * mpu
            w2c = np.linalg.inv(c2w)
            w2c[:3, :] = Rc @ w2c[:3, :]
            if not np.all(np.isfinite(w2c)):
                continue
            ok, enc = cv2.imencode(".jpg", (rgb[..., ::-1] * 255 + 0.5).astype(np.uint8),
                                   [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
            if not ok:
                continue
            jpegs.append(enc.reshape(-1))
            depths.append(np.clip(np.round(z * 1000.0), 0, 65535).astype(np.uint16))
            w2cs.append(w2c[:3].astype(np.float32))
            names.append(f"frame.{fid:04d}")
            vfrac.append(vf)
    except Exception as e:
        return key, f"error:{type(e).__name__}:{e}:{traceback.format_exc()[-300:]}", None
    if len(names) < 8:
        return key, f"too-few-frames:{len(names)}", None
    rgbo = np.empty(len(jpegs), dtype=object)
    for i, b in enumerate(jpegs):
        rgbo[i] = b
    Kv = [round(float(x), 3) for x in (Kn[0, 0], Kn[1, 1], Kn[0, 2], Kn[1, 2])]
    os.makedirs(out_dir, exist_ok=True)
    tmp = npz_path + ".tmp.npz"
    save_npz(tmp, dict(rgb_jpeg=rgbo, depth_mm=np.stack(depths), w2c=np.stack(w2cs),
                       intrinsics=np.tile(np.array(Kv, np.float32), (len(names), 1)),
                       depth_hw=np.array([H, W], np.int32), frame_names=np.array(names)))
    os.replace(tmp, npz_path)
    split = {frames_split[int(n.split(".")[1])] for n in names}
    frames = [{"image": f"{npz_path}::rgb_jpeg::{i}", "depth_path": f"{npz_path}::depth_mm::{i}",
               "depth_scale": 1000.0, "width": W, "height": H, "intrinsics": Kv,
               "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2cs[i]], "frame": nm}
              for i, nm in enumerate(names)]
    rec = {"scene": key, "source": "hypersim", "num_frames": len(frames), "npz": npz_path, "is_metric": True,
           "split": sorted(split)[0] if len(split) == 1 else "mixed", "hypersim_scene": scene, "camera": cam,
           "warped": bool(warp), "skew": round(skew, 6), "valid_frac_med": round(float(np.median(vfrac)), 3),
           "prompt": PROMPT, "solution": SOLUTION, "frames": frames}
    return key, f"ok:{time.time() - t0:.0f}s", rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=f"{H5}/uspace_v12")
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--only_done", action="store_true", help="only scenes with raw/_manifests/<scene>.done")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--jpeg_quality", type=int, default=95)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    cams = {r["scene_name"]: r for r in csv.DictReader(open(f"{H5}/meta/metadata_camera_parameters.csv"))}
    work = {}
    for r in csv.DictReader(open(f"{H5}/meta/metadata_images_split_scene_v1.csv")):
        if r["included_in_public_release"] != "True" or r["split_partition_name"] not in ("train", "val"):
            continue
        work.setdefault((r["scene_name"], r["camera_name"]), {})[int(r["frame_id"])] = r["split_partition_name"]
    keys = sorted(work)
    if a.scenes:
        keys = [k for k in keys if k[0] in set(a.scenes)]
    if a.only_done:
        keys = [k for k in keys if os.path.exists(f"{H5}/raw/_manifests/{k[0]}.done")]
    keys = [k for i, k in enumerate(keys) if i % a.num_shards == a.shard_id]
    if a.skip_existing:
        keys = [k for k in keys if not os.path.exists(os.path.join(a.out_dir, f"{k[0]}__{k[1]}.npz"))]
    os.makedirs(a.out_dir, exist_ok=True)
    suffix = a.tag + ("" if a.num_shards == 1 else f"_shard{a.shard_id}")
    out = os.path.join(a.out_dir, f"scene_recon_hypersim{suffix}.jsonl")
    print(f"[hypersim] {len(keys)} trajectories -> {out}", flush=True)
    n_ok = n_fr = 0
    reasons = {}
    with open(out + ".partial", "w") as w, ProcessPoolExecutor(max_workers=a.num_workers) as ex:
        futs = [ex.submit(build_cam, (s, c, work[(s, c)], cams[s], a.out_dir, a.jpeg_quality))
                for (s, c) in keys if s in cams]
        for k, fut in enumerate(as_completed(futs), 1):
            key, st, rec = fut.result()
            reasons[st.split(":")[0]] = reasons.get(st.split(":")[0], 0) + 1
            if rec:
                n_ok += 1; n_fr += rec["num_frames"]
                w.write(json.dumps(rec) + "\n"); w.flush()
            else:
                print(f"[hypersim] {key}: {st}", flush=True)
            if k % 20 == 0 or k == len(futs):
                print(f"[hypersim] {k}/{len(futs)} done, {n_ok} ok, {n_fr} frames", flush=True)
    os.replace(out + ".partial", out)
    print(f"[hypersim] DONE {n_ok} trajectories {n_fr} frames; {reasons}", flush=True)


if __name__ == "__main__":
    main()
