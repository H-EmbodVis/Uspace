#!/usr/bin/env python
"""
Extract a multi-frame scene-reconstruction dataset from CA-1M (Cubify Anything 1M)
capture tars, emitting the SAME `scene_recon.jsonl` + per-capture npz schema as
extract_scannet_scene_recon.py so SceneReconDataset trains on it unchanged.

CA-1M is built on the ARKitScenes iPad captures that have FARO laser scans. Each
`ca1m-<split>-<video_id>.tar` holds, per frame `<video_id>/<ts_ns>.<kind>/`:
    wide/image.png      768x1024 RGB (the only RGB)
    wide/image/K.json   ARKit intrinsics of that image
    gt/RT.json          4x4 laser-registered pose
    gt/image/K.json     laser-refined intrinsics of the wide image
    gt/depth.png        384x512 uint16 depth rendered from the laser scan
    gt/depth/K.json     == gt/image/K / 2
(also wide/depth.png 192x256 phone LiDAR, T_gravity, instances.json — unused).

FORMAT (verified on ca1m-train-42444499):
  * gt/RT.json is CAMERA->WORLD in OpenCV axes: depth reprojection inlier rate
    0.995 with w2c = inv(RT) and depth/1000, vs 0.000 treating RT as w2c.
  * gt/depth.png is uint16 MILLIMETRES (median 3.1 m indoors), 0 = no laser
    return (~30-70% of pixels are holes). Metric.
  * World coordinates have a large venue offset (~300 m); harmless, the loader
    re-anchors to frame 0.

KEY DESIGN:
  * FRAMES = every `stride`-th frame of the ~10 fps capture (default 7 ~= 0.7 s,
    the same spacing as ScanNet stride 20 @ 30 fps). Only the wanted members are
    read (tar headers are indexed first, then each member is read by offset).
  * Frames with non-finite RT or < `min_valid` valid gt-depth pixels are dropped;
    the capture is cut into segments at the resulting gaps (ScanNet rule).
  * RGB = wide/image.png re-encoded to JPEG (q95, smaller npz; loader decodes).
  * INTRINSICS = gt/image/K at RGB resolution (consistent with gt depth/pose);
    the loader rescales to the 384x512 depth grid (exact factor 2).
  * One npz per capture: rgb_jpeg (N,) object, depth_mm (N,512,384) uint16,
    w2c (N,3,4) float32, intrinsics (N,4) float32, depth_hw, frame_ts (N,) int64.
  * Records carry `is_metric: true`, `video_id` and `visit_id` (ARKitScenes
    raw_train_val_splits.csv; the held-out unit, rescans share a room).

Usage:
    python extract_ca1m_scene_recon.py \
        --tar_dir <3DR>/CA-1M/archives/train --out_dir $DP/ca1m_scene_recon \
        --visit_csv <3DR>/ARKitScenes/tools/raw/raw_train_val_splits.csv \
        --stride 7 --num_workers 32 --shard_id 0 --num_shards 4
"""
import argparse
import csv
import json
import os
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

PROMPT = (
    "These are consecutive frames from a camera moving through an indoor scene. "
    "Estimate the metric depth of every pixel and the camera pose of each frame."
)
SOLUTION = "OK, I will reconstruct the scene from these frames."
WANTED_KEYS = ("gt/RT.json", "gt/image/K.json", "gt/depth.png", "wide/image.png")


def _index_tar(tf):
    """{ts(int): {key: TarInfo}} for the members we may need."""
    idx = {}
    for m in tf.getmembers():
        if not m.isfile():
            continue
        parts = m.name.split("/")
        if len(parts) < 3 or "." not in parts[1]:
            continue
        ts, kind = parts[1].split(".", 1)
        if kind not in ("gt", "wide") or not ts.isdigit():
            continue
        key = kind + "/" + "/".join(parts[2:])
        if key in WANTED_KEYS:
            idx.setdefault(int(ts), {})[key] = m
    return idx


def _read(tf, m, retries=4):
    for k in range(retries):
        try:
            return tf.extractfile(m).read()
        except OSError:
            if k == retries - 1:
                raise
            time.sleep(1.0 + k)


def build_capture(args_tuple):
    """One tar -> one npz + one jsonl record per continuous segment.
    Returns (video_id, status, records_or_None)."""
    (tar_path, out_dir, stride, min_frames, max_gap_mult, min_valid, jpeg_q, visit_id) = args_tuple
    vid = os.path.basename(tar_path).rsplit("-", 1)[-1][: -len(".tar")]
    npz_path = os.path.join(out_dir, f"{vid}.npz")
    try:
        with tarfile.open(tar_path, "r:") as tf:
            idx = _index_tar(tf)
            ts_all = sorted(t for t, d in idx.items() if all(k in d for k in WANTED_KEYS))
            wanted = ts_all[::stride]
            jpegs, depths, w2cs, Ks, kept, kept_pos = [], [], [], [], [], []
            img_hw = depth_hw = None
            for pos, ts in zip(range(0, len(ts_all), stride), wanted):
                d = idx[ts]
                RT = np.array(json.loads(_read(tf, d["gt/RT.json"])), np.float64)
                if RT.shape != (4, 4) or not np.all(np.isfinite(RT)):
                    continue
                depth = cv2.imdecode(np.frombuffer(_read(tf, d["gt/depth.png"]), np.uint8),
                                     cv2.IMREAD_UNCHANGED)
                if depth is None or depth.dtype != np.uint16 or (depth > 0).mean() < min_valid:
                    continue
                img = cv2.imdecode(np.frombuffer(_read(tf, d["wide/image.png"]), np.uint8),
                                   cv2.IMREAD_COLOR)
                if img is None:
                    continue
                K = np.array(json.loads(_read(tf, d["gt/image/K.json"])), np.float64)
                if img_hw is None:
                    img_hw, depth_hw = img.shape[:2], depth.shape
                if img.shape[:2] != img_hw or depth.shape != depth_hw:
                    continue
                ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
                if not ok:
                    continue
                jpegs.append(enc.reshape(-1))
                depths.append(depth)
                w2cs.append(np.linalg.inv(RT)[:3, :].astype(np.float32))
                Ks.append([K[0, 0], K[1, 1], K[0, 2], K[1, 2]])
                kept.append(ts)
                kept_pos.append(pos)
    except Exception as e:
        return vid, f"read-error:{type(e).__name__}:{e}", None

    if len(kept) < min_frames:
        return vid, f"too-few-valid:{len(kept)}/{len(wanted)}", None

    os.makedirs(out_dir, exist_ok=True)
    rgb_obj = np.empty(len(jpegs), dtype=object)
    for i, b in enumerate(jpegs):
        rgb_obj[i] = b
    tmp = npz_path + ".tmp.npz"
    np.savez_compressed(
        tmp,
        rgb_jpeg=rgb_obj,
        depth_mm=np.stack(depths),
        w2c=np.stack(w2cs),
        intrinsics=np.array(Ks, np.float32),
        depth_hw=np.array(depth_hw, np.int32),
        frame_ts=np.array(kept, np.int64),
    )
    os.replace(tmp, npz_path)

    # segments at gaps left by dropped frames (positions are indices into ts_all)
    gap_thresh = max(stride * max_gap_mult, stride + 1)
    segments, s0 = [], 0
    for i in range(1, len(kept_pos)):
        if kept_pos[i] - kept_pos[i - 1] > gap_thresh:
            segments.append((s0, i))
            s0 = i
    segments.append((s0, len(kept_pos)))

    H, W = img_hw
    records = []
    for seg_i, (a, b) in enumerate(segments):
        if b - a < min_frames:
            continue
        frames = []
        for i in range(a, b):
            frames.append({
                "image": f"{npz_path}::rgb_jpeg::{i}",
                "depth_path": f"{npz_path}::depth_mm::{i}",
                "depth_scale": 1000.0,
                "width": int(W), "height": int(H),
                "intrinsics": [round(float(x), 3) for x in Ks[i]],
                "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2cs[i]],
                "frame": str(kept[i]),
            })
        records.append({
            "scene": f"{vid}__seg{seg_i:02d}",
            "source": "ca1m",
            "num_frames": len(frames),
            "npz": npz_path,
            "is_metric": True,
            "video_id": vid,
            "visit_id": visit_id,
            "prompt": PROMPT,
            "solution": SOLUTION,
            "frames": frames,
        })
    if not records:
        return vid, f"no-segment-ge-min_frames:{len(kept)}", None
    return vid, "ok", records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--visit_csv", default="",
                    help="ARKitScenes raw/raw_train_val_splits.csv (video_id -> visit_id)")
    ap.add_argument("--stride", type=int, default=7, help="keep every stride-th frame (~10 fps source)")
    ap.add_argument("--min_frames", type=int, default=8)
    ap.add_argument("--max_gap_mult", type=float, default=1.5)
    ap.add_argument("--min_valid", type=float, default=0.02,
                    help="drop frames whose laser depth covers less than this pixel fraction")
    ap.add_argument("--jpeg_quality", type=int, default=95)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=16)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--skip_existing", action="store_true",
                    help="skip captures whose npz already exists (resume); their records are "
                         "NOT re-emitted, so only use with a fresh per-shard jsonl merge step")
    args = ap.parse_args()

    visit = {}
    if args.visit_csv:
        with open(args.visit_csv) as f:
            for r in csv.DictReader(f):
                if r.get("visit_id") and r["visit_id"] != "NA":
                    visit[r["video_id"]] = r["visit_id"]

    os.makedirs(args.out_dir, exist_ok=True)
    tars = sorted(p for p in os.listdir(args.tar_dir) if p.endswith(".tar"))
    tars = [p for i, p in enumerate(tars) if i % args.num_shards == args.shard_id]
    if args.limit > 0:
        tars = tars[: args.limit]
    work = []
    for p in tars:
        vid = p.rsplit("-", 1)[-1][: -len(".tar")]
        if args.skip_existing and os.path.exists(os.path.join(args.out_dir, f"{vid}.npz")):
            continue
        work.append((os.path.join(args.tar_dir, p), args.out_dir, args.stride, args.min_frames,
                     args.max_gap_mult, args.min_valid, args.jpeg_quality, visit.get(vid)))
    print(f"[ca1m] shard {args.shard_id}/{args.num_shards}: {len(work)} captures "
          f"({len(visit)} visit ids loaded)", flush=True)

    suffix = "" if args.num_shards == 1 else f"_shard{args.shard_id}"
    out_path = os.path.join(args.out_dir, f"scene_recon_ca1m{suffix}.jsonl")
    n_ok = n_seg = n_frames = done = 0
    reasons = {}
    with open(out_path + ".partial", "w") as w:
        with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
            futs = [ex.submit(build_capture, wt) for wt in work]
            for fut in as_completed(futs):
                done += 1
                try:
                    vid, status, recs = fut.result()
                except Exception as e:
                    status, recs = f"worker-exception:{type(e).__name__}:{e}", None
                key = status.split(":")[0]
                reasons[key] = reasons.get(key, 0) + 1
                if key != "ok":
                    print(f"[ca1m] {status}", flush=True)
                if recs:
                    n_ok += 1
                    for rec in recs:
                        n_seg += 1
                        n_frames += rec["num_frames"]
                        w.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    w.flush()
                if done % 50 == 0 or done == len(work):
                    print(f"[ca1m] {done}/{len(work)} captures, {n_ok} ok, {n_seg} segments, "
                          f"{n_frames} frames", flush=True)
    os.replace(out_path + ".partial", out_path)
    print(f"[ca1m] DONE: {n_ok} captures, {n_seg} segments, {n_frames} frames -> {out_path}")
    print(f"[ca1m] status breakdown: {reasons}")


if __name__ == "__main__":
    main()
