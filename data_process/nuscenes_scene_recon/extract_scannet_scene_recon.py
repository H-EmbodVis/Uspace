#!/usr/bin/env python
"""
Extract a multi-frame scene-reconstruction dataset from ScanNet-v2 `.sens` files,
emitting the SAME `scene_recon.jsonl` + per-scene npz schema as
extract_scannetpp_scene_recon.py so SceneReconDataset can jointly train on it.

WHY npz (not VGGT-style raw-file index): ScanNet-v2 ships each scene as ONE
monolithic `<scene>.sens` binary stream (interleaved zlib-depth + jpeg-color +
per-frame pose). There are NO per-frame files on disk to point a lightweight
index at, so we decode the stream, subsample keyframes, and pack them into one
npz per scene — exactly what ScanNet++ already does. The loader reads
"<npz>::rgb_jpeg::<i>" / "<npz>::depth_mm::<i>" refs with zero changes.

.sens FORMAT (version 4, StructureSensor; verified against scene0000_00):
    uint32  version (=4)
    uint64  strlen ; char[strlen] sensor_name
    float32[16] intrinsic_color   (4x4, row-major)   fx~1169 @ 1296x968
    float32[16] extrinsic_color   (4x4)  == identity  (color & depth registered)
    float32[16] intrinsic_depth   (4x4)              fx~577  @ 640x480
    float32[16] extrinsic_depth   (4x4)  == identity
    int32   color_compression   (2 = jpeg)
    int32   depth_compression    (1 = zlib_ushort)
    uint32  color_width, color_height     (1296, 968)
    uint32  depth_width, depth_height     (640, 480)
    float32 depth_shift                   (1000.0 -> raw/1000 = meters)
    uint64  num_frames
    then per frame:
        float32[16] camera_to_world (4x4, row-major); may be inf/nan (bad track)
        uint64 timestamp_color ; uint64 timestamp_depth
        uint64 color_size_bytes ; uint64 depth_size_bytes
        byte[color_size_bytes]  (jpeg)
        byte[depth_size_bytes]  (zlib-compressed uint16, depth_width*depth_height)

KEY DESIGN:
  * FRAMES = every `stride`-th frame (default 20 ~= 1.5fps; ScanNet is 30fps and
    highly redundant). Frames whose camera_to_world is inf/nan are dropped.
  * POSE = camera_to_world 4x4 -> invert -> world->cam (OpenCV), take [:3,:].
    ScanNet poses are already OpenCV convention (x-right, y-down, z-fwd).
  * INTRINSICS = COLOR intrinsics at COLOR resolution (1296x968). The loader
    scales K from (width,height) to the stored depth resolution at train time
    (color & depth share origin: fx_color/fx_depth == 1296/640, verified), so
    storing color-scale intrinsics + color width/height is correct.
  * DEPTH = zlib-decompressed uint16, stored as uint16 mm (raw already mm since
    depth_shift=1000). loader /1000 -> meters. depth_hw = (480,640).
  * RGB = original jpeg bytes stored verbatim (loader cv2.imdecode-compatible).
  * SEGMENTS = split a scene at large frame-index gaps left by dropped invalid
    poses (a window straddling a big teleport is unlearnable), one jsonl record
    per continuous segment; all segments share the single scene npz.

Usage:
    python extract_scannet_scene_recon.py \
        --scans_root data/ScanNet-v2/extracted/scans \
        --out_dir ./scannet_scene_recon \
        --stride 20 --min_frames 8 --num_workers 8
"""
import argparse
import io
import json
import os
import struct
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

PROMPT = (
    "These are consecutive frames from a camera moving through an indoor scene. "
    "Estimate the metric depth of every pixel and the camera pose of each frame."
)
SOLUTION = "OK, I will reconstruct the scene from these frames."


# ----------------------------------------------------------------------------- .sens reader
def _read_header(f):
    """Read the .sens global header, leaving f positioned at the first frame."""
    version = struct.unpack("I", f.read(4))[0]
    strlen = struct.unpack("Q", f.read(8))[0]
    f.read(strlen)                                    # sensor_name (unused)
    intr_color = np.array(struct.unpack("f" * 16, f.read(64)), np.float64).reshape(4, 4)
    f.read(64)                                        # extrinsic_color (identity)
    f.read(64)                                        # intrinsic_depth (derivable)
    f.read(64)                                        # extrinsic_depth (identity)
    color_comp = struct.unpack("i", f.read(4))[0]
    depth_comp = struct.unpack("i", f.read(4))[0]
    color_w = struct.unpack("I", f.read(4))[0]
    color_h = struct.unpack("I", f.read(4))[0]
    depth_w = struct.unpack("I", f.read(4))[0]
    depth_h = struct.unpack("I", f.read(4))[0]
    depth_shift = struct.unpack("f", f.read(4))[0]
    num_frames = struct.unpack("Q", f.read(8))[0]
    return {
        "version": version,
        "intr_color": intr_color,
        "color_comp": color_comp, "depth_comp": depth_comp,
        "color_w": color_w, "color_h": color_h,
        "depth_w": depth_w, "depth_h": depth_h,
        "depth_shift": depth_shift, "num_frames": num_frames,
    }


def _iter_frames(f, hdr, wanted):
    """Yield (frame_idx, cam2world 4x4, jpeg_bytes, depth_uint16 HxW) for the
    frame indices in `wanted` (a set). Unwanted frames are skipped by seeking
    past their color+depth blobs without decoding."""
    dw, dh = hdr["depth_w"], hdr["depth_h"]
    for fi in range(hdr["num_frames"]):
        c2w = np.array(struct.unpack("f" * 16, f.read(64)), np.float64).reshape(4, 4)
        f.read(16)                                    # ts_color, ts_depth
        color_size = struct.unpack("Q", f.read(8))[0]
        depth_size = struct.unpack("Q", f.read(8))[0]
        if fi in wanted:
            jpeg = f.read(color_size)
            draw = f.read(depth_size)
            if hdr["depth_comp"] == 1:                # zlib_ushort
                depth = np.frombuffer(zlib.decompress(draw), np.uint16).reshape(dh, dw)
            elif hdr["depth_comp"] == 0:              # raw_ushort
                depth = np.frombuffer(draw, np.uint16).reshape(dh, dw)
            else:
                raise ValueError(f"unsupported depth_comp={hdr['depth_comp']}")
            yield fi, c2w, jpeg, depth
        else:
            f.seek(color_size + depth_size, os.SEEK_CUR)


def _c2w_to_w2c_opencv(c2w):
    """ScanNet camera_to_world (already OpenCV convention) -> world->cam 3x4."""
    w2c = np.linalg.inv(c2w)
    return w2c[:3, :].astype(np.float32)


# ----------------------------------------------------------------------------- per scene
def build_scene(args_tuple):
    """Decode ONE scene .sens -> one npz + one jsonl record per continuous segment.

    Returns (sid, status, records_or_None).
    """
    (sens_path, out_dir, stride, min_frames, max_gap_mult) = args_tuple
    sid = os.path.basename(sens_path)[: -len(".sens")]
    try:
        with open(sens_path, "rb") as f:
            hdr = _read_header(f)
            nf = hdr["num_frames"]
            wanted = set(range(0, nf, stride))
            fx = float(hdr["intr_color"][0, 0])
            fy = float(hdr["intr_color"][1, 1])
            cx = float(hdr["intr_color"][0, 2])
            cy = float(hdr["intr_color"][1, 2])
            cw, ch = hdr["color_w"], hdr["color_h"]
            dh, dw = hdr["depth_h"], hdr["depth_w"]

            jpegs, depths, w2cs, kept_idx = [], [], [], []
            for fi, c2w, jpeg, depth in _iter_frames(f, hdr, wanted):
                if not np.all(np.isfinite(c2w)):      # drop invalid tracking
                    continue
                w2cs.append(_c2w_to_w2c_opencv(c2w))
                jpegs.append(np.frombuffer(jpeg, dtype=np.uint8))
                depths.append(depth.astype(np.uint16))   # already mm (shift=1000)
                kept_idx.append(fi)
    except Exception as e:
        return sid, f"read-error:{type(e).__name__}:{e}", None

    if len(kept_idx) < min_frames:
        return sid, f"too-few-valid:{len(kept_idx)}", None

    # --- write ONE npz per scene ---
    os.makedirs(out_dir, exist_ok=True)
    npz_path = os.path.join(out_dir, f"{sid}.npz")
    rgb_obj = np.empty(len(jpegs), dtype=object)
    for i, b in enumerate(jpegs):
        rgb_obj[i] = b
    np.savez_compressed(
        npz_path,
        rgb_jpeg=rgb_obj,
        depth_mm=np.stack(depths),                    # (N,dh,dw) uint16
        w2c=np.stack(w2cs),                           # (N,3,4) float32 OpenCV
        intrinsics=np.array([fx, fy, cx, cy], np.float32),
        depth_hw=np.array([dh, dw], np.int32),
        frame_idx=np.array(kept_idx, np.int64),
    )

    # --- split into continuous segments at big frame-index gaps (dropped poses) ---
    diffs = np.diff(kept_idx)
    base_stride = int(np.median(diffs)) if len(diffs) else stride
    gap_thresh = max(base_stride * max_gap_mult, base_stride + 1)
    segments = []
    seg_start = 0
    for i in range(1, len(kept_idx)):
        if kept_idx[i] - kept_idx[i - 1] > gap_thresh:
            segments.append((seg_start, i))
            seg_start = i
    segments.append((seg_start, len(kept_idx)))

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
                "width": cw, "height": ch,
                "intrinsics": [round(fx, 3), round(fy, 3), round(cx, 3), round(cy, 3)],
                "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2cs[i]],
                "frame": f"{kept_idx[i]:06d}",
            })
        records.append({
            "scene": f"{sid}__seg{seg_i:02d}",
            "source": "scannet",
            "num_frames": len(frames),
            "npz": npz_path,
            "prompt": PROMPT,
            "solution": SOLUTION,
            "frames": frames,
        })
    if not records:
        return sid, f"no-segment-ge-min_frames:{len(kept_idx)}", None
    return sid, "ok", records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scans_root", required=True,
                    help="dir of <scene_id>/<scene_id>.sens (extracted)")
    ap.add_argument("--out_dir", default="./scannet_scene_recon")
    ap.add_argument("--stride", type=int, default=20,
                    help="keep every stride-th frame (30fps source; 20 ~= 1.5fps)")
    ap.add_argument("--min_frames", type=int, default=8)
    ap.add_argument("--max_gap_mult", type=float, default=1.5,
                    help="cut a trajectory where the kept-frame index gap exceeds "
                         "this multiple of the median stride (dropped-pose break)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    sens_files = []
    for d in sorted(os.listdir(args.scans_root)):
        p = os.path.join(args.scans_root, d, f"{d}.sens")
        if os.path.exists(p):
            sens_files.append(p)
    sens_files = [p for i, p in enumerate(sens_files)
                  if i % args.num_shards == args.shard_id]
    if args.limit > 0:
        sens_files = sens_files[:args.limit]
    print(f"[scannet] shard {args.shard_id}/{args.num_shards}: {len(sens_files)} scenes")

    suffix = "" if args.num_shards == 1 else f"_shard{args.shard_id}"
    out_path = os.path.join(args.out_dir, f"scene_recon_scannet{suffix}.jsonl")
    work = [(p, args.out_dir, args.stride, args.min_frames, args.max_gap_mult)
            for p in sens_files]
    n_ok = n_seg = n_frames = 0
    reasons = {}
    done = 0
    with open(out_path, "w") as w:
        with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
            futs = {ex.submit(build_scene, wt): wt for wt in work}
            for fut in as_completed(futs):
                done += 1
                try:
                    sid, status, recs = fut.result()
                except Exception as e:
                    status, recs = f"worker-exception:{type(e).__name__}:{e}", None
                reasons[status.split(":")[0]] = reasons.get(status.split(":")[0], 0) + 1
                if recs:
                    n_ok += 1
                    for rec in recs:
                        n_seg += 1
                        n_frames += rec["num_frames"]
                        w.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if done % 20 == 0 or done == len(work):
                    print(f"[scannet] {done}/{len(work)} scenes, {n_ok} ok, "
                          f"{n_seg} segments, {n_frames} frames", flush=True)

    print(f"[scannet] DONE: {n_ok} scenes, {n_seg} segments, {n_frames} frames -> {out_path}")
    print(f"[scannet] status breakdown: {reasons}")


if __name__ == "__main__":
    main()
