#!/usr/bin/env python
"""
Extract a multi-frame scene-reconstruction dataset from ScanNet++ v2 iPhone
captures, emitting the SAME `scene_recon.jsonl` schema as the other
extract_*_scene_recon.py so SceneReconDataset can jointly train on it.

WHY ScanNet++ iPhone for scene-recon:
    HM3D gives synthetic continuous indoor walks; ScanNet++ iPhone gives REAL
    continuous handheld indoor video with COLMAP-accurate poses and ARKit-LiDAR
    metric depth. Real + synthetic indoor trajectories are complementary for the
    small-angle indoor rotation signal the pose head needs.

DATA LAYOUT (each scene tar, NEVER extracted — read as a stream):
    <sid>/iphone/rgb.mkv                   H.265 video, 1920x1440, all frames
    <sid>/iphone/depth.bin                 per-frame lz4 (uint16 mm) OR
                                           per-frame/global raw-deflate (float32 m),
                                           always 192x256. Decoded like the official
                                           scannetpp prepare_iphone_data.extract_depth.
    <sid>/iphone/pose_intrinsic_imu.json   per-frame ARKit pose + intrinsic (all frames)
    <sid>/iphone/colmap/{cameras,images}.txt  COLMAP OPENCV intrinsics + per-frame
                                           world->cam (quaternion+t). Only the
                                           registered keyframes (every ~20th frame)
                                           carry accurate geometry poses.

KEY DESIGN:
  * FRAMES = COLMAP-registered keyframes only (≈470/scene, temporally ordered by
    frame index). Their poses are geometry-grade (SfM), unlike the raw ARKit pose.
  * POSE = COLMAP world->cam, OpenCV axes (cameras.txt model is OPENCV) → matches
    the scene_recon `extrinsics_w2c` (OpenCV 3x4) convention directly, no flip.
  * INTRINSICS = COLMAP cameras.txt (fx,fy,cx,cy) at 1920x1440 (the RGB size).
    depth is 192x256; the dataloader/loss already F.interpolate depth to RGB, so
    we store the RGB-scale intrinsics and the native 192x256 depth.
  * DEPTH = iPhone LiDAR, 192x256 metric meters (float32). Low-res but real; can
    later be swapped for mesh-rendered dense depth.
  * OUTPUT = ONE .npz per scene (NOT loose frames) to respect the network-storage
    small-file penalty: rgb JPEG bytes + depth uint16 stack + poses + intr, plus
    a scene_recon jsonl whose per-frame `image`/`depth_path` point INTO the npz
    (npz_path + member index). dataset_scene_recon.py gets an npz-aware branch.

Usage:
    python extract_scannetpp_scene_recon.py \
        --tars_root $USPACE_DATA_ROOT/scannetppv2/tars \
        --split_dir ./scannetpp_splits \
        --out_dir   ./scannetpp_scene_recon \
        --splits train val \
        --limit 5            # small-batch validation first
"""
import argparse
import io
import json
import os
import tarfile
import tempfile
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np
import lz4.block

DEPTH_H, DEPTH_W = 192, 256          # ScanNet++ iPhone depth resolution
PROMPT = (
    "These are consecutive frames from an indoor walkthrough video. Estimate the "
    "metric depth of every pixel and the camera pose of each frame."
)
SOLUTION = "OK, I will reconstruct the scene from these frames."


# ----------------------------------------------------------------------------- depth
def decode_depth_bin(raw):
    """Port of scannetpp prepare_iphone_data.extract_depth.

    Returns (N, 192, 256) float32 meters. Handles: global raw-deflate float32,
    per-frame lz4 (uint16 mm), per-frame raw-deflate float32.
    """
    try:  # path 1: one global raw-deflate stream of float32 meters
        data = zlib.decompress(raw, wbits=-zlib.MAX_WBITS)
        return np.frombuffer(data, dtype=np.float32).reshape(-1, DEPTH_H, DEPTH_W)
    except Exception:
        pass
    # path 2: [uint32 size][payload] per frame, lz4 (uint16 mm) or raw-deflate float32
    frames, pos = [], 0
    while pos + 4 <= len(raw):
        size = int.from_bytes(raw[pos:pos + 4], "little")
        pos += 4
        payload = raw[pos:pos + size]
        pos += size
        try:
            d = lz4.block.decompress(payload, uncompressed_size=DEPTH_H * DEPTH_W * 2)
            fr = np.frombuffer(d, dtype=np.uint16).reshape(DEPTH_H, DEPTH_W).astype(np.float32) / 1000.0
        except Exception:
            d = zlib.decompress(payload, wbits=-zlib.MAX_WBITS)
            fr = np.frombuffer(d, dtype=np.float32).reshape(DEPTH_H, DEPTH_W)
        frames.append(fr)
    return np.stack(frames) if frames else np.zeros((0, DEPTH_H, DEPTH_W), np.float32)


# ----------------------------------------------------------------------------- colmap
def _q2R(qw, qx, qy, qz):
    n = (qw * qw + qx * qx + qy * qy + qz * qz) ** 0.5
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def parse_colmap_cameras(text):
    """Return (fx, fy, cx, cy) from the single OPENCV camera line."""
    for l in text.splitlines():
        if not l or l.startswith("#"):
            continue
        s = l.split()
        # CAMERA_ID MODEL W H fx fy cx cy [k1 k2 p1 p2]
        fx, fy, cx, cy = float(s[4]), float(s[5]), float(s[6]), float(s[7])
        return fx, fy, cx, cy
    return None


def parse_colmap_images(text):
    """Return {frame_stem: w2c_3x4 (OpenCV)} for every registered image.

    images.txt: two lines per image; the header line is
        IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME
    (the following POINTS2D line is skipped).
    """
    lines = [l for l in text.splitlines() if l and not l.startswith("#")]
    out = {}
    for hdr in lines[0::2]:
        s = hdr.split()
        qw, qx, qy, qz, tx, ty, tz = map(float, s[1:8])
        name = s[-1]
        stem = os.path.splitext(os.path.basename(name))[0]
        w2c = np.eye(4)
        w2c[:3, :3] = _q2R(qw, qx, qy, qz)
        w2c[:3, 3] = [tx, ty, tz]
        out[stem] = w2c[:3]
    return out


# ----------------------------------------------------------------------------- rgb
def decode_mkv_frames(mkv_bytes, wanted_indices):
    """Decode the requested frame indices from an in-memory mkv.

    cv2 needs a path, so we spill the bytes to a temp file (one seq read, no
    small files scattered). Returns {idx: jpeg_bytes}.

    H.265 grab/retrieve occasionally reports "Picture does not contain data" on
    a single frame; the old grab-skip approach then lost that wanted keyframe
    entirely. Instead we DECODE every frame sequentially with cap.read() and keep
    the wanted ones. On a transient decode miss at a wanted index we substitute
    the most recent good frame (a 1-frame substitution is harmless: ScanNet++
    keyframes are ~20 frames = ~0.3s apart), so a keyframe is never dropped.
    """
    with tempfile.NamedTemporaryFile(suffix=".mkv", delete=False) as tmp:
        tmp.write(mkv_bytes)
        tmp_path = tmp.name
    out = {}
    try:
        cap = cv2.VideoCapture(tmp_path)
        wanted = set(wanted_indices)
        max_wanted = max(wanted) if wanted else -1
        last_ok = None            # most recent successfully decoded frame
        idx = 0
        while idx <= max_wanted:
            ok, fr = cap.read()
            if not ok and fr is None:
                break             # end of stream / hard failure
            if ok:
                last_ok = fr
            if idx in wanted:
                use = fr if ok else last_ok
                if use is not None:
                    enc = cv2.imencode(".jpg", use, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
                    out[idx] = enc.tobytes()
            idx += 1
        cap.release()
    finally:
        os.remove(tmp_path)
    return out


# ----------------------------------------------------------------------------- per scene
def build_scene(tar_path, out_dir, split, min_frames, stride, max_gap_mult):
    sid = os.path.splitext(os.path.basename(tar_path))[0]
    try:
        tf = tarfile.open(tar_path)
    except Exception as e:
        return sid, f"open-fail:{e}", None
    names = tf.getnames()

    def member(suffix):
        for n in names:
            if n.endswith(suffix):
                return n
        return None

    m_pose = member("iphone/pose_intrinsic_imu.json")
    m_depth = member("iphone/depth.bin")
    m_rgb = member("iphone/rgb.mkv")
    m_cam = member("iphone/colmap/cameras.txt")
    m_img = member("iphone/colmap/images.txt")
    if not all([m_depth, m_rgb, m_cam, m_img]):
        tf.close()
        return sid, "missing-iphone-members", None

    # --- COLMAP: registered keyframes + geometry poses (OpenCV) ---
    K = parse_colmap_cameras(tf.extractfile(m_cam).read().decode())
    w2c_by_stem = parse_colmap_images(tf.extractfile(m_img).read().decode())
    # temporal order by frame index; optional extra stride to thin dense scenes
    stems = sorted(w2c_by_stem.keys(), key=lambda s: int(s.split("_")[-1]))
    stems = stems[::stride]
    if len(stems) < min_frames:
        tf.close()
        return sid, f"too-few-colmap-frames:{len(stems)}", None
    frame_indices = [int(s.split("_")[-1]) for s in stems]

    # --- depth: decode all, index by frame number ---
    depth_all = decode_depth_bin(tf.extractfile(m_depth).read())
    n_depth = depth_all.shape[0]

    # --- rgb: decode only the wanted keyframes ---
    rgb_map = decode_mkv_frames(tf.extractfile(m_rgb).read(), frame_indices)
    tf.close()

    # --- assemble aligned frame list (need rgb + depth + pose all present) ---
    fx, fy, cx, cy = K
    jpegs, depths, w2cs = [], [], []
    kept_stems = []
    for stem, fi in zip(stems, frame_indices):
        if fi not in rgb_map or fi >= n_depth:
            continue
        jpegs.append(np.frombuffer(rgb_map[fi], dtype=np.uint8))
        # store depth as uint16 mm to keep the npz small; loader /1000 -> meters
        d_mm = np.clip(depth_all[fi] * 1000.0, 0, 65535).astype(np.uint16)
        depths.append(d_mm)
        w2cs.append(w2c_by_stem[stem].astype(np.float32))
        kept_stems.append(stem)
    if len(kept_stems) < min_frames:
        return sid, f"too-few-aligned:{len(kept_stems)}", None

    # --- write ONE npz per scene ---
    os.makedirs(os.path.join(out_dir, split), exist_ok=True)
    npz_path = os.path.join(out_dir, split, f"{sid}.npz")
    # rgb is variable-length jpeg; store as object array of uint8 buffers
    rgb_obj = np.empty(len(jpegs), dtype=object)
    for i, b in enumerate(jpegs):
        rgb_obj[i] = b
    np.savez_compressed(
        npz_path,
        rgb_jpeg=rgb_obj,
        depth_mm=np.stack(depths),                     # (N,192,256) uint16
        w2c=np.stack(w2cs),                            # (N,3,4) float32 OpenCV
        intrinsics=np.array([fx, fy, cx, cy], np.float32),
        depth_hw=np.array([DEPTH_H, DEPTH_W], np.int32),
        frame_stems=np.array(kept_stems),
    )

    # --- split into continuous sub-trajectories at COLMAP registration breaks ---
    # COLMAP keyframes are ~`kf_stride` frames apart; where SfM fails to register
    # a run of frames, the frame-index gap jumps far above that and the pose
    # difference across the gap is a big teleport (verified: rot med 42-48deg at
    # big gaps vs 10-12deg at normal gaps). A window straddling such a gap would
    # reintroduce the unlearnable jump, so we cut the frame list wherever the gap
    # exceeds `max_gap_mult`x the median keyframe stride and emit one record per
    # continuous segment (all segments still share the single scene npz).
    kept_indices = [int(s.split("_")[-1]) for s in kept_stems]
    diffs = np.diff(kept_indices)
    kf_stride = int(np.median(diffs)) if len(diffs) else 1
    gap_thresh = max(kf_stride * max_gap_mult, kf_stride + 1)
    segments = []       # list of (start, end) index ranges into kept_stems
    seg_start = 0
    for i in range(1, len(kept_stems)):
        if kept_indices[i] - kept_indices[i - 1] > gap_thresh:
            segments.append((seg_start, i))
            seg_start = i
    segments.append((seg_start, len(kept_stems)))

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
                "width": 1920, "height": 1440,
                "intrinsics": [round(fx, 3), round(fy, 3), round(cx, 3), round(cy, 3)],
                "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2cs[i]],
                "frame": kept_stems[i],
            })
        records.append({
            "scene": f"{sid}__seg{seg_i:02d}",
            "source": "scannetpp",
            "num_frames": len(frames),
            "npz": npz_path,
            "prompt": PROMPT,
            "solution": SOLUTION,
            "frames": frames,
        })
    if not records:
        return sid, f"no-segment-ge-min_frames:{len(kept_stems)}", None
    return sid, "ok", records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tars_root", required=True,
                    help="dir of <scene_id>.tar files (NOT extracted)")
    ap.add_argument("--split_dir", required=True,
                    help="dir with train.txt / val.txt (scene id lists)")
    ap.add_argument("--out_dir", default="./scannetpp_scene_recon")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--min_frames", type=int, default=8)
    ap.add_argument("--stride", type=int, default=1,
                    help="extra thinning of COLMAP keyframes (1 = keep all ~470)")
    ap.add_argument("--max_gap_mult", type=float, default=1.5,
                    help="cut a trajectory where the frame-index gap exceeds this "
                         "multiple of the median keyframe stride (COLMAP break)")
    ap.add_argument("--limit", type=int, default=0,
                    help="max scenes per split (0=all); use small for validation")
    ap.add_argument("--num_workers", type=int, default=8)
    # multi-node data-parallel sharding (NOT distributed training): each node
    # processes scenes where idx % num_shards == shard_id, writes its own jsonl
    # shard; merge the shards afterwards.
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for split in args.splits:
        split_file = os.path.join(args.split_dir, f"{split}.txt")
        if not os.path.exists(split_file):
            print(f"[skip] no split file {split_file}")
            continue
        scene_ids = [l.strip() for l in open(split_file) if l.strip()]
        if args.limit:
            scene_ids = scene_ids[:args.limit]
        # deterministic shard slice across nodes
        scene_ids = [s for i, s in enumerate(scene_ids)
                     if i % args.num_shards == args.shard_id]
        tar_paths = [os.path.join(args.tars_root, f"{s}.tar") for s in scene_ids]
        tar_paths = [p for p in tar_paths if os.path.exists(p)]
        print(f"[{split}] shard {args.shard_id}/{args.num_shards}: "
              f"{len(tar_paths)} scene tars (limit={args.limit or 'all'})")

        suffix = "" if args.num_shards == 1 else f"_shard{args.shard_id}"
        out_path = os.path.join(args.out_dir, f"scene_recon_{split}{suffix}.jsonl")
        n_scenes = n_records = n_frames = 0
        reasons = {}
        done = 0
        batch_size = max(args.num_workers * 4, args.num_workers)
        with open(out_path, "w") as w:
            for b0 in range(0, len(tar_paths), batch_size):
                batch = tar_paths[b0:b0 + batch_size]
                with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
                    futs = {ex.submit(build_scene, tp, args.out_dir, split,
                                      args.min_frames, args.stride, args.max_gap_mult): tp
                            for tp in batch}
                    for fut in as_completed(futs):
                        done += 1
                        tp = futs[fut]
                        try:
                            sid, status, recs = fut.result()
                        except Exception as e:
                            sid = os.path.splitext(os.path.basename(tp))[0]
                            status, recs = f"worker-exception:{type(e).__name__}:{e}", None
                        reasons[status.split(":")[0]] = reasons.get(status.split(":")[0], 0) + 1
                        if recs:  # list of trajectory-segment records (one scene npz)
                            n_scenes += 1
                            for rec in recs:
                                w.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                n_records += 1
                                n_frames += rec["num_frames"]
                        if done % 10 == 0 or done == len(tar_paths):
                            print(f"[{split}] {done}/{len(tar_paths)} scenes, "
                                  f"{n_scenes} ok, {n_records} segments, {n_frames} frames",
                                  flush=True)
        print(f"[{split}] DONE: {n_scenes} scenes, {n_records} trajectory records, "
              f"{n_frames} frames -> {out_path}")
        print(f"[{split}] status breakdown: {reasons}")


if __name__ == "__main__":
    main()
