#!/usr/bin/env python
"""
Extract a multi-frame scene-reconstruction dataset from TartanAir V2 (lcam_front)
captures, emitting the SAME `scene_recon.jsonl` schema as extract_scannetpp so
SceneReconDataset can jointly train on it.

WHY TartanAir V2 for scene-recon:
    Photorealistic synthetic sequences with PERFECT dense depth + camera poses,
    across diverse indoor/outdoor environments with aggressive 6-DoF motion.
    Complements real indoor (ScanNet++) and outdoor driving (nuScenes/Waymo) with
    large-baseline synthetic geometry the pose head can learn cleanly.

DATA LAYOUT (raw zips, NEVER extracted — read as a stream):
    <env>/Data_<easy|hard>/image_lcam_front.zip
        <env>/Data_<diff>/P00X/image_lcam_front/<6digit>_lcam_front.png       RGB
        <env>/Data_<diff>/P00X/pose_lcam_front.txt                            poses
    <env>/Data_<easy|hard>/depth_lcam_front.zip
        <env>/Data_<diff>/P00X/depth_lcam_front/<6digit>_lcam_front_depth.png depth
        <env>/Data_<diff>/P00X/pose_lcam_front.txt                            (dup)

    * P00X = one continuous subtrajectory (~90-200 frames), 6-8 per env-difficulty.
    * zip namelist() is NOT sorted -> always sort by the 6-digit frame index.
    * image/depth/pose frames align 1:1 by frame index.

KEY DESIGN:
  * FRAMES = all frames in a P subtrajectory (continuous 6-DoF fly-through). No
    keyframe subsampling; store the whole trajectory, train-time windowing picks
    variable-length windows.
  * POSE = pose_lcam_front.txt is `tx ty tz qx qy qz qw` (scalar-last), given as
    camera-to-world in the NED world frame. Converted to OpenCV world->cam (3x4)
    via the canonical tartanair_tools ned2cam permutation:
        P = [[0,1,0],[0,0,1],[1,0,0]]           # ned axes -> opencv optical axes
        c2w_cv = P @ c2w_ned @ P.T              # re-express BOTH frames in opencv
        w2c_cv = inv(c2w_cv)                    # extrinsics_w2c
  * INTRINSICS = fixed pinhole fx=fy=320, cx=cy=320 for the 640x640 lcam_front
    virtual camera (TartanAir V2 synthetic camera; 90 deg FoV).
  * DEPTH = float32 meters packed into the 4 uint8 channels of the png. Decode
    exactly like the official TartanAir reader: cv2.imread(IMREAD_UNCHANGED)
    .view("<f4") with NO channel reorder (the earlier BGRA->RGBA reorder
    scrambled the float bytes and produced a fake "sky = 32992.5m" sentinel;
    correctly decoded, sky / far field reads ~6.55e4 m). Anything non-finite,
    <= 0 or > `depth_clip` (default 65m) is marked invalid (0) by the loader
    (scene_recon/dataset_scene_recon.py::_decode_tartanair_depth). (Historical:
    an early npz variant stored uint16 mm, which maxes at 65.535m, hence the
    65m default; >65m real geometry, mostly distant outdoor background, is
    dropped as weak supervision rather than clamped into a fake wall.)
  * OUTPUT = ONE .npz per P subtrajectory: rgb JPEG bytes + depth uint16 mm stack
    + w2c poses + intrinsics. Each jsonl record is one full subtrajectory.

Usage:
    python extract_tartanair_scene_recon.py \
        --raw_root $USPACE_DATA_ROOT/TartanAir/raw \
        --envs RetroOffice \
        --difficulties easy hard \
        --out_dir ./tartanair_scene_recon \
        --min_frames 8 \
        --depth_clip 100.0
"""
import argparse
import io
import json
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

# TartanAir V2 lcam_front: 640x640 pinhole, 90 deg FoV -> fx=fy=320, cx=cy=320
IMG_HW = 640
FX = FY = 320.0
CX = CY = 320.0
# NED (x-North/fwd, y-East/right, z-Down) -> OpenCV optical (x-right, y-down, z-fwd)
NED2CAM = np.array([[0, 1, 0],
                    [0, 0, 1],
                    [1, 0, 0]], dtype=np.float64)

PROMPT = (
    "These are consecutive frames from a moving camera flying through a 3D scene. "
    "Estimate the metric depth of every pixel and the camera pose of each frame."
)
SOLUTION = "OK, I will reconstruct the scene from these frames."


# ----------------------------------------------------------------------------- depth
def decode_tartanair_depth(png_bytes, depth_clip=None):
    """Decode TartanAir V2 depth (float32 meters packed into 4 uint8 channels).

    Same as the official TartanAir reader: view the (H,W,4) uint8 array as
    little-endian float32 with NO channel reorder. (Reordering BGRA->RGBA first,
    as an earlier version did, scrambles the float bytes: reprojection
    consistency 0.27 vs 0.94.) Sky / far field decodes to ~6.55e4 m. With
    `depth_clip` (meters) anything non-finite, <= 0 or > depth_clip is set to 0,
    exactly like the loader (dataset_scene_recon._decode_tartanair_depth);
    depth_clip=None returns the raw decode.
    """
    arr = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None or arr.ndim != 3 or arr.shape[2] != 4 or arr.dtype != np.uint8:
        raise ValueError(f"TartanAir depth must decode to (H,W,4) uint8, got "
                         f"{None if arr is None else (arr.shape, arr.dtype)}")
    depth = np.ascontiguousarray(arr).view("<f4").squeeze(-1)  # (H,W) float32 meters
    if depth_clip is not None:
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(depth) & (depth > 0) & (depth <= depth_clip)
        depth = np.where(ok, depth, 0.0).astype(np.float32)
    return depth


# ----------------------------------------------------------------------------- pose
def ned_c2w_to_opencv_w2c(vals):
    """Convert one TartanAir pose line to OpenCV world->cam (3x4).

    Args:
        vals: [tx, ty, tz, qx, qy, qz, qw] (scalar-last), camera-to-world in NED.

    Returns:
        (3,4) float32 OpenCV extrinsics_w2c.
    """
    t = np.array(vals[:3], dtype=np.float64)
    q = np.array(vals[3:7], dtype=np.float64)          # [qx, qy, qz, qw]
    R_c2w_ned = Rotation.from_quat(q).as_matrix()       # scipy: scalar-last, direct

    c2w_ned = np.eye(4)
    c2w_ned[:3, :3] = R_c2w_ned
    c2w_ned[:3, 3] = t

    # re-express the full camera-to-world pose in the OpenCV basis (both frames)
    P = np.eye(4)
    P[:3, :3] = NED2CAM
    c2w_cv = P @ c2w_ned @ P.T
    w2c_cv = np.linalg.inv(c2w_cv)
    return w2c_cv[:3, :].astype(np.float32)


# ----------------------------------------------------------------------------- per subtrajectory
def _frame_idx(name):
    """Extract the 6-digit frame index from a file path (e.g. 000027_lcam_front.png)."""
    base = os.path.basename(name)
    return int(base.split("_")[0])


def build_subtraj(args_tuple):
    """Build ONE lightweight jsonl index record for a (env, diff, P) subtrajectory.

    VGGT-style: reads the ALREADY-EXTRACTED original png files under
    <extracted>/<env>/Data_<diff>/P00X/{image,depth}_lcam_front/ plus the
    pose_lcam_front.txt, converts NED camera-to-world -> OpenCV world->cam, and
    records the ORIGINAL absolute file paths. No decode, no npz. The dataloader
    reads raw pngs at train time (depth_format='tartanair_rgba' triggers the
    4xuint8-packed-float32 decode + sky / far-field clip).

    Returns (key, status, record_or_None).
    """
    (env, diff, pkey, extracted_root, min_frames, depth_clip) = args_tuple
    key = f"{env}_{diff}_{pkey}"

    pdir = os.path.join(extracted_root, env, f"Data_{diff}", pkey)
    img_dir = os.path.join(pdir, "image_lcam_front")
    depth_dir = os.path.join(pdir, "depth_lcam_front")
    pose_file = os.path.join(pdir, "pose_lcam_front.txt")
    if not (os.path.isdir(img_dir) and os.path.isdir(depth_dir) and os.path.exists(pose_file)):
        return key, "missing-dirs-or-pose", None

    img_by_idx = {_frame_idx(n): os.path.join(img_dir, n)
                  for n in os.listdir(img_dir) if n.endswith(".png")}
    depth_by_idx = {_frame_idx(n): os.path.join(depth_dir, n)
                    for n in os.listdir(depth_dir) if n.endswith(".png")}
    pose_lines = [l for l in open(pose_file).read().splitlines() if l.strip()]
    n_pose = len(pose_lines)

    frame_ids = sorted(i for i in img_by_idx if i in depth_by_idx and i < n_pose)
    if len(frame_ids) < min_frames:
        return key, f"too-few-frames:{len(frame_ids)}", None

    frames_meta = []
    for fi in frame_ids:
        try:
            vals = [float(x) for x in pose_lines[fi].split()]
            w2c = ned_c2w_to_opencv_w2c(vals)
        except Exception:
            continue
        frames_meta.append({
            "image": img_by_idx[fi],                 # ORIGINAL png absolute path
            "depth_path": depth_by_idx[fi],          # ORIGINAL depth png absolute path
            "depth_format": "tartanair_rgba",        # loader: RGBA-packed float32 decode
            "depth_clip": depth_clip,
            "width": IMG_HW, "height": IMG_HW,
            "intrinsics": [FX, FY, CX, CY],
            "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2c],
            "frame": f"{fi:06d}",
        })

    if len(frames_meta) < min_frames:
        return key, f"too-few-aligned:{len(frames_meta)}", None

    record = {
        "scene": key,
        "source": "tartanair",
        "num_frames": len(frames_meta),
        "prompt": PROMPT,
        "solution": SOLUTION,
        "frames": frames_meta,
    }
    return key, "ok", record


def _list_subtrajs(extracted_root, env, diff):
    """List P00X subtrajectory keys under <extracted>/<env>/Data_<diff>/."""
    ddir = os.path.join(extracted_root, env, f"Data_{diff}")
    if not os.path.isdir(ddir):
        return []
    return sorted(d for d in os.listdir(ddir)
                  if os.path.isdir(os.path.join(ddir, d, "image_lcam_front")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extracted_root", required=True,
                    help="dir of UNZIPPED TartanAir: <env>/Data_<diff>/P00X/"
                         "{image,depth}_lcam_front/*.png + pose_lcam_front.txt")
    ap.add_argument("--envs", nargs="+", default=None,
                    help="environment names to process (default: all found)")
    ap.add_argument("--difficulties", nargs="+", default=["easy", "hard"])
    ap.add_argument("--out_dir", default="./tartanair_scene_recon")
    ap.add_argument("--min_frames", type=int, default=8)
    ap.add_argument("--depth_clip", type=float, default=65.0,
                    help="loader invalidates depth beyond this (m); removes the "
                         "sky / far field (~6.55e4 m when correctly decoded). "
                         "Carried per-frame into the jsonl.")
    ap.add_argument("--limit", type=int, default=0,
                    help="max subtrajectories total (0=all); small for validation")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # discover envs
    if args.envs:
        envs = args.envs
    else:
        envs = sorted(d for d in os.listdir(args.extracted_root)
                      if os.path.isdir(os.path.join(args.extracted_root, d))
                      and not d.startswith("."))
    print(f"[tartanair] {len(envs)} envs, difficulties={args.difficulties}")

    # enumerate all (env, diff, P) work units
    work = []
    for env in envs:
        for diff in args.difficulties:
            for pkey in _list_subtrajs(args.extracted_root, env, diff):
                work.append((env, diff, pkey, args.extracted_root,
                             args.min_frames, args.depth_clip))

    # deterministic shard slice across nodes
    work = [w for i, w in enumerate(work)
            if i % args.num_shards == args.shard_id]
    if args.limit > 0:
        work = work[:args.limit]
    print(f"[tartanair] shard {args.shard_id}/{args.num_shards}: {len(work)} subtrajectories")

    suffix = "" if args.num_shards == 1 else f"_shard{args.shard_id}"
    out_path = os.path.join(args.out_dir, f"scene_recon_tartanair{suffix}.jsonl")
    n_ok = n_frames = 0
    reasons = {}
    done = 0
    batch_size = max(args.num_workers * 4, args.num_workers)

    with open(out_path, "w") as w:
        for b0 in range(0, len(work), batch_size):
            batch = work[b0:b0 + batch_size]
            with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
                futs = {ex.submit(build_subtraj, wt): wt for wt in batch}
                for fut in as_completed(futs):
                    done += 1
                    wt = futs[fut]
                    try:
                        key, status, rec = fut.result()
                    except Exception as e:
                        key = f"{wt[0]}_{wt[1]}_{wt[2]}"
                        status, rec = f"worker-exception:{type(e).__name__}:{e}", None
                    reasons[status.split(":")[0]] = reasons.get(status.split(":")[0], 0) + 1
                    if rec:
                        n_ok += 1
                        n_frames += rec["num_frames"]
                        w.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if done % 10 == 0 or done == len(work):
                        print(f"[tartanair] {done}/{len(work)} subtrajs, "
                              f"{n_ok} ok, {n_frames} frames", flush=True)

    print(f"[tartanair] DONE: {n_ok} subtrajectories, {n_frames} frames -> {out_path}")
    print(f"[tartanair] status breakdown: {reasons}")


if __name__ == "__main__":
    main()
