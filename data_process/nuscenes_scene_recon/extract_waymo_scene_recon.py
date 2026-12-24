#!/usr/bin/env python
"""
Extract a multi-frame scene-reconstruction dataset from the Waymo Open Dataset
v2 (parquet), emitting the SAME `scene_recon.jsonl` schema as
extract_nuscenes_scene_recon.py / extract_mp3d_scene_recon.py so all three can
be jointly trained by SceneReconDataset.

WHY WAYMO for scene-recon:
    Like nuScenes, Waymo is forward-driving: strong forward translation, weak
    rotation. It does NOT supply the rotation signal MP3D does — its value is
    MORE diverse driving depth (different sensor rig, cities, 10 Hz cameras,
    denser 64-beam TOP lidar than nuScenes' 32-beam). It broadens the driving
    half of the mix while MP3D carries the indoor-rotation half.

Unlike nuScenes/MP3D, Waymo RGB is NOT on disk as files — it is encoded bytes
inside `camera_image` parquet, and depth must be projected from the LiDAR range
image. So this extractor WRITES rgb jpgs + depth pngs to --out_dir, then the
jsonl points at them (image = absolute path, depth_path = relative to out_dir).
This mirrors the verified parquet/undistort/depth logic in
data_process/extract_rgb_depth/extract_rgb_depth_waymo.py.

Trajectory construction (a REAL video, not synthesized):
    One segment (= one parquet context) at 10 Hz is one driving clip. We take
    the FRONT camera frames in timestamp order. ~200 frames/segment is more than
    scene-recon needs (the dataset samples `frames` online), so we subsample
    evenly to --max_frames_per_seg (default 40, ~ nuScenes scene length).

Pose convention (matches the nuScenes/MP3D extractors — OpenCV world->cam 3x4):
    world_from_cam(Waymo axes) = vehicle_pose.world_from_vehicle @ camera_calibration.extrinsic
    Waymo camera axes are x=forward(optical), y=left, z=up; the pose encoder /
    depth head expect OpenCV axes x=right, y=down, z=forward. We apply the fixed
    axis swap WAYMO2CV, exactly the role GL2CV plays in the MP3D extractor.

Output layout (under --out_dir):
    waymo_scene_recon/
    ├── rgb/{context}/{idx:03d}.jpg            # undistorted RGB
    ├── depth/{context}/{idx:03d}.png          # uint16 sparse depth, depth_m * 256
    └── scene_recon_{split}.jsonl              # one line per segment

Usage:
    python extract_waymo_scene_recon.py \
        --dataset_dir $USPACE_DATA_ROOT/Waymo \
        --out_dir     ./waymo_scene_recon \
        --split training \
        --num_workers 16
"""
import argparse
import io
import json
import multiprocessing as mp
import os
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import cv2
import numpy as np
from PIL import Image
try:
    from tqdm import tqdm
except ImportError:  # progress bars are optional
    class tqdm:
        """Stand-in without a bar: keeps the counter the resume logic updates."""

        def __init__(self, iterable=None, initial=0, **kwargs):
            self.iterable, self.n = iterable, initial

        def __iter__(self):
            return iter(self.iterable)

        def update(self, n=1):
            self.n += n

        def refresh(self):
            pass

        def close(self):
            pass

# Keep math libs single-threaded per worker so N processes don't oversubscribe.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
cv2.setNumThreads(0)
warnings.simplefilter(action="ignore", category=FutureWarning)

DEPTH_SCALE = 256.0          # depth_m * 256 -> uint16 PNG (same as nuScenes)
MIN_DEPTH = 0.05
MAX_DEPTH = 80.0

WAYMO_FRONT = 1              # CameraName.FRONT
WAYMO_TOP_LIDAR = 1         # LaserName.TOP

PROMPT = (
    "These are consecutive frames from a driving video. Estimate the metric "
    "depth of every pixel and the camera pose of each frame."
)
SOLUTION = "OK, I will reconstruct the scene from these frames."

# Waymo camera axes (x=fwd, y=left, z=up) -> OpenCV axes (x=right, y=down, z=fwd).
#   opencv_x = -waymo_y ; opencv_y = -waymo_z ; opencv_z = waymo_x
WAYMO2CV = np.array([
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0],
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
])


def read_parquet(split_dir, tag, context_name):
    import pandas as pd
    return pd.read_parquet(os.path.join(split_dir, tag, f"{context_name}.parquet"))


def undistort(pil_image, intrinsic):
    """Undistort RGB with the camera intrinsic; return (PIL, new_K 3x3, map_x, map_y).
    Verbatim logic from extract_rgb_depth_waymo.undistort_image."""
    cv_image = np.array(pil_image)
    fx, fy, cx, cy = intrinsic.f_u, intrinsic.f_v, intrinsic.c_u, intrinsic.c_v
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    dist = np.array([intrinsic.k1, intrinsic.k2, intrinsic.p1, intrinsic.p2, intrinsic.k3])
    h, w = cv_image.shape[:2]
    new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 1, (w, h))
    new_K[0, 0] = fx
    new_K[1, 1] = fy
    new_K[0, 2] = w / 2
    new_K[1, 2] = h / 2
    map_x, map_y = cv2.initUndistortRectifyMap(K, dist, None, new_K, (w, h), 5)
    und = cv2.remap(cv_image, map_x, map_y, cv2.INTER_LINEAR)
    return Image.fromarray(und), new_K, map_x, map_y


def world_to_cam_3x4(world_from_vehicle, vehicle_from_cam):
    """Compose vehicle_pose & camera extrinsic, flip to OpenCV axes, return w2c 3x4."""
    world_from_cam = world_from_vehicle @ vehicle_from_cam          # Waymo cam axes
    cam_from_world = np.linalg.inv(world_from_cam)
    w2c_cv = WAYMO2CV @ cam_from_world                              # OpenCV cam axes
    return w2c_cv[:3]


def even_subsample(n_total, k):
    """Evenly pick min(k, n_total) indices spanning [0, n_total)."""
    if n_total <= k:
        return list(range(n_total))
    return list(np.linspace(0, n_total - 1, k).round().astype(int))


def build_segment(split_dir, context, out_dir, max_frames):
    """Process one Waymo segment -> one scene_recon record (or None).

    Returns the jsonl dict. Writes rgb/{context}/*.jpg and depth/{context}/*.png.
    """
    # Heavy Waymo/TF imports are done lazily inside the worker so the parent
    # process (and `--help`) don't pay the multi-second TF import cost.
    import tensorflow as tf
    from waymo_open_dataset import v2
    from waymo_open_dataset.utils import range_image_utils
    from waymo_open_dataset.v2.perception.utils import lidar_utils

    try:
        lidar = read_parquet(split_dir, "lidar", context)
        lidar_calib = read_parquet(split_dir, "lidar_calibration", context)
        camera_calib = read_parquet(split_dir, "camera_calibration", context)
        lidar_pose = read_parquet(split_dir, "lidar_pose", context)
        vehicle_pose = read_parquet(split_dir, "vehicle_pose", context)
        cam_img = read_parquet(split_dir, "camera_image", context)
        lidar_cam_proj = read_parquet(split_dir, "lidar_camera_projection", context)
    except Exception as e:
        print(f"[skip] {context}: read error {e}", flush=True)
        return None

    df = v2.merge(lidar_calib, lidar)
    df = v2.merge(df, lidar_cam_proj)
    df = v2.merge(df, lidar_pose)
    df = v2.merge(df, vehicle_pose)
    df = v2.merge(df, camera_calib)
    df = v2.merge(df, cam_img)

    # Keep only FRONT camera + TOP lidar rows, so each surviving row is exactly
    # one (timestamp, FRONT, TOP) tuple -> one trajectory frame.
    df = df[df["key.camera_name"] == WAYMO_FRONT]
    df = df[df["key.laser_name"] == WAYMO_TOP_LIDAR]
    df = df.sort_values("key.frame_timestamp_micros")
    if len(df) < 8:
        return None

    rgb_dir = os.path.join(out_dir, "rgb", context)
    depth_dir = os.path.join(out_dir, "depth", context)
    os.makedirs(rgb_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)

    rows = list(df.iterrows())
    keep = set(even_subsample(len(rows), max_frames))

    frames = []
    fidx = 0
    for ri, (_, row) in enumerate(rows):
        if ri not in keep:
            continue
        try:
            cam_img_c = v2.CameraImageComponent.from_dict(row)
            cam_calib_c = v2.CameraCalibrationComponent.from_dict(row)
            veh_pose_c = v2.VehiclePoseComponent.from_dict(row)
            lidar_c = v2.LiDARComponent.from_dict(row)
            lidar_calib_c = v2.LiDARCalibrationComponent.from_dict(row)
            lidar_pose_c = v2.LiDARPoseComponent.from_dict(row)
            lidar_proj_c = v2.LiDARCameraProjectionComponent.from_dict(row)

            pil = Image.open(io.BytesIO(cam_img_c.image))
            und_pil, new_K, map_x, map_y = undistort(pil, cam_calib_c.intrinsic)
            W, H = und_pil.size

            # --- depth from lidar range image, projected into this camera ---
            ric = lidar_utils.convert_range_image_to_cartesian(
                range_image=lidar_c.range_image_return1,
                calibration=lidar_calib_c,
                pixel_pose=lidar_pose_c.range_image_return1,
                frame_pose=veh_pose_c,
            )
            extr = np.reshape(cam_calib_c.extrinsic.transform, [1, 4, 4]).astype(np.float32)
            cam_hw = (cam_calib_c.height, cam_calib_c.width)
            rs = ric.shape
            ric = np.reshape(ric, [1, rs[0], rs[1], rs[2]])
            cp = lidar_proj_c.range_image_return1
            cp_t = tf.cast(tf.reshape(tf.convert_to_tensor(cp.values), cp.shape), tf.int32)
            cps = cp_t.shape
            cp_t = np.reshape(cp_t, [1, cps[0], cps[1], cps[2]])
            depth = range_image_utils.build_camera_depth_image(
                ric, extr, cp_t, list(cam_hw), cam_img_c.key.camera_name
            ).numpy().squeeze(axis=0)
            depth = cv2.remap(depth.astype(np.float32), map_x, map_y,
                              cv2.INTER_NEAREST, borderValue=0)
            depth[(depth < MIN_DEPTH) | (depth > MAX_DEPTH)] = 0.0

            # --- pose: world_from_vehicle @ vehicle_from_cam -> OpenCV w2c 3x4 ---
            world_from_vehicle = np.reshape(
                veh_pose_c.world_from_vehicle.transform, [4, 4]).astype(np.float64)
            w2c = world_to_cam_3x4(world_from_vehicle, extr[0].astype(np.float64))

            rgb_rel = os.path.join("rgb", context, f"{fidx:03d}.jpg")
            depth_rel = os.path.join("depth", context, f"{fidx:03d}.png")
            und_pil.save(os.path.join(out_dir, rgb_rel))
            depth_u16 = np.clip(depth * DEPTH_SCALE, 0, 65535).astype(np.uint16)
            cv2.imwrite(os.path.join(out_dir, depth_rel), depth_u16)

            frames.append({
                "image": os.path.join(out_dir, rgb_rel),
                "depth_path": depth_rel,
                "depth_scale": DEPTH_SCALE,
                "width": int(W),
                "height": int(H),
                "intrinsics": [round(float(new_K[0, 0]), 3), round(float(new_K[1, 1]), 3),
                               round(float(new_K[0, 2]), 3), round(float(new_K[1, 2]), 3)],
                "extrinsics_w2c": [[round(float(x), 6) for x in r] for r in w2c],
                "n_lidar_valid": int((depth_u16 > 0).sum()),
                "timestamp": int(cam_img_c.key.frame_timestamp_micros),
            })
            fidx += 1
        except Exception as e:
            print(f"[warn] {context} row {ri}: {e}", flush=True)
            continue

    if len(frames) < 8:
        return None
    return {
        "scene": context,
        "source": "waymo",
        "num_frames": len(frames),
        "prompt": PROMPT,
        "solution": SOLUTION,
        "frames": frames,
    }


_CFG = None


def _init_worker(cfg):
    """Set the per-worker config. With 'spawn' (needed for TF fork-safety) each
    worker is a fresh interpreter that does NOT inherit the parent's globals, so
    _CFG must be injected via the pool initializer rather than relying on fork."""
    global _CFG
    _CFG = cfg


def _worker(context):
    """Process ONE segment, writing a self-contained shard + .done flag.

    Each segment is fully isolated on disk: shards/{context}.jsonl holds its one
    record (or is empty if the segment was dropped), and .done/{context}.done
    marks it complete. This makes the run RESUMABLE and lets the parent skip a
    crashing segment instead of losing the whole pool's progress. Returns the
    frame count (int) so the parent can tally without re-reading shards.
    """
    out_dir = _CFG["out_dir"]
    shards_dir = os.path.join(out_dir, "shards")
    done_dir = os.path.join(out_dir, ".done")
    shard_path = os.path.join(shards_dir, f"{context}.jsonl")
    done_path = os.path.join(done_dir, f"{context}.done")
    attempt_path = os.path.join(done_dir, f"{context}.attempt")

    # Bump the attempt counter BEFORE the heavy native call. If this segment
    # segfaults the worker, the counter survives (it's on disk) so the parent
    # can permanently skip a poison segment instead of retrying it forever.
    n_attempt = 1
    if os.path.exists(attempt_path):
        try:
            n_attempt = int(open(attempt_path).read().strip()) + 1
        except ValueError:
            pass
    with open(attempt_path, "w") as f:
        f.write(f"{n_attempt}\n")

    rec = build_segment(_CFG["split_dir"], context, out_dir, _CFG["max_frames"])
    n_frames = 0
    with open(shard_path, "w") as f:
        if rec is not None:
            rec["split"] = _CFG["suffix"]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_frames = rec["num_frames"]
    # .done is written LAST so a kill mid-write never marks a segment complete.
    with open(done_path, "w") as f:
        f.write(f"{n_frames}\n")
    return n_frames


def main():
    global _CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", required=True,
                    help="Waymo v2 raw root (contains training/ validation/ testing/)")
    ap.add_argument("--out_dir", default="./waymo_scene_recon")
    ap.add_argument("--split", default="training",
                    help="which raw split to read (training/validation/testing)")
    ap.add_argument("--out_split_name", default=None,
                    help="jsonl suffix; defaults to 'train' for training else the split name")
    ap.add_argument("--max_frames_per_seg", type=int, default=40,
                    help="evenly subsample at most this many frames per segment")
    ap.add_argument("--limit", type=int, default=0,
                    help=">0: only process the first N segments (quick trial)")
    ap.add_argument("--num_workers", type=int, default=16)
    ap.add_argument("--max_pool_restarts", type=int, default=50,
                    help="if a worker segfaults the pool aborts; restart it this "
                         "many times, skipping already-.done segments each time")
    ap.add_argument("--max_attempts", type=int, default=2,
                    help="a segment that segfaults this many times is permanently "
                         "skipped (treated as a poison segment), not retried again")
    args = ap.parse_args()

    split_dir = os.path.join(args.dataset_dir, args.split)
    cam_img_dir = os.path.join(split_dir, "camera_image")
    if not os.path.isdir(cam_img_dir):
        raise SystemExit(f"no camera_image/ under {split_dir}")

    contexts = sorted(os.path.splitext(f)[0]
                      for f in os.listdir(cam_img_dir) if f.endswith(".parquet"))
    if args.limit > 0:
        contexts = contexts[:args.limit]
    print(f"Found {len(contexts)} segments under {cam_img_dir}")

    suffix = args.out_split_name or ("train" if args.split == "training" else args.split)
    shards_dir = os.path.join(args.out_dir, "shards")
    done_dir = os.path.join(args.out_dir, ".done")
    os.makedirs(shards_dir, exist_ok=True)
    os.makedirs(done_dir, exist_ok=True)
    _CFG = {"split_dir": split_dir, "out_dir": args.out_dir,
            "max_frames": args.max_frames_per_seg, "suffix": suffix}

    # --- run with resume + pool-restart, so one bad segment can't abort the run ---
    def _attempts(c):
        p = os.path.join(done_dir, f"{c}.attempt")
        if not os.path.exists(p):
            return 0
        try:
            return int(open(p).read().strip())
        except ValueError:
            return 0

    def _poison(c):
        return _attempts(c) >= args.max_attempts

    done = {os.path.splitext(f)[0] for f in os.listdir(done_dir) if f.endswith(".done")}
    if done:
        print(f"[resume] {len(done)} segments already done; skipping them")
    pbar = tqdm(total=len(contexts), initial=len(done), desc="segments")
    # TensorFlow/Waymo native libs are not fork-safe: forked workers segfault on
    # the first lidar range-image decode (the parent's TF state is inherited in a
    # half-initialized form). 'spawn' starts each worker as a fresh interpreter
    # that imports TF cleanly. Required for the validation split; the training
    # split happened to survive fork but spawn is correct for both.
    mp_ctx = mp.get_context("spawn")
    restarts = 0
    while True:
        # Skip both completed segments and poison ones (crashed >= max_attempts).
        todo = [c for c in contexts if c not in done and not _poison(c)]
        if not todo:
            break
        try:
            with ProcessPoolExecutor(max_workers=args.num_workers, mp_context=mp_ctx,
                                     initializer=_init_worker, initargs=(_CFG,)) as ex:
                futs = {ex.submit(_worker, c): c for c in todo}
                for fut in as_completed(futs):
                    fut.result()                       # propagate to trigger restart
                    done.add(futs[fut])
                    pbar.update(1)
        except BrokenProcessPool as e:
            restarts += 1
            # Re-scan .done: workers that finished before the crash left flags.
            done |= {os.path.splitext(f)[0]
                     for f in os.listdir(done_dir) if f.endswith(".done")}
            pbar.n = len(done)
            pbar.refresh()
            if restarts > args.max_pool_restarts:
                print(f"[fatal] pool died {restarts}x (>{args.max_pool_restarts}); "
                      f"giving up with {len(done)}/{len(contexts)} done: {e}", flush=True)
                break
            print(f"[restart {restarts}] pool died ({e}); "
                  f"resuming, {len(done)}/{len(contexts)} done", flush=True)
    pbar.close()

    # --- assemble the final jsonl by concatenating non-empty shards ---
    out_path = os.path.join(args.out_dir, f"scene_recon_{suffix}.jsonl")
    n_seq, n_frames = 0, 0
    with open(out_path, "w") as fout:
        for c in contexts:
            shard = os.path.join(shards_dir, f"{c}.jsonl")
            if not os.path.exists(shard):
                continue
            with open(shard) as fin:
                for line in fin:
                    line = line.strip()
                    if not line:
                        continue
                    fout.write(line + "\n")
                    n_seq += 1
                    n_frames += json.loads(line)["num_frames"]

    poison = sorted(c for c in contexts if _poison(c) and c not in done)
    print(f"\n=== Waymo scene-recon done ===")
    print(f"  {n_seq} segments, {n_frames} frames "
          f"(avg {n_frames / n_seq if n_seq else 0:.1f}/seg) -> {out_path}")
    if poison:
        print(f"  [skipped] {len(poison)} poison segments (crashed >= "
              f"{args.max_attempts}x): {poison[:5]}{' ...' if len(poison) > 5 else ''}")


if __name__ == "__main__":
    main()
