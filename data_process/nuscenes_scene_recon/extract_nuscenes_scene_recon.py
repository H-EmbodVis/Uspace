#!/usr/bin/env python
"""
Extract a small multi-frame scene-reconstruction dataset from nuScenes
(CAM_FRONT), for the DepthVLM camera-head + depth-head joint task.

For each selected scene we take the first N consecutive keyframes (2 Hz), and
for each frame we emit:
  - the CAM_FRONT RGB path (referenced by absolute path; images are NOT copied)
  - camera intrinsics [fx, fy, cx, cy]
  - camera extrinsics world->cam, OpenCV convention, 3x4 (the format that
    vggt_imports.extri_intri_to_pose_encoding expects)
  - a SPARSE depth map (uint16 PNG, depth_m * DEPTH_SCALE) built by projecting
    the LIDAR_TOP point cloud into the camera; pixels with no lidar hit are 0.
    The model's SILog loss already masks `gt > 0`, so sparse maps work as-is.

Output layout (under --out_dir):
    nuscenes_scene_recon/
    ├── depth/{scene_name}/{frame_idx:02d}_{cam}.png   # uint16 sparse depth
    └── scene_recon.jsonl                              # one line per scene

Each jsonl line (a *scene* = one training sample):
    {
      "scene": "scene-0001",
      "num_frames": 16,
      "frames": [
        {
          "image": "<abs path to nuScenes CAM_FRONT jpg>",
          "depth_path": "depth/scene-0001/00_CAM_FRONT.png",
          "depth_scale": 256.0,
          "width": 1600, "height": 900,
          "intrinsics": [fx, fy, cx, cy],
          "extrinsics_w2c": [[...3x4...]],     # OpenCV world->cam
          "timestamp": 1531883530412470
        },
        ... N frames ...
      ]
    }

Usage:
    python extract_nuscenes_scene_recon.py \
        --nusc_root $USPACE_DATA_ROOT/nuScenes \
        --out_dir   ./nuscenes_scene_recon \
        --num_scenes 20 --frames_per_scene 16
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np
try:
    from tqdm import tqdm
except ImportError:  # progress bars are optional
    def tqdm(iterable, **kwargs):
        return iterable

# Keep numpy/cv2 single-threaded per worker so 20 processes don't oversubscribe.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
cv2.setNumThreads(0)

DEPTH_SCALE = 256.0  # depth_m * 256 -> uint16 (same convention as DepthVLM nuScenes)
MIN_DEPTH = 0.05
MAX_DEPTH = 80.0

# Module-level meta, populated once in the main process and inherited by forked
# workers via copy-on-write (avoids re-parsing the 1.3GB+645MB json per worker).
_META = None
_WORKER_CFG = None


def quat_to_rotmat(q):
    """nuScenes quaternion order is [w, x, y, z]."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ])


def make_T(rot, trans):
    T = np.eye(4)
    T[:3, :3] = rot
    T[:3, 3] = trans
    return T


def load_meta(meta_dir, channels=("CAM_FRONT", "LIDAR_TOP")):
    """Load nuScenes meta json, returning the maps we need.

    To avoid holding the full 1.3GB sample_data.json + 645MB ego_pose.json
    in big python dicts longer than necessary, we only keep:
      - samples: token -> sample record (small)
      - scenes:  list of scene records (small)
      - calib:   token -> calibrated_sensor (small)
      - chan_of_calib: calibrated_sensor_token -> channel
      - key_by_sample_chan: (sample_token, channel) -> sample_data (filtered)
      - ego: token -> ego_pose (we keep the whole thing; needed for lookups)
    """
    print("[meta] scene.json")
    scenes = json.load(open(os.path.join(meta_dir, "scene.json")))
    print("[meta] sample.json")
    samples = {s["token"]: s for s in json.load(open(os.path.join(meta_dir, "sample.json")))}
    print("[meta] sensor.json")
    sensors = {s["token"]: s for s in json.load(open(os.path.join(meta_dir, "sensor.json")))}
    print("[meta] calibrated_sensor.json")
    calib = {c["token"]: c for c in json.load(open(os.path.join(meta_dir, "calibrated_sensor.json")))}
    chan_of_calib = {ct: sensors[c["sensor_token"]]["channel"] for ct, c in calib.items()}

    print("[meta] ego_pose.json (645MB, slow)")
    ego = {e["token"]: e for e in json.load(open(os.path.join(meta_dir, "ego_pose.json")))}

    print("[meta] sample_data.json (1.3GB, slow)")
    key_by_sample_chan = {}
    sd_all = json.load(open(os.path.join(meta_dir, "sample_data.json")))
    for sd in sd_all:
        if not sd.get("is_key_frame"):
            continue
        chan = chan_of_calib.get(sd["calibrated_sensor_token"])
        if chan in channels:
            key_by_sample_chan[(sd["sample_token"], chan)] = sd
    del sd_all
    print(f"[meta] indexed {len(key_by_sample_chan)} keyframe sample_data entries for {channels}")

    return {
        "scenes": scenes,
        "samples": samples,
        "calib": calib,
        "ego": ego,
        "key_by_sample_chan": key_by_sample_chan,
    }


def sensor_to_world(sd, calib, ego):
    """Compose sensor->ego (calibrated_sensor) and ego->world (ego_pose)."""
    c = calib[sd["calibrated_sensor_token"]]
    s2e = make_T(quat_to_rotmat(c["rotation"]), np.array(c["translation"]))
    e = ego[sd["ego_pose_token"]]
    e2w = make_T(quat_to_rotmat(e["rotation"]), np.array(e["translation"]))
    return e2w @ s2e


def build_sparse_depth(lidar_sd, cam_sd, calib, ego, nusc_data_dir, K, W, H):
    """Project LIDAR_TOP into the camera image, return a sparse (H, W) depth map (meters)."""
    lidar_path = os.path.join(nusc_data_dir, lidar_sd["filename"])
    if not os.path.exists(lidar_path):
        return None
    pts = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 5)[:, :3]

    lidar_to_world = sensor_to_world(lidar_sd, calib, ego)
    cam_to_world = sensor_to_world(cam_sd, calib, ego)
    world_to_cam = np.linalg.inv(cam_to_world)

    pts_h = np.concatenate([pts, np.ones((pts.shape[0], 1))], axis=1)
    pts_world = (lidar_to_world @ pts_h.T).T[:, :3]
    pts_cam = (world_to_cam @ np.concatenate([pts_world, np.ones((pts_world.shape[0], 1))], 1).T).T[:, :3]

    front = pts_cam[:, 2] > MIN_DEPTH
    pts_cam = pts_cam[front]
    uvw = (K @ pts_cam.T).T
    uv = uvw[:, :2] / uvw[:, 2:3]
    depth = pts_cam[:, 2]

    u = np.round(uv[:, 0]).astype(np.int64)
    v = np.round(uv[:, 1]).astype(np.int64)
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (depth >= MIN_DEPTH) & (depth <= MAX_DEPTH)
    u, v, depth = u[inb], v[inb], depth[inb]

    depth_map = np.zeros((H, W), dtype=np.float32)
    # If multiple lidar points hit the same pixel, keep the nearest (z-buffer).
    order = np.argsort(-depth)  # far first, so nearer overwrites
    depth_map[v[order], u[order]] = depth[order]
    return depth_map, int(inb.sum())


def world_to_cam_3x4(cam_sd, calib, ego):
    cam_to_world = sensor_to_world(cam_sd, calib, ego)
    w2c = np.linalg.inv(cam_to_world)
    return w2c[:3]  # (3, 4)


def collect_scene_frames(scene, cam, data_dir, samples, calib, ego, kbc, depth_root):
    """Collect ALL usable keyframes of a scene for ONE camera channel, computing
    each frame's depth + pose exactly once. Returns a list of per-frame dicts
    (in temporal order).

    Depth PNGs are written once per (scene, cam, frame) and reused across every
    window/stride that includes the frame — avoids recomputing lidar projection.
    """
    scene_name = scene["name"]
    # Depth PNGs are keyed by camera so 6 cams don't collide.
    scene_depth_dir = os.path.join(depth_root, scene_name)
    os.makedirs(scene_depth_dir, exist_ok=True)

    tok = scene["first_sample_token"]
    frames = []
    fidx = 0
    while tok:
        cam_sd = kbc.get((tok, cam))
        lidar_sd = kbc.get((tok, "LIDAR_TOP"))
        tok = samples[tok]["next"]
        if cam_sd is None or lidar_sd is None:
            continue
        img_abs = os.path.join(data_dir, cam_sd["filename"])
        if not os.path.exists(img_abs):
            continue

        c = calib[cam_sd["calibrated_sensor_token"]]
        K = np.array(c["camera_intrinsic"])
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        W, H = int(cam_sd["width"]), int(cam_sd["height"])

        res = build_sparse_depth(lidar_sd, cam_sd, calib, ego, data_dir, K, W, H)
        if res is None:
            continue
        depth_map, n_valid = res

        depth_fname = f"{fidx:02d}_{cam}.png"
        depth_out = os.path.join(scene_depth_dir, depth_fname)
        depth_u16 = np.clip(depth_map * DEPTH_SCALE, 0, 65535).astype(np.uint16)
        cv2.imwrite(depth_out, depth_u16)

        w2c = world_to_cam_3x4(cam_sd, calib, ego)
        frames.append({
            "image": img_abs,
            "depth_path": os.path.join("depth", scene_name, depth_fname),
            "depth_scale": DEPTH_SCALE,
            "width": W,
            "height": H,
            "intrinsics": [round(fx, 3), round(fy, 3), round(cx, 3), round(cy, 3)],
            "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2c],
            "n_lidar_valid": n_valid,
            "timestamp": cam_sd.get("timestamp"),
        })
        fidx += 1
    return frames


ALL_CAMS = [
    "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
    "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
]


def _process_one_scene(scene_idx):
    """Worker: process ONE scene across all configured cams. Reads shared meta
    from module globals (_META) inherited via fork. Returns a list of jsonl
    records (one per scene-cam with enough frames)."""
    meta = _META
    cfg = _WORKER_CFG
    scene = meta["scenes"][scene_idx]
    records = []
    for cam in cfg["cams"]:
        frames = collect_scene_frames(
            scene, cam, cfg["data_dir"], meta["samples"], meta["calib"],
            meta["ego"], meta["key_by_sample_chan"], cfg["depth_root"],
        )
        if len(frames) < cfg["min_frames"]:
            continue
        records.append({
            "scene": scene["name"],
            "cam": cam,
            "num_frames": len(frames),
            "frames": frames,
        })
    return records


def main():
    global _META, _WORKER_CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("--nusc_root", default=os.path.join(os.environ.get("USPACE_DATA_ROOT", "data"), "nuScenes"))
    ap.add_argument("--out_dir", default="./nuscenes_scene_recon")
    ap.add_argument("--num_scenes", type=int, default=20)
    ap.add_argument("--cams", default="CAM_FRONT",
                    help="comma-separated camera channels, or 'all' for the 6 surround cams")
    ap.add_argument("--min_frames", type=int, default=8,
                    help="skip (scene,cam) sequences with fewer usable frames than this")
    ap.add_argument("--num_workers", type=int, default=16,
                    help="parallel scene workers (lidar projection + depth PNG write is I/O+CPU bound)")
    args = ap.parse_args()

    cams = ALL_CAMS if args.cams.strip().lower() == "all" else [c.strip() for c in args.cams.split(",")]

    meta_dir = os.path.join(args.nusc_root, "v1.0-trainval")
    data_dir = os.path.join(args.nusc_root, "data")
    os.makedirs(args.out_dir, exist_ok=True)
    depth_root = os.path.join(args.out_dir, "depth")
    os.makedirs(depth_root, exist_ok=True)

    # Load meta ONCE in the main process; forked workers share it via COW.
    _META = load_meta(meta_dir, channels=tuple(cams) + ("LIDAR_TOP",))
    _WORKER_CFG = {
        "cams": cams, "data_dir": data_dir, "depth_root": depth_root,
        "min_frames": args.min_frames,
    }

    n_scenes = min(args.num_scenes, len(_META["scenes"]))
    out_path = os.path.join(args.out_dir, "scene_recon.jsonl")
    n_seq = 0
    # Parallelize across scenes. Each surround camera is an INDEPENDENT trajectory
    # (different viewpoint/motion) -> genuine diversity, not repetition.
    with open(out_path, "w") as fout, \
         ProcessPoolExecutor(max_workers=args.num_workers) as ex:
        futures = {ex.submit(_process_one_scene, i): i for i in range(n_scenes)}
        for fut in tqdm(as_completed(futures), total=n_scenes, desc="scenes"):
            for rec in fut.result():
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_seq += 1
            fout.flush()

    print(f"\nWrote {n_seq} (scene,cam) sequences across {len(cams)} cams to {out_path}")


if __name__ == "__main__":
    main()
