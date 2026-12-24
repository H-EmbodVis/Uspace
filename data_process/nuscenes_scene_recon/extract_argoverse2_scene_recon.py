#!/usr/bin/env python
"""
Extract a multi-frame scene-reconstruction dataset from the Argoverse 2 *Sensor*
dataset, emitting the SAME `scene_recon.jsonl` schema as
extract_waymo_scene_recon.py / extract_nuscenes_scene_recon.py / extract_mp3d_*
so all sources can be jointly trained by SceneReconDataset.

WHY AV2 for scene-recon:
    Like nuScenes / Waymo it is forward-driving (strong forward translation, weak
    rotation), so it does NOT supply the rotation signal MP3D does. Its value is
    MORE driving depth diversity: a different sensor rig (7 ring cameras + 2
    VLP-32C lidars), different cities, and motion-compensated lidar projection.
    It broadens the driving half of the mix; MP3D still carries indoor rotation.

Trajectory construction (a REAL video, not synthesized):
    One log (= one ~15 s drive at 20 Hz) is one driving clip. We take the
    `ring_front_center` frames in timestamp order and subsample evenly to
    --max_frames_per_seg (default 40, ~ nuScenes/Waymo scene length).

Pose convention (matches the nuScenes/Waymo/MP3D extractors — OpenCV w2c 3x4):
    world_from_cam = city_SE3_ego(t) @ ego_SE3_cam   (city == world frame)
    w2c = inv(world_from_cam)
    AV2 ring cameras are already in the OpenCV optical convention
    (x=right, y=down, z=forward) — this is exactly why the AV2 SDK's
    project_ego_to_img works with the raw pinhole K and no axis swap. So unlike
    MP3D's GL2CV / Waymo's WAYMO2CV, NO axis flip is applied here. The extractor
    runs a one-time cross-frame depth-reprojection self-check (--verify) that
    asserts this convention is correct before trusting it.

Depth source (verbatim from extract_rgb_depth/extract_rgb_depth_argoverse2.py):
    project the closest lidar sweep into the camera with
    loader.project_ego_to_img_motion_compensated, build a sparse euclidean-depth
    map, save as uint16 PNG (depth_m * 256).

Output layout (under --out_dir):
    argoverse2_scene_recon/
    ├── depth/{split}/{log_id}/{idx:03d}.png  # uint16 sparse lidar depth, depth_m * 256
    ├── scene_recon_train.jsonl               # one line per train log
    ├── scene_recon_val.jsonl                 # one line per official val log, if extracted
    └── scene_recon_test.jsonl                # one line per official test log, if extracted

RGB is referenced by its original absolute AV2 path by default, matching the
nuScenes extractor's "do not duplicate RGB" convention. Pass --copy_rgb only if
you need a self-contained output directory.

Usage:
    python extract_argoverse2_scene_recon.py \
        --dataset_dir $USPACE_DATA_ROOT/Argoverse2 \
        --out_dir     ./argoverse2_scene_recon \
        --split       train,val,test \
        --num_workers 16
"""
import argparse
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
cv2.setNumThreads(0)
warnings.simplefilter(action="ignore", category=FutureWarning)

DEPTH_SCALE = 256.0          # depth_m * 256 -> uint16 PNG (same as nuScenes/Waymo)
MIN_DEPTH = 0.05
MAX_DEPTH = 200.0            # VLP-32C range; AV2 depth extractor caps at ~256 m

# AV2's reference depth extractor uses ring_front_center as the canonical forward
# view (it is the highest-res, forward-looking ring camera). One camera -> one
# clean monocular trajectory, exactly like Waymo FRONT.
AV2_CAM = "ring_front_center"

PROMPT = (
    "These are consecutive frames from a driving video. Estimate the metric "
    "depth of every pixel and the camera pose of each frame."
)
SOLUTION = "OK, I will reconstruct the scene from these frames."


def even_subsample(n_total, k):
    """Evenly pick min(k, n_total) indices spanning [0, n_total)."""
    if n_total <= k:
        return list(range(n_total))
    return list(np.linspace(0, n_total - 1, k).round().astype(int))


# Per-worker cached loader. Constructing an AV2SensorDataLoader indexes the
# ENTIRE split dir (all ~700 logs' sensor file paths), which is expensive on a
# networked FS — doing it once per worker and reusing it (as the reference
# extract_rgb_depth_argoverse2.py does) is ~Nx faster than rebuilding it for
# every log. Keyed on split_dir so a worker that somehow sees two splits stays
# correct.
_WORKER_LOADER = None
_WORKER_LOADER_DIR = None


def _get_loader(split_dir):
    """Return a per-worker AV2SensorDataLoader, building it at most once."""
    global _WORKER_LOADER, _WORKER_LOADER_DIR
    if _WORKER_LOADER is None or _WORKER_LOADER_DIR != split_dir:
        from pathlib import Path
        from av2.datasets.sensor.av2_sensor_dataloader import AV2SensorDataLoader
        split_path = Path(split_dir)
        _WORKER_LOADER = AV2SensorDataLoader(data_dir=split_path, labels_dir=split_path)
        _WORKER_LOADER_DIR = split_dir
    return _WORKER_LOADER


def build_log(split_dir, log_id, out_dir, max_frames, split_name="train", copy_rgb=False):
    """Process one AV2 log -> one scene_recon record (or None).

    Returns the jsonl dict. Writes depth/{split}/{log_id}/*.png. If copy_rgb is
    false (default), the record references the original AV2 RGB path; if true,
    RGB is copied to rgb/{split}/{log_id}/*.jpg for a self-contained output dir.
    """
    # Heavy AV2 imports are done lazily inside the worker so the parent process
    # (and `--help`) don't pay the import cost.
    import av2.utils.io as io_utils

    loader = _get_loader(split_dir)

    cam_fpaths = loader.get_ordered_log_cam_fpaths(log_id, AV2_CAM)
    if cam_fpaths is None or len(cam_fpaths) < 8:
        return None

    # Intrinsics + ego_SE3_cam are constant per log (rig is fixed).
    try:
        pinhole = loader.get_log_pinhole_camera(log_id=log_id, cam_name=AV2_CAM)
    except Exception as e:
        print(f"[skip] {log_id}: pinhole error {e}", flush=True)
        return None
    K = pinhole.intrinsics.K
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    img_w, img_h = pinhole.intrinsics.width_px, pinhole.intrinsics.height_px
    ego_SE3_cam = pinhole.extrinsics            # 4x4 ego_from_cam (OpenCV optical)

    if copy_rgb:
        rgb_dir = os.path.join(out_dir, "rgb", split_name, log_id)
        os.makedirs(rgb_dir, exist_ok=True)
    depth_dir = os.path.join(out_dir, "depth", split_name, log_id)
    os.makedirs(depth_dir, exist_ok=True)

    keep = set(even_subsample(len(cam_fpaths), max_frames))

    frames = []
    fidx = 0
    for ci, im_fpath in enumerate(cam_fpaths):
        if ci not in keep:
            continue
        try:
            cam_ts = int(im_fpath.stem)

            # --- pose: world(city)_from_cam -> OpenCV w2c 3x4 (no axis flip) ---
            city_SE3_ego = loader.get_city_SE3_ego(log_id, cam_ts)
            if city_SE3_ego is None:
                continue
            world_from_cam = city_SE3_ego.transform_matrix @ ego_SE3_cam
            w2c = np.linalg.inv(world_from_cam)[:3]

            # --- depth from closest lidar sweep, motion-compensated projection ---
            lidar_fpath = loader.get_closest_lidar_fpath(log_id, cam_ts)
            if lidar_fpath is None:
                continue
            lidar_ts = int(lidar_fpath.stem)
            pts_ego = io_utils.read_lidar_sweep(lidar_fpath, attrib_spec="xyz")
            uv, pts_cam, valid = loader.project_ego_to_img_motion_compensated(
                points_lidar_time=pts_ego, cam_name=AV2_CAM,
                cam_timestamp_ns=cam_ts, lidar_timestamp_ns=lidar_ts, log_id=log_id)
            if uv is None or pts_cam is None or valid is None or valid.sum() == 0:
                continue
            uv_int = np.round(uv[valid]).astype(np.int32)
            pts_cam_valid = pts_cam[valid]
            euclid = np.sqrt((pts_cam_valid ** 2).sum(axis=1)).astype(np.float32)
            depth = np.zeros((img_h, img_w), dtype=np.float32)
            us = np.clip(uv_int[:, 0], 0, img_w - 1)
            vs = np.clip(uv_int[:, 1], 0, img_h - 1)
            depth[vs, us] = euclid
            depth[(depth < MIN_DEPTH) | (depth > MAX_DEPTH)] = 0.0

            depth_rel = os.path.join("depth", split_name, log_id, f"{fidx:03d}.png")
            if copy_rgb:
                rgb_rel = os.path.join("rgb", split_name, log_id, f"{fidx:03d}.jpg")
                Image.open(im_fpath).save(os.path.join(out_dir, rgb_rel))
                image_path = os.path.join(out_dir, rgb_rel)
            else:
                image_path = str(im_fpath)
            depth_u16 = np.clip(depth * DEPTH_SCALE, 0, 65535).astype(np.uint16)
            cv2.imwrite(os.path.join(out_dir, depth_rel), depth_u16)

            frames.append({
                "image": image_path,
                "depth_path": depth_rel,
                "depth_scale": DEPTH_SCALE,
                "width": int(img_w),
                "height": int(img_h),
                "intrinsics": [round(fx, 3), round(fy, 3), round(cx, 3), round(cy, 3)],
                "extrinsics_w2c": [[round(float(x), 6) for x in r] for r in w2c],
                "n_lidar_valid": int((depth_u16 > 0).sum()),
                "timestamp": int(cam_ts),
            })
            fidx += 1
        except Exception as e:
            print(f"[warn] {log_id} frame {ci}: {e}", flush=True)
            continue

    if len(frames) < 8:
        return None
    return {
        "scene": log_id,
        "source": "argoverse2",
        "num_frames": len(frames),
        "prompt": PROMPT,
        "solution": SOLUTION,
        "split": split_name,
        "frames": frames,
    }


def verify_pose_convention(split_dir, log_id, max_frames=40):
    """One-time self-check that the (no-axis-flip) pose convention is correct.

    Back-projects two frames' sparse lidar depth into the WORLD frame via their
    w2c poses and measures how tightly the two static-scene point clouds agree
    (median nearest-neighbour distance). Because lidar is sparse, the absolute
    residual is meters even for a correct pose (the two frames sample different
    points on the same surfaces) — so a single number is not interpretable.
    Instead we CONTRAST the convention we use (no flip) against the wrong
    OpenGL->OpenCV flip: the correct convention must give a clearly smaller NN
    distance. (Mirrors MP3D's GL2CV verification, which compared the two flips.)
    Returns (nn_no_flip_m, nn_wrong_flip_m); convention OK iff no_flip << wrong."""
    rec = build_log(split_dir, log_id, "/tmp/av2_verify", max_frames,
                    split_name="verify", copy_rgb=False)
    if rec is None or len(rec["frames"]) < 2:
        return None
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        cKDTree = None
    f0, f1 = rec["frames"][0], rec["frames"][1]
    FLIP = np.diag([1.0, -1.0, -1.0, 1.0])  # GL2CV-style ray flip (wrong for AV2)

    def backproj_world(fr, flip):
        d = cv2.imread(os.path.join("/tmp/av2_verify", fr["depth_path"]),
                       cv2.IMREAD_UNCHANGED).astype(np.float32) / fr["depth_scale"]
        fx, fy, cx, cy = fr["intrinsics"]
        w2c = np.eye(4); w2c[:3] = np.array(fr["extrinsics_w2c"])
        c2w = np.linalg.inv(w2c)
        if flip is not None:
            c2w = c2w @ flip
        ys, xs = np.where(d > 0)
        rng = d[ys, xs]
        # Stored depth is EUCLIDEAN range; recover the 3D point along each ray.
        dx = (xs - cx) / fx; dy = (ys - cy) / fy
        dn = np.sqrt(dx * dx + dy * dy + 1.0); z = rng / dn
        cam = np.stack([dx * z, dy * z, z, np.ones_like(z)], 0)
        return (c2w @ cam)[:3].T

    def nn_med(flip):
        w0 = backproj_world(f0, flip); w1 = backproj_world(f1, flip)
        if len(w0) < 50 or len(w1) < 50:
            return None
        sub = w0[np.random.choice(len(w0), min(3000, len(w0)), replace=False)]
        if cKDTree is not None:
            dist, _ = cKDTree(w1).query(sub)
        else:
            dist = np.array([np.min(np.linalg.norm(w1 - p, axis=1)) for p in sub])
        return float(np.median(dist))

    nn_ok = nn_med(None)
    nn_wrong = nn_med(FLIP)
    if nn_ok is None or nn_wrong is None:
        return None
    return nn_ok, nn_wrong


_CFG = None


def _init_worker(cfg):
    """Inject per-worker config under 'spawn' (workers don't inherit globals).

    Also primes the per-worker AV2SensorDataLoader now so the expensive
    split-dir indexing happens once at worker startup (in parallel across
    workers) rather than lazily inside the first build_log call.
    """
    global _CFG
    _CFG = cfg
    _get_loader(cfg["split_dir"])


def _worker(log_id):
    """Process ONE log, writing a self-contained shard + .done flag (resumable)."""
    out_dir = _CFG["out_dir"]
    shards_dir = os.path.join(out_dir, "shards", _CFG["suffix"])
    done_dir = os.path.join(out_dir, ".done", _CFG["suffix"])
    shard_path = os.path.join(shards_dir, f"{log_id}.jsonl")
    done_path = os.path.join(done_dir, f"{log_id}.done")
    attempt_path = os.path.join(done_dir, f"{log_id}.attempt")

    n_attempt = 1
    if os.path.exists(attempt_path):
        try:
            n_attempt = int(open(attempt_path).read().strip()) + 1
        except ValueError:
            pass
    with open(attempt_path, "w") as f:
        f.write(f"{n_attempt}\n")

    rec = build_log(
        _CFG["split_dir"], log_id, out_dir, _CFG["max_frames"],
        split_name=_CFG["suffix"], copy_rgb=_CFG["copy_rgb"],
    )
    n_frames = 0
    with open(shard_path, "w") as f:
        if rec is not None:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_frames = rec["num_frames"]
    with open(done_path, "w") as f:
        f.write(f"{n_frames}\n")
    return n_frames


def main():
    global _CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", required=True,
                    help="AV2 sensor root (contains train/ [val/ test/])")
    ap.add_argument("--out_dir", default="./argoverse2_scene_recon")
    ap.add_argument("--split", default="train",
                    help="comma-separated raw official split dirs to read (train,val,test)")
    ap.add_argument("--out_split_name", default=None,
                    help="jsonl suffix; defaults to the split name")
    ap.add_argument("--max_frames_per_seg", type=int, default=40,
                    help="evenly subsample at most this many frames per log")
    ap.add_argument("--limit", type=int, default=0,
                    help=">0: only process the first N logs (quick trial)")
    ap.add_argument("--num_workers", type=int, default=16)
    ap.add_argument("--verify", action="store_true",
                    help="run the cross-frame depth-reprojection pose self-check "
                         "on the first log and exit (no full extraction)")
    ap.add_argument("--copy_rgb", action="store_true",
                    help="copy RGB frames under out_dir/rgb/<split>/<log_id>/; default keeps original absolute AV2 paths")
    ap.add_argument("--allow_missing_splits", action="store_true",
                    help="skip requested split dirs that are not extracted under dataset_dir")
    ap.add_argument("--max_pool_restarts", type=int, default=50)
    ap.add_argument("--max_attempts", type=int, default=2)
    args = ap.parse_args()

    split_names = [s.strip() for s in args.split.split(",") if s.strip()]
    if args.out_split_name and len(split_names) > 1:
        raise SystemExit("--out_split_name is only supported when processing one split")

    def process_split(split_name):
        global _CFG
        split_dir = os.path.join(args.dataset_dir, split_name)
        if not os.path.isdir(split_dir):
            msg = f"no {split_name}/ under {args.dataset_dir}"
            if args.allow_missing_splits:
                print(f"[skip] {msg}")
                return
            raise SystemExit(msg)

        logs = sorted(d for d in os.listdir(split_dir)
                      if os.path.isdir(os.path.join(split_dir, d)))
        if args.limit > 0:
            logs = logs[:args.limit]
        print(f"Found {len(logs)} logs under {split_dir}")

        suffix = args.out_split_name or split_name
        if args.verify:
            print(f"[verify:{suffix}] running pose self-check on {logs[0]} ...")
            res = verify_pose_convention(split_dir, logs[0], args.max_frames_per_seg)
            if res is None:
                print("[verify] inconclusive (too few overlapping lidar points)")
            else:
                nn_ok, nn_wrong = res
                verdict = "OK" if nn_ok < 0.7 * nn_wrong else "SUSPECT"
                print(f"[verify] world-cloud NN median: no-flip={nn_ok:.3f} m  "
                      f"GL2CV-flip(wrong)={nn_wrong:.3f} m. no-flip << wrong => "
                      f"OpenCV no-flip convention {verdict}.")
            return

        shards_dir = os.path.join(args.out_dir, "shards", suffix)
        done_dir = os.path.join(args.out_dir, ".done", suffix)
        os.makedirs(shards_dir, exist_ok=True)
        os.makedirs(done_dir, exist_ok=True)
        _CFG = {
            "split_dir": split_dir,
            "out_dir": args.out_dir,
            "max_frames": args.max_frames_per_seg,
            "suffix": suffix,
            "copy_rgb": args.copy_rgb,
        }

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
            print(f"[resume:{suffix}] {len(done)} logs already done; skipping them")
        pbar = tqdm(total=len(logs), initial=len(done), desc=f"logs:{suffix}")
        # 'spawn' for parity with the Waymo extractor and to keep each worker's AV2
        # loader / numpy state isolated; AV2 itself is fork-safe but spawn is harmless.
        mp_ctx = mp.get_context("spawn")
        restarts = 0
        while True:
            todo = [c for c in logs if c not in done and not _poison(c)]
            if not todo:
                break
            try:
                with ProcessPoolExecutor(max_workers=args.num_workers, mp_context=mp_ctx,
                                         initializer=_init_worker, initargs=(_CFG,)) as ex:
                    futs = {ex.submit(_worker, c): c for c in todo}
                    for fut in as_completed(futs):
                        fut.result()
                        done.add(futs[fut])
                        pbar.update(1)
            except BrokenProcessPool as e:
                restarts += 1
                done |= {os.path.splitext(f)[0]
                         for f in os.listdir(done_dir) if f.endswith(".done")}
                pbar.n = len(done)
                pbar.refresh()
                if restarts > args.max_pool_restarts:
                    print(f"[fatal:{suffix}] pool died {restarts}x; giving up with "
                          f"{len(done)}/{len(logs)} done: {e}", flush=True)
                    break
                print(f"[restart {restarts}:{suffix}] pool died ({e}); resuming, "
                      f"{len(done)}/{len(logs)} done", flush=True)
        pbar.close()

        out_path = os.path.join(args.out_dir, f"scene_recon_{suffix}.jsonl")
        n_seq, n_frames = 0, 0
        with open(out_path, "w") as fout:
            for c in logs:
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

        poison = sorted(c for c in logs if _poison(c) and c not in done)
        print(f"\n=== Argoverse2 scene-recon {suffix} done ===")
        print(f"  {n_seq} logs, {n_frames} frames "
              f"(avg {n_frames / n_seq if n_seq else 0:.1f}/log) -> {out_path}")
        if poison:
            print(f"  [skipped] {len(poison)} poison logs (crashed >= "
                  f"{args.max_attempts}x): {poison[:5]}{' ...' if len(poison) > 5 else ''}")

    for split_name in split_names:
        process_split(split_name)


if __name__ == "__main__":
    main()
