#!/usr/bin/env python
"""
Extract a multi-frame scene-reconstruction dataset from Matterport3D, emitting
the SAME `scene_recon.jsonl` schema as extract_nuscenes_scene_recon.py so the
two can be jointly trained by SceneReconDataset.

WHY MP3D for scene-recon :
    nuScenes is car-forward driving — 90% of motion is on the forward axis and
    rotation is near-zero, so the pose head collapses to identity rotation. MP3D
    is indoor panorama capture: walking between rooms gives real translation AND
    the heading turns at corners give the rotation signal nuScenes lacks.

MP3D geometry:
    Each scan is a set of panorama STATIONS. Each station has 18 frames =
    3 tilt cameras (d0 down / d1 level / d2 up) × 6 yaw (60° apart). All 18 share
    one optical center (the station position). The .conf gives, per frame, a
    cam->world 4x4 in OPENGL axes (y-up, z-back) — verified by cross-frame depth
    reprojection (OpenGL flip → 0.6mm error vs 14mm for naive OpenCV).

How we synthesize a trajectory (NOT a real video — a constructed walk):
    1. Greedy nearest-neighbor path over station centers → a walking tour with
       short hops (forward translation) and turns at corners (heading rotation).
    2. At each station pick the LEVEL-tilt (d1) yaw frame whose forward axis best
       aligns with the direction of travel → as the path curves, the chosen
       heading rotates with it. That rotation is correlated with translation =
       a learnable signal, exactly what's missing in nuScenes.

Output (mirrors the nuScenes extractor):
    Each jsonl line = ONE scan = one training sample:
    {
      "scene": "17DRP5sb8fy",
      "source": "mp3d",
      "num_frames": 42,
      "prompt": "<indoor walkthrough prompt>",
      "frames": [
        {
          "image": "<abs path to undistorted_color_images jpg>",
          "depth_path": "<abs path to undistorted_depth_images png>",
          "depth_scale": 4000.0,
          "width": 1280, "height": 1024,
          "intrinsics": [fx, fy, cx, cy],
          "extrinsics_w2c": [[...3x4...]],   # OpenCV world->cam (axis-flipped)
          "station": "<station_id>", "tilt": 1, "yaw": 3
        }, ... N frames ...
      ]
    }

Usage:
    python extract_mp3d_scene_recon.py \
        --data_root $USPACE_DATA_ROOT/MP3D/v1/scans \
        --out_dir   ./mp3d_scene_recon \
        --num_workers 16
"""
import argparse
import hashlib
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
try:
    from tqdm import tqdm
except ImportError:  # progress bars are optional
    def tqdm(iterable, **kwargs):
        return iterable

# Official MP3D split sizes (61/11/18 = 90). The exact scene lists live in
# scenes_{train,val,test}.txt (Matterport3D repo metadata/, NOT in v1/scans/).
# If those files aren't present we fall back to a DETERMINISTIC hash split that
# keeps the same 61/11/18 sizes and is reproducible across machines — so test
# scenes never leak into train even without the official files.
SPLIT_SIZES = {"train": 61, "val": 11, "test": 18}

DEPTH_SCALE = 4000.0          # MP3D: uint16 / 4000 = meters
DEFAULT_W, DEFAULT_H = 1280, 1024
LEVEL_TILT = 1                # d1 = horizontal camera
# OpenGL(y-up,z-back) cam <-> OpenCV(y-down,z-fwd) cam. Verified empirically.
GL2CV = np.diag([1.0, -1.0, -1.0, 1.0])

PROMPT = (
    "These are consecutive frames from an indoor walkthrough video. Estimate the "
    "metric depth of every pixel and the camera pose of each frame."
)
SOLUTION = "OK, I will reconstruct the scene from these frames."

_SCAN_RE = re.compile(r"^(?P<station>[0-9a-f]+)_d(?P<tilt>\d+)_(?P<yaw>\d+)\.png$")


def assign_splits(scan_ids, split_dir=None):
    """Map every scan_id -> 'train'/'val'/'test'.

    Priority 1: official scenes_{train,val,test}.txt in `split_dir` (or alongside
                data_root). Any scan not listed there is dropped from training-
                relevant splits but still reported.
    Priority 2 (fallback): deterministic md5-hash ordering, sliced 61/11/18.
                Reproducible and machine-independent.
    """
    # try official files
    if split_dir:
        files = {s: os.path.join(split_dir, f"scenes_{s}.txt") for s in SPLIT_SIZES}
        if all(os.path.exists(p) for p in files.values()):
            assign = {}
            for s, p in files.items():
                with open(p) as f:
                    for line in f:
                        sid = line.strip()
                        if sid:
                            assign[sid] = s
            print(f"[split] using official scenes_*.txt from {split_dir}")
            return assign

    # deterministic hash fallback
    ordered = sorted(scan_ids, key=lambda s: hashlib.md5(s.encode()).hexdigest())
    assign = {}
    i = 0
    for s, n in SPLIT_SIZES.items():
        for sid in ordered[i:i + n]:
            assign[sid] = s
        i += n
    for sid in ordered[i:]:          # any extra beyond 90 -> train
        assign[sid] = "train"
    print(f"[split] official files not found; using deterministic md5 hash split "
          f"({SPLIT_SIZES})")
    return assign


def parse_conf(conf_path):
    """Parse a MP3D .conf.

    Returns stations: dict
        station_id -> {
            "center": np.array(3,)            # world position (shared by all frames)
            "frames": { (tilt, yaw): {
                "depth": fname, "rgb": fname, "c2w": 4x4 (OpenGL), "K": (fx,fy,cx,cy)
            } }
        }
    Each `intrinsics_matrix` line applies to the scan rows that follow it (per tilt).
    """
    stations = {}
    cur_K = None
    with open(conf_path) as f:
        for line in f:
            s = line.split()
            if not s:
                continue
            if s[0] == "intrinsics_matrix":
                # fx 0 cx  0 fy cy  0 0 1
                fx, cx, fy, cy = float(s[1]), float(s[3]), float(s[5]), float(s[6])
                cur_K = (fx, fy, cx, cy)
            elif s[0] == "scan":
                depth_fname, rgb_fname = s[1], s[2]
                m = _SCAN_RE.match(depth_fname)
                if m is None:
                    continue
                station = m.group("station")
                tilt, yaw = int(m.group("tilt")), int(m.group("yaw"))
                c2w = np.array(list(map(float, s[3:19])), dtype=np.float64).reshape(4, 4)
                st = stations.setdefault(station, {"center": None, "frames": {}})
                st["frames"][(tilt, yaw)] = {
                    "depth": depth_fname, "rgb": rgb_fname, "c2w": c2w, "K": cur_K,
                }
                if st["center"] is None:
                    st["center"] = c2w[:3, 3].copy()
    return stations


def w2c_opencv_3x4(c2w_gl):
    """conf cam->world (OpenGL axes) → OpenCV world->cam 3x4 for the pose encoder."""
    w2c_gl = np.linalg.inv(c2w_gl)        # world -> cam, still OpenGL cam axes
    w2c_cv = GL2CV @ w2c_gl               # rotate cam axes OpenGL -> OpenCV
    return w2c_cv[:3]


def forward_world(c2w_gl):
    """Camera viewing direction in world. OpenGL cam looks down -z."""
    d = c2w_gl[:3, :3] @ np.array([0.0, 0.0, -1.0])
    n = np.linalg.norm(d)
    return d / n if n > 1e-9 else d


def greedy_path(centers):
    """Greedy nearest-neighbor ordering of station ids by world center."""
    ids = list(centers.keys())
    if len(ids) <= 1:
        return ids
    pts = {i: centers[i] for i in ids}
    start = ids[0]
    path = [start]
    unvisited = set(ids) - {start}
    cur = start
    while unvisited:
        nxt = min(unvisited, key=lambda j: np.linalg.norm(pts[j] - pts[cur]))
        path.append(nxt)
        unvisited.discard(nxt)
        cur = nxt
    return path


def build_scene(data_root, scan_id, max_hop):
    """Build one walk-through sequence for a scan. Returns a jsonl record or None."""
    color_dir = os.path.join(data_root, scan_id, "undistorted_color_images")
    depth_dir = os.path.join(data_root, scan_id, "undistorted_depth_images")
    conf_path = os.path.join(data_root, scan_id, "undistorted_camera_parameters", f"{scan_id}.conf")
    if not (os.path.isdir(color_dir) and os.path.isdir(depth_dir) and os.path.exists(conf_path)):
        return None

    stations = parse_conf(conf_path)
    # keep only stations that have at least one level-tilt yaw frame on disk
    usable = {}
    for sid, st in stations.items():
        yaws = [(t, y) for (t, y) in st["frames"] if t == LEVEL_TILT]
        if not yaws:
            continue
        usable[sid] = st
    if len(usable) < 4:
        return None

    centers = {sid: usable[sid]["center"] for sid in usable}
    path = greedy_path(centers)

    # travel direction at each station = toward the NEXT station on the path
    frames = []
    for idx, sid in enumerate(path):
        st = usable[sid]
        if idx < len(path) - 1:
            travel = centers[path[idx + 1]] - centers[sid]
        else:
            travel = centers[sid] - centers[path[idx - 1]]  # reuse last heading
        d = np.linalg.norm(travel)
        if d > 1e-9:
            travel = travel / d
        # skip a hop that is implausibly long (likely disconnected floor/region)
        if idx < len(path) - 1 and max_hop > 0 and d > max_hop:
            # cut the sequence here; a teleport would inject a bogus huge translation
            if len(frames) >= 4:
                break
            else:
                frames = []  # drop the short dangling prefix, restart after the gap
                continue

        # pick the level-tilt yaw whose forward axis best matches travel direction
        cand = [(t, y) for (t, y) in st["frames"] if t == LEVEL_TILT]
        best = max(cand, key=lambda ty: float(forward_world(st["frames"][ty]["c2w"]) @ travel))
        fr = st["frames"][best]

        rgb_abs = os.path.join(color_dir, fr["rgb"])
        depth_abs = os.path.join(depth_dir, fr["depth"])
        if not (os.path.exists(rgb_abs) and os.path.exists(depth_abs)):
            continue

        fx, fy, cx, cy = fr["K"]
        w2c = w2c_opencv_3x4(fr["c2w"])
        frames.append({
            "image": rgb_abs,
            "depth_path": depth_abs,
            "depth_scale": DEPTH_SCALE,
            "width": DEFAULT_W,
            "height": DEFAULT_H,
            "intrinsics": [round(fx, 3), round(fy, 3), round(cx, 3), round(cy, 3)],
            "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2c],
            "station": sid,
            "tilt": best[0],
            "yaw": best[1],
        })

    if len(frames) < 4:
        return None
    return {
        "scene": scan_id,
        "source": "mp3d",
        "num_frames": len(frames),
        "prompt": PROMPT,
        "solution": SOLUTION,
        "frames": frames,
    }


_CFG = None


def _worker(scan_id):
    return build_scene(_CFG["data_root"], scan_id, _CFG["max_hop"])


def main():
    global _CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True,
                    help="MP3D scans root containing {scan_id}/undistorted_* (unzipped)")
    ap.add_argument("--out_dir", default="./mp3d_scene_recon")
    ap.add_argument("--max_hop", type=float, default=5.0,
                    help="cut the walk if a station-to-station hop exceeds this (m); "
                         "avoids teleport translations across disconnected regions. 0=off")
    ap.add_argument("--num_workers", type=int, default=16)
    ap.add_argument("--split_dir", default=None,
                    help="dir with official scenes_{train,val,test}.txt. If absent, "
                         "a deterministic md5 hash split (61/11/18) is used.")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    _CFG = {"data_root": args.data_root, "max_hop": args.max_hop}

    scan_ids = sorted([
        d for d in os.listdir(args.data_root)
        if os.path.isdir(os.path.join(args.data_root, d, "undistorted_color_images"))
    ])
    print(f"Found {len(scan_ids)} unzipped scans under {args.data_root}")

    split_dir = args.split_dir or os.path.dirname(args.data_root.rstrip("/"))
    assign = assign_splits(scan_ids, split_dir)

    # one output file per split: scene_recon_{train,val,test}.jsonl
    writers = {s: open(os.path.join(args.out_dir, f"scene_recon_{s}.jsonl"), "w")
               for s in SPLIT_SIZES}
    counts = {s: [0, 0] for s in SPLIT_SIZES}  # [n_seq, n_frames]
    unknown = 0

    with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
        futs = {ex.submit(_worker, sid): sid for sid in scan_ids}
        for fut in tqdm(as_completed(futs), total=len(scan_ids), desc="scans"):
            sid = futs[fut]
            rec = fut.result()
            if rec is None:
                continue
            split = assign.get(sid)
            if split is None:
                unknown += 1
                continue
            rec["split"] = split
            writers[split].write(json.dumps(rec, ensure_ascii=False) + "\n")
            writers[split].flush()
            counts[split][0] += 1
            counts[split][1] += rec["num_frames"]

    for w in writers.values():
        w.close()

    print("\n=== MP3D scene-recon extraction done ===")
    for s in SPLIT_SIZES:
        nseq, nfr = counts[s]
        avg = nfr / nseq if nseq else 0
        print(f"  {s:5s}: {nseq:3d} sequences, {nfr:6d} frames (avg {avg:.1f}/seq) "
              f"-> scene_recon_{s}.jsonl")
    if unknown:
        print(f"  ({unknown} scans not in any split list, skipped)")


if __name__ == "__main__":
    main()
