#!/usr/bin/env python
"""
Build the scene-recon jsonl for HM3D data rendered by habitat-sim
(a habitat-sim renderer, not included in this repository), emitting the SAME schema as
extract_mp3d_scene_recon.py / extract_nuscenes_scene_recon.py so it can be
jointly trained by SceneReconDataset.

WHY HM3D :
    The MP3D scene-recon data is panorama-STATION captures — consecutive frames
    are ~52° station-to-station jumps the pose head cannot fit (joint5 MP3D
    rotMed 54.9°). HM3D here is rendered as CONTINUOUS walk trajectories along
    the navmesh geodesic (spline-smoothed, wall-avoiding), so inter-frame
    rotation is ~0-5° (median 0°, max 0.5°) with ~88% overlap — the learnable
    small-angle indoor rotation MP3D lacks.

RENDER OUTPUT (per scene dir <split>/<scene>/):
    rgb/t{ti}_f{fi}.jpg          uint8 HxWx3
    depth/t{ti}_f{fi}.npy        float32 HxW, METRIC METERS (no depth_scale)
    meta.json                    K + per-frame 4x4 cam2world in OpenGL axes
                                 (x-right, y-up, z-back), depth along -z

KEY DESIGN — ONE RECORD PER TRAJECTORY, NOT PER SCENE:
    A rendered scene contains several independent trajectories (t000, t001, ...).
    Each trajectory is a continuous walk; DIFFERENT trajectories start at random
    navmesh points and are discontinuous w.r.t. each other. SceneReconDataset
    samples a window with a random start+stride ACROSS a record's frame list, so
    if we lumped all trajectories into one record a window could straddle a
    t000->t001 boundary and reintroduce exactly the big teleport jump we are
    trying to eliminate. Therefore each trajectory becomes its own jsonl record
    ("scene": "<scene_id>__t000"). This keeps every sampled window inside one
    continuous walk.

POSE CONVENTION — identical handling to extract_mp3d_scene_recon.py:
    meta.json stores cam2world in OpenGL axes. The pose encoder / dataloader
    wants OpenCV world->cam 3x4. Convert with GL2CV @ inv(c2w), exactly as MP3D:
        w2c_gl = inv(c2w_gl); w2c_cv = GL2CV @ w2c_gl; take [:3].

DEPTH — .npy float32 meters. dataset_scene_recon.py already branches on the
    .npy suffix (loads as float32 meters, no /depth_scale). We DO NOT emit a
    depth_scale for .npy records (it is ignored on the .npy path).

Usage:
    python extract_hm3d_scene_recon.py \
        --render_root $USPACE_DATA_ROOT/hm3d_render \
        --out_dir     ./hm3d_scene_recon \
        --min_frames  8
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

# OpenGL(x-right,y-up,z-back) cam <-> OpenCV(x-right,y-down,z-fwd) cam.
# Same matrix used by extract_mp3d_scene_recon.py (verified 0.6mm reprojection).
GL2CV = np.diag([1.0, -1.0, -1.0, 1.0])

PROMPT = (
    "These are consecutive frames from an indoor walkthrough video. Estimate the "
    "metric depth of every pixel and the camera pose of each frame."
)
SOLUTION = "OK, I will reconstruct the scene from these frames."


def w2c_opencv_3x4(c2w_gl):
    """OpenGL cam->world 4x4 -> OpenCV world->cam 3x4 (matches MP3D extractor)."""
    w2c_gl = np.linalg.inv(c2w_gl)   # world->cam, still OpenGL cam axes
    w2c_cv = GL2CV @ w2c_gl          # rotate cam axes OpenGL -> OpenCV
    return w2c_cv[:3]


def _rot_angle_deg(R):
    """Geodesic rotation angle (deg) of a 3x3 rotation matrix."""
    tr = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(tr)))


def _split_on_rotation_spikes(fr_list, max_adj_rot_deg):
    """Split a trajectory's frame list at adjacent-frame rotation spikes.

    WHY: render_hm3d's heading = path TANGENT, and sample_one_trajectory routes
    through random waypoints, so a geodesic path can double back on itself. Where
    it reverses, the tangent flips ~180° in a SINGLE step with ~0 translation
    (verified: disp 0.07-0.75m, rot 60-180°). Those degenerate in-place flips
    have near-zero visual overlap and are exactly the unlearnable big-angle
    rotation HM3D was meant to REMOVE. ~6.5% of transitions and ~20% of 8-frame
    windows are contaminated. Cutting the trajectory into maximal sub-runs whose
    every adjacent rotation is <= max_adj_rot_deg keeps only the continuous
    small-angle walk segments (the learnable indoor rotation signal). Genuine
    corner turns survive: a real corner spreads its heading change over several
    steps (each step small), only instantaneous flips are cut.

    Returns a list of frame sub-lists (each a contiguous run).
    """
    if len(fr_list) < 2:
        return [fr_list]
    c2ws = [np.array(fr["cam2world"], dtype=np.float64) for fr in fr_list]
    # relative rotation between consecutive OpenGL cam poses (axis convention
    # doesn't change the geodesic angle, so measure directly on c2w rotations)
    segments = []
    cur = [fr_list[0]]
    for i in range(1, len(fr_list)):
        R_rel = c2ws[i][:3, :3].T @ c2ws[i - 1][:3, :3]
        if _rot_angle_deg(R_rel) > max_adj_rot_deg:
            segments.append(cur)
            cur = [fr_list[i]]
        else:
            cur.append(fr_list[i])
    segments.append(cur)
    return segments


def build_scene_records(scene_dir, min_frames, max_adj_rot_deg, source="hm3d"):
    """Yield one jsonl record per continuous sub-segment in a rendered scene dir.

    Groups meta.json frames by their trajectory prefix (t000, t001, ...) using
    the frame name "t{ti}_f{fi}". Frames within a trajectory are already in
    temporal order in meta.json (rendered sequentially).

    `source` tags each record (e.g. "hm3d" or "mp3d") — MP3D houses rendered by
    the same render_hm3d.py produce the identical meta.json layout, so this same
    extractor serves both; only the source label differs.
    """
    meta_path = os.path.join(scene_dir, "meta.json")
    if not os.path.exists(meta_path):
        return []
    with open(meta_path) as f:
        meta = json.load(f)

    scene_id = meta["scene_id"]
    fx, fy, cx, cy = meta["K"]
    W, H = meta["width"], meta["height"]
    rgb_dir = os.path.join(scene_dir, "rgb")
    dep_dir = os.path.join(scene_dir, "depth")

    # group frames by trajectory prefix
    trajs: dict[str, list] = {}
    for fr in meta["frames"]:
        name = fr["name"]              # "t000_f001"
        traj = name.split("_", 1)[0]   # "t000"
        trajs.setdefault(traj, []).append(fr)

    records = []
    for traj, fr_list in sorted(trajs.items()):
        # Cut the trajectory at heading-flip spikes (see _split_on_rotation_spikes)
        # so every emitted record is a continuous small-angle walk. A record must
        # never straddle a spike -- the dataloader samples random windows across
        # a record's frames, and a straddling window would contain the exact
        # unlearnable ~180° in-place flip we want to exclude.
        for seg_i, seg in enumerate(_split_on_rotation_spikes(fr_list, max_adj_rot_deg)):
            if len(seg) < min_frames:
                continue
            frames = []
            for fr in seg:
                name = fr["name"]
                # Trust meta.json: it lists exactly the frames the renderer wrote.
                # Per-frame os.path.exists over network storage is ~150 net round-trips/scene
                # and dominates runtime; skip it (files assumed intact).
                rgb_abs = os.path.join(rgb_dir, name + ".jpg")
                dep_abs = os.path.join(dep_dir, name + ".npy")
                c2w = np.array(fr["cam2world"], dtype=np.float64)
                w2c = w2c_opencv_3x4(c2w)
                frames.append({
                    "image": rgb_abs,
                    "depth_path": dep_abs,  # .npy float32 meters (dataloader auto-detects)
                    "width": W,
                    "height": H,
                    "intrinsics": [round(fx, 3), round(fy, 3), round(cx, 3), round(cy, 3)],
                    "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2c],
                    "traj": traj,
                    "frame": name,
                })
            records.append({
                "scene": f"{scene_id}__{traj}_s{seg_i}",
                "source": source,
                "num_frames": len(frames),
                "prompt": PROMPT,
                "solution": SOLUTION,
                "frames": frames,
            })
    return records


_MIN_FRAMES = 8
_MAX_ADJ_ROT = 180.0  # default: no split (one record per trajectory, canonical)
_SOURCE = "hm3d"


def _worker(scene_dir):
    return build_scene_records(scene_dir, _MIN_FRAMES, _MAX_ADJ_ROT, _SOURCE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render_root", required=True,
                    help="hm3d_render root containing <split>/<scene>/meta.json")
    ap.add_argument("--out_dir", default="./hm3d_scene_recon")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--min_frames", type=int, default=8,
                    help="drop trajectories shorter than this many frames "
                         "(training window is 8; shorter records just pad-repeat)")
    ap.add_argument("--num_workers", type=int, default=32,
                    help="parallel workers reading meta.json (hides network-storage "
                         "per-file network latency)")
    ap.add_argument("--source", default="hm3d",
                    help="source tag on each record ('hm3d' or 'mp3d'). MP3D "
                         "houses rendered by the same render_hm3d.py share this "
                         "extractor; only the tag differs.")
    ap.add_argument("--max_adj_rot_deg", type=float, default=180.0,
                    help="OPTIONAL: split a trajectory wherever the adjacent-frame "
                         "rotation exceeds this (deg). Default 180 = no split (one "
                         "record per trajectory, the canonical build). render_hm3d "
                         "heading=path tangent can flip ~180° in-place at path "
                         "reversals; setting e.g. 30 cuts those instantaneous flips "
                         "and keeps only continuous small-angle walk segments. Left "
                         "off by default -- data-side sampling is owned by the data "
                         "agent; this is a knob, not the default.")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    global _MIN_FRAMES, _MAX_ADJ_ROT, _SOURCE
    _MIN_FRAMES = args.min_frames
    _MAX_ADJ_ROT = args.max_adj_rot_deg
    _SOURCE = args.source

    for split in args.splits:
        split_dir = os.path.join(args.render_root, split)
        if not os.path.isdir(split_dir):
            print(f"[skip] no split dir: {split_dir}")
            continue
        scene_dirs = sorted(
            os.path.join(split_dir, d) for d in os.listdir(split_dir)
            if os.path.isdir(os.path.join(split_dir, d))
        )
        out_path = os.path.join(args.out_dir, f"scene_recon_{split}.jsonl")
        n_records = n_frames = 0
        n_scenes_with_data = 0
        with open(out_path, "w") as w, \
                ProcessPoolExecutor(max_workers=args.num_workers) as ex:
            futs = {ex.submit(_worker, sd): sd for sd in scene_dirs}
            done = 0
            for fut in as_completed(futs):
                done += 1
                recs = fut.result()
                if recs:
                    n_scenes_with_data += 1
                for rec in recs:
                    w.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_records += 1
                    n_frames += rec["num_frames"]
                if done % 100 == 0:
                    print(f"[{split}] {done}/{len(scene_dirs)} scenes, "
                          f"{n_records} records so far", flush=True)
        avg = n_frames / n_records if n_records else 0
        print(f"[{split}] {len(scene_dirs)} scene dirs ({n_scenes_with_data} usable) "
              f"-> {n_records} trajectory records, {n_frames} frames "
              f"(avg {avg:.1f}/record) -> {out_path}")


if __name__ == "__main__":
    main()
