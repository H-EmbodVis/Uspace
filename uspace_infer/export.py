"""Write a VideoResult to disk: depth maps, poses, trajectory, fused point cloud, answers."""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image

from .pointcloud import camera_lines, fuse, write_glb, write_ply, write_tum


def colorize_depth(depth, mask=None, lo_pct=2, hi_pct=98):
    """Disparity (1 / depth) in the Spectral_r colormap (paper figure style), percentile-normalised; invalid = black.
    Falls back to OpenCV's TURBO map without matplotlib."""
    d = np.asarray(depth, np.float32)
    m = np.isfinite(d) & (d > 1e-6) if mask is None else mask
    disp = np.zeros_like(d)
    disp[m] = 1.0 / d[m]
    if m.any():
        lo, hi = np.percentile(disp[m], [lo_pct, hi_pct])
        x = np.clip((disp - lo) / max(hi - lo, 1e-9), 0, 1)
    else:
        x = disp
    try:
        from matplotlib import colormaps
        rgb = (colormaps["Spectral_r"](x)[..., :3] * 255).astype(np.uint8)
    except Exception:  # noqa: BLE001
        import cv2
        rgb = cv2.applyColorMap((x * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
    rgb[~m] = 0
    return rgb


def side_by_side(frame):
    """RGB | colored depth of one FrameResult, as an (H, 2W, 3) uint8 image."""
    return np.concatenate([frame.image, colorize_depth(frame.depth)], 1)


def build_scene(frames, voxel=0.02, max_depth=None, max_points=None, frustum_every=None, frustum_scale=None):
    """(points, colors, frame_idx, line segments) of the fused cloud + camera path of a list of FrameResults."""
    P, C, F = fuse(frames, voxel=voxel, max_depth=max_depth, max_points=max_points)
    if not frames:
        return P, C, F, np.zeros((0, 2, 3), np.float32)
    c2ws = np.stack([f.c2w for f in frames])
    ext = np.ptp(P, 0).max() if len(P) else 1.0
    scale = frustum_scale or max(0.03 * float(ext), 0.02)
    every = frustum_every or max(1, len(frames) // 12)
    lines = camera_lines(c2ws, K=np.stack([f.intrinsics for f in frames]), image_hw=frames[0].depth.shape,
                         scale=scale, every=every)
    return P, C, F, lines


def save_outputs(result, out_dir, voxel=0.02, max_depth=None, depth_png=True, glb=True, ply=True):
    """Write depth/<k>.png (uint16, millimetres) + depth_vis/<k>.jpg, poses.json, trajectory_tum.txt,
    cloud.ply / scene.glb and answers.json. Returns {name: path}."""
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    frames = result.frames
    if depth_png:
        os.makedirs(os.path.join(out_dir, "depth"), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "depth_vis"), exist_ok=True)
        for f in frames:
            mm = np.clip(np.nan_to_num(f.depth) * 1000.0, 0, 65535).astype(np.uint16)
            Image.fromarray(mm).save(os.path.join(out_dir, "depth", f"{f.index:05d}.png"))
            Image.fromarray(side_by_side(f)).save(os.path.join(out_dir, "depth_vis", f"{f.index:05d}.jpg"),
                                                  quality=90)
        paths["depth"] = os.path.join(out_dir, "depth")
    poses = {"convention": "OpenCV camera (x right, y down, z forward); c2w maps camera to world; world = first "
                           "camera; units = metres when metric is true",
             "frames": [f.pose_dict() for f in frames], "info": result.info}
    paths["poses"] = os.path.join(out_dir, "poses.json")
    with open(paths["poses"], "w") as fh:
        json.dump(poses, fh, indent=1)
    paths["trajectory"] = os.path.join(out_dir, "trajectory_tum.txt")
    write_tum(paths["trajectory"], [f.time for f in frames], [f.c2w for f in frames])
    if frames and (ply or glb):
        P, C, _, lines = build_scene(frames, voxel=voxel, max_depth=max_depth)
        if ply:
            paths["ply"] = os.path.join(out_dir, "cloud.ply")
            write_ply(paths["ply"], P, C)
        if glb:
            paths["glb"] = os.path.join(out_dir, "scene.glb")
            write_glb(paths["glb"], P, C, lines=lines)
    paths["answers"] = os.path.join(out_dir, "answers.json")
    with open(paths["answers"], "w") as fh:
        json.dump({"qa": [q.to_dict() for q in result.qa],
                   "states": [{"index": f.index, "time": f.time, "state": f.state, "committed": f.committed,
                               "p": f.state_probs, "question": f.question, "answer": f.answer}
                              for f in frames if f.layout == "turn"]}, fh, indent=1)
    return paths
