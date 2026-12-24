#!/usr/bin/env python
"""
Extract a multi-frame scene-reconstruction INDEX from BlendedMVS, emitting the
SAME `scene_recon.jsonl` schema as the other extract_*_scene_recon.py.

VGGT-style: this writes a lightweight jsonl index (original file paths + pose +
intrinsics) — NO pixel/depth packing. The dataloader reads the original jpg/pfm
at train time (depth_format='pfm' triggers the PFM decode).

DATA LAYOUT (already extracted at data/BlendedMVS/extracted/BlendedMVS/):
    <scene_hash>/blended_images/NNNNNNNN.jpg          RGB (use non-_masked)
    <scene_hash>/blended_images/NNNNNNNN_masked.jpg   (skip — object-masked variant)
    <scene_hash>/cams/NNNNNNNN_cam.txt                extrinsic 4x4 (w2c) + intrinsic 3x3
    <scene_hash>/rendered_depth_maps/NNNNNNNN.pfm     float32 metric depth (PFM)

KEY DESIGN:
  * FRAMES = all views in a scene with image+depth+cam present, ordered by index.
  * POSE = cam.txt "extrinsic" block is ALREADY a 4x4 world->cam (OpenCV) matrix
    -> take [:3,:] directly as extrinsics_w2c. NO inverse needed.
  * INTRINSICS = cam.txt "intrinsic" block fx,fy,cx,cy (image and depth share the
    same resolution in BlendedMVS, so no K scaling needed — verified 768x576).
  * DEPTH = rendered_depth_maps/*.pfm, float32 metric meters (depth_format='pfm').
  * OUTPUT = one jsonl record per scene, original paths. No npz.

Usage:
    python extract_blendedmvs_scene_recon.py \
        --bmvs_root data/BlendedMVS/extracted/BlendedMVS \
        --out_dir ./blendedmvs_index \
        --min_frames 8
"""
import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

PROMPT = (
    "These are multi-view images of a scene. Estimate the metric depth of every "
    "pixel and the camera pose of each frame."
)
SOLUTION = "OK, I will reconstruct the scene from these frames."


def parse_cam_txt(path):
    """Parse a BlendedMVS <idx>_cam.txt.

    Returns (w2c_3x4 float list, [fx,fy,cx,cy]) or None on failure.
    Format:
        extrinsic
        r r r t
        r r r t
        r r r t
        0 0 0 1

        intrinsic
        fx 0 cx
        0 fy cy
        0 0 1

        <depth_min> <interval> <?> <depth_max>
    """
    txt = open(path).read()
    m_ext = re.search(r"extrinsic\s*\n(.*?)\n\s*\n", txt, re.DOTALL)
    m_int = re.search(r"intrinsic\s*\n(.*?)\n\s*\n", txt, re.DOTALL)
    if not (m_ext and m_int):
        return None
    ext_vals = [float(x) for x in m_ext.group(1).split()]
    int_vals = [float(x) for x in m_int.group(1).split()]
    if len(ext_vals) < 16 or len(int_vals) < 9:
        return None
    E = np.array(ext_vals[:16]).reshape(4, 4)          # world->cam (OpenCV)
    K = np.array(int_vals[:9]).reshape(3, 3)
    w2c = E[:3, :].tolist()
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    return w2c, [fx, fy, cx, cy]


def _idx(name):
    """00000012.jpg / 00000012_cam.txt / 00000012.pfm -> 12."""
    base = os.path.basename(name)
    return int(base.split("_")[0].split(".")[0])


def _pfm_wh(path):
    """Read (width, height) from a PFM header only (no pixel decode). Returns
    None on failure. The cam.txt intrinsics are defined at this exact resolution,
    so we must record the TRUE (W,H) — not cx*2/cy*2, which is off when the
    principal point isn't centered (e.g. cy=283.9 -> 568 != real 576, a 1.4%
    fy/FoV error, the ScanNet++ FoV-bug class)."""
    try:
        with open(path, "rb") as f:
            hdr = f.readline().decode("ascii", "ignore").rstrip()
            if hdr not in ("Pf", "PF"):
                return None
            dims = f.readline().decode("ascii", "ignore")
            m = re.findall(r"\d+", dims)
            if len(m) < 2:
                return None
            return int(m[0]), int(m[1])
    except Exception:
        return None


def build_scene(args_tuple):
    scene, bmvs_root, min_frames = args_tuple
    sd = os.path.join(bmvs_root, scene)
    img_dir = os.path.join(sd, "blended_images")
    cam_dir = os.path.join(sd, "cams")
    dep_dir = os.path.join(sd, "rendered_depth_maps")
    if not all(os.path.isdir(d) for d in (img_dir, cam_dir, dep_dir)):
        return scene, "missing-subdirs", None

    # index frames present in all three (use non-_masked jpg only)
    imgs = {_idx(n): os.path.join(img_dir, n) for n in os.listdir(img_dir)
            if n.endswith(".jpg") and "_masked" not in n}
    cams = {_idx(n): os.path.join(cam_dir, n) for n in os.listdir(cam_dir)
            if n.endswith("_cam.txt")}
    deps = {_idx(n): os.path.join(dep_dir, n) for n in os.listdir(dep_dir)
            if n.endswith(".pfm")}

    fids = sorted(set(imgs) & set(cams) & set(deps))
    if len(fids) < min_frames:
        return scene, f"too-few-frames:{len(fids)}", None

    frames_meta = []
    for fi in fids:
        parsed = parse_cam_txt(cams[fi])
        if parsed is None:
            continue
        w2c, intr = parsed
        fx, fy, cx, cy = intr
        # image & depth share resolution in BlendedMVS, and the cam.txt K is
        # defined at that native resolution. Read the TRUE (W,H) from the PFM
        # header (header-only, cheap) rather than cx*2/cy*2, which is wrong when
        # the principal point isn't centered (cy=283.9 -> 568 != real 576) and
        # would make the loader mis-scale K -> FoV error (ScanNet++ bug class).
        wh = _pfm_wh(deps[fi])
        if wh is None:
            width, height = int(round(cx * 2)), int(round(cy * 2))  # fallback
        else:
            width, height = wh
        frames_meta.append({
            "image": imgs[fi],
            "depth_path": deps[fi],
            "depth_format": "pfm",
            "width": width, "height": height,
            "intrinsics": [round(x, 3) for x in intr],
            "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2c],
            "frame": f"{fi:08d}",
        })

    if len(frames_meta) < min_frames:
        return scene, f"too-few-parsed:{len(frames_meta)}", None

    record = {
        "scene": f"blendedmvs_{scene}",
        "source": "blendedmvs",
        "num_frames": len(frames_meta),
        "prompt": PROMPT,
        "solution": SOLUTION,
        "frames": frames_meta,
    }
    return scene, "ok", record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bmvs_root", required=True,
                    help="dir of extracted BlendedMVS: <scene_hash>/{blended_images,cams,rendered_depth_maps}/")
    ap.add_argument("--out_dir", default="./blendedmvs_index")
    ap.add_argument("--min_frames", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    scenes = sorted(d for d in os.listdir(args.bmvs_root)
                    if os.path.isdir(os.path.join(args.bmvs_root, d)))
    if args.limit:
        scenes = scenes[:args.limit]
    print(f"[blendedmvs] {len(scenes)} scenes")

    work = [(s, args.bmvs_root, args.min_frames) for s in scenes]
    out_path = os.path.join(args.out_dir, "scene_recon_blendedmvs.jsonl")
    n_ok = n_frames = 0
    reasons = {}
    with open(out_path, "w") as w:
        with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
            futs = {ex.submit(build_scene, wt): wt for wt in work}
            for fut in as_completed(futs):
                try:
                    scene, status, rec = fut.result()
                except Exception as e:
                    status, rec = f"worker-exception:{type(e).__name__}:{e}", None
                reasons[status.split(":")[0]] = reasons.get(status.split(":")[0], 0) + 1
                if rec:
                    n_ok += 1
                    n_frames += rec["num_frames"]
                    w.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[blendedmvs] DONE: {n_ok} scenes, {n_frames} frames -> {out_path}")
    print(f"[blendedmvs] status breakdown: {reasons}")


if __name__ == "__main__":
    main()
