#!/usr/bin/env python
"""
Extract a scene_recon list from Infinigen Trajectory Videos 2K (vveicao/infinigen-traj-2k), data expansion
: 2,000 indoor videos (1,003 layouts of ~1,000 procedural Infinigen scenes), 1024x1024, 15 fps,
45-120 frames, HFoV 48-82 deg, slow ScanNet-like camera paths; metric depth + poses (README: adjacent-frame depth
reprojection agrees within 1% on >= 98.45% of pixels).

Layout (raw/): videos/<video>.tar -> <video>/render/rgb_frames/NNNNNN.jpg, <video>/depth/depth_mm_uint16/NNNNNN.png;
    Infinigen/train-json/<video>.json {frames: {frame_id: {rgb_path, depth_path (relative to videos/),
    rgb_intrinsic 3x3 (pixel centres at integer coords), camera_pose 4x4 cam->world (m, OpenCV axes)}}};
    dataset/Infinigen.json = [["train-json/<video>.json", num_frames, "train"|"val"], ...] (split by layout).
KEY DESIGN: tars are untarred once into <out_root>/<video>/ (marker .untar_ok; rgb + depth only), frames referenced in
    place; depth uint16 mm (depth_scale 1000, 0 = invalid); extrinsics_w2c = inverse(camera_pose); one record per
    video (all frames). The official split is kept (val -> *_val.jsonl).
"""
import argparse
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor

import numpy as np

PROMPT = ("These are consecutive frames from a camera moving through an indoor scene. Estimate the metric depth of "
          "every pixel and the camera pose of each frame.")
SOLUTION = "OK, I will reconstruct the scene from these frames."


def _orth(R):
    u, _, vt = np.linalg.svd(R)
    Rn = u @ vt
    if np.linalg.det(Rn) < 0:
        u[:, -1] *= -1
        Rn = u @ vt
    return Rn


def build(args):
    raw, out_root, video, split, min_frames = args
    dst = os.path.join(out_root, video)
    mark = os.path.join(dst, ".untar_ok")
    try:
        if not os.path.exists(mark):
            os.makedirs(out_root, exist_ok=True)
            subprocess.run(["tar", "xf", os.path.join(raw, "videos", video + ".tar"), "-C", out_root, "--wildcards",
                            f"{video}/render/rgb_frames/*", f"{video}/depth/depth_mm_uint16/*"],
                           check=True, capture_output=True)
            open(mark, "w").close()
        js = json.load(open(os.path.join(raw, "Infinigen", "train-json", video + ".json")))
        frames = []
        for fid in sorted(js["frames"], key=lambda k: int(k) if str(k).isdigit() else k):
            f = js["frames"][fid]
            img, dep = os.path.join(out_root, f["rgb_path"]), os.path.join(out_root, f["depth_path"])
            if not (os.path.exists(img) and os.path.exists(dep)):
                continue
            K = np.asarray(f["rgb_intrinsic"], np.float64)
            P = np.asarray(f["camera_pose"], np.float64)
            if not (np.isfinite(K).all() and np.isfinite(P).all()):
                continue
            R = _orth(P[:3, :3])
            w2c = np.concatenate([R.T, (-R.T @ P[:3, 3])[:, None]], 1)
            frames.append({"image": img, "depth_path": dep, "depth_scale": 1000.0,
                           "width": int(f.get("original_width", 1024)), "height": int(f.get("original_height", 1024)),
                           "intrinsics": [round(K[0, 0], 4), round(K[1, 1], 4), round(K[0, 2], 4), round(K[1, 2], 4)],
                           "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2c], "frame": str(fid)})
        if len(frames) < min_frames:
            return video, "too-few-frames", None
        hfov = float(np.degrees(2 * np.arctan(frames[0]["width"] / 2 / frames[0]["intrinsics"][0])))
        return video, "ok", {"scene": f"infinigen_traj_{video}", "source": "infinigentraj", "num_frames": len(frames),
                             "is_metric": True, "split": split, "prompt": PROMPT, "solution": SOLUTION, "seq": video,
                             "hfov_deg": round(hfov, 1), "frames": frames}
    except Exception as e:  # noqa: BLE001
        return video, f"error:{type(e).__name__}:{str(e)[:100]}", None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--out_prefix", required=True, help="writes <prefix>_train.jsonl and <prefix>_val.jsonl")
    ap.add_argument("--min_frames", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=16)
    a = ap.parse_args()
    raw, out_root = os.path.abspath(a.raw), os.path.abspath(a.out_root)
    index = json.load(open(os.path.join(raw, "dataset", "Infinigen.json")))
    jobs = []
    for rel, _n, split in index:
        video = os.path.basename(rel)[:-5]
        if os.path.exists(os.path.join(raw, "videos", video + ".tar")):
            jobs.append((raw, out_root, video, split, a.min_frames))
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"[infinigen_traj] {len(jobs)} / {len(index)} videos present", flush=True)
    outs = {s: open(f"{a.out_prefix}_{s}.jsonl.tmp", "w") for s in ("train", "val")}
    st, nf = {}, {"train": 0, "val": 0}
    with ProcessPoolExecutor(a.num_workers) as ex:
        for video, s, rec in ex.map(build, jobs):
            st[s.split(":")[0]] = st.get(s.split(":")[0], 0) + 1
            if rec:
                outs[rec["split"]].write(json.dumps(rec) + "\n")
                nf[rec["split"]] += rec["num_frames"]
            elif s != "ok":
                print(f"[infinigen_traj] skip {video}: {s}", flush=True)
    for s, f in outs.items():
        f.close()
        os.replace(f"{a.out_prefix}_{s}.jsonl.tmp", f"{a.out_prefix}_{s}.jsonl")
    print(f"[infinigen_traj] DONE {st} frames {nf}", flush=True)


if __name__ == "__main__":
    main()
