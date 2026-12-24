#!/usr/bin/env python
"""
Extract a multi-frame object-centric reconstruction dataset from WildRGBD category
archives (HF hongchi/wildrgbd), emitting the SAME `scene_recon.jsonl` + per-scene
npz schema as extract_scannet_scene_recon.py so SceneReconDataset trains on it.

Archive layout (one per category, `<cat>.zip`, large ones split into .z01..z03):
    <cat>/types.json               {single|multi|hand: ["scenes/scene_NNN", ...]}
    <cat>/camera_eval_list.json    {train: [...], val: [...]}  (official pose-eval split, same naming)
    <cat>/nvs_list.json
    <cat>/scenes/scene_NNN/rgb/NNNNN.png     480x640 RGB (portrait)
    <cat>/scenes/scene_NNN/depth/NNNNN.png   480x640 uint16
    <cat>/scenes/scene_NNN/masks/NNNNN.png   (unused)
    <cat>/scenes/scene_NNN/metadata          {"fps":30,"w":480,"h":640,"K":[9, COLUMN-major]}
    <cat>/scenes/scene_NNN/cam_poses.txt     "<idx> <16 floats row-major 4x4>" per frame

FORMAT (verified on apple scene_000..002):
  * cam_poses are CAMERA->WORLD (OpenCV axes), first frame = identity: reprojection
    inlier 0.93-0.96 with w2c = inv(pose) vs 0.64-0.80 as w2c.
  * metadata K is column-major (K = reshape(3,3).T); row-major puts cx,cy in the
    bottom row.
  * depth is uint16 MILLIMETRES (median 0.3-0.6 m object distance), 0 = invalid;
    poses share that metric scale (the reprojection test uses both). Metric.
  * ~330 frames per scene at 30 fps sweeping up to 180 deg from the first view;
    stride 10 gives ~10 deg per kept frame, so a 32-frame window covers a full orbit.

KEY DESIGN:
  * Every archive is read in place, nothing is extracted: single-part zips with
    zipfile, split zips (.z01..) with splitzip.SplitZip (zip64 central directory of
    the last volume + per-disk member offsets). 7z on split zips streamed at
    ~3-40 MB/s from network storage; in-place member reads take ~25 ms.
  * FRAMES = every `stride`-th posed frame with rgb+depth present and >= min_valid
    valid depth; segments cut at gaps (ScanNet rule). RGB re-encoded to JPEG q95.
  * One npz per scene at <out_dir>/<cat>/<scene>.npz: rgb_jpeg, depth_mm, w2c,
    intrinsics (4,), depth_hw, frame_idx. Records carry is_metric, category,
    capture `type` (single/multi/hand) and `split` (heldout = official
    camera_eval_list val; everything else train).

Usage:
    python extract_wildrgbd_scene_recon.py --raw_dir <3DR>/WildRGBD/raw \
        --out_dir $DP/wildrgbd_scene_recon --tmp_root /dev/shm/wildrgbd_tmp \
        --cats apple,banana --stride 10 --num_workers 32
"""
import argparse
import glob
import json
import os
import shutil
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from splitzip import SplitZip  # noqa: E402

PROMPT = (
    "These are frames from a multi-view object capture. Estimate the metric "
    "depth of every pixel and the camera pose of each frame."
)
SOLUTION = "OK, I will reconstruct the scene from these frames."

_ZIP = None  # per-worker ZipFile (single-part categories)


def _init_worker(zip_path):
    """Single-part: open a ZipFile per worker. Split: keep the SplitZip inherited from
    the parent through fork (index parsed once) but drop its file handles, which would
    otherwise share seek offsets across processes."""
    global _ZIP
    if isinstance(_ZIP, SplitZip):
        _ZIP._fh = {}
    else:
        _ZIP = zipfile.ZipFile(zip_path) if zip_path else None


def _read(root, rel):
    """Bytes of <cat>/<rel> from the open zip, or from the extracted dir `root`."""
    for k in range(4):
        try:
            if _ZIP is not None:
                return _ZIP.read(rel)
            with open(os.path.join(root, rel), "rb") as f:
                return f.read()
        except KeyError:
            return None
        except FileNotFoundError:
            return None
        except OSError:
            if k == 3:
                raise
            time.sleep(1.0 + k)


def build_scene(t):
    (root, cat, scene, out_dir, stride, min_frames, max_gap_mult, min_valid, jpeg_q, typ, split, frame_ids) = t
    base = f"{cat}/scenes/{scene}"
    try:
        meta = json.loads(_read(root, f"{base}/metadata"))
        K = np.array(meta["K"], np.float64).reshape(3, 3).T
        poses = {}
        for line in _read(root, f"{base}/cam_poses.txt").decode().strip().splitlines():
            v = line.split()
            if len(v) == 17:
                poses[int(v[0])] = np.array(v[1:], np.float64).reshape(4, 4)
        idx = [i for i in sorted(poses) if i in frame_ids]
        if not idx:
            return f"{cat}/{scene}", "no-posed-frames", None
        jpegs, depths, w2cs, kept_pos, kept_idx = [], [], [], [], []
        hw = None
        for pos in range(0, len(idx), stride):
            fi = idx[pos]
            c2w = poses[fi]
            if not np.all(np.isfinite(c2w)):
                continue
            db = _read(root, f"{base}/depth/{fi:05d}.png")
            rb = _read(root, f"{base}/rgb/{fi:05d}.png")
            if db is None or rb is None:
                continue
            depth = cv2.imdecode(np.frombuffer(db, np.uint8), cv2.IMREAD_UNCHANGED)
            img = cv2.imdecode(np.frombuffer(rb, np.uint8), cv2.IMREAD_COLOR)
            if depth is None or img is None or depth.dtype != np.uint16 or (depth > 0).mean() < min_valid:
                continue
            if hw is None:
                hw = img.shape[:2]
            if img.shape[:2] != hw or depth.shape != hw:
                continue
            ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
            if not ok:
                continue
            jpegs.append(enc.reshape(-1))
            depths.append(depth)
            w2cs.append(np.linalg.inv(c2w)[:3, :].astype(np.float32))
            kept_pos.append(pos)
            kept_idx.append(fi)
    except Exception as e:
        return f"{cat}/{scene}", f"read-error:{type(e).__name__}:{e}", None

    if len(kept_idx) < min_frames:
        return f"{cat}/{scene}", f"too-few-valid:{len(kept_idx)}", None

    sdir = os.path.join(out_dir, cat)
    os.makedirs(sdir, exist_ok=True)
    npz_path = os.path.join(sdir, f"{scene}.npz")
    rgb_obj = np.empty(len(jpegs), dtype=object)
    for i, b in enumerate(jpegs):
        rgb_obj[i] = b
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    tmp = npz_path + ".tmp.npz"
    np.savez_compressed(tmp, rgb_jpeg=rgb_obj, depth_mm=np.stack(depths), w2c=np.stack(w2cs),
                        intrinsics=np.array([fx, fy, cx, cy], np.float32),
                        depth_hw=np.array(hw, np.int32), frame_idx=np.array(kept_idx, np.int64))
    os.replace(tmp, npz_path)

    gap_thresh = max(stride * max_gap_mult, stride + 1)
    segments, s0 = [], 0
    for i in range(1, len(kept_pos)):
        if kept_pos[i] - kept_pos[i - 1] > gap_thresh:
            segments.append((s0, i))
            s0 = i
    segments.append((s0, len(kept_pos)))

    H, W = hw
    records = []
    for seg_i, (a, b) in enumerate(segments):
        if b - a < min_frames:
            continue
        frames = [{
            "image": f"{npz_path}::rgb_jpeg::{i}",
            "depth_path": f"{npz_path}::depth_mm::{i}",
            "depth_scale": 1000.0,
            "width": int(W), "height": int(H),
            "intrinsics": [round(fx, 3), round(fy, 3), round(cx, 3), round(cy, 3)],
            "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2cs[i]],
            "frame": f"{kept_idx[i]:05d}",
        } for i in range(a, b)]
        sc = f"{cat}_{scene}" if len(segments) == 1 else f"{cat}_{scene}__seg{seg_i:02d}"
        records.append({
            "scene": sc, "source": "wildrgbd", "num_frames": len(frames), "npz": npz_path,
            "is_metric": True, "category": cat, "type": typ, "split": split,
            "prompt": PROMPT, "solution": SOLUTION, "frames": frames,
        })
    if not records:
        return f"{cat}/{scene}", f"no-segment-ge-min_frames:{len(kept_idx)}", None
    return f"{cat}/{scene}", "ok", records


def _category_inputs(raw_dir, cat, tmp_root):
    """Return (zip_path_or_None, root_dir_or_None, names, cleanup_dir_or_None).
    Split archives are read in place through SplitZip (set as the parent's _ZIP so the
    fork-started workers inherit the parsed index); nothing is extracted."""
    global _ZIP
    zpath = os.path.join(raw_dir, f"{cat}.zip")
    parts = sorted(glob.glob(os.path.join(raw_dir, f"{cat}.z[0-9][0-9]")))
    if not parts:
        _ZIP = None
        with zipfile.ZipFile(zpath) as z:
            names = z.namelist()
        return zpath, None, names, None
    t0 = time.time()
    _ZIP = SplitZip(zpath)
    names = _ZIP.namelist()
    _ZIP.close()
    print(f"[wildrgbd] {cat}: split archive ({len(parts) + 1} volumes), {len(names)} entries indexed "
          f"in {time.time() - t0:.0f}s", flush=True)
    return zpath, None, names, None


def run_category(cat, a):
    zpath, root, names, cleanup = _category_inputs(a.raw_dir, cat, a.tmp_root)
    try:
        def J(rel):
            if isinstance(_ZIP, SplitZip):
                return json.loads(_ZIP.read(rel)) if rel in _ZIP else {}
            if zpath:
                with zipfile.ZipFile(zpath) as z:
                    return json.loads(z.read(rel)) if rel in z.namelist() else {}
            p = os.path.join(root, rel)
            return json.load(open(p)) if os.path.exists(p) else {}
        types = J(f"{cat}/types.json")
        evals = J(f"{cat}/camera_eval_list.json")
        # list entries are "scenes/scene_NNN"
        def sname(s):
            return s.rstrip("/").split("/")[-1]
        type_of = {sname(s): t for t, ss in types.items() for s in ss}
        val = {sname(s) for s in evals.get("val", [])}
        frames_of = {}
        for n in names:
            p = n.split("/")
            if len(p) == 5 and p[1] == "scenes" and p[3] == "rgb" and p[4].endswith(".png"):
                frames_of.setdefault(p[2], set()).add(int(p[4][:-4]))
        scenes = sorted(frames_of)
        if a.limit_scenes:
            scenes = scenes[: a.limit_scenes]
        work = [(root, cat, s, a.out_dir, a.stride, a.min_frames, a.max_gap_mult, a.min_valid, a.jpeg_quality,
                 type_of.get(s), "heldout" if s in val else "train", frames_of[s]) for s in scenes]
        recs_all, reasons = [], {}
        with ProcessPoolExecutor(max_workers=a.num_workers, initializer=_init_worker, initargs=(zpath,)) as ex:
            for fut in as_completed([ex.submit(build_scene, w) for w in work]):
                try:
                    key, status, recs = fut.result()
                except Exception as e:
                    key, status, recs = cat, f"worker-exception:{type(e).__name__}:{e}", None
                reasons[status.split(":")[0]] = reasons.get(status.split(":")[0], 0) + 1
                if recs:
                    recs_all += recs
                elif not status.startswith("too-few"):
                    print(f"[wildrgbd] {key}: {status}", flush=True)
        recs_all.sort(key=lambda r: r["scene"])
        out = os.path.join(a.out_dir, f"scene_recon_wildrgbd_{cat}.jsonl")
        with open(out + ".partial", "w") as w:
            for r in recs_all:
                w.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(out + ".partial", out)
        nf = sum(r["num_frames"] for r in recs_all)
        print(f"[wildrgbd] {cat}: {len(scenes)} scenes -> {len(recs_all)} records, {nf} frames, "
              f"heldout {sum(r['split'] == 'heldout' for r in recs_all)}; {reasons}", flush=True)
    finally:
        if cleanup:
            shutil.rmtree(cleanup, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tmp_root", default="/dev/shm/wildrgbd_tmp")
    ap.add_argument("--cats", default="", help="comma list; default = every <cat>.zip in raw_dir")
    ap.add_argument("--skip_done", action="store_true", help="skip categories whose jsonl exists")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--min_frames", type=int, default=8)
    ap.add_argument("--max_gap_mult", type=float, default=1.5)
    ap.add_argument("--min_valid", type=float, default=0.05)
    ap.add_argument("--jpeg_quality", type=int, default=95)
    ap.add_argument("--limit_scenes", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=32)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    cats = a.cats.split(",") if a.cats else sorted(p[:-4] for p in os.listdir(a.raw_dir) if p.endswith(".zip"))
    for cat in cats:
        if a.skip_done and os.path.exists(os.path.join(a.out_dir, f"scene_recon_wildrgbd_{cat}.jsonl")):
            print(f"[wildrgbd] {cat}: done, skipping", flush=True)
            continue
        t0 = time.time()
        try:
            run_category(cat, a)
        except Exception as e:
            print(f"[wildrgbd] {cat}: FAILED {type(e).__name__}: {e}", flush=True)
        print(f"[wildrgbd] {cat}: {time.time() - t0:.0f}s", flush=True)
    print("[wildrgbd] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
