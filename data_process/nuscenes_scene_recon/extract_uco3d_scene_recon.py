#!/usr/bin/env python
"""
Extract a scene_recon list from uCO3D (UnCommon Objects in 3D, facebook/uco3d) `vggt_omega_anno` tars,
data expansion. Object-centric turntable-like phone videos, ~1k LVIS categories.

Layout: vggt_omega_anno/<xx>.tar holds one inner <seq>.tar per sequence with
    images/NNNNN.png (portrait ~1076x1913), depths/NNNNN.exr (float32), cam_from_worlds.npy (N,3,4),
    intrinsics.npy (N,3,3), image_names.json (row order of the two arrays; frame numbers have gaps)
KEY DESIGN:
  * LABELS ARE PSEUDO-GT: depth and cameras are VGGT-Omega predictions (Q0 on a probe sequence = 1.00, i.e.
    self-consistent by construction, not verified against a scanner). Depth covers only ~13-18% of pixels
    (confident / object region), arbitrary scale -> is_metric False, like co3dv2.
  * Repacked (the raw tars are ~3 MB/frame): every `stride`-th frame, RGB resized to long side `long_side`
    (INTER_AREA) as JPEG q95, depth resized NEAREST to the same size as uint16 PNG with depth_scale 1000
    (units / 1000; > 65.5 units -> 0 = invalid), K scaled with pixel-centre convention.
  * extrinsics_w2c = cam_from_worlds (OpenCV camera-from-world, VGGT convention), R re-orthonormalised.
  * Only complete outer tars (no .part) are read; per-sequence .done markers make reruns resumable, so the
    list can be rebuilt after the rest of the download lands.
Usage:
    python extract_uco3d_scene_recon.py --raw data/uCO3D/raw/vggt_omega_anno --out_root data/uCO3D/extracted \
        --out data_process/nuscenes_scene_recon/uco3d_split/scene_recon_uco3d_all.jsonl
"""
import argparse
import glob
import io
import json
import os
import shutil
import tarfile
import tempfile
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

PROMPT = ("These are frames from a multi-view object capture. Estimate the metric depth of every pixel and the "
          "camera pose of each frame.")
SOLUTION = "OK, I will reconstruct the scene from these frames."
DEPTH_SCALE = 1000.0


def _orth(R):
    u, _, vt = np.linalg.svd(R)
    Rn = u @ vt
    if np.linalg.det(Rn) < 0:
        u[:, -1] *= -1
        Rn = u @ vt
    return Rn


def convert_seq(src, dst, stride, long_side):
    """src = extracted inner dir; writes dst/{images,depths}; returns record frames."""
    E = np.load(os.path.join(src, "cam_from_worlds.npy")).astype(np.float64)
    K = np.load(os.path.join(src, "intrinsics.npy")).astype(np.float64)
    names = json.load(open(os.path.join(src, "image_names.json")))
    os.makedirs(os.path.join(dst, "images"), exist_ok=True)
    os.makedirs(os.path.join(dst, "depths"), exist_ok=True)
    frames = []
    for i in range(0, len(names), stride):
        b = names[i].rsplit(".", 1)[0]
        im = cv2.imread(os.path.join(src, "images", names[i]), cv2.IMREAD_COLOR)
        d = cv2.imread(os.path.join(src, "depths", b + ".exr"), cv2.IMREAD_UNCHANGED)
        e = E[i]
        if im is None or d is None or not np.isfinite(e).all() or not np.isfinite(K[i]).all():
            continue
        h, w = im.shape[:2]
        s = min(1.0, long_side / max(h, w))
        nw, nh = int(round(w * s)), int(round(h * s))
        if s < 1.0:
            im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        if d.ndim == 3:
            d = d[..., 0]
        d = cv2.resize(d.astype(np.float32), (nw, nh), interpolation=cv2.INTER_NEAREST)
        d[~np.isfinite(d)] = 0
        q = np.round(d * DEPTH_SCALE)
        q[(q < 0) | (q > 65535)] = 0
        cv2.imwrite(os.path.join(dst, "images", b + ".jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(os.path.join(dst, "depths", b + ".png"), q.astype(np.uint16))
        sx, sy = nw / w, nh / h
        k = K[i]
        frames.append({
            "image": os.path.join(dst, "images", b + ".jpg"),
            "depth_path": os.path.join(dst, "depths", b + ".png"),
            "depth_scale": DEPTH_SCALE, "width": nw, "height": nh,
            "intrinsics": [round(k[0, 0] * sx, 4), round(k[1, 1] * sy, 4),
                           round((k[0, 2] + 0.5) * sx - 0.5, 4), round((k[1, 2] + 0.5) * sy - 0.5, 4)],
            "extrinsics_w2c": [[round(float(x), 6) for x in row]
                               for row in np.concatenate([_orth(e[:3, :3]), e[:3, 3:4]], 1)],
            "frame": b,
        })
    return frames


def do_outer(args):
    tar_path, out_root, stride, long_side, min_frames, tmp_root = args
    recs, stats = [], {}
    with tarfile.open(tar_path) as outer:
        for m in outer:
            if not m.isfile() or not m.name.endswith(".tar"):
                continue
            seq = os.path.basename(m.name)[:-4]
            dst = os.path.join(out_root, seq)
            done = os.path.join(dst, ".done.json")
            if os.path.exists(done):
                rec = json.load(open(done))
                stats["skip"] = stats.get("skip", 0) + 1
                if rec:
                    recs.append(rec)
                continue
            work = tempfile.mkdtemp(dir=tmp_root)
            try:
                with tarfile.open(fileobj=io.BytesIO(outer.extractfile(m).read())) as inner:
                    inner.extractall(work)
                src = os.path.join(work, seq)
                frames = convert_seq(src, dst, stride, long_side)
                rec = None
                if len(frames) >= min_frames:
                    rec = {"scene": f"uco3d_{seq}", "source": "uco3d", "num_frames": len(frames),
                           "is_metric": False, "split": "train", "prompt": PROMPT, "solution": SOLUTION,
                           "seq": seq, "outer_tar": os.path.basename(tar_path), "frame_stride": stride,
                           "label": "vggt_omega_pseudo", "frames": frames}
                    recs.append(rec)
                    stats["ok"] = stats.get("ok", 0) + 1
                else:
                    stats["too-few-frames"] = stats.get("too-few-frames", 0) + 1
                json.dump(rec, open(done, "w"))
            except Exception as e:  # noqa: BLE001
                stats["error"] = stats.get("error", 0) + 1
                print(f"[uco3d] {seq}: {type(e).__name__}: {str(e)[:120]}", flush=True)
            finally:
                shutil.rmtree(work, ignore_errors=True)
    return os.path.basename(tar_path), stats, recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--long_side", type=int, default=1024)
    ap.add_argument("--min_frames", type=int, default=16)
    ap.add_argument("--tmp_root", default="/tmp")
    ap.add_argument("--limit_tars", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=16)
    a = ap.parse_args()
    out_root = os.path.abspath(a.out_root)
    os.makedirs(out_root, exist_ok=True)
    tars = sorted(glob.glob(os.path.join(os.path.abspath(a.raw), "*.tar")))  # *.tar.part excluded
    if a.limit_tars:
        tars = tars[:a.limit_tars]
    print(f"[uco3d] {len(tars)} complete outer tars -> {out_root}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".tmp"
    nr = nf = 0
    with ProcessPoolExecutor(a.num_workers) as ex, open(tmp, "w") as f:
        for name, st, recs in ex.map(do_outer, [(t, out_root, a.stride, a.long_side, a.min_frames, a.tmp_root)
                                                for t in tars]):
            print(f"[uco3d] {name}: {st}", flush=True)
            for r in recs:
                f.write(json.dumps(r) + "\n")
                nr += 1
                nf += r["num_frames"]
    os.replace(tmp, a.out)
    print(f"[uco3d] DONE records={nr} frames={nf} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
