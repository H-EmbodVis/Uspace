#!/usr/bin/env python
"""
Extract a multi-frame reconstruction dataset from Dynamic Replica (Meta, CVPR'23;
dynamic humans/animals in Replica indoor scenes, synthetic), emitting the SAME
`scene_recon.jsonl` + per-sequence npz schema as extract_scannet_scene_recon.py.

Download (data machine): 3DR/DynamicReplica/scripts/dr_download.py. Layout:
    archives/<split>/<split>_000.zip      frame_annotations_<split>.jgz only
    archives/<split>/<split>_NNN.zip      <seq>_source_{left,right}/{images,depths,masks,flow_*,...}
Annotations are CO3D-style (PyTorch3D): per frame `image.path` (720x1280 png),
`depth.path` (*.geometric.png, float16 payload in uint16) + `scale_adjustment`,
`viewpoint` {R, T, focal_length, principal_point, intrinsics_format=ndc_isotropic},
`camera_name` left/right; 300 frames per sequence and camera.

KEY DESIGN:
  * LEFT camera only (the right view is a fixed-baseline stereo twin).
  * POSE / K = extract_co3dv2_scene_recon.opencv_from_cameras_projection (the same
    NDC-isotropic -> OpenCV conversion as Co3D); depth = float16 decode x scale_adjustment.
  * FRAMES = every `stride`-th frame (default 3 = 0.1 s of the 30 fps render).
  * One npz per sequence, depth stored as uint16 mm (values > 65.5 m or non-finite
    -> 0), RGB re-encoded JPEG q95: rgb_jpeg, depth_mm, w2c, intrinsics (4,),
    depth_hw, frame_idx. Records carry `split` (train/valid) and is_metric
    (default True: Replica meshes are metric; confirm with --probe before relying on it).
  * Data zips are read in place (zipfile); a sequence is emitted only if all its
    selected left frames are present in the downloaded zips (partial downloads OK).

Usage:
    python extract_dynreplica_scene_recon.py --dr_root <3DR>/DynamicReplica \
        --out_dir $DP/dynreplica_scene_recon --splits valid train --stride 3 --num_workers 32
"""
import argparse
import glob
import gzip
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_co3dv2_scene_recon import opencv_from_cameras_projection  # noqa: E402

PROMPT = (
    "These are consecutive frames from a camera moving through an indoor scene with moving "
    "people or animals. Estimate the metric depth of every pixel and the camera pose of each frame."
)
SOLUTION = "OK, I will reconstruct the scene from these frames."
_ZIPS = {}


def _zip(path):
    z = _ZIPS.get(path)
    if z is None:
        z = _ZIPS[path] = zipfile.ZipFile(path)
    return z


def _read(path, name):
    for k in range(4):
        try:
            return _zip(path).read(name)
        except OSError:
            if k == 3:
                raise
            _ZIPS.pop(path, None)
            time.sleep(1 + k)


def decode_depth(buf, scale_adjustment):
    raw = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.dtype != np.uint16:
        return None
    d = raw.view(np.float16).astype(np.float32) * float(scale_adjustment)
    d[~np.isfinite(d) | (d <= 0)] = 0.0
    return d


def build_sequence(t):
    (split, seq, frames, member_zip, out_dir, stride, min_frames, jpeg_q, is_metric) = t
    frames = sorted(frames, key=lambda f: f["frame_number"])[::stride]
    if any(f["image"]["path"] not in member_zip or f["depth"]["path"] not in member_zip for f in frames):
        return seq, "incomplete-download", None
    jpegs, depths, w2cs, kept = [], [], [], []
    K = None
    try:
        for f in frames:
            img = cv2.imdecode(np.frombuffer(_read(member_zip[f["image"]["path"]], f["image"]["path"]), np.uint8),
                               cv2.IMREAD_COLOR)
            d = decode_depth(_read(member_zip[f["depth"]["path"]], f["depth"]["path"]),
                             f["depth"].get("scale_adjustment", 1.0))
            if img is None or d is None or (d > 0).mean() < 0.05:
                continue
            vp = f["viewpoint"]
            H, W = int(f["image"]["size"][0]), int(f["image"]["size"][1])
            R_w2c, tvec, Kf = opencv_from_cameras_projection(
                np.array(vp["R"], np.float64), np.array(vp["T"], np.float64),
                np.array(vp["focal_length"], np.float64), np.array(vp["principal_point"], np.float64),
                np.array([H, W], np.float64))
            if K is None:
                K = Kf
            w2c = np.concatenate([R_w2c, tvec.reshape(3, 1)], 1).astype(np.float32)
            if not np.all(np.isfinite(w2c)):
                continue
            ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
            dm = np.round(d * 1000.0)
            dm[dm > 65535] = 0
            jpegs.append(enc.reshape(-1))
            depths.append(dm.astype(np.uint16))
            w2cs.append(w2c)
            kept.append(int(f["frame_number"]))
    except Exception as e:
        return seq, f"read-error:{type(e).__name__}:{e}", None
    if len(kept) < min_frames:
        return seq, f"too-few-valid:{len(kept)}", None
    sdir = os.path.join(out_dir, split)
    os.makedirs(sdir, exist_ok=True)
    npz_path = os.path.join(sdir, f"{seq}.npz")
    rgb_obj = np.empty(len(jpegs), dtype=object)
    for i, b in enumerate(jpegs):
        rgb_obj[i] = b
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    tmp = npz_path + ".tmp.npz"
    np.savez_compressed(tmp, rgb_jpeg=rgb_obj, depth_mm=np.stack(depths), w2c=np.stack(w2cs),
                        intrinsics=np.array([fx, fy, cx, cy], np.float32),
                        depth_hw=np.array(depths[0].shape, np.int32), frame_idx=np.array(kept, np.int64))
    os.replace(tmp, npz_path)
    H, W = depths[0].shape
    rec = {
        "scene": f"dynreplica_{seq}", "source": "dynreplica", "num_frames": len(kept), "npz": npz_path,
        "is_metric": bool(is_metric), "split": split, "prompt": PROMPT, "solution": SOLUTION,
        "frames": [{
            "image": f"{npz_path}::rgb_jpeg::{i}", "depth_path": f"{npz_path}::depth_mm::{i}",
            "depth_scale": 1000.0, "width": int(W), "height": int(H),
            "intrinsics": [round(fx, 3), round(fy, 3), round(cx, 3), round(cy, 3)],
            "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2cs[i]],
            "frame": f"{kept[i]:04d}",
        } for i in range(len(kept))],
    }
    return seq, "ok", [rec]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dr_root", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--splits", nargs="+", default=["valid", "train"])
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--min_frames", type=int, default=8)
    ap.add_argument("--jpeg_quality", type=int, default=95)
    ap.add_argument("--not_metric", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip_existing", action="store_true",
                    help="reuse an existing npz (records rebuilt from it are NOT re-emitted; use for resume)")
    ap.add_argument("--num_workers", type=int, default=32)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    for split in a.splits:
        adir = os.path.join(a.dr_root, "archives", split)
        ann = json.loads(gzip.decompress(zipfile.ZipFile(os.path.join(adir, f"{split}_000.zip")).read(
            f"frame_annotations_{split}.jgz")))
        seqs = {}
        for f in ann:
            if f.get("camera_name") == "left":
                seqs.setdefault(f["sequence_name"], []).append(f)
        member_zip = {}
        zips = sorted(p for p in glob.glob(os.path.join(adir, f"{split}_*.zip")) if not p.endswith("_000.zip"))
        for zp in zips:
            for n in zipfile.ZipFile(zp).namelist():
                member_zip[n] = zp
        names = sorted(seqs)[: a.limit] if a.limit else sorted(seqs)
        print(f"[dynreplica] {split}: {len(seqs)} left sequences, {len(zips)} data zips, "
              f"{len(member_zip)} members", flush=True)
        work = []
        for s in names:
            if a.skip_existing and os.path.exists(os.path.join(a.out_dir, split, f"{s}.npz")):
                continue
            fr = seqs[s]
            need = {x for f in fr[:: a.stride] for x in (f["image"]["path"], f["depth"]["path"])}
            mz = {n: member_zip[n] for n in need if n in member_zip}
            work.append((split, s, fr, mz, a.out_dir, a.stride, a.min_frames, a.jpeg_quality, not a.not_metric))
        recs, reasons = [], {}
        with ProcessPoolExecutor(max_workers=a.num_workers) as ex:
            for fut in as_completed([ex.submit(build_sequence, w) for w in work]):
                seq, status, rr = fut.result()
                reasons[status.split(":")[0]] = reasons.get(status.split(":")[0], 0) + 1
                if rr:
                    recs += rr
                elif status != "incomplete-download":
                    print(f"[dynreplica] {seq}: {status}", flush=True)
        recs.sort(key=lambda r: r["scene"])
        out = os.path.join(a.out_dir, f"scene_recon_dynreplica_{split}.jsonl")
        with open(out + ".partial", "w") as w:
            for r in recs:
                w.write(json.dumps(r) + "\n")
        os.replace(out + ".partial", out)
        print(f"[dynreplica] {split}: {len(recs)} records, {sum(r['num_frames'] for r in recs)} frames -> {out}; "
              f"{reasons}", flush=True)


if __name__ == "__main__":
    main()
