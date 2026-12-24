#!/usr/bin/env python3
"""Extract the exact ScanNet(-v2) RGB frames the Stream3D-1M annotations reference.

Stream3D-1M image paths look like
    scannet/<scene_id>/<NNNNN>.jpg       e.g. scannet/scene0000_00/00030.jpg
where <NNNNN> is the native ScanNet frame index (30fps source; the annotation
sampling lands on a clean step of 30, verified across 11100 adjacent pairs).

ScanNet ships each scene as a monolithic `<scene>/<scene>.sens` stream with the
color frames stored as verbatim JPEG blobs. This script reads, per scene, the
UNION of frame indices the Stream3D annotations require, pulls just those color
JPEGs straight out of the .sens (no re-encode), and writes them as
    <out_root>/scannet/<scene_id>/<NNNNN>.jpg
so the annotation's relative path resolves under <out_root>/.

The .sens header/frame reader is shared with
data_process/nuscenes_scene_recon/extract_scannet_scene_recon.py (same binary
format: version4, color_compression=jpeg). Here we keep ONLY the color jpeg at the
wanted indices — no depth, no pose (Stream3D is a semantic/language task).

Usage:
    python extract_scannet_stream3d_frames.py \
        --stream3d_dir $USPACE_DATA_ROOT/Stream3D-1M-Dataset \
        --scannet_scans $USPACE_DATA_ROOT/ScanNet-v2/scans \
        --out_root $USPACE_DATA_ROOT/stream3d_frames \
        --num_workers 8
    # shard: --num_shards N --shard_id K
"""
import argparse
import collections
import glob
import json
import os
import re
import struct
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

PREFIX = "scannet"


def _frame_num(path: str):
    """scannet/<scene>/00030.jpg -> 30."""
    fn = path.split("/")[-1]
    m = re.findall(r"\d+", fn)
    return int(m[-1]) if m else None


def collect_required(stream3d_dir: str):
    req = collections.defaultdict(set)
    files = sorted(glob.glob(os.path.join(stream3d_dir, f"{PREFIX}_*_train.json")))
    for fp in files:
        with open(fp) as f:
            data = json.load(f)
        for r in data:
            if r.get("dataset_type") != PREFIX:
                continue
            sid = r["scene_id"]
            for p in r.get("images", []):
                n = _frame_num(p)
                if n is not None:
                    req[sid].add(n)
    return {sid: sorted(fs) for sid, fs in req.items()}, files


# --- .sens readers (color-only; mirrors extract_scannet_scene_recon.py) ---
def _read_header(f):
    struct.unpack("I", f.read(4))[0]                   # version
    strlen = struct.unpack("Q", f.read(8))[0]
    f.read(strlen)                                     # sensor_name
    f.read(64)                                         # intrinsic_color
    f.read(64)                                         # extrinsic_color
    f.read(64)                                         # intrinsic_depth
    f.read(64)                                         # extrinsic_depth
    color_comp = struct.unpack("i", f.read(4))[0]
    depth_comp = struct.unpack("i", f.read(4))[0]
    color_w = struct.unpack("I", f.read(4))[0]
    color_h = struct.unpack("I", f.read(4))[0]
    depth_w = struct.unpack("I", f.read(4))[0]
    depth_h = struct.unpack("I", f.read(4))[0]
    struct.unpack("f", f.read(4))[0]                   # depth_shift
    num_frames = struct.unpack("Q", f.read(8))[0]
    return {"color_comp": color_comp, "depth_comp": depth_comp,
            "color_w": color_w, "color_h": color_h,
            "depth_w": depth_w, "depth_h": depth_h, "num_frames": num_frames}


def _iter_color(f, hdr, wanted):
    """Yield (frame_idx, jpeg_bytes) for indices in `wanted`; seek past the rest.

    Each per-frame record: camera2world(64) + 2 timestamps(16) + color_size(8) +
    depth_size(8) + color_blob + depth_blob. We only keep the color blob.
    """
    for fi in range(hdr["num_frames"]):
        f.read(64)                                     # camera2world (unused here)
        f.read(16)                                     # ts_color, ts_depth
        color_size = struct.unpack("Q", f.read(8))[0]
        depth_size = struct.unpack("Q", f.read(8))[0]
        if fi in wanted:
            jpeg = f.read(color_size)
            f.seek(depth_size, os.SEEK_CUR)            # skip depth
            yield fi, jpeg
        else:
            f.seek(color_size + depth_size, os.SEEK_CUR)


def build_scene(args_tuple):
    scene_id, wanted, scans_root, out_root = args_tuple
    out_dir = os.path.join(out_root, PREFIX, scene_id)
    os.makedirs(out_dir, exist_ok=True)

    todo = set(n for n in wanted
               if not os.path.exists(os.path.join(out_dir, f"{n:05d}.jpg")))
    if not todo:
        return (scene_id, len(wanted), 0, 0, "skip(all present)")

    sens_path = os.path.join(scans_root, scene_id, f"{scene_id}.sens")
    if not os.path.exists(sens_path):
        return (scene_id, len(wanted), 0, len(todo), "ERR:no .sens")

    try:
        written = 0
        with open(sens_path, "rb") as f:
            hdr = _read_header(f)
            if hdr["color_comp"] != 2:
                return (scene_id, len(wanted), 0, len(todo),
                        f"ERR:color_comp={hdr['color_comp']} (expect 2=jpeg)")
            nf = hdr["num_frames"]
            valid = set(n for n in todo if 0 <= n < nf)
            oob = len(todo) - len(valid)
            for fi, jpeg in _iter_color(f, hdr, valid):
                # verbatim jpeg bytes -> file (no re-encode)
                with open(os.path.join(out_dir, f"{fi:05d}.jpg"), "wb") as out:
                    out.write(jpeg)
                written += 1
        return (scene_id, len(wanted), written, oob, "ok")
    except Exception as e:
        return (scene_id, len(wanted), 0, len(todo), f"ERR:{type(e).__name__}:{e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream3d_dir", required=True,
                    help="dir with scannet_*_train.json annotation files")
    ap.add_argument("--scannet_scans", required=True,
                    help="ScanNet-v2 extracted/scans dir (<scene>/<scene>.sens)")
    ap.add_argument("--out_root", required=True,
                    help="image root; frames go to <out_root>/scannet/<scene>/<NNNNN>.jpg")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    args = ap.parse_args()

    req, files = collect_required(args.stream3d_dir)
    print(f"[scannet] annotation files: {[os.path.basename(f) for f in files]}")
    print(f"[scannet] scenes requiring frames: {len(req)}")
    print(f"[scannet] total union frames to extract: {sum(len(v) for v in req.values())}")

    scenes = sorted(req.keys())
    if args.num_shards > 1:
        scenes = [s for i, s in enumerate(scenes) if i % args.num_shards == args.shard_id]
        print(f"[scannet] shard {args.shard_id}/{args.num_shards}: {len(scenes)} scenes")
    if args.limit > 0:
        scenes = scenes[: args.limit]

    work = [(sid, req[sid], args.scannet_scans, args.out_root) for sid in scenes]

    t0 = time.time()
    done = frames_ok = frames_oob = errs = 0
    with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
        futs = [ex.submit(build_scene, w) for w in work]
        for fut in as_completed(futs):
            sid, nwant, nwrite, noob, status = fut.result()
            done += 1
            frames_ok += nwrite
            frames_oob += noob
            if status.startswith("ERR"):
                errs += 1
            if done % 20 == 0 or status.startswith("ERR"):
                rate = done / (time.time() - t0)
                print(f"[scannet] {done}/{len(work)} scenes | {sid}: "
                      f"want {nwant} wrote {nwrite} oob {noob} [{status}] | "
                      f"{rate:.1f} scene/s | frames_ok={frames_ok}")
    dt = time.time() - t0
    print(f"\n[scannet] DONE: {done} scenes, {frames_ok} frames written, "
          f"{frames_oob} out-of-range, {errs} scene errors, {dt/60:.1f} min")


if __name__ == "__main__":
    main()
