#!/usr/bin/env python3
"""Extract the exact ScanNet++ RGB frames the Stream3D-1M annotations reference.

Stream3D-1M ships only annotations; its image paths look like
    scannetpp/<scene_id>/frame_<NNNNNN>.jpg
where <NNNNNN> is the 0-based frame index into the scene's iPhone RGB video
(`<scene>/iphone/rgb.mkv`, native ~10fps, one key `frame_000000`.. in
`pose_intrinsic_imu.json` per decoded frame — verified 4600 keys == 4600 mkv
frames, so frame_N == mkv frame N, a direct 1:1 map).

This script reads, per scene, the UNION of frame indices actually required by the
Stream3D annotation JSONs, decodes just those frames from rgb.mkv (random access
via decord), and writes them as
    <out_root>/scannetpp/<scene_id>/frame_<NNNNNN>.jpg
so the annotation's relative path resolves under <out_root>/.

Why not reuse our existing scannetpp npz (scannetpp_scene_recon_full16)? That npz
holds only the COLMAP-registered stride-20 subset (starts mid-sequence, e.g.
frame 160), which covers only ~61% of the frames Stream3D asks for. The raw mkv
has every frame, so we decode from it.

The original data lives in per-scene tars:
    <scannetpp_tars>/<scene_id>.tar  ->  <scene_id>/iphone/rgb.mkv
We stream `rgb.mkv` out of the tar to a temp file (random-access decode needs a
real file / seekable stream), decode the wanted frames, then delete the temp.

Usage:
    python extract_scannetpp_stream3d_frames.py \
        --stream3d_dir $USPACE_DATA_ROOT/Stream3D-1M-Dataset \
        --scannetpp_tars $USPACE_DATA_ROOT/scannetppv2/tars \
        --out_root $USPACE_DATA_ROOT/stream3d_frames \
        --num_workers 8 --tmp_dir /dev/shm/spp_stream3d
    # shard across machines/processes: --num_shards N --shard_id K
"""
import argparse
import collections
import glob
import json
import os
import re
import shutil
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

PREFIX = "scannetpp"


def _frame_num(path: str):
    """scannetpp/<scene>/frame_000060.jpg -> 60."""
    fn = path.split("/")[-1]
    m = re.findall(r"\d+", fn)
    return int(m[-1]) if m else None


def collect_required(stream3d_dir: str):
    """{scene_id: sorted list of required frame indices} across all scannetpp jsons."""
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


def _extract_mkv_from_tar(tar_path: str, scene_id: str, tmp_dir: str):
    """Stream <scene>/iphone/rgb.mkv out of the tar to a temp file; return its path."""
    member_name = f"{scene_id}/iphone/rgb.mkv"
    os.makedirs(tmp_dir, exist_ok=True)
    dst = os.path.join(tmp_dir, f"{scene_id}.rgb.mkv")
    with tarfile.open(tar_path, "r") as tf:
        try:
            m = tf.getmember(member_name)
        except KeyError:
            # some tars may not prefix with scene_id; search
            m = next((x for x in tf.getmembers()
                      if x.name.endswith("iphone/rgb.mkv")), None)
            if m is None:
                raise FileNotFoundError(f"rgb.mkv not in {tar_path}")
        src = tf.extractfile(m)
        with open(dst, "wb") as out:
            shutil.copyfileobj(src, out, length=16 * 1024 * 1024)
    return dst


def build_scene(args_tuple):
    scene_id, wanted, tar_path, out_root, tmp_dir, jpeg_q = args_tuple
    out_dir = os.path.join(out_root, PREFIX, scene_id)
    os.makedirs(out_dir, exist_ok=True)

    # resumable: drop frames already written at correct name
    todo = [n for n in wanted
            if not os.path.exists(os.path.join(out_dir, f"frame_{n:06d}.jpg"))]
    if not todo:
        return (scene_id, len(wanted), 0, 0, "skip(all present)")
    if not os.path.exists(tar_path):
        return (scene_id, len(wanted), 0, len(todo), "ERR:no tar")

    tmp_mkv = None
    try:
        tmp_mkv = _extract_mkv_from_tar(tar_path, scene_id, tmp_dir)
        # Prefer decord for random access; fall back to cv2 sequential.
        written = 0
        bad = 0
        try:
            import decord
            vr = decord.VideoReader(tmp_mkv, num_threads=1)
            nframes = len(vr)
            valid = [n for n in todo if 0 <= n < nframes]
            bad += len(todo) - len(valid)
            if valid:
                batch = vr.get_batch(valid).asnumpy()  # (K,H,W,3) RGB
                for idx, n in enumerate(valid):
                    rgb = batch[idx]
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    ok = cv2.imwrite(
                        os.path.join(out_dir, f"frame_{n:06d}.jpg"), bgr,
                        [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
                    written += int(bool(ok))
        except Exception:
            # cv2 sequential fallback
            cap = cv2.VideoCapture(tmp_mkv)
            nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            want_set = set(n for n in todo if 0 <= n < nframes)
            bad += len(todo) - len(want_set)
            i = 0
            max_n = max(want_set) if want_set else -1
            while i <= max_n:
                ok, fr = cap.read()
                if not ok:
                    break
                if i in want_set:
                    cv2.imwrite(os.path.join(out_dir, f"frame_{i:06d}.jpg"), fr,
                                [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
                    written += 1
                i += 1
            cap.release()
        return (scene_id, len(wanted), written, bad, "ok")
    except Exception as e:
        return (scene_id, len(wanted), 0, len(todo), f"ERR:{type(e).__name__}:{e}")
    finally:
        if tmp_mkv and os.path.exists(tmp_mkv):
            os.remove(tmp_mkv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream3d_dir", required=True,
                    help="dir with scannetpp_*_train.json annotation files")
    ap.add_argument("--scannetpp_tars", required=True,
                    help="dir of <scene_id>.tar (scannetppv2/tars)")
    ap.add_argument("--out_root", required=True,
                    help="image root; frames go to <out_root>/scannetpp/<scene>/frame_*.jpg")
    ap.add_argument("--tmp_dir", default="/dev/shm/spp_stream3d",
                    help="scratch for streamed rgb.mkv (fast local/tmpfs preferred)")
    ap.add_argument("--jpeg_quality", type=int, default=95)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help=">0: only first N scenes")
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    args = ap.parse_args()

    req, files = collect_required(args.stream3d_dir)
    print(f"[scannetpp] annotation files: {[os.path.basename(f) for f in files]}")
    print(f"[scannetpp] scenes requiring frames: {len(req)}")
    total_frames = sum(len(v) for v in req.values())
    print(f"[scannetpp] total union frames to extract: {total_frames}")

    scenes = sorted(req.keys())
    if args.num_shards > 1:
        scenes = [s for i, s in enumerate(scenes) if i % args.num_shards == args.shard_id]
        print(f"[scannetpp] shard {args.shard_id}/{args.num_shards}: {len(scenes)} scenes")
    if args.limit > 0:
        scenes = scenes[: args.limit]

    work = []
    missing_tar = 0
    for sid in scenes:
        tar_path = os.path.join(args.scannetpp_tars, f"{sid}.tar")
        if not os.path.exists(tar_path):
            missing_tar += 1
        work.append((sid, req[sid], tar_path, args.out_root, args.tmp_dir,
                     args.jpeg_quality))
    if missing_tar:
        print(f"[scannetpp] WARNING: {missing_tar} scenes have no tar (will error-skip)")

    t0 = time.time()
    done = frames_ok = frames_bad = errs = 0
    with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
        futs = [ex.submit(build_scene, w) for w in work]
        for fut in as_completed(futs):
            sid, nwant, nwrite, nbad, status = fut.result()
            done += 1
            frames_ok += nwrite
            frames_bad += nbad
            if status.startswith("ERR"):
                errs += 1
            if done % 20 == 0 or status.startswith("ERR"):
                rate = done / (time.time() - t0)
                print(f"[scannetpp] {done}/{len(work)} scenes | {sid}: "
                      f"want {nwant} wrote {nwrite} bad {nbad} [{status}] | "
                      f"{rate:.1f} scene/s | frames_ok={frames_ok}")
    dt = time.time() - t0
    print(f"\n[scannetpp] DONE: {done} scenes, {frames_ok} frames written, "
          f"{frames_bad} out-of-range, {errs} scene errors, {dt/60:.1f} min")


if __name__ == "__main__":
    main()
