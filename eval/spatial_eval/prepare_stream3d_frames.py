#!/usr/bin/env python3
"""Extract every frame Stream3D-Bench (HF JonnyYu828/Stream3D-Bench, stream3d_bench.json) references (CPU).

The benchmark ships annotations only. Its `images` paths resolve under one image root:
    scannet/<scene>/<NNNNN>.jpg          ScanNet-v2 .sens color frame N (30 fps source; the bench samples 1 fps)
    scannetpp/<scene>/frame_<NNNNNN>.jpg ScanNet++ iphone/rgb.mkv decoded frame N, re-encoded as JPEG quality 95
    ca1m/<video>/<timestamp>.png         CA-1M val tar member <video>/<timestamp>.wide/image.png, copied verbatim
ScanNet frames are the original JPEG bytes of the .sens stream (no re-encoding).

    python eval/spatial_eval/prepare_stream3d_frames.py --bench_json <Stream3D-Bench>/stream3d_bench.json \
        --out_root <Stream3D-Bench>/frames --scannet_scans <ScanNet-v2>/scans \
        --scannetpp_root <ScanNet++>/data --ca1m_dir <dir with ca1m-val-<video>.tar> [--datasets scannet,scannetpp,ca1m]
    python eval/spatial_eval/prepare_stream3d_frames.py --bench_json ... --out_root ... --verify_only
--scannet_scans: <scans>/<scene>/<scene>.sens. --scannetpp_root: <root>/<scene>/iphone/rgb.mkv (or --scannetpp_tars
with <scene>.tar holding <scene>/iphone/rgb.mkv). Writes <out_root>/VERIFY.json (complete = every frame present).
"""
import argparse
import collections
import json
import os
import random
import re
import shutil
import struct
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed


def required_frames(bench_json):
    """{dataset: {scene: set(relative image path)}}"""
    data = json.load(open(bench_json))
    req = collections.defaultdict(lambda: collections.defaultdict(set))
    for r in data:
        for p in r["images"]:
            ds, scene = p.split("/")[:2]
            assert ds == r["dataset_type"] and scene == r["scene_id"], (p, r["question_id"])
            req[ds][scene].add(p)
    return req


def frame_index(path):
    return int(re.findall(r"\d+", path.split("/")[-1])[-1])


# ------------------------------------------------------------------ ScanNet (.sens, color JPEG blobs copied verbatim)
def _read_header(f):
    struct.unpack("I", f.read(4))[0]                   # version
    strlen = struct.unpack("Q", f.read(8))[0]
    f.read(strlen)                                     # sensor_name
    f.read(64 * 4)                                     # intrinsic / extrinsic color, intrinsic / extrinsic depth
    color_comp = struct.unpack("i", f.read(4))[0]
    struct.unpack("i", f.read(4))[0]                   # depth_comp
    f.read(16)                                         # color_w, color_h, depth_w, depth_h
    struct.unpack("f", f.read(4))[0]                   # depth_shift
    num_frames = struct.unpack("Q", f.read(8))[0]
    return {"color_comp": color_comp, "num_frames": num_frames}


def _iter_color(f, hdr, wanted):
    for fi in range(hdr["num_frames"]):
        f.read(64)                                     # camera2world
        f.read(16)                                     # timestamps
        color_size = struct.unpack("Q", f.read(8))[0]
        depth_size = struct.unpack("Q", f.read(8))[0]
        if fi in wanted:
            jpeg = f.read(color_size)
            f.seek(depth_size, os.SEEK_CUR)
            yield fi, jpeg
        else:
            f.seek(color_size + depth_size, os.SEEK_CUR)


def scannet_scene(args_tuple):
    scene_id, wanted, scans_root, out_root = args_tuple
    out_dir = os.path.join(out_root, "scannet", scene_id)
    os.makedirs(out_dir, exist_ok=True)
    todo = set(n for n in wanted if not os.path.exists(os.path.join(out_dir, f"{n:05d}.jpg")))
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
                return (scene_id, len(wanted), 0, len(todo), f"ERR:color_comp={hdr['color_comp']} (expect 2=jpeg)")
            valid = set(n for n in todo if 0 <= n < hdr["num_frames"])
            oob = len(todo) - len(valid)
            for fi, jpeg in _iter_color(f, hdr, valid):
                with open(os.path.join(out_dir, f"{fi:05d}.jpg"), "wb") as out:
                    out.write(jpeg)
                written += 1
        return (scene_id, len(wanted), written, oob, "ok")
    except Exception as e:  # noqa: BLE001
        return (scene_id, len(wanted), 0, len(todo), f"ERR:{type(e).__name__}:{e}")


# ------------------------------------------------------------------ ScanNet++ (iphone/rgb.mkv, decord, JPEG q95)
def scannetpp_scene(args_tuple):
    scene_id, wanted, src, out_root, tmp_dir, jpeg_q = args_tuple
    import cv2
    out_dir = os.path.join(out_root, "scannetpp", scene_id)
    os.makedirs(out_dir, exist_ok=True)
    todo = [n for n in wanted if not os.path.exists(os.path.join(out_dir, f"frame_{n:06d}.jpg"))]
    if not todo:
        return (scene_id, len(wanted), 0, 0, "skip(all present)")
    if not os.path.exists(src):
        return (scene_id, len(wanted), 0, len(todo), f"ERR:missing {src}")
    tmp_mkv = None
    try:
        mkv = src
        if src.endswith(".tar"):
            os.makedirs(tmp_dir, exist_ok=True)
            tmp_mkv = os.path.join(tmp_dir, f"{scene_id}.rgb.mkv")
            with tarfile.open(src, "r") as tf:
                try:
                    m = tf.getmember(f"{scene_id}/iphone/rgb.mkv")
                except KeyError:
                    m = next((x for x in tf.getmembers() if x.name.endswith("iphone/rgb.mkv")), None)
                    if m is None:
                        raise FileNotFoundError(f"rgb.mkv not in {src}")
                with open(tmp_mkv, "wb") as out:
                    shutil.copyfileobj(tf.extractfile(m), out, length=16 * 1024 * 1024)
            mkv = tmp_mkv
        import decord
        vr = decord.VideoReader(mkv, num_threads=1)
        valid = [n for n in todo if 0 <= n < len(vr)]
        bad = len(todo) - len(valid)
        written = 0
        if valid:
            batch = vr.get_batch(valid).asnumpy()  # (K,H,W,3) RGB
            for idx, n in enumerate(valid):
                bgr = cv2.cvtColor(batch[idx], cv2.COLOR_RGB2BGR)
                ok = cv2.imwrite(os.path.join(out_dir, f"frame_{n:06d}.jpg"), bgr,
                                 [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
                written += int(bool(ok))
        return (scene_id, len(wanted), written, bad, "ok")
    except Exception as e:  # noqa: BLE001
        return (scene_id, len(wanted), 0, len(todo), f"ERR:{type(e).__name__}:{e}")
    finally:
        if tmp_mkv and os.path.exists(tmp_mkv):
            os.remove(tmp_mkv)


# ------------------------------------------------------------------ CA-1M (val tars, PNG members copied verbatim)
def ca1m_scene(args_tuple):
    vid, rels, tar_path, out_root = args_tuple
    out_dir = os.path.join(out_root, "ca1m", vid)
    os.makedirs(out_dir, exist_ok=True)
    want = {os.path.basename(p)[:-4] for p in rels if not os.path.exists(os.path.join(out_root, p))}
    if not want:
        return vid, len(rels), 0, 0, "skip(all present)"
    written = 0
    try:
        with tarfile.open(tar_path) as tf:
            for m in tf:
                parts = m.name.split("/")                  # <vid>/<ts>.wide/image.png
                if len(parts) == 3 and parts[2] == "image.png" and parts[1].endswith(".wide"):
                    ts = parts[1][: -len(".wide")]
                    if ts in want:
                        data = tf.extractfile(m).read()
                        tmp = os.path.join(out_dir, f".{ts}.png.tmp")
                        with open(tmp, "wb") as fo:
                            fo.write(data)
                        os.replace(tmp, os.path.join(out_dir, f"{ts}.png"))
                        written += 1
        missing = len(want) - written
        return vid, len(rels), written, missing, "ok" if missing == 0 else f"ERR:{missing} ts not in tar"
    except Exception as e:  # noqa: BLE001
        return vid, len(rels), written, len(want) - written, f"ERR:{type(e).__name__}:{e}"


def run_pool(fn, work, nw, tag):
    t0 = time.time()
    tot = errs = 0
    with ProcessPoolExecutor(max_workers=nw) as ex:
        futs = [ex.submit(fn, w) for w in work]
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            tot += res[2]
            if str(res[-1]).startswith("ERR"):
                errs += 1
            if i % 10 == 0 or str(res[-1]).startswith("ERR") or i == len(work):
                print(f"[{tag}] {i}/{len(work)} {res} | frames written {tot} | {time.time() - t0:.0f}s", flush=True)
    print(f"[{tag}] DONE scenes={len(work)} written={tot} scene_errors={errs} {time.time() - t0:.0f}s", flush=True)


def verify(req, out_root, bench_json, sample_decode=0.02, seed=0):
    import cv2
    rng = random.Random(seed)
    rep = {"bench_json": os.path.basename(bench_json), "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "datasets": {}}
    for ds, scenes in sorted(req.items()):
        n = miss = empty = bad_decode = decoded = 0
        missing_scenes = collections.Counter()
        for scene, rels in scenes.items():
            for p in rels:
                n += 1
                fp = os.path.join(out_root, p)
                if not os.path.exists(fp):
                    miss += 1
                    missing_scenes[scene] += 1
                    continue
                if os.path.getsize(fp) == 0:
                    empty += 1
                    continue
                if rng.random() < sample_decode:
                    decoded += 1
                    im = cv2.imread(fp)
                    if im is None or im.size == 0:
                        bad_decode += 1
        rep["datasets"][ds] = {"scenes": len(scenes), "frames_required": n, "missing": miss, "empty": empty,
                               "decoded_sample": decoded, "decode_fail": bad_decode,
                               "scenes_with_missing": len(missing_scenes),
                               "missing_by_scene": dict(missing_scenes.most_common())}
    rep["frames_required_total"] = sum(v["frames_required"] for v in rep["datasets"].values())
    rep["missing_total"] = sum(v["missing"] + v["empty"] + v["decode_fail"] for v in rep["datasets"].values())
    rep["complete"] = rep["missing_total"] == 0
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bench_json", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--datasets", default="scannet,scannetpp,ca1m")
    ap.add_argument("--scannet_scans", default=None)
    ap.add_argument("--scannetpp_root", default=None)
    ap.add_argument("--scannetpp_tars", default=None)
    ap.add_argument("--ca1m_dir", default=None, help="dir with ca1m-val-<video>.tar")
    ap.add_argument("--num_workers", type=int, default=16)
    ap.add_argument("--spp_workers", type=int, default=6, help="ScanNet++ decodes whole batches in RAM")
    ap.add_argument("--tmp_dir", default="/tmp/spp_stream3d_bench")
    ap.add_argument("--verify_only", action="store_true")
    args = ap.parse_args()

    req = required_frames(args.bench_json)
    print({ds: (len(s), sum(len(v) for v in s.values())) for ds, s in req.items()}, flush=True)
    os.makedirs(args.out_root, exist_ok=True)
    if not args.verify_only:
        dsets = args.datasets.split(",")
        if "scannet" in dsets:
            assert args.scannet_scans, "--scannet_scans required"
            work = [(s, sorted(frame_index(p) for p in rels), args.scannet_scans, args.out_root)
                    for s, rels in sorted(req["scannet"].items())]
            run_pool(scannet_scene, work, args.num_workers, "scannet")
        if "scannetpp" in dsets:
            assert args.scannetpp_root or args.scannetpp_tars, "--scannetpp_root or --scannetpp_tars required"

            def src(s):
                if args.scannetpp_root:
                    return os.path.join(args.scannetpp_root, s, "iphone", "rgb.mkv")
                return os.path.join(args.scannetpp_tars, f"{s}.tar")
            work = [(s, sorted(frame_index(p) for p in rels), src(s), args.out_root, args.tmp_dir, 95)
                    for s, rels in sorted(req["scannetpp"].items())]
            run_pool(scannetpp_scene, work, args.spp_workers, "scannetpp")
        if "ca1m" in dsets:
            assert args.ca1m_dir, "--ca1m_dir required"
            work = [(v, sorted(rels), os.path.join(args.ca1m_dir, f"ca1m-val-{v}.tar"), args.out_root)
                    for v, rels in sorted(req["ca1m"].items())]
            missing = [w[0] for w in work if not os.path.exists(w[2])]
            if missing:
                print(f"[ca1m] {len(missing)} tars missing, e.g. {missing[:3]}", flush=True)
            run_pool(ca1m_scene, [w for w in work if os.path.exists(w[2])], args.num_workers, "ca1m")
    rep = verify(req, args.out_root, args.bench_json)
    with open(os.path.join(args.out_root, "VERIFY.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "datasets"}), flush=True)
    for ds, v in rep["datasets"].items():
        print(ds, {k: v[k] for k in v if k != "missing_by_scene"}, flush=True)
    return 0 if rep["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
