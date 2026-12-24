#!/usr/bin/env python
"""
TartanAirV2 (all 6 pinhole cameras) -> uspace scene_recon npz + jsonl (sources "tartanair2" / "tartanair2mc").

WHY (LingBot-Map gives TartanAirV2 10.8% of its stage-2 mix): photoreal
synthetic scenes with exact metric depth + poses, 90 deg HFoV cameras. The existing "tartanair" source is ONLY the
lcam_front stream of these same 74 environments (extract_tartanair_scene_recon.py, all frames). New here:
  * the other five cube-face cameras (left / right / back / top / bottom): sideways / backward / up / down views of the
    same flights -> viewing-direction and motion-direction diversity;
  * MULTI-CAMERA records: one record per flight holding all cameras' frames in camera blocks, so global / sparse /
    co-visibility windows can pair e.g. the left camera at t with the front camera at t' after the drone turned:
    wide-rotation, co-visible pairs (the ETH3D rotation-shrink gap).

Inputs (READ-ONLY, streamed from the zips; nothing is extracted):
    <raw_root>/<Env>/Data_<easy|hard>/{image,depth}_lcam_<cam>.zip
        <Env>/Data_<diff>/<P>/image_lcam_<cam>/<6digit>_lcam_<cam>.png          RGB 640x640
        <Env>/Data_<diff>/<P>/depth_lcam_<cam>/<6digit>_lcam_<cam>_depth.png    float32 m packed in RGBA
        <Env>/Data_<diff>/<P>/pose_lcam_<cam>.txt                               tx ty tz qx qy qz qw, c2w NED
Conventions are those of the existing tartanair source (validated reprojection 0.94); the depth decode and the
NED -> OpenCV pose conversion are imported from extract_tartanair_scene_recon.py unchanged. Intrinsics 320/320/320/320.

Output, per flight <Env>__<diff>__<P>, split into time chunks c00, c01, ... of <= --chunk (150)
stride-frames per camera (bounds npz size and the loader's per-npz array cache; a tail < chunk/4 joins the previous):
    <out_dir>/<flight>__cNN.npz          rgb_jpeg (q95, 640x640), depth_mm uint16 (N,320,320; z-depth mm, 0 = invalid / sky /
                                    > depth_clip), w2c float32 (N,3,4) OpenCV world->cam, intrinsics (N,4) at 640x640
                                    (pixel-corner), depth_hw (320,320), frame_names "<cam>/<idx>", cams, cam_starts
    <out_dir>/<flight>.recs.json    the flight's records (resume marker; jsonl is assembled from these)
    scene_recon_tartanair2[_tag].jsonl    one record per (chunk, camera)  -> source "tartanair2"
    scene_recon_tartanair2mc[_tag].jsonl  one record per chunk, camera blocks in CAMS order -> source "tartanair2mc"
Frames: every --frame_stride-th frame of each camera; frames with < 10% valid depth are dropped; a camera block needs
>= 8 frames. Split: the 8 environments held out by the existing tartanair source (tartanair_split val) are "val" here
too, so no environment is train in one TartanAir source and val in another.

usage: OMP_NUM_THREADS=1 nice -n 19 python3 extract_tartanair2_scene_recon.py --num_workers 12 --skip_existing [--envs A B]
"""
import argparse, glob, json, os, struct, sys, time, traceback, zipfile, zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import cv2
import numpy as np

cv2.setNumThreads(1)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_tartanair_scene_recon import decode_tartanair_depth, ned_c2w_to_opencv_w2c  # noqa: E402

RAW = os.path.join(os.environ.get("USPACE_DATA_ROOT", "data"), "TartanAirV2", "raw")
OUT = os.path.join(os.environ.get("USPACE_DATA_ROOT", "data"), "TartanAirV2", "uspace_v13")
CAMS = ["front", "left", "right", "back", "top", "bottom"]
VAL_ENVS = {"CyberPunkDowntown", "FactoryWeather", "ModUrbanCity", "OldBrickHouseDay", "OldScandinavia", "PolarSciFi",
            "SeasonalForestWinterNight", "VictorianStreet"}  # = tartanair_split val environments
K = [320.0, 320.0, 320.0, 320.0]
HW, DHW = 640, 320
IO_THREADS = 8
PROMPT = ("These are consecutive frames from a moving camera flying through a 3D scene. "
          "Estimate the metric depth of every pixel and the camera pose of each frame.")
PROMPT_MC = ("These are frames from several cameras mounted on a drone flying through a 3D scene. "
             "Estimate the metric depth of every pixel and the camera pose of each frame.")
SOLUTION = "OK, I will reconstruct the scene from these frames."


def save_npz(path, arrays):
    with zipfile.ZipFile(path, "w", allowZip64=True) as zf:
        for k, a in arrays.items():
            zi = zipfile.ZipInfo(k + ".npy", date_time=(2026, 10, 19, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED if a.dtype == object else zipfile.ZIP_DEFLATED
            zi._compresslevel = 1
            with zf.open(zi, "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(a), allow_pickle=True)


def _read(z, info, tries=4):
    for t in range(tries):
        try:
            return z.read(info)
        except Exception:  # transient read errors on network storage
            if t == tries - 1:
                raise
            time.sleep(2 + 3 * t)


def _raw_member(path, info, tries=4):
    """One zip member by raw offset with its own file handle, so many threads can read one archive concurrently
    (ZipFile serialises reads on a shared handle; member reads from network storage are latency-bound, ~0.15 s each).
    CRC-checked; retried on transient errors."""
    for t in range(tries):
        try:
            with open(path, "rb") as f:
                f.seek(info.header_offset)
                h = f.read(30)
                n, m = struct.unpack("<HH", h[26:30])
                f.seek(info.header_offset + 30 + n + m)
                data = f.read(info.compress_size)
            if info.compress_type == zipfile.ZIP_DEFLATED:
                data = zlib.decompress(data, -15)
            elif info.compress_type != zipfile.ZIP_STORED:
                raise ValueError(f"compress_type {info.compress_type}")
            if zlib.crc32(data) & 0xFFFFFFFF != info.CRC:
                raise IOError("crc mismatch")
            return data
        except Exception:
            if t == tries - 1:
                raise
            time.sleep(2 + 3 * t)


def flight_cam(zi, zd, env, diff, p, cam, stride, depth_clip, jpeg_q):
    pre = f"{env}/Data_{diff}/{p}/"
    ims = {int(os.path.basename(i.filename)[:6]): i for i in zi.infolist()
           if i.filename.startswith(pre + f"image_lcam_{cam}/") and i.filename.endswith(".png")}
    dps = {int(os.path.basename(i.filename)[:6]): i for i in zd.infolist()
           if i.filename.startswith(pre + f"depth_lcam_{cam}/") and i.filename.endswith(".png")}
    poses = [l.split() for l in _read(zi, pre + f"pose_lcam_{cam}.txt").decode().splitlines() if l.strip()]
    idx = sorted(set(ims) & set(dps))
    idx = [i for i in idx[::stride] if i < len(poses)]
    out, dropped = [], 0
    fetch = lambda i: (_raw_member(zi.filename, ims[i]), _raw_member(zd.filename, dps[i]))
    order = sorted(idx, key=lambda i: ims[i].header_offset)  # archive order
    with ThreadPoolExecutor(IO_THREADS) as ex:
        fetched = ex.map(fetch, order)  # all reads queued at once (IO_THREADS in flight); bytes buffered until decoded
        for i, (bi, bd) in zip(order, fetched):
            fr = _frame(i, bi, bd, poses, depth_clip, jpeg_q)
            if fr is None:
                dropped += 1
            else:
                out.append(fr)
    out.sort(key=lambda f: f["i"])
    return out, dropped, len(idx)


def _frame(i, bi, bd, poses, depth_clip, jpeg_q):
    if True:
        im = cv2.imdecode(np.frombuffer(bi, np.uint8), cv2.IMREAD_COLOR)
        d = decode_tartanair_depth(bd, depth_clip=depth_clip)
        if im is None or im.shape[:2] != (HW, HW) or d.shape != (HW, HW):
            return None
        d = cv2.resize(d, (DHW, DHW), interpolation=cv2.INTER_NEAREST)
        vf = float((d > 0).mean())
        if vf < 0.1:
            return None
        ok, enc = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
        if not ok:
            return None
        w2c = ned_c2w_to_opencv_w2c([float(x) for x in poses[i]])
        if not np.all(np.isfinite(w2c)):
            return None
        return dict(i=i, jpg=enc.reshape(-1), d=np.round(d * 1000).astype(np.uint16), w2c=w2c, vf=vf)


def build_envdiff(args):
    env, diff, a = args
    raw, out_dir = a["raw_root"], a["out_dir"]
    res = []
    try:
        zs = {}
        for cam in CAMS:
            fi, fd = f"{raw}/{env}/Data_{diff}/image_lcam_{cam}.zip", f"{raw}/{env}/Data_{diff}/depth_lcam_{cam}.zip"
            if os.path.exists(fi) and os.path.exists(fd):
                zs[cam] = (zipfile.ZipFile(fi), zipfile.ZipFile(fd))
        if "front" not in zs:
            return env, diff, "error:no front zips", res
        flights = sorted({n.split("/")[2] for n in zs["front"][0].namelist() if n.count("/") >= 3})
        if a["max_flights"]:
            flights = flights[: a["max_flights"]]
        for p in flights:
            key = f"{env}__{diff}__{p}"
            rec_path = os.path.join(out_dir, key + ".recs.json")
            if a["skip_existing"] and os.path.exists(rec_path):
                res.append((key, "skip", 0, 0)); continue
            t0 = time.time(); percam, stats = {}, {}
            for cam in [c for c in CAMS if c in zs and c in a["cams"]]:
                fr, nd, nsel = flight_cam(*zs[cam], env, diff, p, cam, a["frame_stride"], a["depth_clip"], a["jpeg_q"])
                stats[cam] = dict(selected=nsel, kept=len(fr), dropped=nd)
                percam[cam] = fr
            # time chunks of <= chunk stride-frames per camera (bounded npz / loader cache size); a short tail
            # (< chunk/4) is merged into the previous chunk
            span = a["chunk"] * a["frame_stride"]
            last = max([f["i"] for fr in percam.values() for f in fr], default=-1)
            edges = list(range(0, last + 1, span)) + [last + 1]
            if len(edges) > 2 and last + 1 - edges[-2] < span // 4:
                edges.pop(-2)
            recs, nfr, nchunks = [], 0, 0
            split = "val" if env in VAL_ENVS else "train"
            for c, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
                blocks = [(cam, [f for f in percam[cam] if lo <= f["i"] < hi]) for cam in CAMS if cam in percam]
                blocks = [(cam, fr) for cam, fr in blocks if len(fr) >= 8]
                if not blocks:
                    continue
                ckey = f"{key}__c{c:02d}"
                npz_path = os.path.join(out_dir, ckey + ".npz")
                allf = [f for _, fr in blocks for f in fr]
                starts, s0 = [], 0
                for cam, fr in blocks:
                    starts.append(s0); s0 += len(fr)
                rgbo = np.empty(len(allf), dtype=object)
                for k, f in enumerate(allf):
                    rgbo[k] = f["jpg"]
                names = np.array([f"{cam}/{f['i']:06d}" for cam, fr in blocks for f in fr])
                tmp = npz_path + ".tmp.npz"
                save_npz(tmp, dict(rgb_jpeg=rgbo, depth_mm=np.stack([f["d"] for f in allf]),
                                   w2c=np.stack([f["w2c"] for f in allf]),
                                   intrinsics=np.tile(np.array(K, np.float32), (len(allf), 1)),
                                   depth_hw=np.array([DHW, DHW], np.int32), frame_names=names,
                                   cams=np.array([c_ for c_, _ in blocks]), cam_starts=np.array(starts, np.int32),
                                   frame_stride=np.int32(a["frame_stride"])))
                os.replace(tmp, npz_path)
                frames = [{"image": f"{npz_path}::rgb_jpeg::{k}", "depth_path": f"{npz_path}::depth_mm::{k}",
                           "depth_scale": 1000.0, "width": HW, "height": HW, "intrinsics": K,
                           "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in allf[k]["w2c"]],
                           "frame": str(names[k])} for k in range(len(allf))]
                common = dict(npz=npz_path, is_metric=True, split=split, tartanair_env=env, difficulty=diff, flight=p,
                              chunk=c, hfov_deg=90.0, frame_stride=a["frame_stride"], solution=SOLUTION)
                for (cam, fr), st in zip(blocks, starts):
                    recs.append(dict(scene=f"{ckey}__{cam}", source="tartanair2", num_frames=len(fr), cam=cam,
                                     valid_frac_med=round(float(np.median([f["vf"] for f in fr])), 3), prompt=PROMPT,
                                     frames=frames[st: st + len(fr)], **common))
                if len(blocks) >= 2:
                    recs.append(dict(scene=f"{ckey}__mc", source="tartanair2mc", num_frames=len(allf),
                                     cam_blocks=[[c_, st, len(fr)] for (c_, fr), st in zip(blocks, starts)],
                                     prompt=PROMPT_MC, frames=frames, **common))
                nfr += len(allf); nchunks += 1
            json.dump({"records": recs, "stats": stats}, open(rec_path + ".tmp", "w"))
            os.replace(rec_path + ".tmp", rec_path)
            res.append((key, f"ok:{time.time() - t0:.0f}s", nchunks, nfr))
    except Exception as e:
        return env, diff, f"error:{type(e).__name__}:{e}:{traceback.format_exc()[-400:]}", res
    return env, diff, "ok", res


def assemble(out_dir, tag):
    per = {"tartanair2": [], "tartanair2mc": []}
    for p in sorted(glob.glob(os.path.join(out_dir, "*.recs.json"))):
        for r in json.load(open(p))["records"]:
            per[r["source"]].append(json.dumps(r))
    for src, lines in per.items():
        op = os.path.join(out_dir, f"scene_recon_{src}{tag}.jsonl")
        open(op + ".tmp", "w").write("".join(l + "\n" for l in lines)); os.replace(op + ".tmp", op)
        print(f"[tartanair2] {src}: {len(lines)} records -> {op}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_root", default=RAW)
    ap.add_argument("--out_dir", default=OUT)
    ap.add_argument("--envs", nargs="*", default=None)
    ap.add_argument("--difficulties", nargs="*", default=["easy", "hard"])
    ap.add_argument("--cams", nargs="*", default=CAMS)
    ap.add_argument("--frame_stride", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=150, help="stride-frames per camera per npz / record")
    ap.add_argument("--depth_clip", type=float, default=65.0)
    ap.add_argument("--jpeg_q", type=int, default=95)
    ap.add_argument("--max_flights", type=int, default=0, help="per env-difficulty (pilot)")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    envs = a.envs or sorted(os.listdir(a.raw_root))
    tasks = [(e, d) for e in envs for d in a.difficulties if os.path.isdir(f"{a.raw_root}/{e}/Data_{d}")]
    os.makedirs(a.out_dir, exist_ok=True)
    cfg = dict(raw_root=a.raw_root, out_dir=a.out_dir, cams=a.cams, frame_stride=a.frame_stride, chunk=a.chunk,
               depth_clip=a.depth_clip, jpeg_q=a.jpeg_q, max_flights=a.max_flights, skip_existing=a.skip_existing)
    print(f"[tartanair2] {len(tasks)} env-difficulty tasks, cams {a.cams}, stride {a.frame_stride} -> {a.out_dir}",
          flush=True)
    t0 = time.time(); nfr = 0
    with ProcessPoolExecutor(max_workers=a.num_workers) as ex:
        futs = [ex.submit(build_envdiff, (e, d, cfg)) for e, d in tasks]
        for k, fut in enumerate(as_completed(futs), 1):
            env, diff, st, res = fut.result()
            nfr += sum(r[3] for r in res)
            print(f"[tartanair2] {k}/{len(futs)} {env}/{diff} {st[:300]} flights={len(res)} "
                  f"frames+={sum(r[3] for r in res)} total_frames={nfr} elapsed={(time.time() - t0) / 60:.1f}min", flush=True)
    assemble(a.out_dir, a.tag)
    print("[tartanair2] DONE", flush=True)


if __name__ == "__main__":
    main()
