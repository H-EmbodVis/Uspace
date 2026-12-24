#!/usr/bin/env python
"""
TartanGround (ground-robot trajectories in the TartanAir environments, 6 left cube cameras) -> uspace scene_recon npz
+ jsonl (sources "tartanground" / "tartangroundmc").

Same conventions as extract_tartanair2_scene_recon.py (640x640 RGB, 90 deg HFoV, K 320/320/320/320, DepthPlanar packed
float32 RGBA, NED c2w poses "tx ty tz qx qy qz qw"); its npz writer, member reader and depth / pose decoders are reused.
Only the layout differs:
    <raw_root>/<Env>/Data_<diff|omni>/<P>/{image,depth}_lcam_<cam>.zip    members image_lcam_<cam>/<6d>_lcam_<cam>.png,
                                                                            depth_lcam_<cam>/<6d>_lcam_<cam>_depth.png
    <raw_root>/<Env>/Data_<diff|omni>/<P>/metadata.zip                      pose_lcam_<cam>.txt, <P>_metadata.json
Output per flight <Env>__<diff>__<P>, time chunks c00.. of <= --chunk stride-frames per camera (as tartanair2).
Split: TartanAir val environments (tartanair_split val) are "val" here too.
usage: OMP_NUM_THREADS=1 nice -n 19 python3 extract_tartanground_scene_recon.py --num_workers 12 --skip_existing
"""
import argparse, glob, json, os, sys, time, traceback, zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_tartanair2_scene_recon import (CAMS, DHW, HW, IO_THREADS, K, SOLUTION, VAL_ENVS, _frame,  # noqa: E402
                                            _raw_member, _read, save_npz)

RAW = os.path.join(os.environ.get("USPACE_DATA_ROOT", "data"), "TartanGround", "raw")
OUT = os.path.join(os.environ.get("USPACE_DATA_ROOT", "data"), "TartanGround", "uspace_v14")
PROMPT = ("These are consecutive frames from a camera on a ground robot moving through a 3D scene. "
          "Estimate the metric depth of every pixel and the camera pose of each frame.")
PROMPT_MC = ("These are frames from several cameras mounted on a ground robot moving through a 3D scene. "
             "Estimate the metric depth of every pixel and the camera pose of each frame.")


def flight_cam(fdir, cam, poses, stride, depth_clip, jpeg_q):
    zi = zipfile.ZipFile(os.path.join(fdir, f"image_lcam_{cam}.zip"))
    zd = zipfile.ZipFile(os.path.join(fdir, f"depth_lcam_{cam}.zip"))
    ims = {int(os.path.basename(i.filename)[:6]): i for i in zi.infolist() if i.filename.endswith(".png")}
    dps = {int(os.path.basename(i.filename)[:6]): i for i in zd.infolist() if i.filename.endswith(".png")}
    idx = [i for i in sorted(set(ims) & set(dps))[::stride] if i < len(poses)]
    out, dropped = [], 0
    fetch = lambda i: (_raw_member(zi.filename, ims[i]), _raw_member(zd.filename, dps[i]))
    order = sorted(idx, key=lambda i: ims[i].header_offset)
    with ThreadPoolExecutor(IO_THREADS) as ex:
        for i, (bi, bd) in zip(order, ex.map(fetch, order)):
            fr = _frame(i, bi, bd, poses, depth_clip, jpeg_q)
            if fr is None:
                dropped += 1
            else:
                out.append(fr)
    out.sort(key=lambda f: f["i"])
    return out, dropped, len(idx)


def build_flight(args):
    env, diff, p, a = args
    fdir = f"{a['raw_root']}/{env}/Data_{diff}/{p}"
    key = f"{env}__{diff}__{p}"
    rec_path = os.path.join(a["out_dir"], key + ".recs.json")
    if a["skip_existing"] and os.path.exists(rec_path):
        return key, "skip", 0, 0
    try:
        t0 = time.time()
        meta = zipfile.ZipFile(os.path.join(fdir, "metadata.zip"))
        names = set(meta.namelist())
        percam, stats = {}, {}
        for cam in a["cams"]:
            if f"pose_lcam_{cam}.txt" not in names or not os.path.exists(os.path.join(fdir, f"image_lcam_{cam}.zip")) \
                    or not os.path.exists(os.path.join(fdir, f"depth_lcam_{cam}.zip")):
                continue
            poses = [l.split() for l in _read(meta, f"pose_lcam_{cam}.txt").decode().splitlines() if l.strip()]
            fr, nd, nsel = flight_cam(fdir, cam, poses, a["frame_stride"], a["depth_clip"], a["jpeg_q"])
            stats[cam] = dict(selected=nsel, kept=len(fr), dropped=nd)
            percam[cam] = fr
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
            npz_path = os.path.join(a["out_dir"], ckey + ".npz")
            allf = [f for _, fr in blocks for f in fr]
            starts, s0 = [], 0
            for cam, fr in blocks:
                starts.append(s0); s0 += len(fr)
            rgbo = np.empty(len(allf), dtype=object)
            for k, f in enumerate(allf):
                rgbo[k] = f["jpg"]
            fnames = np.array([f"{cam}/{f['i']:06d}" for cam, fr in blocks for f in fr])
            tmp = npz_path + ".tmp.npz"
            save_npz(tmp, dict(rgb_jpeg=rgbo, depth_mm=np.stack([f["d"] for f in allf]),
                               w2c=np.stack([f["w2c"] for f in allf]),
                               intrinsics=np.tile(np.array(K, np.float32), (len(allf), 1)),
                               depth_hw=np.array([DHW, DHW], np.int32), frame_names=fnames,
                               cams=np.array([c_ for c_, _ in blocks]), cam_starts=np.array(starts, np.int32),
                               frame_stride=np.int32(a["frame_stride"])))
            os.replace(tmp, npz_path)
            frames = [{"image": f"{npz_path}::rgb_jpeg::{k}", "depth_path": f"{npz_path}::depth_mm::{k}",
                       "depth_scale": 1000.0, "width": HW, "height": HW, "intrinsics": K,
                       "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in allf[k]["w2c"]],
                       "frame": str(fnames[k])} for k in range(len(allf))]
            common = dict(npz=npz_path, is_metric=True, split=split, tartanair_env=env, difficulty=diff, flight=p,
                          chunk=c, hfov_deg=90.0, frame_stride=a["frame_stride"], solution=SOLUTION)
            for (cam, fr), st in zip(blocks, starts):
                recs.append(dict(scene=f"{ckey}__{cam}", source="tartanground", num_frames=len(fr), cam=cam,
                                 valid_frac_med=round(float(np.median([f["vf"] for f in fr])), 3), prompt=PROMPT,
                                 frames=frames[st: st + len(fr)], **common))
            if len(blocks) >= 2:
                recs.append(dict(scene=f"{ckey}__mc", source="tartangroundmc", num_frames=len(allf),
                                 cam_blocks=[[c_, st, len(fr)] for (c_, fr), st in zip(blocks, starts)],
                                 prompt=PROMPT_MC, frames=frames, **common))
            nfr += len(allf); nchunks += 1
        json.dump({"records": recs, "stats": stats}, open(rec_path + ".tmp", "w"))
        os.replace(rec_path + ".tmp", rec_path)
        return key, f"ok:{time.time() - t0:.0f}s", nchunks, nfr
    except Exception as e:  # noqa: BLE001
        return key, f"error:{type(e).__name__}:{e}:{traceback.format_exc()[-300:]}", 0, 0


def assemble(out_dir, tag):
    per = {"tartanground": [], "tartangroundmc": []}
    for p in sorted(glob.glob(os.path.join(out_dir, "*.recs.json"))):
        for r in json.load(open(p))["records"]:
            per[r["source"]].append(json.dumps(r))
    for src, lines in per.items():
        op = os.path.join(out_dir, f"scene_recon_{src}{tag}.jsonl")
        open(op + ".tmp", "w").write("".join(l + "\n" for l in lines)); os.replace(op + ".tmp", op)
        print(f"[tartanground] {src}: {len(lines)} records -> {op}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_root", default=RAW)
    ap.add_argument("--out_dir", default=OUT)
    ap.add_argument("--envs", nargs="*", default=None)
    ap.add_argument("--cams", nargs="*", default=CAMS)
    ap.add_argument("--frame_stride", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=150)
    ap.add_argument("--depth_clip", type=float, default=65.0)
    ap.add_argument("--jpeg_q", type=int, default=95)
    ap.add_argument("--max_flights", type=int, default=0, help="total cap (pilot)")
    ap.add_argument("--num_workers", type=int, default=12)
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    envs = a.envs or sorted(os.listdir(a.raw_root))
    tasks = [(e, os.path.basename(d)[5:], p) for e in envs for d in sorted(glob.glob(f"{a.raw_root}/{e}/Data_*"))
             for p in sorted(os.listdir(d)) if os.path.isdir(os.path.join(d, p))]
    if a.max_flights:
        tasks = tasks[: a.max_flights]
    os.makedirs(a.out_dir, exist_ok=True)
    cfg = dict(raw_root=a.raw_root, out_dir=a.out_dir, cams=a.cams, frame_stride=a.frame_stride, chunk=a.chunk,
               depth_clip=a.depth_clip, jpeg_q=a.jpeg_q, skip_existing=a.skip_existing)
    print(f"[tartanground] {len(tasks)} flights, cams {a.cams}, stride {a.frame_stride} -> {a.out_dir}", flush=True)
    t0, nfr, nerr = time.time(), 0, 0
    with ProcessPoolExecutor(max_workers=a.num_workers) as ex:
        futs = [ex.submit(build_flight, (e, d, p, cfg)) for e, d, p in tasks]
        for k, fut in enumerate(as_completed(futs), 1):
            key, st, nc, nf = fut.result()
            nfr += nf; nerr += st.startswith("error")
            if st.startswith("error") or k % 20 == 0 or k == len(futs):
                print(f"[tartanground] {k}/{len(futs)} {key} {st[:300]} frames_total={nfr} errors={nerr} "
                      f"elapsed={(time.time() - t0) / 60:.1f}min", flush=True)
    assemble(a.out_dir, a.tag)
    print(f"[tartanground] DONE errors={nerr}", flush=True)


if __name__ == "__main__":
    main()
