#!/usr/bin/env python
"""
SceneNet RGB-D (synthetic indoor, random-walk camera trajectories; METRIC) -> uspace scene_recon npz + jsonl
(source "scenenet").

Inputs (data/SceneNetRGBD/raw/, HF mirror haotongl/SceneNetRGBD, sha256-verified):
    SceneNetRGBD-val.tar.gz, train_{0..16}.tar.gz   <split>/<shard>/<traj>/{photo/<f>.jpg, depth/<f>.png, instance/...}
    protobufs/scenenet_rgbd_{val,train_K}.pb         trajectories (render_path "<shard>/<traj>", 300 views each)
The tarballs are streamed (gzip -dc | tarfile 'r|'); members of one trajectory are contiguous, so a trajectory is
complete when the next one starts. Nothing is extracted to disk.

Conversion (pySceneNetRGBD conventions):
  * camera: 320x240, HFoV 60 / VFoV 45 -> fx = 160/tan(30), fy = 120/tan(22.5), cx, cy = 160, 120 (pixel-corner
    convention; rays through pixel centres u + 0.5). fx != fy (non-square pixels), stored as is.
  * pose per view: midpoint of shutter_open / shutter_close (camera + lookat); z = normalize(lookat - camera),
    x = normalize(z x up), y = -normalize(x x z), up = +Y; w2c = [R | -R c] (OpenCV: x right, y down, z forward).
  * depth: uint16 mm EUCLIDEAN RAY DISTANCE -> planar z = d / |K^-1 [u+.5, v+.5, 1]|, uint16 mm (depth_scale 1000),
    full res 320x240; 0 / > 30 m -> 0. Frames with < 10% valid depth dropped; trajectories with < 8 frames dropped.
  * rgb: the original JPEG bytes (no re-encode). Frames with mean grey < 8 (black renders) are dropped.
  * one record per trajectory, frames in frame_num order; split = tarball split (official train / val).
Output: <out_dir>/<scene>.npz (scene = <split>_<shard>_<traj>) + scene_recon_scenenet_<shard><tag>.jsonl
        (+ .done marker per shard; reruns skip done shards, --skip_existing skips trajectories with an npz).

Usage: OMP_NUM_THREADS=1 python3 -I extract_scenenet_scene_recon.py --num_workers 12 [--shards val train_0 ..]
       [--max_traj 5 --tag _pilot] [--frame_stride 1]
"""
import argparse, glob, json, math, os, struct, subprocess, tarfile, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import cv2
import numpy as np

cv2.setNumThreads(1)
SN = os.path.join(os.environ.get("USPACE_DATA_ROOT", "data"), "SceneNetRGBD")
W, H, HFOV, VFOV = 320, 240, 60.0, 45.0
FX, FY = (W / 2) / math.tan(math.radians(HFOV / 2)), (H / 2) / math.tan(math.radians(VFOV / 2))
CX, CY = W / 2, H / 2
DSCALE, ZMAX = 1000.0, 30.0
LUM_MIN = 8.0  # frames whose mean grey level is below this are dropped (pilot: ~7% black frames in some trajectories)
PROMPT = ("These are frames from a camera moving through an indoor room. "
          "Estimate the metric depth of every pixel and the camera pose of each frame.")
SOLUTION = "OK, I will reconstruct the scene from these frames."


# ---------------------------------------------------------------- protobuf (pure-python wire decoder)
def _varint(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1
        r |= (c & 0x7F) << s; s += 7
        if c < 0x80:
            return r, i


def _fields(b):
    i, n = 0, len(b)
    while i < n:
        key, i = _varint(b, i)
        f, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(b, i)
        elif wt == 1:
            v = b[i:i + 8]; i += 8
        elif wt == 2:
            ln, i = _varint(b, i); v = b[i:i + ln]; i += ln
        elif wt == 5:
            v = b[i:i + 4]; i += 4
        else:
            raise ValueError(f"wire type {wt}")
        yield f, wt, v


def _num(wt, v):
    return struct.unpack("<d" if wt == 1 else "<f", v)[0]


def _pose(b):
    out = {}
    for f, wt, v in _fields(b):
        if f in (1, 2) and wt == 2:
            p = [0.0, 0.0, 0.0]
            for g, wt2, u in _fields(v):
                if 1 <= g <= 3 and wt2 in (1, 5):
                    p[g - 1] = _num(wt2, u)
            out["camera" if f == 1 else "lookat"] = np.array(p, np.float64)
    return out


def load_trajectories(pb):
    """{render_path: {frame_num: (camera xyz, lookat xyz)}} with the shutter midpoint."""
    out = {}
    for f, wt, tb in _fields(open(pb, "rb").read()):
        if f != 1 or wt != 2:
            continue
        rp, views = None, {}
        for g, wt2, v in _fields(tb):
            if g == 4 and wt2 == 2:
                rp = v.decode()
            elif g == 3 and wt2 == 2:
                fn, po, pc = None, None, None
                for h, wt3, u in _fields(v):
                    if h == 1 and wt3 == 0:
                        fn = u
                    elif h == 2 and wt3 == 2:
                        po = _pose(u)
                    elif h == 3 and wt3 == 2:
                        pc = _pose(u)
                if fn is not None and po and pc and len(po) == 2 and len(pc) == 2:
                    views[fn] = (0.5 * (po["camera"] + pc["camera"]), 0.5 * (po["lookat"] + pc["lookat"]))
        if rp is not None:
            out[rp] = views
    return out


def w2c_from(cam, look):
    z = look - cam
    nz = np.linalg.norm(z)
    if not np.isfinite(nz) or nz < 1e-8:
        return None
    z = z / nz
    x = np.cross(z, np.array([0.0, 1.0, 0.0]))
    nx = np.linalg.norm(x)
    if nx < 1e-8:
        return None
    x = x / nx
    y = -np.cross(x, z); y = y / np.linalg.norm(y)
    R = np.stack([x, y, z])
    return np.concatenate([R, (-R @ cam)[:, None]], 1)


# ---------------------------------------------------------------- npz
def save_npz(path, arrays):
    import zipfile
    with zipfile.ZipFile(path, "w", allowZip64=True) as zf:
        for k, a in arrays.items():
            zi = zipfile.ZipInfo(k + ".npy", date_time=(2026, 10, 19, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED if a.dtype == object else zipfile.ZIP_DEFLATED
            zi._compresslevel = 6  # depth_mm: -18% vs level 1 (pilot), decompression time unchanged
            with zf.open(zi, "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(a), allow_pickle=True)


_u = np.arange(W, dtype=np.float64)[None, :] + 0.5
_v = np.arange(H, dtype=np.float64)[:, None] + 0.5
RAYN = np.sqrt(((_u - CX) / FX) ** 2 + ((_v - CY) / FY) ** 2 + 1.0)  # |K^-1 [u+.5, v+.5, 1]|


def build_traj(split, rp, frames, views, out_dir, stride):
    """frames: {frame_num: {'photo': bytes, 'depth': bytes}} -> (record or None, status)."""
    shard, traj = rp.split("/")
    scene = f"{split}_{shard}_{traj}"
    keep, n_dark = [], 0
    for fn in sorted(frames)[::stride]:
        fr = frames[fn]
        if "photo" not in fr or "depth" not in fr or fn not in views:
            continue
        T = w2c_from(*views[fn])
        if T is None:
            continue
        d = cv2.imdecode(np.frombuffer(fr["depth"], np.uint8), cv2.IMREAD_UNCHANGED)
        if d is None or d.shape != (H, W):
            continue
        g = cv2.imdecode(np.frombuffer(fr["photo"], np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is None or g.shape != (H, W):
            continue
        if float(g.mean()) < LUM_MIN:  # (near-)black render: lights off / camera inside geometry
            n_dark += 1
            continue
        z = d.astype(np.float64) / RAYN / DSCALE  # ray mm -> planar z m
        z = np.where((d > 0) & (z < ZMAX), z, 0.0)
        vf = float((z > 0).mean())
        if vf < 0.1:
            continue
        keep.append((fn, fr["photo"], np.round(z * DSCALE).astype(np.uint16), T, vf))
    if len(keep) < 8:
        return None, f"short:{len(keep)}"
    npz_path = os.path.join(out_dir, f"{scene}.npz")
    rgbo = np.empty(len(keep), dtype=object)
    for k, x in enumerate(keep):
        rgbo[k] = np.frombuffer(x[1], np.uint8)
    w2c = np.stack([x[3] for x in keep]).astype(np.float32)
    K = [round(FX, 4), round(FY, 4), CX, CY]
    tmp = npz_path + ".tmp.npz"
    save_npz(tmp, dict(rgb_jpeg=rgbo, depth_mm=np.stack([x[2] for x in keep]), w2c=w2c,
                       intrinsics=np.tile(np.array(K, np.float32), (len(keep), 1)),
                       depth_hw=np.array([H, W], np.int32), frame_names=np.array([f"{x[0]}.jpg" for x in keep])))
    os.replace(tmp, npz_path)
    fr = [{"image": f"{npz_path}::rgb_jpeg::{k}", "depth_path": f"{npz_path}::depth_mm::{k}", "depth_scale": DSCALE,
           "width": W, "height": H, "intrinsics": K,
           "extrinsics_w2c": [[round(float(v), 6) for v in row] for row in w2c[k]], "frame": f"{x[0]}.jpg"}
          for k, x in enumerate(keep)]
    rec = {"scene": scene, "source": "scenenet", "num_frames": len(fr), "npz": npz_path, "is_metric": True,
           "split": split, "render_path": rp, "valid_frac_med": round(float(np.median([x[4] for x in keep])), 3), "dark_dropped": n_dark,
           "hfov_deg": HFOV, "prompt": PROMPT, "solution": SOLUTION, "frames": fr}
    return rec, "ok"


def run_shard(args):
    shard, out_dir, tag, max_traj, skip_existing, stride = args
    split = "val" if shard == "val" else "train"
    tgz = f"{SN}/raw/SceneNetRGBD-val.tar.gz" if shard == "val" else f"{SN}/raw/{shard}.tar.gz"
    pb = f"{SN}/raw/protobufs/scenenet_rgbd_{shard}.pb"
    out = os.path.join(out_dir, f"scene_recon_scenenet_{shard}{tag}.jsonl")
    done_mark = out + ".done"
    if os.path.exists(done_mark):
        return shard, "skip_done", 0, 0
    t0 = time.time()
    trajs = load_trajectories(pb)
    stats = {"ok": 0, "skip": 0, "bad": 0, "frames": 0}
    proc = subprocess.Popen(["gzip", "-dc", tgz], stdout=subprocess.PIPE, bufsize=1 << 20)
    cur, frames = None, {}
    w = open(out + ".partial", "w")

    def flush():
        if cur is None:
            return
        rp = "/".join(cur.split("/")[1:3])
        scene = f"{split}_{rp.replace('/', '_')}"
        if skip_existing and os.path.exists(os.path.join(out_dir, f"{scene}.npz")):
            stats["skip"] += 1; return
        if rp not in trajs:
            stats["bad"] += 1; print(f"[{shard}] no protobuf for {rp}", flush=True); return
        try:
            rec, st = build_traj(split, rp, frames, trajs[rp], out_dir, stride)
        except Exception as e:  # keep going; report
            rec, st = None, f"error:{type(e).__name__}:{e}:{traceback.format_exc()[-200:]}"
        if rec is None:
            stats["bad"] += 1; print(f"[{shard}] {rp} {st}", flush=True); return
        w.write(json.dumps(rec) + "\n"); w.flush()
        stats["ok"] += 1; stats["frames"] += rec["num_frames"]
        if stats["ok"] % 50 == 0:
            print(f"[{shard}] {stats} {time.time() - t0:.0f}s", flush=True)

    n_traj = 0
    with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
        for m in tf:
            parts = m.name.split("/")
            if len(parts) < 5 or not m.isfile():
                continue
            key = "/".join(parts[:3])
            if key != cur:
                flush()
                n_traj += 1
                if max_traj and n_traj > max_traj:
                    cur = None
                    break
                cur, frames = key, {}
            kind, fname = parts[3], parts[4]
            if kind not in ("photo", "depth"):
                continue
            try:
                fn = int(fname.split(".")[0])
            except ValueError:
                continue
            frames.setdefault(fn, {})[kind] = tf.extractfile(m).read()
        else:
            flush()
    proc.kill(); proc.wait()
    w.close()
    os.replace(out + ".partial", out)
    if not max_traj:
        open(done_mark, "w").write(json.dumps(stats) + "\n")
    print(f"[{shard}] DONE {stats} {time.time() - t0:.0f}s", flush=True)
    return shard, "ok", stats["ok"], stats["frames"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=f"{SN}/uspace_v13")
    ap.add_argument("--shards", nargs="*", default=None, help="val train_0 .. train_16 (default all)")
    ap.add_argument("--num_workers", type=int, default=12)
    ap.add_argument("--max_traj", type=int, default=0, help="pilot: first N trajectories per shard")
    ap.add_argument("--frame_stride", type=int, default=1)
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    shards = a.shards or ["val"] + [f"train_{k}" for k in range(17)]
    os.makedirs(a.out_dir, exist_ok=True)
    print(f"[scenenet] {len(shards)} shards -> {a.out_dir}", flush=True)
    with ProcessPoolExecutor(max_workers=min(a.num_workers, len(shards))) as ex:
        futs = [ex.submit(run_shard, (s, a.out_dir, a.tag, a.max_traj, a.skip_existing, a.frame_stride)) for s in shards]
        for fut in as_completed(futs):
            print("[scenenet] shard result", fut.result(), flush=True)
    print("[scenenet] ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
