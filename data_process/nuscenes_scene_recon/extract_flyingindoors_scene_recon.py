#!/usr/bin/env python
"""
Infinigen2 Flying Indoors (infinigen/infinigen2-flying-indoors; Part A 2000 / B 8000 / C 6000
stereo videos, procedural dynamic indoor scenes, 4 trajectories per scene, 24 frames 1280x720) -> uspace scene_recon
npz + jsonl (source "flyingindoors"). Only the left camera is used (the right one is a 0.06-0.36 m rectified
stereo shift of it: near-duplicate views).

Inputs (README + Part*/cvdpack.json): <scene>_traj<k>/{rgb-CameraLeft.mkv (FFV1 bgr0), depth-CameraLeft.mkv
    (FFV1 gray16le, cvdpack "f32_as_log_int16", min 0.05 / max 5633: d = exp(log_min + q/65534 * (log_max - log_min)),
    q = 65535 -> NaN), camera-CameraLeft.npz {K (N,3,3) px, T (N,4,4) cam->world OpenCV axes, HW (N,2)}}.
    Depth is planar z in metres; world = Blender (+Z up, metres); pixel centres at +0.5.
Conversion: frames decoded with ffmpeg (lossless) -> rgb JPEG, depth -> uint16 mm at half resolution (INTER_NEAREST;
    > 65.535 m or NaN -> 0; the loader scales K to the depth resolution); w2c = inverse(T). Metric.
    One record per trajectory; "seq" = scene id so make_splits_v14.py holds out whole scenes (all 4 trajectories).
Resumable per trajectory (out_dir/_done/<traj>.json); the jsonl is rebuilt from all _done files on every run.
Usage: python3 extract_flyingindoors_scene_recon.py --raw <v12_dl>/InfinigenFlyingIndoors/raw --parts PartA PartB \
           --out_dir data/InfinigenFlyingIndoors/uspace_v14 --out_jsonl <P>/flyingindoors_split/scene_recon_flyingindoors_all.jsonl \
           --ffmpeg <imageio_ffmpeg binary> --num_workers 12 [--limit N]
"""
import argparse, glob, json, os, subprocess, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

from extract_megadepth_scene_recon import save_npz  # noqa: E402

cv2.setNumThreads(1)
PROMPT = ("These are consecutive frames from a camera flying through an indoor scene. Estimate the metric depth of "
          "every pixel and the camera pose of each frame.")
SOLUTION = "OK, I will reconstruct the scene from these frames."
DSCALE = 1000.0
LOG_MIN, LOG_MAX = np.log(0.05), np.log(5633.0)


def decode(ffmpeg, path, pix_fmt, W, H, ch, dtype):
    out = subprocess.run([ffmpeg, "-loglevel", "error", "-threads", "1", "-i", path, "-f", "rawvideo",
                          "-pix_fmt", pix_fmt, "-"], check=True, capture_output=True).stdout
    a = np.frombuffer(out, dtype=dtype)
    n = a.size // (W * H * ch)
    return a[: n * W * H * ch].reshape(n, H, W, ch) if ch > 1 else a[: n * W * H].reshape(n, H, W)


def build_traj(args):
    tdir, part, out_dir, ffmpeg, jpeg_q = args
    traj = os.path.basename(tdir)
    done = os.path.join(out_dir, "_done", traj + ".json")
    if os.path.exists(done):
        return traj, "skip", json.load(open(done))
    t0 = time.time()
    recs = []
    try:
        cam = np.load(os.path.join(tdir, "camera-CameraLeft.npz"), allow_pickle=False)
        K, T, HW = cam["K"], cam["T"], cam["HW"]
        H, W = (int(x) for x in HW[0])
        rgb = decode(ffmpeg, os.path.join(tdir, "rgb-CameraLeft.mkv"), "bgr24", W, H, 3, np.uint8)
        dq = decode(ffmpeg, os.path.join(tdir, "depth-CameraLeft.mkv"), "gray16le", W, H, 1, "<u2")
        N = min(len(rgb), len(dq), len(T))
        if N < 8 or not (len(rgb) == len(dq) == len(T)):
            raise ValueError(f"frame counts rgb {len(rgb)} depth {len(dq)} poses {len(T)}")
        rgbo = np.empty(N, dtype=object)
        dm, w2c, Ks, vf = [], [], [], []
        for i in range(N):
            q = dq[i]
            d = np.exp(LOG_MIN + q.astype(np.float64) / 65534.0 * (LOG_MAX - LOG_MIN))
            d[q == 65535] = np.nan
            d = cv2.resize(d.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
            m = np.round(d * DSCALE)
            m = np.where(np.isfinite(m) & (m > 0) & (m <= 65535), m, 0).astype(np.uint16)
            dm.append(m)
            vf.append(float((m > 0).mean()))
            Ti = T[i].astype(np.float64)
            if not np.all(np.isfinite(Ti)):
                raise ValueError(f"pose {i} not finite")
            w2c.append(np.linalg.inv(Ti)[:3].astype(np.float32))
            ok, enc = cv2.imencode(".jpg", rgb[i], [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
            if not ok:
                raise ValueError(f"jpeg {i}")
            rgbo[i] = enc.reshape(-1)
            Ks.append([float(K[i][0, 0]), float(K[i][1, 1]), float(K[i][0, 2]), float(K[i][1, 2])])
        key = f"flyingindoors_{part}_{traj}"
        npz_path = os.path.join(out_dir, f"{key}.npz")
        tmp = npz_path + ".tmp.npz"
        save_npz(tmp, dict(rgb_jpeg=rgbo, depth_mm=np.stack(dm), w2c=np.stack(w2c),
                           intrinsics=np.array(Ks, np.float32), depth_hw=np.array([H // 2, W // 2], np.int32)))
        os.replace(tmp, npz_path)
        fr = [{"image": f"{npz_path}::rgb_jpeg::{k}", "depth_path": f"{npz_path}::depth_mm::{k}",
               "depth_scale": DSCALE, "width": W, "height": H,
               "intrinsics": [round(x, 4) for x in Ks[k]],
               "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2c[k]], "frame": f"{k:04d}"}
              for k in range(N)]
        scene = traj.rsplit("_traj", 1)[0]
        recs.append({"scene": key, "source": "flyingindoors", "seq": scene, "part": part, "traj": traj,
                     "num_frames": N, "npz": npz_path, "is_metric": True, "split": "train",
                     "valid_frac_med": round(float(np.median(vf)), 3),
                     "prompt": PROMPT, "solution": SOLUTION, "frames": fr})
        st = f"ok {time.time() - t0:.0f}s"
    except Exception:  # noqa: BLE001
        st = "FAILED " + traceback.format_exc().strip().splitlines()[-1][:200]
    os.makedirs(os.path.dirname(done), exist_ok=True)
    if not st.startswith("FAILED"):
        json.dump(recs, open(done + ".tmp", "w"))
        os.replace(done + ".tmp", done)
    return traj, st, recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--parts", nargs="+", default=["PartA"])
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--ffmpeg", required=True)
    ap.add_argument("--num_workers", type=int, default=12)
    ap.add_argument("--jpeg_q", type=int, default=95)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    need = ("rgb-CameraLeft.mkv", "depth-CameraLeft.mkv", "camera-CameraLeft.npz")
    jobs = []
    for part in a.parts:
        for tdir in sorted(glob.glob(os.path.join(a.raw, part, "*_traj*"))):
            if all(os.path.exists(os.path.join(tdir, f)) for f in need):  # fully downloaded trajectories only
                jobs.append((tdir, part, a.out_dir, a.ffmpeg, a.jpeg_q))
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"[flyingindoors] {len(jobs)} trajectories -> {a.out_dir}", flush=True)
    nfail = 0
    with ProcessPoolExecutor(a.num_workers) as ex:
        futs = [ex.submit(build_traj, j) for j in jobs]
        for k, fu in enumerate(as_completed(futs), 1):
            traj, st, _ = fu.result()
            nfail += st.startswith("FAILED")
            if st.startswith("FAILED") or k % 100 == 0 or k == len(jobs):
                print(f"[flyingindoors] {k}/{len(jobs)} {traj} {st}", flush=True)
    recs = []
    for f in sorted(glob.glob(os.path.join(a.out_dir, "_done", "*.json"))):
        recs += json.load(open(f))
    os.makedirs(os.path.dirname(a.out_jsonl), exist_ok=True)
    with open(a.out_jsonl + ".tmp", "w") as g:
        for r in recs:
            g.write(json.dumps(r) + "\n")
    os.replace(a.out_jsonl + ".tmp", a.out_jsonl)
    print(f"[flyingindoors] DONE records {len(recs)} frames {sum(r['num_frames'] for r in recs)} fails {nfail} "
          f"-> {a.out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
