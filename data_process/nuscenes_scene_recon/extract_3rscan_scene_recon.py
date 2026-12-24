#!/usr/bin/env python
"""
3RScan (Wald et al. ICCV'19; Tango RGB-D rescans of 478 indoor rooms, 1,381 released scans) ->
uspace scene_recon npz + jsonl (source "3rscan"). Terms of use: released scans only; scans of the official
TEST references are reporting-only, so they are excluded entirely.

Inputs: <raw>/<scan>/sequence.zip -> _info.txt (m_colorWidth/Height 960x540, m_depthWidth/Height 224x172,
    m_depthShift 1000, m_calibrationColorIntrinsic) + frame-NNNNNN.{color.jpg, depth.pgm (uint16 mm), pose.txt
    (4x4 cam->world)}; 3RScan.json (reference -> rescans, type train/validation/test). Depth shares the colour FoV
    (224x172 is an anisotropic downscale), which the loader handles by scaling K per axis to the depth resolution.
Conversion:
  * the Tango was held in portrait: the stored image's +x points down in the gravity-aligned world (checked
    on 3 scans: camera x axis has world z -0.54..-0.79, camera y ~0). Colour and depth are rotated 90 deg clockwise
    to upright; K -> [fy, fx, H - cy, cx] at 540x960; camera axes X' = (-y, x, z), c2w' = c2w . inv(M).
  * frames with non-finite / non-rigid poses or < 5 % valid depth are dropped; records with < 8 frames dropped.
  * one record per scan, all frames; rgb JPEG (q95) + depth uint16 mm in one npz. Metric.
  * "seq" = reference id (rescans of one room share it); split "val" for --n_val VALIDATION references by sha1,
    every other train/validation reference -> "train" (make_splits_v14 keeps this field split).
Resumable per scan (out_dir/_done/<scan>.json); the jsonl is rebuilt from all _done files on every run.
Usage: python3 extract_3rscan_scene_recon.py --raw <hd>/3RScan/raw <vlm>/3RScan/raw --meta <hd>/3RScan/3RScan.json \
           --out_dir data/3RScan/uspace_v14 --out_jsonl <P>/3rscan_split/scene_recon_3rscan_all.jsonl --num_workers 12
"""
import argparse, glob, hashlib, json, os, re, time, traceback, zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

from extract_megadepth_scene_recon import save_npz  # noqa: E402

cv2.setNumThreads(1)
PROMPT = ("These are consecutive frames from a handheld camera scanning an indoor room. Estimate the metric depth "
          "of every pixel and the camera pose of each frame.")
SOLUTION = "OK, I will reconstruct the scene from these frames."
DSCALE = 1000.0
MIN_VALID = 0.05
M = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], np.float64)  # X_new = M X_old
M_INV = np.linalg.inv(M)


def parse_info(txt):
    kv = {}
    for ln in txt.splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            kv[k.strip()] = v.strip()
    K = np.array(kv["m_calibrationColorIntrinsic"].split(), np.float64).reshape(4, 4)
    return dict(W=int(kv["m_colorWidth"]), H=int(kv["m_colorHeight"]), shift=float(kv.get("m_depthShift", 1000)),
                fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2])


def build_scan(args):
    zpath, scan, ref, split, out_dir, jpeg_q = args
    done = os.path.join(out_dir, "_done", scan + ".json")
    if os.path.exists(done):
        return scan, "skip", json.load(open(done))
    t0 = time.time()
    recs = []
    try:
        with zipfile.ZipFile(zpath) as zf:
            names = set(zf.namelist())
            info = parse_info(zf.read("_info.txt").decode())
            W, H = info["W"], info["H"]
            idx = sorted(int(m.group(1)) for n in names if (m := re.fullmatch(r"frame-(\d+)\.color\.jpg", n)))
            rgbo, dm, w2c, vf, kept = [], [], [], [], []
            for i in idx:
                stem = f"frame-{i:06d}"
                if f"{stem}.depth.pgm" not in names or f"{stem}.pose.txt" not in names:
                    continue
                c2w = np.array(zf.read(f"{stem}.pose.txt").decode().split(), np.float64)
                if c2w.size != 16:
                    continue
                c2w = c2w.reshape(4, 4)
                R = c2w[:3, :3]
                if not np.all(np.isfinite(c2w)) or abs(np.linalg.det(R) - 1) > 1e-2 or \
                        np.abs(R.T @ R - np.eye(3)).max() > 1e-2:
                    continue
                d = cv2.imdecode(np.frombuffer(zf.read(f"{stem}.depth.pgm"), np.uint8), cv2.IMREAD_UNCHANGED)
                img = cv2.imdecode(np.frombuffer(zf.read(f"{stem}.color.jpg"), np.uint8), cv2.IMREAD_COLOR)
                if d is None or img is None or img.shape[:2] != (H, W) or d.dtype != np.uint16:
                    continue
                v = float((d > 0).mean())
                if v < MIN_VALID:
                    continue
                if info["shift"] != DSCALE:
                    d = np.clip(np.round(d.astype(np.float64) * DSCALE / info["shift"]), 0, 65535).astype(np.uint16)
                ok, enc = cv2.imencode(".jpg", cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),
                                       [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
                if not ok:
                    continue
                rgbo.append(enc.reshape(-1))
                dm.append(cv2.rotate(d, cv2.ROTATE_90_CLOCKWISE))
                w2c.append(np.linalg.inv(c2w @ M_INV)[:3].astype(np.float32))
                vf.append(v)
                kept.append(i)
        if len(kept) < 8:
            raise ValueError(f"only {len(kept)} usable frames of {len(idx)}")
        Wn, Hn = H, W  # upright
        Kn = [round(info["fy"], 4), round(info["fx"], 4), round(H - info["cy"], 4), round(info["cx"], 4)]
        key = f"3rscan_{scan}"
        npz_path = os.path.join(out_dir, f"{key}.npz")
        tmp = npz_path + ".tmp.npz"
        ro = np.empty(len(rgbo), dtype=object)
        for k, e in enumerate(rgbo):
            ro[k] = e
        save_npz(tmp, dict(rgb_jpeg=ro, depth_mm=np.stack(dm), w2c=np.stack(w2c),
                           intrinsics=np.array([Kn] * len(kept), np.float32),
                           depth_hw=np.array(dm[0].shape, np.int32), frame_index=np.array(kept, np.int32)))
        os.replace(tmp, npz_path)
        fr = [{"image": f"{npz_path}::rgb_jpeg::{k}", "depth_path": f"{npz_path}::depth_mm::{k}",
               "depth_scale": DSCALE, "width": Wn, "height": Hn, "intrinsics": Kn,
               "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2c[k]], "frame": f"{kept[k]:06d}"}
              for k in range(len(kept))]
        recs.append({"scene": key, "source": "3rscan", "seq": ref, "scan": scan, "num_frames": len(fr),
                     "n_frames_raw": len(idx), "npz": npz_path, "is_metric": True, "split": split,
                     "valid_frac_med": round(float(np.median(vf)), 3),
                     "prompt": PROMPT, "solution": SOLUTION, "frames": fr})
        st = f"ok {len(kept)}/{len(idx)} {time.time() - t0:.0f}s"
    except Exception:  # noqa: BLE001
        st = "FAILED " + traceback.format_exc().strip().splitlines()[-1][:200]
    if not st.startswith("FAILED"):
        os.makedirs(os.path.dirname(done), exist_ok=True)
        json.dump(recs, open(done + ".tmp", "w"))
        os.replace(done + ".tmp", done)
    return scan, st, recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", nargs="+", required=True, help="dirs holding <scan>/sequence.zip (first one wins)")
    ap.add_argument("--meta", required=True, help="3RScan.json")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--num_workers", type=int, default=12)
    ap.add_argument("--jpeg_q", type=int, default=95)
    ap.add_argument("--n_val", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    ref_of, type_of = {}, {}
    for ent in json.load(open(a.meta)):
        ids = [ent["reference"]] + [s["reference"] for s in ent["scans"]]
        for s in ids:
            ref_of[s], type_of[s] = ent["reference"], ent["type"]
    val_refs = set(sorted({ref_of[s] for s in ref_of if type_of[s] == "validation"},
                          key=lambda r: hashlib.sha1(r.encode()).hexdigest())[:a.n_val])
    os.makedirs(a.out_dir, exist_ok=True)
    zips, n_test, n_unknown = {}, 0, 0
    for root in a.raw:
        for z in sorted(glob.glob(os.path.join(root, "*", "sequence.zip"))):
            scan = os.path.basename(os.path.dirname(z))
            if scan in zips:
                continue
            if scan not in type_of:
                n_unknown += 1
                continue
            if type_of[scan] == "test":  # reporting-only (ToU)
                n_test += 1
                continue
            zips[scan] = z
    jobs = [(z, s, ref_of[s], "val" if ref_of[s] in val_refs else "train", a.out_dir, a.jpeg_q)
            for s, z in sorted(zips.items())]
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"[3rscan] {len(jobs)} scans (skipped: test {n_test}, not in 3RScan.json {n_unknown}) -> {a.out_dir}",
          flush=True)
    nfail = 0
    with ProcessPoolExecutor(a.num_workers) as ex:
        futs = [ex.submit(build_scan, j) for j in jobs]
        for k, fu in enumerate(as_completed(futs), 1):
            scan, st, _ = fu.result()
            nfail += st.startswith("FAILED")
            if st.startswith("FAILED") or k % 100 == 0 or k == len(jobs):
                print(f"[3rscan] {k}/{len(jobs)} {scan} {st}", flush=True)
    recs = []
    for f in sorted(glob.glob(os.path.join(a.out_dir, "_done", "*.json"))):
        recs += json.load(open(f))
    os.makedirs(os.path.dirname(a.out_jsonl), exist_ok=True)
    with open(a.out_jsonl + ".tmp", "w") as g:
        for r in recs:
            g.write(json.dumps(r) + "\n")
    os.replace(a.out_jsonl + ".tmp", a.out_jsonl)
    print(f"[3rscan] DONE records {len(recs)} (val {sum(r['split'] == 'val' for r in recs)}) frames "
          f"{sum(r['num_frames'] for r in recs)} fails {nfail} -> {a.out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
