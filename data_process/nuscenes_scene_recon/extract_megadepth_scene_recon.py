#!/usr/bin/env python
"""
MegaDepth v1 (MVS depth on Flickr landmark SfM; NON-METRIC) -> uspace scene_recon npz + jsonl (source "megadepth").

Inputs (data/MegaDepth/):
    scene_info/<id>.npz        D2-Net scene_info (base files without _0.x suffix = all images of the scene):
                               image_paths (Undistorted_SfM/<id>/images/X.jpg), depth_paths, intrinsics (3x3),
                               poses (4x4 w2c, OpenCV), overlap_matrix
    MegaDepth_v1_x/phoenix/S6/zl548/MegaDepth_v1/<id>/dense0/{imgs/X.jpg, depths/X.h5}
  Verified: v1 dense0/imgs == scene_info images
  (all names present, 2*cx,2*cy == W,H, depth h5 size == image size, depth reprojection inliers(5%) 0.94-0.99,
  photometric NCC 0.78-0.83 vs 0.02-0.12 no-motion).

Conversion:
  * one record per (scene, orientation): landscape frames -> centre crop 4:3 -> 1024x768; portrait -> 3:4 ->
    768x1024 (record = "<id>__land" / "<id>__port"). K: cx,cy shifted by the crop, then scaled.
  * depth: h5 "depth" (SfM units), same crop, INTER_NEAREST to half res; NaN/Inf/<=0 -> 0 (LingBot rule).
  * per-record scale normalisation (non-metric, free): s = 5 / median(valid depth over the record), applied to
    depth and w2c translation; stored uint16 with depth_scale 500 (max 131 units = ~26x median; above -> 0).
  * frames with < 10% valid depth dropped; records with < 8 frames dropped.
  * frame order: greedy co-visibility chain over overlap_matrix (start = max total overlap; next = unvisited
    frame with max overlap to the last one), so index-sampler windows are mostly co-visible; the covis sampler
    (precompute_covis.py --mode megadepth) re-reads overlap_matrix by image basename (frame field).
  * held out: 0015 and 0022 (MegaDepth-1500 benchmark scenes) -> split "val"; everything else "train".

Usage: python3 extract_megadepth_scene_recon.py --num_workers 12 [--scenes 0001 ..]
"""
import argparse, glob, json, os, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import cv2
import numpy as np

cv2.setNumThreads(1)
MD = os.path.join(os.environ.get("USPACE_DATA_ROOT", "data"), "MegaDepth")
V1 = f"{MD}/MegaDepth_v1_x"
VAL = {"0015", "0022"}
PROMPT = ("These are photos of a landmark taken from different viewpoints. "
          "Estimate the depth of every pixel and the camera pose of each frame.")
SOLUTION = "OK, I will reconstruct the scene from these frames."
TGT = {"land": (1024, 768), "port": (768, 1024)}
NORM_MED, DSCALE = 5.0, 500.0


def save_npz(path, arrays):
    import zipfile
    with zipfile.ZipFile(path, "w", allowZip64=True) as zf:
        for k, a in arrays.items():
            zi = zipfile.ZipInfo(k + ".npy", date_time=(2026, 10, 19, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED if a.dtype == object else zipfile.ZIP_DEFLATED
            zi._compresslevel = 1
            with zf.open(zi, "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(a), allow_pickle=True)


def chain_order(O):
    n = len(O)
    if n <= 2:
        return list(range(n))
    O = O.copy(); np.fill_diagonal(O, -1)
    cur = int(np.argmax(O.sum(1))); order = [cur]; used = np.zeros(n, bool); used[cur] = True
    best_any = O[cur].copy()
    for _ in range(n - 1):
        cand = np.where(used, -2, O[cur])
        j = int(np.argmax(cand))
        if cand[j] <= 0:  # nothing co-visible with the last frame: best link to any visited frame
            j = int(np.argmax(np.where(used, -2, best_any)))
        order.append(j); used[j] = True; cur = j; best_any = np.maximum(best_any, O[j])
    return order


def crop_box(W, H, aw, ah):
    if W * ah >= H * aw:  # too wide -> crop width
        cw, ch = int(round(H * aw / ah)), H
    else:
        cw, ch = W, int(round(W * ah / aw))
    return (W - cw) // 2, (H - ch) // 2, cw, ch


def build_scene(args):
    sid, out_dir, jpeg_q = args
    import h5py
    t0 = time.time(); recs = []
    try:
        z = np.load(f"{MD}/scene_info/{sid}.npz", allow_pickle=True)
        ip, dp, Ks, Ts = z["image_paths"], z["depth_paths"], z["intrinsics"], z["poses"]
        O = np.asarray(z["overlap_matrix"], np.float64); O = np.where(np.isfinite(O) & (O >= 0), O, 0.0); O = np.minimum(O, O.T)
        groups = {"land": [], "port": []}
        for i in range(len(ip)):
            if ip[i] is None or dp[i] is None:
                continue
            nm = os.path.basename(str(ip[i]))
            img = f"{V1}/phoenix/S6/zl548/MegaDepth_v1/{sid}/dense0/imgs/{nm}"
            dep = f"{V1}/{dp[i]}"
            if not (os.path.exists(img) and os.path.exists(dep)):
                continue
            K = np.asarray(Ks[i], np.float64); W, H = 2 * K[0, 2], 2 * K[1, 2]
            groups["land" if W >= H else "port"].append((i, nm, img, dep))
        for ori, items in groups.items():
            if len(items) < 8:
                continue
            Wt, Ht = TGT[ori]
            frames = []
            for (i, nm, img, dep) in items:
                im = cv2.imread(img, cv2.IMREAD_COLOR)
                if im is None:
                    continue
                with h5py.File(dep, "r") as h:
                    d = h["depth"][:].astype(np.float32)
                H, W = im.shape[:2]
                if d.shape != (H, W):
                    continue
                x0, y0, cw, ch = crop_box(W, H, *TGT[ori])
                K = np.asarray(Ks[i], np.float64).copy(); K[0, 2] -= x0; K[1, 2] -= y0
                sx, sy = Wt / cw, Ht / ch
                Kn = [K[0, 0] * sx, K[1, 1] * sy, K[0, 2] * sx, K[1, 2] * sy]
                im = cv2.resize(im[y0:y0 + ch, x0:x0 + cw], (Wt, Ht), interpolation=cv2.INTER_AREA if sx < 1 else cv2.INTER_LINEAR)
                d = d[y0:y0 + ch, x0:x0 + cw]
                d = np.where(np.isfinite(d) & (d > 0), d, 0.0).astype(np.float32)
                d = cv2.resize(d, (Wt // 2, Ht // 2), interpolation=cv2.INTER_NEAREST)
                vf = float((d > 0).mean())
                if vf < 0.1:
                    continue
                T = np.asarray(Ts[i], np.float64)[:3].copy()
                if not np.all(np.isfinite(T)):
                    continue
                ok, enc = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
                if not ok:
                    continue
                frames.append(dict(i=i, nm=nm, jpg=enc.reshape(-1), d=d, K=Kn, T=T, vf=vf))
            if len(frames) < 8:
                continue
            med = float(np.median(np.concatenate([f["d"][f["d"] > 0][::7] for f in frames])))
            s = NORM_MED / med
            idx = np.array([f["i"] for f in frames])
            order = chain_order(O[np.ix_(idx, idx)])
            frames = [frames[k] for k in order]
            dm, w2c, n_clip = [], [], 0
            for f in frames:
                q = np.round(f["d"] * s * DSCALE)
                n_clip += int((q > 65535).sum())
                dm.append(np.where(q > 65535, 0, q).astype(np.uint16))
                T = f["T"].copy(); T[:, 3] *= s; w2c.append(T.astype(np.float32))
            key = f"{sid}__{ori}"
            npz_path = os.path.join(out_dir, f"{key}.npz")
            rgbo = np.empty(len(frames), dtype=object)
            for k, f in enumerate(frames):
                rgbo[k] = f["jpg"]
            Kall = np.array([f["K"] for f in frames], np.float32)
            tmp = npz_path + ".tmp.npz"
            save_npz(tmp, dict(rgb_jpeg=rgbo, depth_mm=np.stack(dm), w2c=np.stack(w2c), intrinsics=Kall,
                               depth_hw=np.array([Ht // 2, Wt // 2], np.int32),
                               frame_names=np.array([f["nm"] for f in frames]), scene_scale=np.float64(s)))
            os.replace(tmp, npz_path)
            fr = [{"image": f"{npz_path}::rgb_jpeg::{k}", "depth_path": f"{npz_path}::depth_mm::{k}",
                   "depth_scale": DSCALE, "width": Wt, "height": Ht,
                   "intrinsics": [round(float(x), 3) for x in f["K"]],
                   "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2c[k]], "frame": f["nm"]}
                  for k, f in enumerate(frames)]
            recs.append({"scene": key, "source": "megadepth", "num_frames": len(fr), "npz": npz_path, "is_metric": False,
                         "split": "val" if sid in VAL else "train", "megadepth_scene": sid, "orientation": ori,
                         "scene_scale": round(s, 6), "depth_clip_px": n_clip,
                         "valid_frac_med": round(float(np.median([f["vf"] for f in frames])), 3),
                         "prompt": PROMPT, "solution": SOLUTION, "frames": fr})
    except Exception as e:
        return sid, f"error:{type(e).__name__}:{e}:{traceback.format_exc()[-300:]}", []
    return sid, f"ok:{time.time() - t0:.0f}s", recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=f"{MD}/uspace_v13")
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--jpeg_quality", type=int, default=95)
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    sids = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{MD}/scene_info/*.npz") if "_" not in os.path.basename(f))
    if a.scenes:
        sids = [s for s in sids if s in set(a.scenes)]
    if a.skip_existing:
        sids = [s for s in sids if not glob.glob(os.path.join(a.out_dir, f"{s}__*.npz"))]
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f"scene_recon_megadepth{a.tag}.jsonl")
    print(f"[megadepth] {len(sids)} scenes -> {out}", flush=True)
    n_ok = n_fr = 0
    with open(out + ".partial", "w") as w, ProcessPoolExecutor(max_workers=a.num_workers) as ex:
        futs = [ex.submit(build_scene, (s, a.out_dir, a.jpeg_quality)) for s in sids]
        for k, fut in enumerate(as_completed(futs), 1):
            sid, st, recs = fut.result()
            for r in recs:
                n_ok += 1; n_fr += r["num_frames"]; w.write(json.dumps(r) + "\n")
            w.flush()
            print(f"[megadepth] {k}/{len(futs)} {sid} {st} recs={len(recs)} total {n_ok} recs {n_fr} frames", flush=True)
    os.replace(out + ".partial", out)
    print(f"[megadepth] DONE {n_ok} records {n_fr} frames", flush=True)


if __name__ == "__main__":
    main()
