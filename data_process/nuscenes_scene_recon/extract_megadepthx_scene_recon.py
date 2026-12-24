#!/usr/bin/env python
"""
MegaDepth-X (Li et al. 2026, "Long-tail Internet Photo Reconstruction"; MegaScenes landmarks,
clean dense MVS depth on COLMAP SfM; NON-METRIC) -> uspace scene_recon npz + jsonl (source "megadepthx").
Same packing as extract_megadepth_scene_recon.py (MegaDepth v1, source "megadepth"); only the inputs differ.

Inputs: release/<scene>.tar.gz, each with numbered components <k>/{images/<name>, depths/<name>.npz {"depth"},
    sparse/{cameras,images,points3D,frames,rigs}.bin}. images.bin is the classic COLMAP layout (qvec/tvec =
    world->cam, OpenCV axes; xys + point3D_ids), cameras are undistorted PINHOLE (others skipped).
Conversion (per component; the scene archive is untarred to a local tmp dir and deleted afterwards):
  * one record per (component, orientation): landscape -> centre crop 4:3 -> 1024x768, portrait -> 768x1024;
    K shifted by the crop, then scaled. depth (SfM units, image res) gets the same crop, INTER_NEAREST to half res.
  * frames with < MIN_VALID (5%) valid depth dropped; records with < 8 frames dropped.
  * frame order: greedy co-visibility chain over the SfM track overlap |P_a & P_b| / min(|P_a|, |P_b|) (the
    precompute_covis "track" formula); records longer than --max_frames keep the first max_frames of the chain
    (a connected, co-visible subset) to bound storage.
  * per-record scale normalisation s = 5 / median(valid depth), applied to depth and w2c translation; uint16
    depth with depth_scale 500 (max 131 units; above -> 0).
  * held out: --n_val scenes by sha1(scene) -> split "val".
Usage: python3 extract_megadepthx_scene_recon.py --release <raw>/release --out_dir data/MegaDepthX/uspace_v14 \
           --num_workers 16 [--scenes A B] [--limit N]
"""
import argparse, glob, hashlib, json, os, shutil, subprocess, sys, tempfile, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np
import scipy.sparse as sp

cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from extract_megadepth_scene_recon import chain_order, crop_box, save_npz  # noqa: E402

RW = os.environ.get("COLMAP_SCRIPTS_DIR", HERE)   # directory holding COLMAP's scripts/python/read_write_model.py
sys.path.insert(0, RW)
import read_write_model as rw  # noqa: E402

PROMPT = ("These are photos of a landmark taken from different viewpoints. "
          "Estimate the depth of every pixel and the camera pose of each frame.")
SOLUTION = "OK, I will reconstruct the scene from these frames."
TGT = {"land": (1024, 768), "port": (768, 1024)}
NORM_MED, DSCALE = 5.0, 500.0
# MegaDepth-X depth is sparser than v1 (per-photo valid fraction median 0.07-0.25 on 4 probe scenes; v1's 10% rule
# kept 34-83% of photos, 5% keeps ~60-90%); thin-depth frames still carry pose supervision.
MIN_VALID = 0.05


def qvec2rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def track_overlap(pids):
    """pids: list of int arrays (valid 3D point ids per image) -> (n,n) overlap |a&b|/min(|a|,|b|)."""
    allp = np.unique(np.concatenate([p for p in pids if len(p)] or [np.zeros(0, np.int64)]))
    if len(allp) == 0:
        return np.zeros((len(pids), len(pids)))
    rows = np.concatenate([np.full(len(p), i) for i, p in enumerate(pids)])
    cols = np.searchsorted(allp, np.concatenate(pids))
    A = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(pids), len(allp)))
    A.data[:] = 1.0
    A.sum_duplicates(); A.data[:] = 1.0
    inter = (A @ A.T).toarray()
    cnt = np.diag(inter).copy()
    mn = np.minimum(cnt[:, None], cnt[None, :])
    return np.where(mn > 0, inter / np.maximum(mn, 1), 0.0)


def build_component(scene, cdir, out_dir, split, jpeg_q, max_frames):
    recs = []
    cams = rw.read_cameras_binary(os.path.join(cdir, "sparse", "cameras.bin"))
    ims = rw.read_images_binary(os.path.join(cdir, "sparse", "images.bin"))
    comp = os.path.basename(cdir)
    groups = {"land": [], "port": []}
    for im in ims.values():
        cam = cams.get(im.camera_id)
        if cam is None or cam.model != "PINHOLE":
            continue
        img = os.path.join(cdir, "images", im.name)
        dep = os.path.join(cdir, "depths", im.name + ".npz")
        if not (os.path.exists(img) and os.path.exists(dep)):
            continue
        fx, fy, cx, cy = cam.params
        pid = np.asarray(im.point3D_ids, np.int64)
        groups["land" if cam.width >= cam.height else "port"].append(
            (im, cam, img, dep, np.unique(pid[pid >= 0])))
    for ori, items in groups.items():
        if len(items) < 8:
            continue
        Wt, Ht = TGT[ori]
        frames = []
        for (im, cam, img, dep, pid) in items:
            x = cv2.imread(img, cv2.IMREAD_COLOR)
            if x is None:
                continue
            d = np.load(dep)["depth"].astype(np.float32)
            H, W = x.shape[:2]
            if d.shape != (H, W) or (W, H) != (cam.width, cam.height):
                continue
            x0, y0, cw, ch = crop_box(W, H, *TGT[ori])
            fx, fy, cx, cy = cam.params
            sx, sy = Wt / cw, Ht / ch
            Kn = [fx * sx, fy * sy, (cx - x0) * sx, (cy - y0) * sy]
            x = cv2.resize(x[y0:y0 + ch, x0:x0 + cw], (Wt, Ht), interpolation=cv2.INTER_AREA if sx < 1 else cv2.INTER_LINEAR)
            d = d[y0:y0 + ch, x0:x0 + cw]
            d = np.where(np.isfinite(d) & (d > 0), d, 0.0).astype(np.float32)
            d = cv2.resize(d, (Wt // 2, Ht // 2), interpolation=cv2.INTER_NEAREST)
            vf = float((d > 0).mean())
            if vf < MIN_VALID:
                continue
            T = np.concatenate([qvec2rot(im.qvec), np.asarray(im.tvec, np.float64)[:, None]], 1)
            if not np.all(np.isfinite(T)):
                continue
            ok, enc = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
            if not ok:
                continue
            frames.append(dict(nm=im.name, jpg=enc.reshape(-1), d=d, K=Kn, T=T, vf=vf, pid=pid))
        if len(frames) < 8:
            continue
        O = track_overlap([f["pid"] for f in frames])
        order = chain_order(O)
        n_total = len(order)
        frames = [frames[k] for k in order[:max_frames]]
        med = float(np.median(np.concatenate([f["d"][f["d"] > 0][::7] for f in frames])))
        s = NORM_MED / med
        dm, w2c, n_clip = [], [], 0
        for f in frames:
            q = np.round(f["d"] * s * DSCALE)
            n_clip += int((q > 65535).sum())
            dm.append(np.where(q > 65535, 0, q).astype(np.uint16))
            T = f["T"].copy(); T[:, 3] *= s; w2c.append(T.astype(np.float32))
        key = f"{scene}__c{comp}__{ori}"
        npz_path = os.path.join(out_dir, f"{key}.npz")
        rgbo = np.empty(len(frames), dtype=object)
        for k, f in enumerate(frames):
            rgbo[k] = f["jpg"]
        tmp = npz_path + ".tmp.npz"
        save_npz(tmp, dict(rgb_jpeg=rgbo, depth_mm=np.stack(dm), w2c=np.stack(w2c),
                           intrinsics=np.array([f["K"] for f in frames], np.float32),
                           depth_hw=np.array([Ht // 2, Wt // 2], np.int32),
                           frame_names=np.array([f["nm"] for f in frames]), scene_scale=np.float64(s)))
        os.replace(tmp, npz_path)
        fr = [{"image": f"{npz_path}::rgb_jpeg::{k}", "depth_path": f"{npz_path}::depth_mm::{k}",
               "depth_scale": DSCALE, "width": Wt, "height": Ht,
               "intrinsics": [round(float(v), 3) for v in f["K"]],
               "extrinsics_w2c": [[round(float(v), 6) for v in row] for row in w2c[k]], "frame": f["nm"]}
              for k, f in enumerate(frames)]
        recs.append({"scene": key, "source": "megadepthx", "num_frames": len(fr), "npz": npz_path, "is_metric": False,
                     "split": split, "megadepthx_scene": scene, "component": comp, "orientation": ori,
                     "n_frames_before_cap": n_total, "scene_scale": round(s, 6), "depth_clip_px": n_clip,
                     "valid_frac_med": round(float(np.median([f["vf"] for f in frames])), 3),
                     "prompt": PROMPT, "solution": SOLUTION, "frames": fr})
    return recs


def build_scene(args):
    tgz, out_dir, split, jpeg_q, max_frames, tmp_root = args
    scene = os.path.basename(tgz)[:-7]
    t0 = time.time()
    done = os.path.join(out_dir, "_done", scene + ".json")
    if os.path.exists(done):
        return scene, "skip", json.load(open(done))
    work = tempfile.mkdtemp(dir=tmp_root)
    try:
        subprocess.run(["tar", "xzf", tgz, "-C", work], check=True, capture_output=True)
        recs = []
        for cdir in sorted(glob.glob(os.path.join(work, "*"))):
            if os.path.isdir(os.path.join(cdir, "sparse")):
                recs += build_component(scene, cdir, out_dir, split, jpeg_q, max_frames)
        json.dump(recs, open(done + ".tmp", "w")); os.replace(done + ".tmp", done)
        return scene, f"ok:{time.time() - t0:.0f}s", recs
    except Exception as e:  # noqa: BLE001
        return scene, f"error:{type(e).__name__}:{str(e)[:120]}:{traceback.format_exc()[-200:]}", []
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n_val", type=int, default=10)
    ap.add_argument("--max_frames", type=int, default=400)
    ap.add_argument("--jpeg_quality", type=int, default=95)
    ap.add_argument("--tmp_root", default="/tmp")
    ap.add_argument("--num_workers", type=int, default=8)
    a = ap.parse_args()
    tgzs = sorted(glob.glob(os.path.join(a.release, "*.tar.gz")))
    names = [os.path.basename(t)[:-7] for t in tgzs]
    val = set(sorted(names, key=lambda s: hashlib.sha1(s.encode()).hexdigest())[:a.n_val])
    if a.scenes:
        tgzs = [t for t in tgzs if os.path.basename(t)[:-7] in set(a.scenes)]
    if a.limit:
        tgzs = tgzs[:a.limit]
    os.makedirs(os.path.join(a.out_dir, "_done"), exist_ok=True)
    out = os.path.join(a.out_dir, "scene_recon_megadepthx_all.jsonl")
    print(f"[mdx] {len(tgzs)} scenes ({len(val)} val scenes overall) -> {out}", flush=True)
    n_ok = n_fr = 0
    with open(out + ".partial", "w") as w, ProcessPoolExecutor(max_workers=a.num_workers) as ex:
        futs = [ex.submit(build_scene, (t, a.out_dir, "val" if os.path.basename(t)[:-7] in val else "train",
                                        a.jpeg_quality, a.max_frames, a.tmp_root)) for t in tgzs]
        for k, fut in enumerate(as_completed(futs), 1):
            scene, st, recs = fut.result()
            for r in recs:
                n_ok += 1; n_fr += r["num_frames"]; w.write(json.dumps(r) + "\n")
            w.flush()
            print(f"[mdx] {k}/{len(futs)} {scene} {st} recs={len(recs)} total {n_ok} recs {n_fr} frames", flush=True)
    os.replace(out + ".partial", out)
    print(f"[mdx] DONE {n_ok} records {n_fr} frames", flush=True)


if __name__ == "__main__":
    main()
