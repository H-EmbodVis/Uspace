#!/usr/bin/env python
"""
InfinigenSV (HF MatchLab/Infinigen, "Infinigen Stereo Video", CC-BY-NC-SA-4.0) -> uspace scene_recon npz +
jsonl (source "infinigensv"). 89 procedural natural outdoor scenes (forest / mountain / river / rock; train 49, val 10,
test 30), stereo 1280x720 videos of ~96 frames, metric depth + per-frame cameras.

Inputs (raw/<split>/<scene>/frames/):
  Image/camera_<c>/Image_0_0_<NNNN>_<c>.png  RGB 1280x720 (.exr HDR copies are not used)
  Depth/camera_<c>/Depth_0_0_<NNNN>_<c>.npy  float32 720x1280, metres (README "depth in meters")
  camview/camera_<c>/camview_0_0_<NNNN>_<c>.npz  K 3x3 (fx = fy = 2000, cx = 640, cy = 360), T 4x4 cam->world with
    OpenCV axes (x right, y down, z forward; checked: y column = -world z, z-up world), HW
Conversion:
  * left camera only (camera_1 sits ~9.5 cm along camera x: a near-duplicate view); one record per scene, all frames.
  * w2c = inverse(T) with R re-orthonormalised; K = (fx, fy, cx, cy) at 1280x720.
  * depth: z (or ray -> z with --depth_is_ray; decided by the pilot reprojection test) -> uint16 cm (depth_scale 100,
    <= 655.35 m, else 0) at half resolution (INTER_NEAREST; the loader scales K); rgb JPEG at full resolution. Metric.
  * official split kept: val -> "val", train + test -> "train" (their test set is not one of our benchmarks);
    "seq" = scene id.
  * a scene is extracted only when every manifest-listed png / npy / camview of camera_0 is on disk (--manifest), so a
    rerun during the download never freezes a partial scene.
Resumable per scene (out_dir/_done/<scene>.json); the jsonl is rebuilt from all _done files on every run.
Usage: python3 extract_infinigensv_scene_recon.py --raw <v12_dl>/InfinigenSV/raw --manifest <tools>/v14_manifests/MatchLab__Infinigen.tsv \
           --out_dir data/InfinigenSV/uspace_v14 --out_jsonl <P>/infinigensv_split/scene_recon_infinigensv_all.jsonl --num_workers 8
"""
import argparse, collections, glob, json, os, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

from extract_megadepth_scene_recon import save_npz  # noqa: E402

cv2.setNumThreads(1)
PROMPT = ("These are consecutive frames from a camera moving through an outdoor natural scene. Estimate the metric "
          "depth of every pixel and the camera pose of each frame.")
SOLUTION = "OK, I will reconstruct the scene from these frames."
DSCALE = 100.0
CAM = "camera_0"


def _orth(R):
    u, _, vt = np.linalg.svd(R)
    Rn = u @ vt
    if np.linalg.det(Rn) < 0:
        u[:, -1] *= -1
        Rn = u @ vt
    return Rn


def ray_to_z(d, K):
    H, W = d.shape
    x = (np.arange(W) - K[0, 2]) / K[0, 0]
    y = (np.arange(H) - K[1, 2]) / K[1, 1]
    return d / np.sqrt(1.0 + x[None, :] ** 2 + y[:, None] ** 2)


def build_scene(args):
    split, scene, raw, out_dir, jpeg_q, min_frames, depth_is_ray = args
    done = os.path.join(out_dir, "_done", scene + ".json")
    if os.path.exists(done):
        return scene, "skip", json.load(open(done))
    t0 = time.time()
    try:
        base = os.path.join(raw, split, scene, "frames")
        ids = sorted(os.path.basename(p)[len("Image_0_0_"):-len("_0.png")]
                     for p in glob.glob(os.path.join(base, "Image", CAM, "Image_0_0_*_0.png")))
        rgbo, dep, w2c, Ks, names, nbad = [], [], [], [], [], 0
        H = W = None
        for n in ids:
            img = cv2.imread(os.path.join(base, "Image", CAM, f"Image_0_0_{n}_0.png"), cv2.IMREAD_COLOR)
            cv = np.load(os.path.join(base, "camview", CAM, f"camview_0_0_{n}_0.npz"))
            d = np.load(os.path.join(base, "Depth", CAM, f"Depth_0_0_{n}_0.npy")).astype(np.float64)
            K, T = np.asarray(cv["K"], np.float64), np.asarray(cv["T"], np.float64)
            if img is None or d.ndim != 2 or img.shape[:2] != d.shape or not (np.isfinite(K).all() and np.isfinite(T).all()):
                nbad += 1
                continue
            if H is None:
                H, W = d.shape
            if d.shape != (H, W):
                nbad += 1
                continue
            d[~np.isfinite(d) | (d <= 0)] = 0.0
            if depth_is_ray:
                d = ray_to_z(d, K)
            z = cv2.resize(d.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
            q = np.round(z * DSCALE)
            dep.append(np.where((q > 0) & (q <= 65535), q, 0).astype(np.uint16))
            ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
            if not ok:
                dep.pop()
                nbad += 1
                continue
            rgbo.append(enc.reshape(-1))
            R = _orth(T[:3, :3])
            M = np.eye(4)
            M[:3, :3] = R.T
            M[:3, 3] = -R.T @ T[:3, 3]
            w2c.append(M[:3].astype(np.float32))
            Ks.append([K[0, 0], K[1, 1], K[0, 2], K[1, 2]])
            names.append(n)
        recs = []
        if len(names) >= min_frames:
            key = f"infinigensv_{scene}"
            npz_path = os.path.join(out_dir, f"{key}.npz")
            ro = np.empty(len(rgbo), dtype=object)
            for k, e in enumerate(rgbo):
                ro[k] = e
            tmp = npz_path + ".tmp.npz"
            save_npz(tmp, dict(rgb_jpeg=ro, depth_mm=np.stack(dep), w2c=np.stack(w2c), intrinsics=np.array(Ks, np.float32),
                               depth_hw=np.array([H // 2, W // 2], np.int32), frame_names=np.array(names)))
            os.replace(tmp, npz_path)
            fr = [{"image": f"{npz_path}::rgb_jpeg::{k}", "depth_path": f"{npz_path}::depth_mm::{k}",
                   "depth_scale": DSCALE, "width": W, "height": H,
                   "intrinsics": [round(float(x), 4) for x in Ks[k]],
                   "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2c[k]],
                   "frame": names[k]} for k in range(len(names))]
            recs.append({"scene": key, "source": "infinigensv", "seq": scene, "official_split": split,
                         "num_frames": len(fr), "npz": npz_path, "is_metric": True,
                         "split": "val" if split == "val" else "train", "camera": CAM,
                         "prompt": PROMPT, "solution": SOLUTION, "frames": fr})
        os.makedirs(os.path.dirname(done), exist_ok=True)
        json.dump(recs, open(done + ".tmp", "w"))
        os.replace(done + ".tmp", done)
        nf = sum(r["num_frames"] for r in recs)
        return scene, f"ok:{len(recs)} frames:{nf} bad:{nbad} {time.time() - t0:.0f}s", recs
    except Exception as e:  # noqa: BLE001
        return scene, f"error:{type(e).__name__}:{str(e)[:120]}:{traceback.format_exc()[-300:]}", []


def ready_scenes(raw, manifest):
    """(split, scene) whose camera_0 png / Depth npy / camview files listed in the manifest are all on disk."""
    need = collections.defaultdict(list)
    for line in open(manifest):
        p = line.split("\t")[0]
        parts = p.split("/")
        if len(parts) == 6 and parts[4] == CAM and (
                (parts[3] == "Image" and p.endswith(".png")) or (parts[3] == "Depth" and p.endswith(".npy"))
                or parts[3] == "camview"):
            need[(parts[0], parts[1])].append(p)
    return sorted(k for k, ps in need.items() if all(os.path.exists(os.path.join(raw, p)) for p in ps)), len(need)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--jpeg_q", type=int, default=95)
    ap.add_argument("--min_frames", type=int, default=8)
    ap.add_argument("--depth_is_ray", action="store_true")
    ap.add_argument("--scenes", default="", help="comma list of scene ids (default: every ready scene)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    todo, ntot = ready_scenes(a.raw, a.manifest)
    if a.scenes:
        todo = [k for k in todo if k[1] in a.scenes.split(",")]
    print(f"[infinigensv] {len(todo)}/{ntot} scenes ready -> {a.out_dir}", flush=True)
    with ProcessPoolExecutor(a.num_workers) as ex:
        futs = [ex.submit(build_scene, (sp, sc, a.raw, a.out_dir, a.jpeg_q, a.min_frames, a.depth_is_ray)) for sp, sc in todo]
        for k, fu in enumerate(as_completed(futs), 1):
            sc, st, _ = fu.result()
            print(f"[infinigensv] {k}/{len(todo)} {sc} {st}", flush=True)
    recs = []
    for f in sorted(glob.glob(os.path.join(a.out_dir, "_done", "*.json"))):
        recs += json.load(open(f))
    os.makedirs(os.path.dirname(a.out_jsonl), exist_ok=True)
    with open(a.out_jsonl + ".tmp", "w") as g:
        for r in recs:
            g.write(json.dumps(r) + "\n")
    os.replace(a.out_jsonl + ".tmp", a.out_jsonl)
    print(f"[infinigensv] DONE records {len(recs)} frames {sum(r['num_frames'] for r in recs)} -> {a.out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
