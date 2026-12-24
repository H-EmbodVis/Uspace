#!/usr/bin/env python
"""
ScanNet++ v2 DSLR -> uspace scene_recon npz + jsonl (source "scannetpp_dslr").

Input (per scene tar, data/scannetppv2/tars/<scene>.tar):
    dslr/resized_images/*.JPG   1752x1168 OPENCV_FISHEYE (k1..k4), ~260 stills / scene
    dslr/colmap/{cameras,images,points3D}.txt   poses in the laser-scan (mesh) frame, metric
    dslr/nerfstudio/transforms.json             per-image is_bad flag
    scans/mesh_aligned_0.05.ply                 laser-scan mesh (same frame as the colmap poses)

Output (one npz per scene in --out_dir, default data/scannetppv2/uspace_v12/):
    rgb_jpeg (N,) object     undistorted PINHOLE image, OUT_W x OUT_H (876x584), JPEG q95
    depth_mm (N,DH,DW) uint16 z-depth (mm) ray-cast from the mesh at the same pinhole camera,
                              DH x DW = half the image res (438x292); 0 = ray missed / invalid
    w2c (N,3,4) float32      OpenCV world->camera (colmap qvec/tvec)
    intrinsics (N,4) float32 fx fy cx cy at IMAGE res, COLMAP pixel-corner convention (cx = W/2)
    depth_hw, frame_names, hfov_deg
plus scene_recon_scannetpp_dslr[_shardK].jsonl (one record per scene, frames in capture order).

PINHOLE FoV (recorded per frame): per-scene HFoV drawn deterministically from sha1(scene) in
U[--hfov_min, --hfov_max] (default 75..105 deg; aspect 3:2 fixed -> VFoV 53..82 deg). Even 105 deg
keeps the whole pinhole inside the full-frame fisheye (max r ~ 0.7 of the half-diagonal), so no black
borders; wider than ~110 deg the periphery is stretched > 3x. Undistortion renders at the output
res with a direct bilinear remap from the full-res fisheye (centre fx 617 @1752 vs pinhole fx 336..571 @876).

Validation per frame (stored in the per-scene stats json): COLMAP sparse points observed by the
image (POINT3D_ID >= 0) are projected into the pinhole camera and compared with the rendered depth:
inlier = |d_render - z| / z < 5%. Frames with < min_valid depth coverage are dropped.

Usage:
    LD_LIBRARY_PATH=<o3d_shim> python3 extract_scannetpp_dslr_scene_recon.py \
        --scenes_file <list> --out_dir <...>/scannetppv2/uspace_v12 --num_workers 32 [--shard_id K --num_shards S]
(open3d may need libEGL.so.1 / libusb-1.0.so.0 on headless machines.)
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

cv2.setNumThreads(1)

DATA = os.path.join(os.environ.get("USPACE_DATA_ROOT", "data"), "scannetppv2")
PROMPT = ("These are photos taken while walking through an indoor scene. "
          "Estimate the metric depth of every pixel and the camera pose of each frame.")
SOLUTION = "OK, I will reconstruct the scene from these frames."
OUT_W, OUT_H = 876, 584
DEPTH_DIV = 2


def save_npz(path, arrays):
    """np.load-compatible npz: JPEG bytes STORED (already compressed), the rest DEFLATE level 1
    (np.savez_compressed's level 6 on the JPEG object array was ~15% of the scene CPU time)."""
    import zipfile
    with zipfile.ZipFile(path, "w", allowZip64=True) as zf:
        for k, a in arrays.items():
            zi = zipfile.ZipInfo(k + ".npy", date_time=(2026, 10, 18, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED if a.dtype == object else zipfile.ZIP_DEFLATED
            zi._compresslevel = 1
            with zf.open(zi, "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(a), allow_pickle=True)


def scene_hfov(scene, lo, hi):
    u = int(hashlib.sha1(scene.encode()).hexdigest()[:8], 16) / float(1 << 32)
    return round(lo + (hi - lo) * u, 2)


def qvec2R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def read_cameras(p):
    cams = {}
    for ln in open(p):
        if ln.startswith("#") or not ln.strip():
            continue
        e = ln.split()
        cams[int(e[0])] = (e[1], int(e[2]), int(e[3]), [float(x) for x in e[4:]])
    return cams


def read_images(p):
    """[(name, cam_id, R, t, point3d_ids observed)]"""
    lines = [ln for ln in open(p) if not ln.startswith("#")]
    out = []
    for i in range(0, len(lines) - 1, 2):
        e = lines[i].split()
        if len(e) < 10:
            continue
        R = qvec2R([float(v) for v in e[1:5]])
        t = np.array([float(v) for v in e[5:8]])
        tok = lines[i + 1].split()
        try:  # a few scenes have a malformed POINTS2D line; the ids only feed the validation stats
            pts = np.array(tok, dtype=np.float64).reshape(-1, 3)[:, 2].astype(np.int64)
        except ValueError:
            pts = np.zeros(0, np.int64)
        out.append((e[9], int(e[8]), R, t, np.unique(pts[pts >= 0])))
    return out


def read_points3d(p):
    ids, xyz = [], []
    for ln in open(p):
        if ln.startswith("#"):
            continue
        e = ln.split(maxsplit=4)
        if len(e) < 4:
            continue
        ids.append(int(e[0]))
        xyz.append((float(e[1]), float(e[2]), float(e[3])))
    return np.array(ids, np.int64), np.array(xyz, np.float64)


def build_scene(args_tuple):
    (scene, out_dir, tmp_root, hfov_lo, hfov_hi, min_valid, jpeg_q, drop_bad, keep_tmp) = args_tuple
    import open3d as o3d  # Load after configuring the shared library path.
    t0 = time.time()
    npz_path = os.path.join(out_dir, f"{scene}.npz")
    work = os.path.join(tmp_root, scene)
    try:
        os.makedirs(tmp_root, exist_ok=True)
        if not os.path.exists(os.path.join(work, "scans", "mesh_aligned_0.05.ply")):
            members = [f"{scene}/dslr/colmap", f"{scene}/dslr/resized_images",
                       f"{scene}/dslr/nerfstudio/transforms.json", f"{scene}/scans/mesh_aligned_0.05.ply"]
            r = subprocess.run(["tar", "xf", f"{DATA}/tars/{scene}.tar", "-C", tmp_root] + members,
                               capture_output=True, text=True)
            if r.returncode != 0:
                return scene, f"tar-error:{r.stderr.strip()[:200]}", None, None
        D = os.path.join(work, "dslr")
        cams = read_cameras(os.path.join(D, "colmap", "cameras.txt"))
        imgs = read_images(os.path.join(D, "colmap", "images.txt"))
        pid, pxyz = read_points3d(os.path.join(D, "colmap", "points3D.txt"))
        pidx = {int(k): i for i, k in enumerate(pid)}
        bad = set()
        tj = os.path.join(D, "nerfstudio", "transforms.json")
        if os.path.exists(tj):
            T = json.load(open(tj))
            for f in T.get("frames", []) + T.get("test_frames", []):
                if f.get("is_bad"):
                    bad.add(os.path.basename(f["file_path"]))
        imgs.sort(key=lambda r: r[0])  # DSC numbering = capture order

        hfov = scene_hfov(scene, hfov_lo, hfov_hi)
        f_out = (OUT_W / 2.0) / np.tan(np.radians(hfov) / 2.0)
        K = np.array([[f_out, 0, OUT_W / 2.0], [0, f_out, OUT_H / 2.0], [0, 0, 1.0]])  # colmap convention
        DW, DH = OUT_W // DEPTH_DIV, OUT_H // DEPTH_DIV
        Kd = K.copy(); Kd[:2] /= DEPTH_DIV

        mesh = o3d.io.read_triangle_mesh(os.path.join(work, "scans", "mesh_aligned_0.05.ply"))
        if len(mesh.triangles) == 0:
            return scene, "empty-mesh", None, None
        rs = o3d.t.geometry.RaycastingScene(nthreads=1)  # 1 thread per worker (dev-box CPU quota)
        rs.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        del mesh

        u, v = np.meshgrid(np.arange(DW) + 0.5, np.arange(DH) + 0.5)
        rays_c = np.stack([(u - Kd[0, 2]) / Kd[0, 0], (v - Kd[1, 2]) / Kd[1, 1], np.ones_like(u)], -1).reshape(-1, 3)

        maps = {}
        jpegs, depths, w2cs, names, fstats = [], [], [], [], []
        n_bad_skipped = 0
        for (name, cid, R, t, obs) in imgs:
            is_bad = name in bad
            if is_bad and drop_bad:
                n_bad_skipped += 1
                continue
            model, w, h, prm = cams[cid]
            if model != "OPENCV_FISHEYE":
                return scene, f"camera-model:{model}", None, None
            if cid not in maps:
                fx, fy, cx, cy, k1, k2, k3, k4 = prm
                Ks = np.array([[fx, 0, cx - 0.5], [0, fy, cy - 0.5], [0, 0, 1]])
                S = 1  # direct bilinear remap from the full-res fisheye (2x+INTER_AREA cost 4x the CPU)
                Kn = np.array([[f_out * S, 0, OUT_W * S / 2.0 - 0.5], [0, f_out * S, OUT_H * S / 2.0 - 0.5], [0, 0, 1]])
                m1, m2 = cv2.fisheye.initUndistortRectifyMap(Ks, np.array([k1, k2, k3, k4]), np.eye(3), Kn,
                                                             (OUT_W * S, OUT_H * S), cv2.CV_32FC1)
                inside = (m1 >= 0) & (m1 <= w - 1) & (m2 >= 0) & (m2 <= h - 1)
                maps[cid] = (m1, m2, float(1 - inside.mean()), (w, h))
            m1, m2, frac_out, (w, h) = maps[cid]
            img = cv2.imread(os.path.join(D, "resized_images", name), cv2.IMREAD_COLOR)
            if img is None or img.shape[:2] != (h, w):
                continue
            und = cv2.remap(img, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            if und.shape[:2] != (OUT_H, OUT_W):
                und = cv2.resize(und, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)

            C = -R.T @ t
            dirs = rays_c @ R  # = (R^T d_c^T)^T
            rays = np.concatenate([np.broadcast_to(C, dirs.shape), dirs], 1).astype(np.float32)
            th = rs.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().reshape(DH, DW)
            dep = np.where(np.isfinite(th) & (th > 0.05) & (th < 30.0), th, 0.0)
            valid = float((dep > 0).mean())

            # sparse-point check
            sel = [pidx[i] for i in obs if int(i) in pidx]
            X = pxyz[sel] if sel else np.zeros((0, 3))
            Xc = X @ R.T + t
            zc = Xc[:, 2]
            fr_ok = zc > 0.05
            uu = Kd[0, 0] * Xc[:, 0] / np.where(fr_ok, zc, 1) + Kd[0, 2]
            vv = Kd[1, 1] * Xc[:, 1] / np.where(fr_ok, zc, 1) + Kd[1, 2]
            ins = fr_ok & (uu >= 0) & (uu < DW) & (vv >= 0) & (vv < DH)
            dz = dep[vv[ins].astype(int), uu[ins].astype(int)]
            zz = zc[ins]
            hasd = dz > 0
            rel = np.abs(dz[hasd] - zz[hasd]) / zz[hasd]
            st = {"name": name, "is_bad": is_bad, "valid": round(valid, 4), "n_pts": int(ins.sum()),
                  "pt_has_depth": round(float(hasd.mean()), 4) if ins.any() else None,
                  "inl05": round(float((rel < 0.05).mean()), 4) if rel.size else None,
                  "relerr_med": round(float(np.median(rel)), 5) if rel.size else None,
                  "depth_med": round(float(np.median(dep[dep > 0])), 3) if valid > 0 else None}
            fstats.append(st)
            if valid < min_valid:
                st["dropped"] = "low-valid"
                continue
            ok, enc = cv2.imencode(".jpg", und, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
            if not ok:
                continue
            jpegs.append(enc.reshape(-1))
            depths.append(np.clip(np.round(dep * 1000.0), 0, 65535).astype(np.uint16))
            w2cs.append(np.concatenate([R, t[:, None]], 1).astype(np.float32))
            names.append(name)
    except Exception as e:
        return scene, f"error:{type(e).__name__}:{e}:{traceback.format_exc()[-400:]}", None, None
    finally:
        if not keep_tmp:
            shutil.rmtree(work, ignore_errors=True)

    if len(names) < 8:
        return scene, f"too-few-frames:{len(names)}", None, {"frames": fstats}
    os.makedirs(out_dir, exist_ok=True)
    rgb = np.empty(len(jpegs), dtype=object)
    for i, b in enumerate(jpegs):
        rgb[i] = b
    Kv = [round(float(x), 3) for x in (K[0, 0], K[1, 1], K[0, 2], K[1, 2])]
    tmp = npz_path + ".tmp.npz"
    save_npz(tmp, dict(rgb_jpeg=rgb, depth_mm=np.stack(depths), w2c=np.stack(w2cs),
                       intrinsics=np.tile(np.array(Kv, np.float32), (len(names), 1)),
                       depth_hw=np.array([DH, DW], np.int32), frame_names=np.array(names),
                       hfov_deg=np.float32(hfov)))
    os.replace(tmp, npz_path)
    frames = []
    for i, nm in enumerate(names):
        frames.append({
            "image": f"{npz_path}::rgb_jpeg::{i}",
            "depth_path": f"{npz_path}::depth_mm::{i}",
            "depth_scale": 1000.0,
            "width": OUT_W, "height": OUT_H,
            "intrinsics": Kv,
            "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2cs[i]],
            "frame": nm,
        })
    rec = {"scene": scene, "source": "scannetpp_dslr", "num_frames": len(frames), "npz": npz_path,
           "is_metric": True, "hfov_deg": hfov, "prompt": PROMPT, "solution": SOLUTION, "frames": frames}
    summ = {"scene": scene, "hfov": hfov, "n_images": len(imgs), "n_kept": len(names),
            "n_bad": len(bad), "n_bad_skipped": n_bad_skipped, "frac_out_of_fisheye": maps and list(maps.values())[0][2],
            "sec": round(time.time() - t0, 1), "frames": fstats}
    return scene, "ok", rec, summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes_file", required=True, help="one scene id per line")
    ap.add_argument("--out_dir", default=f"{DATA}/uspace_v12")
    ap.add_argument("--tmp_root", default="/dev/shm/v12ingest")
    ap.add_argument("--hfov_min", type=float, default=75.0)
    ap.add_argument("--hfov_max", type=float, default=105.0)
    ap.add_argument("--min_valid", type=float, default=0.10)
    ap.add_argument("--jpeg_quality", type=int, default=95)
    ap.add_argument("--drop_bad", type=int, default=0, help="1 = skip nerfstudio is_bad images")
    ap.add_argument("--num_workers", type=int, default=16)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--skip_existing", action="store_true",
                    help="skip scenes whose npz exists (records are NOT re-emitted; merge shard jsonls)")
    ap.add_argument("--keep_tmp", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    scenes = [s.strip() for s in open(a.scenes_file) if s.strip()]
    scenes = [s for i, s in enumerate(scenes) if i % a.num_shards == a.shard_id]
    if a.skip_existing:
        scenes = [s for s in scenes if not os.path.exists(os.path.join(a.out_dir, f"{s}.npz"))]
    os.makedirs(a.out_dir, exist_ok=True)
    suffix = a.tag + ("" if a.num_shards == 1 else f"_shard{a.shard_id}")
    out_jsonl = os.path.join(a.out_dir, f"scene_recon_scannetpp_dslr{suffix}.jsonl")
    out_stats = os.path.join(a.out_dir, f"stats_scannetpp_dslr{suffix}.jsonl")
    print(f"[dslr] {len(scenes)} scenes, workers {a.num_workers} -> {out_jsonl}", flush=True)
    n_ok = n_fr = 0
    reasons = {}
    with open(out_jsonl + ".partial", "w") as wj, open(out_stats + ".partial", "w") as ws:
        with ProcessPoolExecutor(max_workers=a.num_workers) as ex:
            futs = [ex.submit(build_scene, (s, a.out_dir, a.tmp_root, a.hfov_min, a.hfov_max, a.min_valid,
                                            a.jpeg_quality, bool(a.drop_bad), a.keep_tmp)) for s in scenes]
            for k, fut in enumerate(as_completed(futs), 1):
                try:
                    scene, status, rec, summ = fut.result()
                except Exception as e:
                    scene, status, rec, summ = "?", f"worker-exception:{e}", None, None
                key = status.split(":")[0]
                reasons[key] = reasons.get(key, 0) + 1
                if rec:
                    n_ok += 1
                    n_fr += rec["num_frames"]
                    wj.write(json.dumps(rec) + "\n"); wj.flush()
                if summ:
                    summ["status"] = status
                    ws.write(json.dumps(summ) + "\n"); ws.flush()
                if key != "ok":
                    print(f"[dslr] {scene}: {status}", flush=True)
                if k % 10 == 0 or k == len(futs):
                    print(f"[dslr] {k}/{len(futs)} done, {n_ok} ok, {n_fr} frames", flush=True)
    os.replace(out_jsonl + ".partial", out_jsonl)
    os.replace(out_stats + ".partial", out_stats)
    print(f"[dslr] DONE {n_ok} scenes {n_fr} frames; {reasons}", flush=True)


if __name__ == "__main__":
    main()
