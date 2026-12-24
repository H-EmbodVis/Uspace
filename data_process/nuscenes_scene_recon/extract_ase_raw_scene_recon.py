#!/usr/bin/env python
"""
Aria Synthetic Environments, raw release (train_chunk_NNNNNNN.zip, 10 scenes each) -> uspace
scene_recon npz + jsonl (source "ase", the same source as the CUT3R-processed ASE of id 30, whose ~500 scene ids
are skipped here so nothing is duplicated).

Inputs per scene <id>/: rgb/vignette%07d.jpg (704x704 Aria RGB fisheye, sensor orientation = sideways),
    depth/depth%07d.png (uint16 mm, distance along the ray), trajectory.csv (one T_world_device per frame, 10 Hz,
    row i <-> image i). Calibration: projectaria_tools ase.get_ase_rgb_calibration() (Fisheye624, f 297.64).
Conversion (as CUT3R's ASE: 512x512 pinhole, f = 297.6375, c = 255.5, HFoV 81.4 deg, upright):
  * projectaria_tools distort_by_calibration fisheye -> linear camera (rgb bilinear, depth nearest), then
    rotate_camera_calib_cw90deg + np.rot90(k=3) to upright;
  * depth: ray -> z = ray / |K^-1 [u, v, 1]|, uint16 mm at half resolution (256x256, nearest);
  * pose: c2w = T_world_device . T_device_camera(rotated linear calib); w2c = inverse. Metric (synthetic GT).
  * every --stride-th frame (default 2: 5 Hz); scenes with < 16 kept frames dropped; one record per scene.
  * held out: make_splits_v14 (ase: sha1(seq)); seq = scene id.
Resumable per chunk (out_dir/_done/<chunk>.json); the jsonl is rebuilt from all _done files on every run.
Usage: python3 extract_ase_raw_scene_recon.py --raw <3DR>/ASE_full/raw --out_dir data/ASE_full/uspace_v14 \
           --out_jsonl <P>/ase_full_split/scene_recon_ase_full_all.jsonl --skip_jsonl <P>/ase_split/*.jsonl --num_workers 12
"""
import argparse, glob, io, json, os, time, traceback, zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

cv2.setNumThreads(1)
PROMPT = ("These are consecutive frames from a camera moving through an indoor scene. Estimate the metric depth of "
          "every pixel and the camera pose of each frame.")
SOLUTION = "OK, I will reconstruct the scene from these frames."
DSCALE = 1000.0
OUT_W = 512
FOCAL = 297.6375


def _calibs():
    from projectaria_tools.core import calibration
    from projectaria_tools.projects import ase
    src = ase.get_ase_rgb_calibration()
    lin = calibration.get_linear_camera_calibration(OUT_W, OUT_W, FOCAL, "camera-rgb", src.get_transform_device_camera())
    rot = calibration.rotate_camera_calib_cw90deg(lin)
    return calibration, src, lin, rot


def build_chunk(args):
    zpath, out_dir, skip, stride, jpeg_q = args
    chunk = os.path.basename(zpath)[:-4]
    done = os.path.join(out_dir, "_done", chunk + ".json")
    if os.path.exists(done):
        return chunk, "skip", json.load(open(done))
    t0 = time.time()
    calibration, src, lin, rot = _calibs()
    from projectaria_tools.core import image as pimage
    from projectaria_tools.projects.ase import readers
    T_dev_cam = rot.get_transform_device_camera().to_matrix()
    fx, fy = rot.get_focal_lengths()
    cx, cy = rot.get_principal_point()
    u, v = np.meshgrid(np.arange(OUT_W), np.arange(OUT_W))
    nrm = np.sqrt(((u - cx) / fx) ** 2 + ((v - cy) / fy) ** 2 + 1.0)  # rotated linear camera, pixel centres at ints
    recs, notes = [], []
    with zipfile.ZipFile(zpath) as zf:
        names = set(zf.namelist())
        scenes = sorted({n.split("/")[0] for n in names if n.endswith("/trajectory.csv")}, key=int)
        for sid in scenes:
            if sid in skip:
                notes.append(f"{sid}:dup")
                continue
            try:
                tmp = os.path.join(out_dir, "_tmp", f"{chunk}_{sid}.csv")
                os.makedirs(os.path.dirname(tmp), exist_ok=True)
                with open(tmp, "wb") as g:
                    g.write(zf.read(f"{sid}/trajectory.csv"))
                traj = readers.read_trajectory_file(tmp)
                os.remove(tmp)
                Ts = traj["Ts_world_from_device"]
                rgbo, dm, w2c, kept = [], [], [], []
                for i in range(0, len(Ts), stride):
                    ri, di = f"{sid}/rgb/vignette{i:07d}.jpg", f"{sid}/depth/depth{i:07d}.png"
                    if ri not in names or di not in names:
                        continue
                    img = cv2.imdecode(np.frombuffer(zf.read(ri), np.uint8), cv2.IMREAD_COLOR)
                    dep = cv2.imdecode(np.frombuffer(zf.read(di), np.uint8), cv2.IMREAD_UNCHANGED)
                    if img is None or dep is None or dep.dtype != np.uint16:
                        continue
                    img_u = calibration.distort_by_calibration(img, lin, src)
                    dep_u = calibration.distort_by_calibration(dep, lin, src, pimage.InterpolationMethod.NEAREST_NEIGHBOR)
                    img_r = np.ascontiguousarray(np.rot90(img_u, k=3))
                    dep_r = np.rot90(dep_u, k=3).astype(np.float64)
                    z = np.round(dep_r / nrm)
                    z = np.where((z > 0) & (z <= 65535), z, 0).astype(np.uint16)
                    z = cv2.resize(z, (OUT_W // 2, OUT_W // 2), interpolation=cv2.INTER_NEAREST)
                    if (z > 0).mean() < 0.05:
                        continue
                    c2w = Ts[i].to_matrix() @ T_dev_cam
                    if not np.all(np.isfinite(c2w)):
                        continue
                    ok, enc = cv2.imencode(".jpg", img_r, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
                    if not ok:
                        continue
                    rgbo.append(enc.reshape(-1))
                    dm.append(z)
                    w2c.append(np.linalg.inv(c2w)[:3].astype(np.float32))
                    kept.append(i)
                if len(kept) < 16:
                    notes.append(f"{sid}:few{len(kept)}")
                    continue
                key = f"ase_raw_{sid}"
                npz_path = os.path.join(out_dir, f"{key}.npz")
                ro = np.empty(len(rgbo), dtype=object)
                for k, e in enumerate(rgbo):
                    ro[k] = e
                from extract_megadepth_scene_recon import save_npz
                save_npz(npz_path + ".tmp.npz", dict(rgb_jpeg=ro, depth_mm=np.stack(dm), w2c=np.stack(w2c),
                                                     intrinsics=np.array([[fx, fy, cx, cy]] * len(kept), np.float32),
                                                     depth_hw=np.array([OUT_W // 2, OUT_W // 2], np.int32),
                                                     frame_index=np.array(kept, np.int32)))
                os.replace(npz_path + ".tmp.npz", npz_path)
                K = [round(float(fx), 4), round(float(fy), 4), round(float(cx), 4), round(float(cy), 4)]
                fr = [{"image": f"{npz_path}::rgb_jpeg::{k}", "depth_path": f"{npz_path}::depth_mm::{k}",
                       "depth_scale": DSCALE, "width": OUT_W, "height": OUT_W, "intrinsics": K,
                       "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2c[k]], "frame": f"{kept[k]:07d}"}
                      for k in range(len(kept))]
                recs.append({"scene": key, "source": "ase", "seq": sid, "chunk": chunk, "num_frames": len(fr),
                             "frame_stride": stride, "npz": npz_path, "is_metric": True, "split": "train",
                             "hfov_deg": 81.4, "prompt": PROMPT, "solution": SOLUTION, "frames": fr})
            except Exception:  # noqa: BLE001
                notes.append(f"{sid}:FAILED " + traceback.format_exc().strip().splitlines()[-1][:160])
    os.makedirs(os.path.dirname(done), exist_ok=True)
    json.dump(recs, open(done + ".tmp", "w"))
    os.replace(done + ".tmp", done)
    return chunk, f"ok:{len(recs)} {' '.join(notes)[:300]} {time.time() - t0:.0f}s", recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--skip_jsonl", nargs="*", default=[], help="lists whose 'seq' scene ids are skipped (CUT3R ASE)")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--num_workers", type=int, default=12)
    ap.add_argument("--jpeg_q", type=int, default=95)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    skip = set()
    for p in a.skip_jsonl:
        for ln in open(p):
            skip.add(str(json.loads(ln)["seq"]))
    os.makedirs(a.out_dir, exist_ok=True)
    zips = sorted(glob.glob(os.path.join(a.raw, "train_chunk_*.zip")))  # finished downloads only
    if a.limit:
        zips = zips[:a.limit]
    print(f"[ase_raw] {len(zips)} chunks, skipping {len(skip)} CUT3R scene ids -> {a.out_dir}", flush=True)
    with ProcessPoolExecutor(a.num_workers) as ex:
        futs = [ex.submit(build_chunk, (z, a.out_dir, skip, a.stride, a.jpeg_q)) for z in zips]
        for k, fu in enumerate(as_completed(futs), 1):
            chunk, st, _ = fu.result()
            print(f"[ase_raw] {k}/{len(zips)} {chunk} {st}", flush=True)
    recs = []
    for f in sorted(glob.glob(os.path.join(a.out_dir, "_done", "*.json"))):
        recs += json.load(open(f))
    os.makedirs(os.path.dirname(a.out_jsonl), exist_ok=True)
    with open(a.out_jsonl + ".tmp", "w") as g:
        for r in recs:
            g.write(json.dumps(r) + "\n")
    os.replace(a.out_jsonl + ".tmp", a.out_jsonl)
    print(f"[ase_raw] DONE records {len(recs)} frames {sum(r['num_frames'] for r in recs)} -> {a.out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
