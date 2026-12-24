#!/usr/bin/env python
"""
AerialMegaDepth (Vuong et al., CVPR 2025; HF kvuong2711/aerialmegadepth, gated, research-only,
CC BY-NC-ND) -> uspace scene_recon npz + jsonl (source "aerialmegadepth"). Per MegaDepth scene: ~600 Google-Earth
aerial renders (<scene>_NNN.jpeg, 1920x1080 frames of a 20 s orbit video) + the MegaDepth ground photos, localized
into one SfM with dense depth.

Inputs (checked on 0017): <scene>.zip ->
  <scene>/sfm_output_localization/sfm_superpoint+superglue/localized_dense_metric/
    images/<name>  (aerial "<scene>_NNN.jpeg", ground "<flickr>.jpg.jpg")
    depths/<name minus last extension>.h5 {"depth": float32 (H, W) at image resolution, 0 = invalid}
    sparse/{cameras,images,points3D}.bin  (COLMAP; SIMPLE_PINHOLE f, cx, cy; qvec/tvec = world->cam, OpenCV)
  Depth is in the georegistered (metric) frame, but aerial depth is 30-110+ m (median ~47 m on 0017), beyond the
  metric z_far rule, so the source is used NON-METRIC with MegaDepth-X's per-record normalisation.
Conversion (as extract_megadepthx_scene_recon.py; members are read from the zip, nothing is unpacked but sparse/):
  * groups by orientation: landscape -> centre crop 4:3 -> 1024x768, portrait -> 768x1024; K shifted / scaled;
    depth gets the same crop, INTER_NEAREST to half resolution; frames with < 5 % valid depth dropped.
  * order: greedy co-visibility chain over SfM tracks (|P_a & P_b| / min); the whole chain is cut into consecutive
    records of <= --max_frames (a record < 8 frames is merged into the previous one).
  * per-record scale s = 5 / median(valid depth) on depth and w2c translation; uint16 depth, depth_scale 500.
  * every record is split "train"; make_splits_v14.py holds out whole scenes. "aerial_frac" per record.
Resumable per scene (out_dir/_done/<scene>.json); the jsonl is rebuilt from all _done files on every run.
Usage: python3 extract_aerialmegadepth_scene_recon.py --raw <AerialMegaDepth raw dir> \
           --out_dir data/AerialMegaDepth/uspace_v14 --out_jsonl <P>/aerialmegadepth_split/scene_recon_aerialmegadepth_all.jsonl
"""
import argparse, glob, io, json, os, shutil, sys, tempfile, time, traceback, zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import h5py
import numpy as np

cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from extract_megadepth_scene_recon import chain_order, crop_box, save_npz  # noqa: E402
from extract_megadepthx_scene_recon import qvec2rot, track_overlap, rw  # noqa: E402

PROMPT = ("These are aerial and ground photos of a landmark taken from different viewpoints. "
          "Estimate the depth of every pixel and the camera pose of each frame.")
SOLUTION = "OK, I will reconstruct the scene from these frames."
TGT = {"land": (1024, 768), "port": (768, 1024)}
NORM_MED, DSCALE, MIN_VALID = 5.0, 500.0, 0.05
SUB = "sfm_output_localization/sfm_superpoint+superglue/localized_dense_metric"


def build_scene(args):
    zpath, out_dir, jpeg_q, max_frames, tmp_root = args
    scene = os.path.basename(zpath)[:-4]
    done = os.path.join(out_dir, "_done", scene + ".json")
    if os.path.exists(done):
        return scene, "skip", json.load(open(done))
    t0 = time.time()
    work = tempfile.mkdtemp(dir=tmp_root)
    try:
        z = zipfile.ZipFile(zpath)
        base = f"{scene}/{SUB}/"
        names = set(z.namelist())
        for f in ("cameras.bin", "images.bin", "points3D.bin"):
            with open(os.path.join(work, f), "wb") as g:
                g.write(z.read(base + "sparse/" + f))
        cams = rw.read_cameras_binary(os.path.join(work, "cameras.bin"))
        ims = rw.read_images_binary(os.path.join(work, "images.bin"))
        groups = {"land": [], "port": []}
        nskip = 0
        for im in ims.values():
            cam = cams.get(im.camera_id)
            img, dep = base + "images/" + im.name, base + "depths/" + os.path.splitext(im.name)[0] + ".h5"
            if cam is None or cam.model not in ("SIMPLE_PINHOLE", "PINHOLE") or img not in names or dep not in names:
                nskip += 1
                continue
            pid = np.asarray(im.point3D_ids, np.int64)
            groups["land" if cam.width >= cam.height else "port"].append((im, cam, img, dep, np.unique(pid[pid >= 0])))
        recs = []
        for ori, items in groups.items():
            if len(items) < 8:
                continue
            Wt, Ht = TGT[ori]
            frames = []
            for (im, cam, img, dep, pid) in items:
                x = cv2.imdecode(np.frombuffer(z.read(img), np.uint8), cv2.IMREAD_COLOR)
                if x is None:
                    continue
                with h5py.File(io.BytesIO(z.read(dep)), "r") as hf:
                    d = hf["depth"][()].astype(np.float32)
                H, W = x.shape[:2]
                if d.shape != (H, W) or (W, H) != (cam.width, cam.height):
                    continue
                if cam.model == "SIMPLE_PINHOLE":
                    f, cx, cy = cam.params
                    fx = fy = f
                else:
                    fx, fy, cx, cy = cam.params
                x0, y0, cw, ch = crop_box(W, H, Wt, Ht)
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
                frames.append(dict(nm=im.name, jpg=enc.reshape(-1), d=d, K=Kn, T=T, vf=vf, pid=pid,
                                   aerial=im.name.startswith(scene + "_")))
            if len(frames) < 8:
                continue
            order = chain_order(track_overlap([f["pid"] for f in frames]))
            chunks = [order[i:i + max_frames] for i in range(0, len(order), max_frames)]
            if len(chunks) > 1 and len(chunks[-1]) < 8:
                last = chunks.pop()  # pop first: chunks[-2] = chunks[-2] + chunks.pop() shifts the target index
                chunks[-1] = chunks[-1] + last
            for ci, ch_idx in enumerate(chunks):
                fs = [frames[k] for k in ch_idx]
                med = float(np.median(np.concatenate([f["d"][f["d"] > 0][::7] for f in fs])))
                s = NORM_MED / med
                dm, w2c, n_clip = [], [], 0
                for f in fs:
                    q = np.round(f["d"] * s * DSCALE)
                    n_clip += int((q > 65535).sum())
                    dm.append(np.where(q > 65535, 0, q).astype(np.uint16))
                    T = f["T"].copy(); T[:, 3] *= s; w2c.append(T.astype(np.float32))
                key = f"amd_{scene}__{ori}__c{ci:02d}"
                npz_path = os.path.join(out_dir, f"{key}.npz")
                rgbo = np.empty(len(fs), dtype=object)
                for k, f in enumerate(fs):
                    rgbo[k] = f["jpg"]
                tmp = npz_path + ".tmp.npz"
                save_npz(tmp, dict(rgb_jpeg=rgbo, depth_mm=np.stack(dm), w2c=np.stack(w2c),
                                   intrinsics=np.array([f["K"] for f in fs], np.float32),
                                   depth_hw=np.array([Ht // 2, Wt // 2], np.int32),
                                   frame_names=np.array([f["nm"] for f in fs]), scene_scale=np.float64(s)))
                os.replace(tmp, npz_path)
                fr = [{"image": f"{npz_path}::rgb_jpeg::{k}", "depth_path": f"{npz_path}::depth_mm::{k}",
                       "depth_scale": DSCALE, "width": Wt, "height": Ht,
                       "intrinsics": [round(float(v), 3) for v in f["K"]],
                       "extrinsics_w2c": [[round(float(v), 6) for v in row] for row in w2c[k]], "frame": f["nm"]}
                      for k, f in enumerate(fs)]
                recs.append({"scene": key, "source": "aerialmegadepth", "seq": scene, "num_frames": len(fr),
                             "npz": npz_path, "is_metric": False, "split": "train", "orientation": ori, "chunk": ci,
                             "scene_scale": round(s, 6), "depth_clip_px": n_clip,
                             "aerial_frac": round(float(np.mean([f["aerial"] for f in fs])), 3),
                             "valid_frac_med": round(float(np.median([f["vf"] for f in fs])), 3),
                             "prompt": PROMPT, "solution": SOLUTION, "frames": fr})
        os.makedirs(os.path.dirname(done), exist_ok=True)
        json.dump(recs, open(done + ".tmp", "w"))
        os.replace(done + ".tmp", done)
        nf = sum(r["num_frames"] for r in recs)
        return scene, f"ok:{len(recs)} frames:{nf} skipped_images:{nskip} {time.time() - t0:.0f}s", recs
    except Exception as e:  # noqa: BLE001
        return scene, f"error:{type(e).__name__}:{str(e)[:120]}:{traceback.format_exc()[-300:]}", []
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--max_frames", type=int, default=300)
    ap.add_argument("--jpeg_q", type=int, default=95)
    ap.add_argument("--tmp_root", default="/tmp")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--scenes", default="", help="comma list (default: every finished <scene>.zip)")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out_dir, "_done"), exist_ok=True)
    zips = sorted(glob.glob(os.path.join(a.raw, "[0-9]*.zip")))  # finished downloads only (no .part)
    if a.scenes:
        keep = set(a.scenes.split(","))
        zips = [p for p in zips if os.path.basename(p)[:-4] in keep]
    print(f"[amd] {len(zips)} scenes -> {a.out_dir}", flush=True)
    with ProcessPoolExecutor(a.num_workers) as ex:
        futs = [ex.submit(build_scene, (p, a.out_dir, a.jpeg_q, a.max_frames, a.tmp_root)) for p in zips]
        for k, fu in enumerate(as_completed(futs), 1):
            scene, st, _ = fu.result()
            print(f"[amd] {k}/{len(zips)} {scene} {st}", flush=True)
    recs = []
    for f in sorted(glob.glob(os.path.join(a.out_dir, "_done", "*.json"))):
        recs += json.load(open(f))
    os.makedirs(os.path.dirname(a.out_jsonl), exist_ok=True)
    with open(a.out_jsonl + ".tmp", "w") as g:
        for r in recs:
            g.write(json.dumps(r) + "\n")
    os.replace(a.out_jsonl + ".tmp", a.out_jsonl)
    print(f"[amd] DONE records {len(recs)} frames {sum(r['num_frames'] for r in recs)} -> {a.out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
