#!/usr/bin/env python
"""
OmniWorld-Game (InternRobotics/OmniWorld, HF release: 484 scenes / 11,482 splits; our subset 125 scenes /
3,014 splits, manifest omniworld_v14sub.tsv) -> uspace scene_recon npz + jsonl (source "omniworld"). Game-engine
captures at 1280x720 / 24 fps, depth from the engine z-buffer, cameras refined by the dataset authors.

Inputs (HF README):
  annotations/OmniWorld-Game/<uid>/<uid>_others.tar.gz: split_info.json {"split": [[orig frame idx, ...], ...]},
    camera/split_<i>.json {focals (per frame, px, fx = fy), cx, cy, quats (w,x,y,z; unnormalised), trans,
    invalid_frame (split-local indices)}: [R(q) | trans] is the OpenCV world-to-camera matrix.
  <uid>_depth_<k>.tar.gz depth/<orig 6d>.png: uint16, d = v / 65535, z = d / (far - d (far - near)) / 0.004 with
    near 1, far 1000; d < 0.0015 (too close) or d > 65500/65535 (sky) invalid.
  videos/OmniWorld-Game/<uid>/<uid>_rgb_<k>.tar.gz color/<orig 6d>.png.
  metadata/omniworld_game_metadata.csv: "Metric Scale" per scene (5 values, one per game) maps depth and camera
    translation to metres (README: scale c2w translation and valid depth); "Test Split Index" -> splits excluded.
Conversion:
  * one record per non-test split; frames: every --stride-th of the split's valid frames (24 fps -> 12 fps).
  * w2c_metric = [R | t * scale] (scaling c2w translation by s scales t by s); K = (f, f, cx, cy) at 1280x720.
  * depth: metric z -> uint16 cm (depth_scale 100, <= 655.35 m, else 0) at half resolution (INTER_NEAREST; the
    loader scales K to the depth resolution); rgb re-encoded as JPEG at full resolution. Metric.
  * "seq" = uid, so make_splits_v14.py holds out whole scenes.
Resumable per scene (out_dir/_done/<uid>.json); the jsonl is rebuilt from all _done files on every run.
Usage: python3 extract_omniworld_scene_recon.py --raw <v12_dl>/OmniWorld/raw --meta 3DR/OmniWorld/meta/omniworld_game_metadata.csv \
           --out_dir data/OmniWorld/uspace_v14 --out_jsonl <P>/omniworld_split/scene_recon_omniworld_all.jsonl --num_workers 8
"""
import argparse, csv, glob, json, os, tarfile, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

from extract_megadepth_scene_recon import save_npz  # noqa: E402

cv2.setNumThreads(1)
PROMPT = ("These are consecutive frames from a camera moving through a scene. Estimate the metric depth of every "
          "pixel and the camera pose of each frame.")
SOLUTION = "OK, I will reconstruct the scene from these frames."
DSCALE = 100.0
NEAR, FAR = 1.0, 1000.0


def quat_wxyz_to_R(q):
    w, x, y, z = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def depth_metric(v, scale):
    d = v.astype(np.float64) / 65535.0
    z = d / (FAR - d * (FAR - NEAR)) / 0.004 * scale
    z[(d < 0.0015) | (d > 65500.0 / 65535.0)] = 0.0
    return z


def frame_idx(name):
    return int(os.path.basename(name)[:-4])


def build_scene(args):
    uid, raw, meta, out_dir, stride, jpeg_q, min_frames = args
    done = os.path.join(out_dir, "_done", uid + ".json")
    if os.path.exists(done):
        return uid, "skip", json.load(open(done))
    t0 = time.time()
    scale = float(meta["Metric Scale"])
    test = {int(x) for x in meta["Test Split Index"].split(",") if x.strip()}
    ann = os.path.join(raw, "annotations", "OmniWorld-Game", uid)
    vid = os.path.join(raw, "videos", "OmniWorld-Game", uid)
    cams, si = {}, None
    with tarfile.open(os.path.join(ann, f"{uid}_others.tar.gz"), "r:gz") as t:
        for m in t:
            n = "/" + m.name.lstrip("./")
            if n.endswith("/split_info.json"):
                si = json.load(t.extractfile(m))
            elif "/camera/split_" in n and n.endswith(".json"):
                cams[int(n.rsplit("_", 1)[1][:-5])] = json.load(t.extractfile(m))
    plan, want = {}, {}  # split -> [(orig idx, split-local idx)]; orig idx -> split
    for i, orig in enumerate(si["split"]):
        if i in test or i not in cams:
            continue
        c = cams[i]
        if len(c["focals"]) != len(orig) or len(c["quats"]) != len(orig):
            continue
        bad = set(c["invalid_frame"])
        keep = [(o, j) for j, o in enumerate(orig) if j not in bad][::stride]
        if len(keep) >= min_frames:
            plan[i] = keep
            for o, _ in keep:
                want[o] = i
    rgb, dep = {}, {}
    for tp in sorted(glob.glob(os.path.join(vid, f"{uid}_rgb_*.tar.gz"))):
        with tarfile.open(tp, "r:gz") as t:  # gzip: one sequential pass per part
            for m in t:
                if m.isfile() and m.name.endswith(".png") and frame_idx(m.name) in want:
                    img = cv2.imdecode(np.frombuffer(t.extractfile(m).read(), np.uint8), cv2.IMREAD_COLOR)
                    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
                    if ok:
                        rgb[frame_idx(m.name)] = (enc.reshape(-1), img.shape[:2])
    for tp in sorted(glob.glob(os.path.join(ann, f"{uid}_depth_*.tar.gz"))):
        with tarfile.open(tp, "r:gz") as t:
            for m in t:
                if m.isfile() and m.name.endswith(".png") and frame_idx(m.name) in want:
                    v = cv2.imdecode(np.frombuffer(t.extractfile(m).read(), np.uint8), cv2.IMREAD_UNCHANGED)
                    if v is None or v.dtype != np.uint16 or v.ndim != 2:
                        continue
                    H, W = v.shape
                    z = cv2.resize(depth_metric(v, scale).astype(np.float32), (W // 2, H // 2),
                                   interpolation=cv2.INTER_NEAREST)
                    q = np.round(z * DSCALE)
                    dep[frame_idx(m.name)] = np.where((q > 0) & (q <= 65535), q, 0).astype(np.uint16)
    recs, nbad, nmiss = [], 0, 0
    for i, keep in sorted(plan.items()):
        key = f"omniworld_{uid}_s{i:02d}"
        try:
            c = cams[i]
            keep2 = [(o, j) for o, j in keep if o in rgb and o in dep and rgb[o][1] == (2 * dep[o].shape[0], 2 * dep[o].shape[1])]
            nmiss += len(keep) - len(keep2)
            if len(keep2) < min_frames:
                nbad += 1
                continue
            T = len(keep2)
            H, W = rgb[keep2[0][0]][1]
            if any(rgb[o][1] != (H, W) for o, _ in keep2):
                raise ValueError("mixed image sizes")
            rgbo = np.empty(T, dtype=object)
            w2c, Ks = [], []
            for k, (o, j) in enumerate(keep2):
                rgbo[k] = rgb[o][0]
                M = np.eye(4)
                M[:3, :3] = quat_wxyz_to_R(c["quats"][j])
                M[:3, 3] = np.asarray(c["trans"][j], np.float64) * scale
                w2c.append(M[:3].astype(np.float32))
                Ks.append([float(c["focals"][j]), float(c["focals"][j]), float(c["cx"]), float(c["cy"])])
            npz_path = os.path.join(out_dir, f"{key}.npz")
            tmp = npz_path + ".tmp.npz"
            save_npz(tmp, dict(rgb_jpeg=rgbo, depth_mm=np.stack([dep[o] for o, _ in keep2]), w2c=np.stack(w2c),
                               intrinsics=np.array(Ks, np.float32), depth_hw=np.array([H // 2, W // 2], np.int32),
                               frame_names=np.array([f"{o:06d}" for o, _ in keep2])))
            os.replace(tmp, npz_path)
            fr = [{"image": f"{npz_path}::rgb_jpeg::{k}", "depth_path": f"{npz_path}::depth_mm::{k}",
                   "depth_scale": DSCALE, "width": W, "height": H,
                   "intrinsics": [round(float(x), 4) for x in Ks[k]],
                   "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2c[k]],
                   "frame": f"{keep2[k][0]:06d}"} for k in range(T)]
            recs.append({"scene": key, "source": "omniworld", "seq": uid, "split_idx": i, "num_frames": T,
                         "frame_stride": stride, "metric_scale": scale, "npz": npz_path, "is_metric": True,
                         "split": "train", "prompt": PROMPT, "solution": SOLUTION, "frames": fr})
        except Exception:  # noqa: BLE001
            nbad += 1
            print(f"[omniworld] {key} FAILED\n{traceback.format_exc()}", flush=True)
    os.makedirs(os.path.dirname(done), exist_ok=True)
    json.dump(recs, open(done + ".tmp", "w"))
    os.replace(done + ".tmp", done)
    nf = sum(r["num_frames"] for r in recs)
    return uid, (f"ok:{len(recs)} frames:{nf} test_splits:{len(test)} bad:{nbad} missing_frames:{nmiss} "
                 f"{time.time() - t0:.0f}s"), recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--jpeg_q", type=int, default=95)
    ap.add_argument("--min_frames", type=int, default=8)
    ap.add_argument("--scenes", default="", help="comma list of uids (default: every scene with others + rgb + depth)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    meta = {r["UID"]: r for r in csv.DictReader(open(a.meta, encoding="utf-8"))}
    ann = os.path.join(a.raw, "annotations", "OmniWorld-Game")
    uids = []
    for u in sorted(os.listdir(ann)):
        if u in meta and os.path.exists(os.path.join(ann, u, f"{u}_others.tar.gz")) \
                and glob.glob(os.path.join(ann, u, f"{u}_depth_*.tar.gz")) \
                and glob.glob(os.path.join(a.raw, "videos", "OmniWorld-Game", u, f"{u}_rgb_*.tar.gz")):
            uids.append(u)
    if a.scenes:
        uids = [u for u in a.scenes.split(",") if u in uids]

    def nbytes(u):
        return sum(os.path.getsize(f) for f in glob.glob(os.path.join(ann, u, "*.tar.gz"))
                   + glob.glob(os.path.join(a.raw, "videos", "OmniWorld-Game", u, "*.tar.gz")))
    uids.sort(key=lambda u: -nbytes(u))  # biggest scenes first (balances the pool tail)
    print(f"[omniworld] {len(uids)} scenes -> {a.out_dir}", flush=True)
    with ProcessPoolExecutor(a.num_workers) as ex:
        futs = [ex.submit(build_scene, (u, a.raw, meta[u], a.out_dir, a.stride, a.jpeg_q, a.min_frames)) for u in uids]
        for k, fu in enumerate(as_completed(futs), 1):
            u, st, _ = fu.result()
            print(f"[omniworld] {k}/{len(uids)} {u} {st}", flush=True)
    recs = []
    for f in sorted(glob.glob(os.path.join(a.out_dir, "_done", "*.json"))):
        recs += json.load(open(f))
    os.makedirs(os.path.dirname(a.out_jsonl), exist_ok=True)
    with open(a.out_jsonl + ".tmp", "w") as g:
        for r in recs:
            g.write(json.dumps(r) + "\n")
    os.replace(a.out_jsonl + ".tmp", a.out_jsonl)
    print(f"[omniworld] DONE records {len(recs)} frames {sum(r['num_frames'] for r in recs)} -> {a.out_jsonl}",
          flush=True)


if __name__ == "__main__":
    main()
