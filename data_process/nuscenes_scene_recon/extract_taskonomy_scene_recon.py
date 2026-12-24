#!/usr/bin/env python
"""
Taskonomy tiny (EPFL, 34 buildings: <b>_{rgb,depth_zbuffer,point_info}.tar, 366,784 views) -> uspace
scene_recon npz + jsonl (source "taskonomy"). Gibson building scans rendered at 512x512 from a few fixed camera
positions per building (22 in allensville, 118 in klickitat); each position renders ~100+ views, each view fixating
one sampled 3D point, and every point is seen from ~5-6 positions. Real-scan textures, mesh-rendered metric depth.

Inputs (checked on allensville point 12 views 0/2):
  point_info json: camera_location (world, z up); camera_rotation_final = Blender XYZ Euler of cam->world
    (R = Rz Ry Rx, camera looks along -Z, +Y up): the fixated point_location maps to (0, 0, -camera_distance) in
    camera axes exactly; field_of_view_rads varies per view (p10/50/90 ~49/61/73 deg); resolution 512.
  depth_zbuffer png: uint16 z-depth in 1/512 m (centre pixel / 512 = camera_distance to 1 mm); 65535 = no mesh
    (1-4 % of pixels).
Conversion:
  * c2w_cv = [R diag(1,-1,-1) | camera_location]; w2c = its inverse.
  * K: f = (W/2) / tan(fov/2), cx = (W-1)/2, cy = (H-1)/2 (OpenCV pixel centres; Blender principal point = centre).
  * depth -> uint16 mm (depth_scale 1000); 65535 or > 65.535 m -> 0. Metric.
  * records: one per (building, room), a point going whole to the room of most of its views ("room" is per view);
    frames ordered point by point (all views of a point together, by view_id;
    points chained by greedy nearest neighbour of point_location), so index windows hold overlapping wide-baseline
    views. Rooms with > --max_frames views are cut at point boundaries into consecutive chunks; a short tail chunk
    is merged into the previous one; records < --min_frames views are dropped.
  * rgb re-encoded as JPEG; every record is split "train" (make_splits_v14.py holds out by group key).
Unreadable views (a few corrupt source PNGs) are dropped and counted.
Resumable per building (out_dir/_done/<b>.json, --redo b1,b2 rebuilds); the jsonl is rebuilt from all _done files.
Usage: python3 extract_taskonomy_scene_recon.py --raw 3DR/Taskonomy/raw --out_dir data/Taskonomy/uspace_v14 \
           --out_jsonl <P>/taskonomy_split/scene_recon_taskonomy_all.jsonl --num_workers 12 [--buildings a,b]
"""
import argparse, collections, glob, json, os, tarfile, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

from extract_megadepth_scene_recon import save_npz  # noqa: E402

cv2.setNumThreads(1)
PROMPT = ("These are multi-view images of an indoor scene taken from several camera positions. "
          "Estimate the metric depth of every pixel and the camera pose of each frame.")
SOLUTION = "OK, I will reconstruct the scene from these frames."
DSCALE = 1000.0
FLIP = np.diag([1.0, -1.0, -1.0])


def euler_xyz(rx, ry, rz):
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    X = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Z @ Y @ X


def stem_of(name):
    """rgb/point_107_view_4_domain_rgb.png -> point_107_view_4"""
    return os.path.basename(name).split("_domain_")[0]


def chain_points(locs):
    """Greedy nearest-neighbour chain over point locations (n x 3), starting at the lowest x+y."""
    n = len(locs)
    left = np.ones(n, bool)
    cur = int(np.argmin(locs[:, 0] + locs[:, 1]))
    order = [cur]
    left[cur] = False
    for _ in range(n - 1):
        d = np.linalg.norm(locs - locs[cur], axis=1)
        d[~left] = np.inf
        cur = int(np.argmin(d))
        order.append(cur)
        left[cur] = False
    return order


def plan_records(infos, max_frames, min_frames):
    """-> list of (room, chunk index, [stems]) in chained point order."""
    views = collections.defaultdict(list)
    for s, d in infos.items():
        views[d["point_uuid"]].append(s)
    rooms = collections.defaultdict(dict)  # a point goes whole to the room of most of its views ("room" is per view)
    for pu, ss in views.items():
        room = collections.Counter(infos[s]["room"] for s in ss).most_common(1)[0][0]
        rooms[room][pu] = ss
    out = []
    for room in sorted(rooms):
        pts = rooms[room]
        keys = sorted(pts)
        locs = np.array([infos[pts[k][0]]["point_location"] for k in keys], np.float64)
        chunks, cur = [], []
        for i in chain_points(locs):
            g = sorted(pts[keys[i]], key=lambda s: infos[s]["view_id"])
            if cur and len(cur) + len(g) > max_frames:
                chunks.append(cur)
                cur = []
            cur += g
        if cur:
            if chunks and len(cur) < min_frames:
                chunks[-1] += cur
            else:
                chunks.append(cur)
        out += [(room, ci, c) for ci, c in enumerate(chunks) if len(c) >= min_frames]
    return out


def index_tar(path, want_ext):
    tf = tarfile.open(path, "r:")
    return tf, {stem_of(m.name): m for m in tf.getmembers() if m.isfile() and m.name.endswith(want_ext)}


def build_building(args):
    b, raw, out_dir, jpeg_q, max_frames, min_frames, redo = args
    done = os.path.join(out_dir, "_done", b + ".json")
    if os.path.exists(done) and not redo:
        return b, "skip", json.load(open(done))
    t0 = time.time()
    with tarfile.open(os.path.join(raw, f"{b}_point_info.tar"), "r:") as tp:
        infos = {stem_of(m.name): json.load(tp.extractfile(m)) for m in tp if m.isfile() and m.name.endswith(".json")}
    trgb, mrgb = index_tar(os.path.join(raw, f"{b}_rgb.tar"), ".png")
    tdep, mdep = index_tar(os.path.join(raw, f"{b}_depth_zbuffer.tar"), ".png")
    nmiss = sum(1 for s in infos if s not in mrgb or s not in mdep)
    infos = {s: d for s, d in infos.items() if s in mrgb and s in mdep}
    recs, nbad, nskip = [], 0, 0
    for room, ci, stems in plan_records(infos, max_frames, min_frames):
        key = f"taskonomy_{b}_{room[:10]}_c{ci:02d}"
        try:
            good = []
            rgbl = []
            dm, w2c, Ks, hw = [], [], [], None
            for s in stems:
                d = infos[s]
                img = cv2.imdecode(np.frombuffer(trgb.extractfile(mrgb[s]).read(), np.uint8), cv2.IMREAD_COLOR)
                dp = cv2.imdecode(np.frombuffer(tdep.extractfile(mdep[s]).read(), np.uint8), cv2.IMREAD_UNCHANGED)
                if img is None or dp is None or dp.shape != img.shape[:2] or dp.dtype != np.uint16:
                    nskip += 1  # a few source PNGs are corrupt (libpng CRC / filter errors): drop the view
                    print(f"[taskonomy] {key} skip unreadable view {s}", flush=True)
                    continue
                H, W = img.shape[:2]
                if hw is None:
                    hw = (H, W)
                elif hw != (H, W):
                    raise ValueError(f"size {s}: {(H, W)} vs {hw}")
                q = np.round(dp.astype(np.float64) * (DSCALE / 512.0))
                dm.append(np.where((dp < 65535) & (q > 0) & (q <= 65535), q, 0).astype(np.uint16))
                c2w = np.eye(4)
                c2w[:3, :3] = euler_xyz(*d["camera_rotation_final"]) @ FLIP
                c2w[:3, 3] = d["camera_location"]
                w2c.append(np.linalg.inv(c2w)[:3].astype(np.float32))
                f = 0.5 * W / np.tan(0.5 * float(d["field_of_view_rads"]))
                Ks.append([f, f, (W - 1) / 2.0, (H - 1) / 2.0])  # square pixels, 512x512
                ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
                if not ok:
                    raise ValueError(f"jpeg {s}")
                rgbl.append(enc.reshape(-1))
                good.append(s)
            stems = good
            T = len(stems)
            if T < min_frames:
                nbad += 1
                continue
            rgbo = np.empty(T, dtype=object)
            for t in range(T):
                rgbo[t] = rgbl[t]
            H, W = hw
            npz_path = os.path.join(out_dir, f"{key}.npz")
            tmp = npz_path + ".tmp.npz"
            save_npz(tmp, dict(rgb_jpeg=rgbo, depth_mm=np.stack(dm), w2c=np.stack(w2c),
                               intrinsics=np.array(Ks, np.float32), depth_hw=np.array([H, W], np.int32),
                               frame_names=np.array(stems)))
            os.replace(tmp, npz_path)
            fr = [{"image": f"{npz_path}::rgb_jpeg::{k}", "depth_path": f"{npz_path}::depth_mm::{k}",
                   "depth_scale": DSCALE, "width": W, "height": H,
                   "intrinsics": [round(float(x), 4) for x in Ks[k]],
                   "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2c[k]],
                   "frame": stems[k], "point": int(infos[stems[k]]["point_uuid"]),
                   "camera": infos[stems[k]]["camera_uuid"][:12]} for k in range(T)]
            recs.append({"scene": key, "source": "taskonomy", "building": b, "room": room, "chunk": ci,
                         "num_frames": T, "num_cameras": len({x["camera"] for x in fr}),
                         "npz": npz_path, "is_metric": True, "split": "train",
                         "prompt": PROMPT, "solution": SOLUTION, "frames": fr})
        except Exception:  # noqa: BLE001
            nbad += 1
            print(f"[taskonomy] {key} FAILED\n{traceback.format_exc()}", flush=True)
    trgb.close()
    tdep.close()
    os.makedirs(os.path.dirname(done), exist_ok=True)
    json.dump(recs, open(done + ".tmp", "w"))
    os.replace(done + ".tmp", done)
    nf = sum(r["num_frames"] for r in recs)
    return b, f"ok:{len(recs)} frames:{nf} bad:{nbad} missing_views:{nmiss} unreadable_views:{nskip} {time.time() - t0:.0f}s", recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--num_workers", type=int, default=12)
    ap.add_argument("--jpeg_q", type=int, default=95)
    ap.add_argument("--max_frames", type=int, default=192)
    ap.add_argument("--min_frames", type=int, default=8)
    ap.add_argument("--buildings", default="", help="comma list (default: every building with all 3 tars)")
    ap.add_argument("--redo", default="", help="comma list of buildings to rebuild even if _done exists")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    have = collections.defaultdict(set)
    for p in glob.glob(os.path.join(a.raw, "*.tar")):  # finished downloads only (no .part)
        b, dom = os.path.basename(p)[:-4].split("_", 1)
        have[b].add(dom)
    blds = [b for b in have if have[b] >= {"rgb", "depth_zbuffer", "point_info"}]
    if a.buildings:
        blds = [b for b in a.buildings.split(",") if b in blds]
    blds.sort(key=lambda b: -os.path.getsize(os.path.join(a.raw, f"{b}_rgb.tar")))  # big buildings first
    print(f"[taskonomy] {len(blds)} buildings -> {a.out_dir}", flush=True)
    with ProcessPoolExecutor(a.num_workers) as ex:
        redo = set(a.redo.split(",")) if a.redo else set()
        futs = [ex.submit(build_building, (b, a.raw, a.out_dir, a.jpeg_q, a.max_frames, a.min_frames, b in redo))
                for b in blds]
        for k, fu in enumerate(as_completed(futs), 1):
            b, st, _ = fu.result()
            print(f"[taskonomy] {k}/{len(blds)} {b} {st}", flush=True)
    recs = []
    for f in sorted(glob.glob(os.path.join(a.out_dir, "_done", "*.json"))):
        recs += json.load(open(f))
    os.makedirs(os.path.dirname(a.out_jsonl), exist_ok=True)
    with open(a.out_jsonl + ".tmp", "w") as g:
        for r in recs:
            g.write(json.dumps(r) + "\n")
    os.replace(a.out_jsonl + ".tmp", a.out_jsonl)
    print(f"[taskonomy] DONE records {len(recs)} frames {sum(r['num_frames'] for r in recs)} -> {a.out_jsonl}",
          flush=True)


if __name__ == "__main__":
    main()
