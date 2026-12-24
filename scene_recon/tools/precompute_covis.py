#!/usr/bin/env python3
"""Offline per-record co-visibility graphs for the v12 co-visibility window sampler
(SAMPLING field p_covis in scene_recon/dataset_scene_recon.py).

One output per record (= scene): <out_dir>/<scene>.covis.npz with
    ov    (N,N) float16  symmetric overlap in [0,1], diag 1, 0 = unknown / none
    rot   (N,N) uint8    relative rotation angle(R_a R_b^T) in degrees (rounded)
    keys  (N,)  str      record frame keys (frame["frame"], else frame["image"]); rows may be a
                         subset of the record frames (the loader aligns by key)
    kind  str            "depth" | "track" | "megadepth"
    meta  str            JSON: mode, parameters, timings
The dataset finds it via the record field "covis" or the sampling field covis_dir
("<covis_dir>/<scene>.covis.npz"), so the training jsonl does not have to change.

Modes
  depth      GT-depth reprojection:
             sample <= --max_pts valid pixels of frame a on a low-res grid (--grid_w columns), lift with
             a's depth + pose, project into every b: visible if in front, inside b's image and
             (b has no depth there | |z_b - D_b| / z_b < --depth_test | z_b < D_b). ov(a->b) = visible
             fraction; ov = (a->b + b->a) / 2.
  track      COLMAP SfM tracks: |P_a & P_b| / min(|P_a|, |P_b|) over 3D points that project inside the
             record's (pinhole) training image with the record pose (v12 plan 3.3: fisheye SfM sees more
             than the crop). Thresholds to use in the sampler: covis_lo 0.01-0.02, covis_frac 0.5.
  megadepth  import the D2-Net / LoFTR MegaDepth `scene_info` npz: `overlap_matrix` (D2-Net, -1 =
             no info -> 0; symmetrised with min) or `pair_infos` ([((i, j), overlap, ...)], LoFTR);
             rows are matched to record frames by image basename; rotations from `poses` (w2c 4x4).

Parallel over records (--workers), resumable (existing outputs are skipped; atomic writes),
nice-friendly (--nice, one BLAS thread per worker). Truncated jsonl lines (a *.partial file being
appended) are skipped.

usage
  python3 precompute_covis.py --jsonl a.jsonl [b.jsonl.partial ...] --out_dir DIR --mode depth \\
      [--grid_w 110 --max_pts 512 --pair_budget 200000 --depth_test 0.10] [--workers 8] [--limit N] [--scenes s1,s2]
  python3 precompute_covis.py ... --mode track --colmap_tpl /x/{scene}/dslr/colmap \\
      [--colmap_tar_tpl /data/scannetppv2/tars/{scene}.tar --tar_member {scene}/dslr/colmap]
  python3 precompute_covis.py ... --mode megadepth --scene_info_tpl /x/scene_info/{scene}.npz
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
import zlib
from multiprocessing import Pool

import numpy as np

_NPZ_REF = "::"


# ---------------------------------------------------------------------------- records
def read_records(paths, sources=None, scenes=None):
    """Records of the given jsonl(s), first record per scene; truncated lines skipped."""
    out, seen, bad = [], set(), 0
    for p in paths:
        root = os.path.dirname(os.path.abspath(p))
        with open(p) as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    bad += 1
                    continue
                if sources and rec.get("source") not in sources:
                    continue
                sc = str(rec.get("scene"))
                if scenes and sc not in scenes or sc in seen:
                    continue
                seen.add(sc)
                rec["_data_root"] = root
                out.append(rec)
    return out, bad


def frame_key(fr):
    return str(fr.get("frame") or fr.get("image") or "")


def out_path(out_dir, scene):
    return os.path.join(out_dir, str(scene).replace("/", "_") + ".covis.npz")


def save_out(path, ov, rot, keys, kind, meta):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, ov=ov.astype(np.float16), rot=rot.astype(np.uint8),
                 keys=np.array(keys, dtype=str), kind=np.array(kind), meta=np.array(json.dumps(meta)))
    os.replace(tmp, path)


def rot_deg_matrix(w2c):
    R = np.asarray(w2c, dtype=np.float64)[:, :3, :3]
    tr = np.einsum("aij,bij->ab", R, R)
    return np.clip(np.rint(np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))), 0, 180).astype(np.uint8)


# ---------------------------------------------------------------------------- depth
_NPZ_DEPTH = {}


def load_depth(fr, data_root):
    """(depth_m float32 (H,W), K 3x3 scaled to the depth resolution), dataset semantics.
    npz refs ("<npz>::depth_mm::<i>") are read here (whole member once per record, without
    touching rgb); every other format goes through the dataset loader."""
    dp = fr["depth_path"]
    if isinstance(dp, str) and _NPZ_REF in dp and dp.split(_NPZ_REF)[0].endswith(".npz") \
            and not fr.get("depth_format"):
        path, key, i = dp.split(_NPZ_REF)
        ck = (path, key)
        if ck not in _NPZ_DEPTH:
            _NPZ_DEPTH.clear()
            for t in range(4):
                try:
                    with np.load(path, allow_pickle=False) as z:
                        _NPZ_DEPTH[ck] = z[key]
                    break
                except Exception:
                    if t == 3:
                        raise
                    time.sleep(1.0 + t)
        d = _NPZ_DEPTH[ck][int(i)].astype(np.float32) / float(fr.get("depth_scale", 1000.0))
        fx, fy, cx, cy = fr["intrinsics"]
        dh, dw = d.shape
        sx, sy = dw / float(fr.get("width", dw)), dh / float(fr.get("height", dh))
        return d, np.array([[fx * sx, 0, cx * sx], [0, fy * sy, cy * sy], [0, 0, 1]])
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # scene_recon/
    from dataset_scene_recon import _load_frame_depth   # heavy import (torch); only for other formats
    return _load_frame_depth(fr, data_root)


def lowres(d, K, grid_w):
    s = max(1, int(round(d.shape[1] / float(grid_w))))
    o = s // 2
    dl = d[o::s, o::s].astype(np.float32)
    dl[~np.isfinite(dl) | (dl <= 1e-3) | (dl > 1e3)] = 0.0
    Kl = np.array([[K[0, 0] / s, 0, (K[0, 2] - o) / s], [0, K[1, 1] / s, (K[1, 2] - o) / s], [0, 0, 1]])
    return dl, Kl


def covis_depth(rec, a):
    fr = rec["frames"]
    if a.frame_stride > 1:
        fr = fr[::a.frame_stride]
    N = len(fr)
    t0 = time.time()
    Ds, Ks = [], []
    for f in fr:
        d, K = load_depth(f, rec["_data_root"])
        dl, Kl = lowres(d, K, a.grid_w)
        Ds.append(dl)
        Ks.append(Kl)
    _NPZ_DEPTH.clear()
    t_load = time.time() - t0
    shapes = {D.shape for D in Ds}
    if len(shapes) != 1:
        raise ValueError(f"mixed depth shapes {shapes}")
    GH, GW = Ds[0].shape
    E = np.asarray([f["extrinsics_w2c"] for f in fr], dtype=np.float64)[:, :3, :4]
    R = E[:, :, :3].astype(np.float32)
    t = E[:, :, 3].astype(np.float32)
    Kst = np.stack(Ks).astype(np.float32)
    Dst = np.stack(Ds)
    vg, ug = np.mgrid[0:GH, 0:GW]
    rng = np.random.default_rng(zlib.crc32(str(rec.get("scene")).encode()))
    # points per source frame: cost ~ N^2 * M, so cap N * M at --pair_budget (>= 128 points)
    max_pts = int(min(a.max_pts, max(128, a.pair_budget // max(N, 1)))) if a.pair_budget else a.max_pts
    C = np.zeros((N, N), np.float32)
    ar = np.arange(N)[:, None]
    for i in range(N):
        z = Ds[i]
        ok = np.flatnonzero(z.ravel() > 0)
        if ok.size < 10:
            continue
        if ok.size > max_pts:
            ok = rng.choice(ok, max_pts, replace=False)
        zz = z.ravel()[ok]
        uu, vv = ug.ravel()[ok], vg.ravel()[ok]
        Ki = Ks[i]
        Xc = np.stack([(uu - Ki[0, 2]) / Ki[0, 0] * zz, (vv - Ki[1, 2]) / Ki[1, 1] * zz, zz]).astype(np.float32)
        Xw = R[i].T @ (Xc - t[i][:, None])                          # (3,M)
        Xb = np.matmul(R, Xw) + t[:, :, None]                        # (N,3,M)
        zb = Xb[:, 2]
        front = zb > 1e-3
        zs = np.where(front, zb, 1.0)
        ub = np.rint(Kst[:, 0, 0, None] * Xb[:, 0] / zs + Kst[:, 0, 2, None])
        vb = np.rint(Kst[:, 1, 1, None] * Xb[:, 1] / zs + Kst[:, 1, 2, None])
        inside = front & (ub >= 0) & (ub < GW) & (vb >= 0) & (vb < GH)
        ui = np.clip(ub, 0, GW - 1).astype(np.int64)
        vi = np.clip(vb, 0, GH - 1).astype(np.int64)
        Db = Dst[ar, vi, ui]
        vis = inside & ((Db <= 1e-3) | (np.abs(Db - zb) < a.depth_test * np.maximum(zb, 1e-3)) | (zb < Db))
        C[i] = vis.mean(1)
    ov = 0.5 * (C + C.T)
    np.fill_diagonal(ov, 1.0)
    meta = dict(grid=[GW, GH], max_pts=max_pts, depth_test=a.depth_test, frame_stride=a.frame_stride,
                hole=float(np.mean(Dst <= 0)), t_load=round(t_load, 2), t_cov=round(time.time() - t0 - t_load, 2))
    return ov, rot_deg_matrix(E), [frame_key(f) for f in fr], meta


# ---------------------------------------------------------------------------- track
def _qvec2R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def read_colmap_images(path):
    """{image name: point3D ids (unique, >= 0)} from a COLMAP images.txt."""
    lines = [l for l in open(path) if not l.startswith("#")]
    out = {}
    for i in range(0, len(lines) - 1, 2):
        e = lines[i].split()
        if len(e) < 10:
            continue
        p = np.array(lines[i + 1].split(), dtype=np.float64).reshape(-1, 3)[:, 2].astype(np.int64)
        out[e[9]] = np.unique(p[p >= 0])
    return out


def read_colmap_points(path):
    ids, xyz = [], []
    for l in open(path):
        if l.startswith("#") or not l.strip():
            continue
        e = l.split(" ", 4)
        ids.append(int(e[0]))
        xyz.append((float(e[1]), float(e[2]), float(e[3])))
    ids = np.array(ids, np.int64)
    xyz = np.array(xyz, np.float64).reshape(-1, 3)
    o = np.argsort(ids)
    return ids[o], xyz[o]


def match_name(key, names):
    """record frame key -> COLMAP / scene_info image name (exact, '<prefix>_<name>', basename)."""
    if key in names:
        return key
    b = os.path.basename(key.split(_NPZ_REF)[0]) if _NPZ_REF in key else os.path.basename(key)
    if b in names:
        return b
    if "_" in b and b.split("_", 1)[1] in names:
        return b.split("_", 1)[1]
    return None


def overlap_from_sets(pids):
    from scipy.sparse import csr_matrix
    allp = np.unique(np.concatenate(pids)) if pids else np.zeros(0, np.int64)
    rows = np.concatenate([np.full(len(p), i) for i, p in enumerate(pids)])
    cols = np.searchsorted(allp, np.concatenate(pids))
    A = csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(pids), len(allp)))
    inter = (A @ A.T).toarray()
    n = np.array([len(p) for p in pids], np.float64)
    ov = inter / np.maximum(np.minimum(n[:, None], n[None, :]), 1)
    np.fill_diagonal(ov, 1.0)
    return ov


def colmap_dir_for(rec, a, tmp):
    sc = str(rec["scene"])
    if a.colmap_tpl:
        d = a.colmap_tpl.format(scene=sc)
        if os.path.exists(os.path.join(d, "images.txt")):
            return d
    if a.colmap_tar_tpl:
        member = a.tar_member.format(scene=sc)
        subprocess.run(["tar", "xf", a.colmap_tar_tpl.format(scene=sc), "-C", tmp,
                        f"{member}/images.txt", f"{member}/points3D.txt"], check=True)
        return os.path.join(tmp, member)
    raise FileNotFoundError(f"no COLMAP model for {sc}")


def covis_track(rec, a):
    t0 = time.time()
    tmp = tempfile.mkdtemp(prefix="covis_", dir=a.tmp_root)
    try:
        d = colmap_dir_for(rec, a, tmp)
        ims = read_colmap_images(os.path.join(d, "images.txt"))
        ids, xyz = read_colmap_points(os.path.join(d, "points3D.txt"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    keys, pids, w2cs = [], [], []
    for f in rec["frames"]:
        nm = match_name(frame_key(f), ims) or match_name(str(f.get("image", "")), ims)
        if nm is None:
            continue
        pid = ims[nm]
        k = np.clip(np.searchsorted(ids, pid), 0, max(len(ids) - 1, 0))
        m = ids[k] == pid if len(ids) else np.zeros(len(pid), bool)
        E = np.asarray(f["extrinsics_w2c"], np.float64)[:3]
        X = xyz[k[m]] @ E[:, :3].T + E[:, 3]
        fx, fy, cx, cy = f["intrinsics"]
        W, H = float(f.get("width", 2 * cx)), float(f.get("height", 2 * cy))
        z = X[:, 2]
        zs = np.where(z > 0.05, z, 1.0)
        u, v = fx * X[:, 0] / zs + cx, fy * X[:, 1] / zs + cy
        inside = (z > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        keys.append(frame_key(f))
        pids.append(pid[m][inside])
        w2cs.append(E)
    if len(keys) < 2:
        raise ValueError("fewer than 2 record frames matched the COLMAP model")
    ov = overlap_from_sets(pids)
    meta = dict(n_matched=len(keys), n_record=len(rec["frames"]),
                pts_med=float(np.median([len(p) for p in pids])), t=round(time.time() - t0, 2))
    return ov, rot_deg_matrix(w2cs), keys, meta


# ---------------------------------------------------------------------------- megadepth
def covis_megadepth(rec, a):
    """D2-Net / LoFTR MegaDepth scene_info -> record-aligned overlap. Record frames are matched by
    image basename; poses (w2c) come from the record if present, else scene_info `poses`."""
    t0 = time.time()
    si = np.load(a.scene_info_tpl.format(scene=str(rec["scene"])), allow_pickle=True)
    paths = list(si["image_paths"])
    n = len(paths)
    if "overlap_matrix" in si.files:
        O = np.asarray(si["overlap_matrix"], np.float64)
        O = np.where(np.isfinite(O) & (O >= 0), O, 0.0)
        O = np.minimum(O, O.T)                    # D2-Net matrix is per-direction; be conservative
        fmt = "d2net"
    elif "pair_infos" in si.files:
        O = np.zeros((n, n))
        for pi in si["pair_infos"]:
            (i, j), ov = pi[0], float(pi[1])
            O[i, j] = O[j, i] = max(O[i, j], ov)
        fmt = "loftr"
    else:
        raise KeyError(f"scene_info has neither overlap_matrix nor pair_infos: {si.files}")
    names = {os.path.basename(str(p)): i for i, p in enumerate(paths) if p is not None and str(p) != "None"}
    poses = si["poses"] if "poses" in si.files else None
    rows, keys, w2cs = [], [], []
    for f in rec["frames"]:
        nm = match_name(frame_key(f), names) or match_name(str(f.get("image", "")), names)
        if nm is None:
            continue
        i = names[nm]
        rows.append(i)
        keys.append(frame_key(f))
        if "extrinsics_w2c" in f:
            w2cs.append(np.asarray(f["extrinsics_w2c"], np.float64)[:3])
        elif poses is not None and poses[i] is not None:
            w2cs.append(np.asarray(poses[i], np.float64)[:3])
        else:
            w2cs.append(np.eye(4)[:3])
    if len(rows) < 2:
        raise ValueError("fewer than 2 record frames matched scene_info image_paths")
    r = np.array(rows)
    ov = O[np.ix_(r, r)]
    np.fill_diagonal(ov, 1.0)
    return ov, rot_deg_matrix(w2cs), keys, dict(format=fmt, n_matched=len(rows), t=round(time.time() - t0, 2))


MODES = {"depth": covis_depth, "track": covis_track, "megadepth": covis_megadepth}


def work(job):
    rec, a = job
    op =out_path(a.out_dir, rec["scene"])
    if os.path.exists(op) and not a.overwrite:
        return dict(scene=rec["scene"], status="skip")
    t0 = time.time()
    try:
        ov, rot, keys, meta = MODES[a.mode](rec, a)
        meta.update(mode=a.mode, n=len(keys), sec=round(time.time() - t0, 2),
                    created=time.strftime("%Y-%m-%dT%H:%M:%S"))
        save_out(op, ov, rot, keys, a.mode, meta)
        q = ov[np.triu_indices(len(keys), 1)]
        return dict(scene=rec["scene"], status="ok", n=len(keys), sec=meta["sec"],
                    covis02=float(np.mean(q >= 0.2)) if q.size else None)
    except Exception as e:
        return dict(scene=rec["scene"], status="error", err=f"{type(e).__name__}: {e}"[:300],
                    sec=round(time.time() - t0, 2))


def _init_worker(niceness):
    if niceness:
        try:
            os.nice(niceness)
        except OSError:
            pass


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jsonl", nargs="+", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--mode", choices=sorted(MODES), default="depth")
    p.add_argument("--sources", default="", help="comma list of record sources to keep (default all)")
    p.add_argument("--scenes", default="", help="comma list of scenes (default all)")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--nice", type=int, default=19)
    p.add_argument("--overwrite", action="store_true")
    # depth
    p.add_argument("--grid_w", type=int, default=110, help="low-res depth grid width (438-px depth -> stride 4)")
    p.add_argument("--max_pts", type=int, default=512, help="sampled valid pixels per source frame")
    p.add_argument("--pair_budget", type=int, default=200000,
                   help="cap N * points-per-frame (keeps big scenes ~linear in N); 0 = off")
    p.add_argument("--depth_test", type=float, default=0.10)
    p.add_argument("--frame_stride", type=int, default=1, help="keep every k-th record frame (rows = subset)")
    # track
    p.add_argument("--colmap_tpl", default="")
    p.add_argument("--colmap_tar_tpl", default="")
    p.add_argument("--tar_member", default="{scene}/dslr/colmap")
    p.add_argument("--tmp_root", default=None)
    # megadepth
    p.add_argument("--scene_info_tpl", default="")
    a = p.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    recs, bad = read_records(a.jsonl, set(filter(None, a.sources.split(","))),
                             set(filter(None, a.scenes.split(","))))
    if a.limit:
        recs = recs[:a.limit]
    todo = [r for r in recs if a.overwrite or not os.path.exists(out_path(a.out_dir, r["scene"]))]
    print(f"[precompute_covis] mode={a.mode} records={len(recs)} (truncated lines skipped {bad}) "
          f"todo={len(todo)} workers={a.workers} out={a.out_dir}", flush=True)
    log = open(os.path.join(a.out_dir, "_precompute_log.jsonl"), "a")
    t0, done, nerr = time.time(), 0, 0
    jobs = [(r, a) for r in todo]
    it = (Pool(a.workers, _init_worker, (a.nice,)).imap_unordered(work, jobs) if a.workers > 1
          else map(work, jobs))
    if a.workers <= 1:
        _init_worker(a.nice)
    for res in it:
        done += 1
        nerr += res["status"] == "error"
        log.write(json.dumps(res) + "\n")
        log.flush()
        el = time.time() - t0
        print(f"[{done}/{len(todo)}] {res['scene']} {res['status']} n={res.get('n')} "
              f"sec={res.get('sec')} covis02={res.get('covis02')} {res.get('err', '')} | "
              f"elapsed {el / 60:.1f} min, ETA {el / done * (len(todo) - done) / 60:.1f} min", flush=True)
    print(f"[precompute_covis] done {done} (errors {nerr}) in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0 if nerr == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
