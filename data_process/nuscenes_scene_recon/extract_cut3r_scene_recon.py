#!/usr/bin/env python
"""
Extract scene_recon.jsonl lists from the CUT3R-preprocessed HF releases (yslan/3dscene_*), data expansion
: Spring (Sintel-like Blender film, 960x540), ASE (Aria Synthetic Environments, indoor 512x512) and
ARKitScenes highres / lowres (real indoor, iPad). One tar per sequence under data/<DS>/raw (or cut3r/<res>/<split>).

KEY DESIGN:
  * Step 1 untars each sequence once into <out_root>/<seq>/ (marker .untar_ok; Spring skips flow_*), then frames
    are referenced IN PLACE.
  * Conventions are CUT3R's loaders (CUT3R src/dust3r/datasets): poses are cam-to-world
    OpenCV; we store the inverse as extrinsics_w2c (3,4) with R re-orthonormalised.
        spring : rgb/NNNN.png, depth/NNNN.npy float meters (inf = invalid, loader .npy path, sanitize drops it),
                 cam/NNNN.safetensor {intrinsics 3x3, pose 4x4 c2w}
        ase    : color/NNNNNNN.jpg, depth/NNNNNNN.png uint16 mm, pose/NNNNNNN.txt 4x4 c2w,
                 intrinsic/intrinsic_color.txt 4x4. ASE depth is distance ALONG THE RAY, not z: Q0 on 6 pilot
                 records was 0.39-0.61 as given and 0.985-0.999 after z = r / |K^-1 [u v 1]|, so we write
                 depth_z/NNNNNNN.png (uint16 mm, pixel centres at integer u,v like the intrinsics) and use that.
        arkit_highres : vga_wide/<vid>_<ts>.jpg + highres_depth/<vid>_<ts>.png uint16 mm (portrait 480x640),
                 scene_metadata.npz {images, intrinsics (w,h,fx,fy,cx,cy), trajectories c2w}
        arkit_lowres  : same with lowres_depth/ and new_scene_metadata.npz (CUT3R's choice)
        unreal4k : <scene>/<cam 0|1>/NNNNN_rgb.png (682x384), NNNNN_depth.npy float32 metres, NNNNN.npz
                 {intrinsics 3x3, cam2world 4x4} (cams 0/1 = rectified stereo pair, baseline 0.5 m).
                 Only the left camera (0) is used (like flyingindoors); one sequence per scene.
                 cam2world rotations have det -1 (Unreal left-handed world; geometry is consistent with the plain
                 inverse: L/R agreement 0.98, adjacent 0.94), so the WORLD is mirrored, c2w <- diag(1,-1,1,1) c2w
                 (same for every frame: relative poses and depth unchanged, rotations proper). Without it _orth
                 flips an axis per frame and Q0 consistency is ~0.03.
  * ARKitScenes: video ids in eval_blocklist_v1.json (union.ids.arkit_video, visit-expanded: VSI / OST /
    MindCube / Stream3D) and ids already in our CA-1M lists (--skip_ids; CA-1M has laser-scan depth) are dropped.
  * Records: frames in order, every `stride`-th, split into chunks of <= `chunk` frames (>= min_frames each).
  * is_metric True for all four (CUT3R treats them as metric); verified by the Q0 reprojection scan.
"""
import argparse
import glob
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

SOLUTION = "OK, I will reconstruct the scene from these frames."
PROMPTS = {
    "spring": "These are consecutive frames from an animated film shot. Estimate the metric depth of every pixel "
              "and the camera pose of each frame.",
    "ase": "These are consecutive frames from a camera moving through an indoor scene. Estimate the metric depth of "
           "every pixel and the camera pose of each frame.",
    "unreal4k": "These are consecutive frames from a camera moving through a rendered scene. Estimate the metric "
                "depth of every pixel and the camera pose of each frame.",
    "arkit": "These are consecutive frames from a handheld camera moving through an indoor scene. Estimate the "
             "metric depth of every pixel and the camera pose of each frame.",
}
SOURCE = {"spring": "spring", "ase": "ase", "arkit_highres": "arkitscenes", "arkit_lowres": "arkitscenes",
          "unreal4k": "unreal4k"}


def _orth(R):
    u, _, vt = np.linalg.svd(R)
    Rn = u @ vt
    if np.linalg.det(Rn) < 0:
        u[:, -1] *= -1
        Rn = u @ vt
    return Rn


def _w2c(c2w):
    c2w = np.asarray(c2w, np.float64)
    R = _orth(c2w[:3, :3])
    t = c2w[:3, 3]
    return np.concatenate([R.T, (-R.T @ t)[:, None]], 1)


def untar(args):
    tar, out_root, excl = args
    seq = os.path.basename(tar)[:-4]
    mark = os.path.join(out_root, seq, ".untar_ok")
    if os.path.exists(mark):
        return seq, "skip"
    cmd = ["tar", "xf", tar, "-C", out_root] + [f"--exclude={e}" for e in excl]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return seq, f"fail:{r.stderr.strip()[:120]}"
    open(mark, "w").close()
    return seq, "ok"


def _frame(img, dep, w, h, K, c2w, name, depth_scale=None):
    fr = {"image": img, "depth_path": dep, "width": int(w), "height": int(h),
          "intrinsics": [round(float(K[0]), 4), round(float(K[1]), 4), round(float(K[2]), 4), round(float(K[3]), 4)],
          "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in _w2c(c2w)], "frame": name}
    if depth_scale is not None:
        fr["depth_scale"] = depth_scale
    return fr


def frames_spring(d):
    from safetensors.numpy import load_file
    out = []
    names = sorted(f[:-4] for f in os.listdir(os.path.join(d, "rgb")) if f.endswith(".png"))
    h, w = cv2.imread(os.path.join(d, "rgb", names[0] + ".png")).shape[:2] if names else (0, 0)
    for b in names:
        dp, cp = os.path.join(d, "depth", b + ".npy"), os.path.join(d, "cam", b + ".safetensor")
        if not (os.path.exists(dp) and os.path.exists(cp)):
            continue
        c = load_file(cp)
        K, P = c["intrinsics"], c["pose"]
        if not (np.isfinite(K).all() and np.isfinite(P).all()):
            continue
        out.append(_frame(os.path.join(d, "rgb", b + ".png"), dp, w, h, (K[0, 0], K[1, 1], K[0, 2], K[1, 2]), P, b))
    return out


def _ase_ray_to_z(src, dst, K):
    if os.path.exists(dst):
        return True
    r = cv2.imread(src, cv2.IMREAD_UNCHANGED)
    if r is None:
        return False
    h, w = r.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    n = np.sqrt(((u - K[2]) / K[0]) ** 2 + ((v - K[3]) / K[1]) ** 2 + 1.0)
    z = np.round(r.astype(np.float64) / n).astype(np.uint16)  # 0 stays 0
    tmp = dst[:-4] + ".tmp.png"
    cv2.imwrite(tmp, z)
    os.replace(tmp, dst)
    return True


def frames_ase(d):
    Kf = np.loadtxt(os.path.join(d, "intrinsic", "intrinsic_color.txt"))
    K = (Kf[0, 0], Kf[1, 1], Kf[0, 2], Kf[1, 2])
    names = sorted(f[:-4] for f in os.listdir(os.path.join(d, "color")) if f.endswith(".jpg"))
    h, w = cv2.imread(os.path.join(d, "color", names[0] + ".jpg")).shape[:2] if names else (0, 0)
    os.makedirs(os.path.join(d, "depth_z"), exist_ok=True)
    out = []
    for b in names:
        rp, pp = os.path.join(d, "depth", b + ".png"), os.path.join(d, "pose", b + ".txt")
        dp = os.path.join(d, "depth_z", b + ".png")
        if not (os.path.exists(rp) and os.path.exists(pp)) or not _ase_ray_to_z(rp, dp, K):
            continue
        P = np.loadtxt(pp)
        if P.shape != (4, 4) or not np.isfinite(P).all():
            continue
        out.append(_frame(os.path.join(d, "color", b + ".jpg"), dp, w, h, K, P, b, 1000.0))
    return out


def frames_arkit(d, res):
    meta = "scene_metadata.npz" if res == "highres" else "new_scene_metadata.npz"
    ddir = "highres_depth" if res == "highres" else "lowres_depth"
    m = np.load(os.path.join(d, meta), allow_pickle=True)
    order = np.argsort(m["images"])
    out = []
    shape_ok = None
    for i in order:
        b = str(m["images"][i])
        img, dp = os.path.join(d, "vga_wide", b.replace(".png", ".jpg")), os.path.join(d, ddir, b)
        if not (os.path.exists(img) and os.path.exists(dp)):
            continue
        w, h, fx, fy, cx, cy = m["intrinsics"][i]
        if shape_ok is None:
            ih, iw = cv2.imread(img).shape[:2]
            shape_ok = (int(iw), int(ih)) == (int(w), int(h))
        if not shape_ok:
            return None  # metadata size != image size: skip the scene rather than guess a rotation
        P = m["trajectories"][i]
        if not np.isfinite(P).all():
            continue
        out.append(_frame(img, dp, w, h, (fx, fy, cx, cy), P, b[:-4], 1000.0))
    return out


def frames_unreal4k(d):
    names = sorted(f[:-8] for f in os.listdir(d) if f.endswith("_rgb.png"))
    h, w = cv2.imread(os.path.join(d, names[0] + "_rgb.png")).shape[:2] if names else (0, 0)
    out = []
    for b in names:
        dp, cp = os.path.join(d, b + "_depth.npy"), os.path.join(d, b + ".npz")
        if not (os.path.exists(dp) and os.path.exists(cp)):
            continue
        c = np.load(cp)
        K, P = c["intrinsics"], np.diag([1.0, -1.0, 1.0, 1.0]) @ c["cam2world"]  # mirror the left-handed world
        if not (np.isfinite(K).all() and np.isfinite(P).all()) or np.linalg.det(P[:3, :3]) <= 0:
            continue
        out.append(_frame(os.path.join(d, b + "_rgb.png"), dp, w, h, (K[0, 0], K[1, 1], K[0, 2], K[1, 2]), P, b))
    return out


def build(args):
    ds, d, split, stride, chunk, min_frames = args
    seq = os.path.basename(d)
    try:
        if ds == "unreal4k":
            seq = os.path.basename(os.path.dirname(d)) + "_cam" + seq
            fr = frames_unreal4k(d)
        elif ds == "spring":
            fr = frames_spring(d)
        elif ds == "ase":
            fr = frames_ase(d)
        else:
            fr = frames_arkit(d, ds.split("_")[1])
    except Exception as e:  # noqa: BLE001
        return seq, f"error:{type(e).__name__}:{str(e)[:80]}", []
    if fr is None:
        return seq, "size-mismatch", []
    fr = fr[::stride]
    if len(fr) < min_frames:
        return seq, "too-few-frames", []
    n_chunks = max(1, round(len(fr) / chunk))
    bounds = np.linspace(0, len(fr), n_chunks + 1).astype(int)
    recs = []
    for c in range(n_chunks):
        sub = fr[bounds[c]:bounds[c + 1]]
        if len(sub) < min_frames:
            continue
        h = sub[0]
        hfov = float(np.degrees(2 * np.arctan(h["width"] / 2 / h["intrinsics"][0])))
        recs.append({"scene": f"{ds}_{split}_{seq}__c{c:02d}", "source": SOURCE[ds], "num_frames": len(sub),
                     "is_metric": True, "split": split, "prompt": PROMPTS["arkit" if ds.startswith("arkit") else ds],
                     "solution": SOLUTION, "seq": seq, "chunk": c, "frame_stride": stride,
                     "hfov_deg": round(hfov, 1), "frames": sub})
    return seq, "ok", recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["spring", "ase", "arkit_highres", "arkit_lowres", "unreal4k"])
    ap.add_argument("--raw", required=True, help="dir of per-sequence tars")
    ap.add_argument("--out_root", required=True, help="untar destination")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=400)
    ap.add_argument("--min_frames", type=int, default=16)
    ap.add_argument("--blocklist", default="")
    ap.add_argument("--skip_ids", default="", help="file of sequence ids to drop (e.g. CA-1M video ids)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=16)
    a = ap.parse_args()
    out_root = os.path.abspath(a.out_root)
    os.makedirs(out_root, exist_ok=True)
    tars = sorted(glob.glob(os.path.join(os.path.abspath(a.raw), "*.tar")))
    drop = {}
    if a.blocklist:
        for v in json.load(open(a.blocklist))["union"]["ids"]["arkit_video"]:
            drop[str(v)] = "eval-blocklist"
    if a.skip_ids:
        for v in open(a.skip_ids).read().split():
            drop.setdefault(v, "skip-ids")
    kept = [t for t in tars if os.path.basename(t)[:-4] not in drop]
    dropped = {}
    for t in tars:
        r = drop.get(os.path.basename(t)[:-4])
        if r:
            dropped[r] = dropped.get(r, 0) + 1
    if a.limit:
        kept = kept[:a.limit]
    print(f"[cut3r:{a.dataset}] {len(tars)} tars, dropped {dropped}, untarring {len(kept)} -> {out_root}", flush=True)
    excl = ["*/flow_forward/*", "*/flow_backward/*"] if a.dataset == "spring" else []
    st = {}
    with ProcessPoolExecutor(a.num_workers) as ex:
        for seq, s in ex.map(untar, [(t, out_root, excl) for t in kept]):
            st[s.split(":")[0]] = st.get(s.split(":")[0], 0) + 1
            if s.startswith("fail"):
                print(f"[cut3r] untar {seq}: {s}", flush=True)
    print(f"[cut3r:{a.dataset}] untar {st}", flush=True)
    seqs = [os.path.join(out_root, os.path.basename(t)[:-4]) for t in kept]
    seqs = [d for d in seqs if os.path.exists(os.path.join(d, ".untar_ok"))]
    if a.dataset == "unreal4k":
        seqs = [os.path.join(d, "0") for d in seqs]  # left camera only
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    stats, nf, nr = {}, 0, 0
    tmp = a.out + ".tmp"
    with ProcessPoolExecutor(a.num_workers) as ex, open(tmp, "w") as f:
        for seq, s, recs in ex.map(build, [(a.dataset, d, a.split, a.stride, a.chunk, a.min_frames) for d in seqs]):
            stats[s.split(":")[0]] = stats.get(s.split(":")[0], 0) + 1
            if s != "ok":
                print(f"[cut3r] skip {seq}: {s}", flush=True)
            for r in recs:
                nf += r["num_frames"]
                nr += 1
                f.write(json.dumps(r) + "\n")
    os.replace(tmp, a.out)
    print(f"[cut3r:{a.dataset}] DONE {stats} records={nr} frames={nf} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
