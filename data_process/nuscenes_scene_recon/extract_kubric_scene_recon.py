#!/usr/bin/env python
"""
Kubric MOVi-F (yslan/3dscene_kubric_movif: 33 tars of ~50 scenes, TAPVid-style export) -> uspace
scene_recon npz + jsonl (source "kubric"). Synthetic dynamic scenes (GSO objects tossed onto a textured floor under an
HDRI dome, camera on a sphere), 24 frames 512x512.

Inputs: part_NNNN.tar -> <seq>/{<seq>.npy, <seq>_dense*.npy (dense tracks, unused), frames/NNN.png, depths/NNN.png}.
    <seq>.npy is a pickled dict: depth_range (2,) f16; intrinsics (T,3,3) f16, normalised Kubric/Blender form
    [[f,0,-.5],[0,-f,-.5],[0,0,-1]]; matrix_world (T,4,4) f16 cam->world in Blender axes (-Z forward, +Y up); point
    tracks. It holds numpy arrays only and is read with an Unpickler that admits numpy array reconstruction only.
Conversion:
  * depth PNG is uint16 linear in depth_range and is RAY distance (checked on 0000: multi-view agreement < 0.5 %
    on the image periphery 0.944 / 0.870 as ray vs 0.863 / 0.619 as z) -> z = ray / |K^-1 [u+.5, v+.5, 1]|, stored as
    uint16 mm (depth_scale 1000); >= 65.535 m -> 0.
  * pose: c2w_cv = matrix_world . diag(1,-1,-1,1), rotation re-orthonormalised (float16 storage); w2c = its inverse.
  * K: fx = fy = f*W, cx = -K[0,2]*W, cy = -K[1,2]*H (pixel centres at +0.5, as in the tracks).
  * NON-METRIC (object scales are randomised). One record per scene (all frames); rgb re-encoded as JPEG.
  * every record is split "train"; make_splits_v14.py holds out scenes by sha1(seq).
Resumable per tar (out_dir/_done/<part>.json); the jsonl is rebuilt from all _done files on every run.
Usage: python3 extract_kubric_scene_recon.py --raw <v12_dl>/Kubric/raw --out_dir data/Kubric/uspace_v14 \
           --out_jsonl <P>/kubric_split/scene_recon_kubric_all.jsonl --num_workers 8 [--limit N]
"""
import argparse, glob, io, json, os, pickle, tarfile, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

from extract_megadepth_scene_recon import save_npz  # noqa: E402

cv2.setNumThreads(1)
PROMPT = ("These are frames from a camera moving around objects that fall and collide on the ground. "
          "Estimate the depth of every pixel and the camera pose of each frame.")
SOLUTION = "OK, I will reconstruct the scene from these frames."
DSCALE = 1000.0
FLIP = np.diag([1.0, -1.0, -1.0, 1.0])


class _NumpyOnly(pickle.Unpickler):
    OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
          ("numpy", "ndarray"), ("numpy", "dtype")}

    def find_class(self, module, name):
        if (module, name) in self.OK:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing {module}.{name}")


def load_meta(fobj):
    ver = np.lib.format.read_magic(fobj)
    np.lib.format._read_array_header(fobj, ver)
    d = _NumpyOnly(io.BytesIO(fobj.read())).load()
    return d.item() if getattr(d, "shape", None) == () else d


def _orth(R):
    u, _, vt = np.linalg.svd(R)
    Rn = u @ vt
    if np.linalg.det(Rn) < 0:
        u[:, -1] *= -1
        Rn = u @ vt
    return Rn


def build_part(args):
    tar_path, out_dir, jpeg_q = args
    part = os.path.basename(tar_path)[:-4]
    done = os.path.join(out_dir, "_done", part + ".json")
    if os.path.exists(done):
        return part, "skip", json.load(open(done))
    t0 = time.time()
    recs, nbad = [], 0
    with tarfile.open(tar_path) as tf:  # uncompressed: headers are scanned, member data is read on demand
        mem = {m.name: m for m in tf.getmembers() if m.isfile()}
        for seq in sorted({n.split("/")[0] for n in mem}):
            try:
                meta = load_meta(tf.extractfile(mem[f"{seq}/{seq}.npy"]))
                lo, hi = (float(x) for x in meta["depth_range"])
                fnames = sorted(n for n in mem if n.startswith(f"{seq}/frames/") and n.endswith(".png"))
                T = len(fnames)
                if T < 8 or meta["matrix_world"].shape[0] != T or meta["intrinsics"].shape[0] != T:
                    nbad += 1
                    continue
                rgbo = np.empty(T, dtype=object)
                dm, w2c, Ks = [], [], []
                for t, fn in enumerate(fnames):
                    stem = os.path.basename(fn)
                    img = cv2.imdecode(np.frombuffer(tf.extractfile(mem[fn]).read(), np.uint8), cv2.IMREAD_COLOR)
                    dp = cv2.imdecode(np.frombuffer(tf.extractfile(mem[f"{seq}/depths/{stem}"]).read(), np.uint8),
                                      cv2.IMREAD_UNCHANGED)
                    H, W = img.shape[:2]
                    if dp is None or dp.shape != (H, W) or dp.dtype != np.uint16:
                        raise ValueError(f"depth {stem}: {None if dp is None else (dp.shape, dp.dtype)}")
                    Kn = meta["intrinsics"][t].astype(np.float64)
                    fx, fy, cx, cy = Kn[0, 0] * W, -Kn[1, 1] * H, -Kn[0, 2] * W, -Kn[1, 2] * H
                    u, v = np.meshgrid((np.arange(W) + 0.5 - cx) / fx, (np.arange(H) + 0.5 - cy) / fy)
                    z = (lo + dp.astype(np.float64) / 65535.0 * (hi - lo)) / np.sqrt(u * u + v * v + 1.0)
                    q = np.round(z * DSCALE)
                    dm.append(np.where(np.isfinite(q) & (q > 0) & (q <= 65535), q, 0).astype(np.uint16))
                    c2w = meta["matrix_world"][t].astype(np.float64) @ FLIP
                    c2w[:3, :3] = _orth(c2w[:3, :3])
                    w2c.append(np.linalg.inv(c2w)[:3].astype(np.float32))
                    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
                    if not ok:
                        raise ValueError(f"jpeg {stem}")
                    rgbo[t] = enc.reshape(-1)
                    Ks.append([fx, fy, cx, cy])
                key = f"kubric_{part}_{seq}"
                npz_path = os.path.join(out_dir, f"{key}.npz")
                tmp = npz_path + ".tmp.npz"
                save_npz(tmp, dict(rgb_jpeg=rgbo, depth_mm=np.stack(dm), w2c=np.stack(w2c),
                                   intrinsics=np.array(Ks, np.float32), depth_hw=np.array([H, W], np.int32),
                                   frame_names=np.array([os.path.basename(f) for f in fnames]),
                                   depth_range=np.array([lo, hi], np.float32)))
                os.replace(tmp, npz_path)
                fr = [{"image": f"{npz_path}::rgb_jpeg::{k}", "depth_path": f"{npz_path}::depth_mm::{k}",
                       "depth_scale": DSCALE, "width": W, "height": H,
                       "intrinsics": [round(float(x), 4) for x in Ks[k]],
                       "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2c[k]],
                       "frame": os.path.basename(fnames[k])[:-4]} for k in range(T)]
                recs.append({"scene": key, "source": "kubric", "seq": f"{part}_{seq}", "num_frames": T,
                             "npz": npz_path, "is_metric": False, "split": "train",
                             "depth_range": [round(lo, 4), round(hi, 4)],
                             "prompt": PROMPT, "solution": SOLUTION, "frames": fr})
            except Exception:  # noqa: BLE001
                nbad += 1
                print(f"[kubric] {part}/{seq} FAILED\n{traceback.format_exc()}", flush=True)
    os.makedirs(os.path.dirname(done), exist_ok=True)
    json.dump(recs, open(done + ".tmp", "w"))
    os.replace(done + ".tmp", done)
    return part, f"ok:{len(recs)} bad:{nbad} {time.time() - t0:.0f}s", recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--jpeg_q", type=int, default=95)
    ap.add_argument("--limit", type=int, default=0, help="first N tars only")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    tars = sorted(glob.glob(os.path.join(a.raw, "part_*.tar")))  # finished downloads only (no .part)
    if a.limit:
        tars = tars[:a.limit]
    print(f"[kubric] {len(tars)} tars -> {a.out_dir}", flush=True)
    with ProcessPoolExecutor(a.num_workers) as ex:
        futs = [ex.submit(build_part, (t, a.out_dir, a.jpeg_q)) for t in tars]
        for k, fu in enumerate(as_completed(futs), 1):
            part, st, _ = fu.result()
            print(f"[kubric] {k}/{len(tars)} {part} {st}", flush=True)
    recs = []
    for f in sorted(glob.glob(os.path.join(a.out_dir, "_done", "*.json"))):
        recs += json.load(open(f))
    os.makedirs(os.path.dirname(a.out_jsonl), exist_ok=True)
    with open(a.out_jsonl + ".tmp", "w") as g:
        for r in recs:
            g.write(json.dumps(r) + "\n")
    os.replace(a.out_jsonl + ".tmp", a.out_jsonl)
    print(f"[kubric] DONE records {len(recs)} frames {sum(r['num_frames'] for r in recs)} -> {a.out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
