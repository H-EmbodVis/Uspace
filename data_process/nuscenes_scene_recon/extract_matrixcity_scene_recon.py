#!/usr/bin/env python
"""
MatrixCity (HF BoDai/MatrixCity, Unreal Engine 5 city, v14 subset manifest BoDai__MatrixCity__v14sub.tsv)
-> uspace scene_recon npz + jsonl, two sources:
  "matrixcity"        street views (small_city 4 road sets + big_city 4 areas), 1000x1000, HFoV 90, camera 3 m above the
                      road, one frame every ~5 m along straight roads; METRIC.
  "matrixcityaerial"  small_city aerial blocks 1-10, 1920x1080, HFoV 45, ~300 m altitude, pitch -60, lawnmower rows of
                      ~37 m steps; depth 200-400 m is beyond the metric anchor range (80 m), so NON-METRIC with the
                      AerialMegaDepth per-record normalisation (median depth -> NORM_MED).

Inputs (raw = <v12_dl>/MatrixCity/v14sub):
  <city>/<view>/train/<set>.tar (big_city: byte-split parts <set>.tar00, .tar01, ... = one tar) -> <set>/NNNN.png
  <city>_depth/<view>/train/<set>_depth.tar -> <set>_depth/NNNN.exr  float depth in CENTIMETRES (z, not ray; sky 65504)
  <city>/<view>/train/<set>/transforms.json {camera_angle_x, frames: [{frame_index, rot_mat}]}: rot_mat = 4x4 cam->world
    in METRES with the rotation block scaled by 0.01, OpenGL camera axes (x right, y up, z back), z-up world.
  Pilot checks (block_3 + small_city_road_outside): depth x0.01 with translation x1 reprojects across frames
  (aerial <1% agreement 0.91-0.99; street 0.77-0.84 with zero centre/edge bias, while the ray hypothesis shows -45% edge
  bias); K = (W/2 / tan(angle_x / 2), same, W/2, H/2).
Conversion:
  * only frames listed in transforms.json (the curated subset); street frames looking up or down (|pitch| > 45) dropped.
  * street: segments split at jumps > 20 m or a pitch change, chunked to <= --max_frames (short tails merged); aerial:
    one record per block in frame order, chunked the same way.
  * c2w_cv = [R / 0.01 * diag(1,-1,-1) | t]; w2c = inverse. Aerial: t and depth x (NORM_MED / median depth).
  * depth -> uint16 at half resolution (INTER_NEAREST); street cm (depth_scale 100, sky / > 655 m -> 0), aerial
    normalised x DSCALE_AERIAL; rgb JPEG at full resolution.
  * tars are streamed once (split parts chained), image and depth members matched by frame index; frames are encoded in a
    process pool; memory holds at most a few open chunks.
Resumable per set (out_dir/_done/<set>.json); both jsonl files are rebuilt from all _done files on every run.
Usage: python3 extract_matrixcity_scene_recon.py --raw <v12_dl>/MatrixCity/v14sub --manifest <tools>/v14_manifests/BoDai__MatrixCity__v14sub.tsv \
           --out_dir data/MatrixCity/uspace_v14 --out_street <P>/matrixcity_split/scene_recon_matrixcity_all.jsonl \
           --out_aerial <P>/matrixcityaerial_split/scene_recon_matrixcityaerial_all.jsonl --num_workers 16
"""
import argparse, glob, io, itertools, json, os, re, tarfile, time, traceback
from multiprocessing import Pool

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from extract_megadepth_scene_recon import save_npz  # noqa: E402

cv2.setNumThreads(1)
PROMPT_STREET = ("These are consecutive frames from a camera moving along the streets of a city. Estimate the metric "
                 "depth of every pixel and the camera pose of each frame.")
PROMPT_AERIAL = ("These are aerial frames of a city taken from a drone flying over it. Estimate the depth of every pixel "
                 "and the camera pose of each frame.")
SOLUTION = "OK, I will reconstruct the scene from these frames."
DSCALE_STREET = 100.0
NORM_MED, DSCALE_AERIAL = 5.0, 500.0
SKY_CM = 65000.0
G2C = np.diag([1.0, -1.0, -1.0])


class Chain(io.RawIOBase):
    """Read-only stream over byte-split tar parts (tar00, tar01, ...)."""

    def __init__(self, paths):
        self.paths, self.i, self.f = list(paths), 0, None

    def readable(self):
        return True

    def readinto(self, b):
        while self.i < len(self.paths):
            if self.f is None:
                self.f = open(self.paths[self.i], "rb", buffering=8 << 20)
            n = self.f.readinto(b)
            if n:
                return n
            self.f.close()
            self.f, self.i = None, self.i + 1
        return 0


def sets_in(raw, manifest):
    """Every set whose image parts, depth tar and transforms.json are all on disk (manifest-complete)."""
    files = [l.split("\t")[0] for l in open(manifest) if l.strip()]
    out = []
    for f in files:
        m = re.match(r"(small_city|big_city)/(street|aerial)/train/([^/]+)/transforms\.json$", f)
        if not m:
            continue
        city, view, name = m.groups()
        parts = sorted(x for x in files if re.match(rf"{city}/{view}/train/{re.escape(name)}\.tar(\d\d)?$", x))
        dep = f"{city}_depth/{view}/train/{name}_depth.tar"
        need = parts + [dep, f]
        ready = bool(parts) and dep in files and all(os.path.exists(os.path.join(raw, x)) for x in need)
        out.append(dict(city=city, view=view, name=name, key=f"{city}_{view}_{name}", parts=parts, depth=dep, tf=f,
                        ready=ready))
    return out


def plan(js, view, max_frames):
    """frame_index -> c2w (OpenCV, metres), and chunks (lists of frame_index) in capture order."""
    c2w, pitch = {}, {}
    for fr in js["frames"]:
        T = np.asarray(fr["rot_mat"], np.float64)
        s = np.linalg.norm(T[:3, 0])
        R = T[:3, :3] / s
        M = np.eye(4)
        M[:3, :3] = R @ G2C
        M[:3, 3] = T[:3, 3]
        if np.isfinite(M).all():
            c2w[fr["frame_index"]] = M
            pitch[fr["frame_index"]] = np.degrees(np.arcsin(np.clip(-R[2, 2], -1, 1)))
    idx = sorted(c2w)
    if view == "street":
        idx = [i for i in idx if abs(pitch[i]) <= 45]
    segs, cur = [], []
    for i in idx:
        if cur and view == "street" and (np.linalg.norm(c2w[i][:3, 3] - c2w[cur[-1]][:3, 3]) > 20
                                         or abs(pitch[i] - pitch[cur[-1]]) > 1):
            segs.append(cur)
            cur = []
        cur.append(i)
    if cur:
        segs.append(cur)
    chunks = []
    for s in segs:
        cs = [s[k:k + max_frames] for k in range(0, len(s), max_frames)]
        if len(cs) > 1 and len(cs[-1]) < 8:
            last = cs.pop()
            cs[-1] = cs[-1] + last
        chunks += cs
    return c2w, chunks


def encode(args):
    fi, png, exr, view, jpeg_q = args
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    d = cv2.imdecode(np.frombuffer(exr, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None or d is None:
        return fi, None
    d = (d if d.ndim == 2 else d[..., 0]).astype(np.float32)
    if d.shape != img.shape[:2]:
        return fi, None
    H, W = d.shape
    d[~np.isfinite(d) | (d <= 0) | (d >= SKY_CM)] = 0.0
    z = cv2.resize(d / 100.0, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)  # metres
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
    return fi, (enc.reshape(-1), z.astype(np.float32), (H, W)) if ok else None


def members(tf):
    for m in tf:
        b = os.path.basename(m.name)
        if m.isfile() and b[:4].isdigit():
            yield int(os.path.splitext(b)[0]), tf.extractfile(m).read()


def write_chunk(st, ci, fis, got, c2w, fx_ratio, out_dir):
    fis = [i for i in fis if got.get(i) is not None]
    if len(fis) < 8:
        return None
    H, W = got[fis[0]][2]
    if any(got[i][2] != (H, W) for i in fis):
        return None
    fx = W / 2 * fx_ratio
    aerial = st["view"] == "aerial"
    z = np.stack([got[i][1] for i in fis])
    s = 1.0
    if aerial:
        v = z[z > 0]
        if v.size == 0:
            return None
        s = NORM_MED / float(np.median(v))
    dsc = DSCALE_AERIAL if aerial else DSCALE_STREET
    q = np.round(z * s * dsc)
    dm = np.where((q > 0) & (q <= 65535), q, 0).astype(np.uint16)
    w2c = []
    for i in fis:
        M = c2w[i].copy()
        M[:3, 3] *= s
        w2c.append(np.linalg.inv(M)[:3].astype(np.float32))
    K = [fx, fx, W / 2, H / 2]
    key = f"matrixcity_{st['key']}_c{ci:03d}"
    npz_path = os.path.join(out_dir, f"{key}.npz")
    ro = np.empty(len(fis), dtype=object)
    for k, i in enumerate(fis):
        ro[k] = got[i][0]
    tmp = npz_path + ".tmp.npz"
    save_npz(tmp, dict(rgb_jpeg=ro, depth_mm=dm, w2c=np.stack(w2c), intrinsics=np.array([K] * len(fis), np.float32),
                       depth_hw=np.array([H // 2, W // 2], np.int32), frame_names=np.array([f"{i:04d}" for i in fis]),
                       scene_scale=np.float64(s)))
    os.replace(tmp, npz_path)
    fr = [{"image": f"{npz_path}::rgb_jpeg::{k}", "depth_path": f"{npz_path}::depth_mm::{k}", "depth_scale": dsc,
           "width": W, "height": H, "intrinsics": [round(float(x), 4) for x in K],
           "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2c[k]], "frame": f"{i:04d}"}
          for k, i in enumerate(fis)]
    return {"scene": key, "source": "matrixcityaerial" if aerial else "matrixcity", "seq": st["key"], "chunk": ci,
            "num_frames": len(fr), "npz": npz_path, "is_metric": not aerial, "split": "train", "scene_scale": round(s, 6),
            "city": st["city"], "view": st["view"], "prompt": PROMPT_AERIAL if aerial else PROMPT_STREET,
            "solution": SOLUTION, "frames": fr}


def build_set(st, raw, out_dir, pool, jpeg_q, max_frames):
    done = os.path.join(out_dir, "_done", st["key"] + ".json")
    if os.path.exists(done):
        return "skip", json.load(open(done))
    t0 = time.time()
    js = json.load(open(os.path.join(raw, st["tf"])))
    c2w, chunks = plan(js, st["view"], max_frames)
    fx_ratio = 1.0 / np.tan(js["camera_angle_x"] / 2)
    owner = {i: ci for ci, ch in enumerate(chunks) for i in ch}
    left = {ci: len(ch) for ci, ch in enumerate(chunks)}
    got = {}
    recs, nbad = [], 0
    timg = tarfile.open(fileobj=io.BufferedReader(Chain([os.path.join(raw, p) for p in st["parts"]]), 8 << 20), mode="r|")
    tdep = tarfile.open(os.path.join(raw, st["depth"]), mode="r|")
    dit, dbuf = members(tdep), {}

    def jobs():
        for fi, png in members(timg):
            if fi not in owner:
                continue
            while fi not in dbuf:
                try:
                    k, b = next(dit)
                except StopIteration:
                    break
                if k in owner:
                    dbuf[k] = b
            if fi in dbuf:
                yield fi, png, dbuf.pop(fi), st["view"], jpeg_q

    it = jobs()
    while True:  # bounded batches: Pool.imap would drain the whole tar into memory (no backpressure)
        batch = list(itertools.islice(it, 256))
        if not batch:
            break
        for fi, res in pool.imap(encode, batch, chunksize=4):
            ci = owner[fi]
            got[fi] = res
            nbad += res is None
            left[ci] -= 1
            if left[ci] == 0:
                r = write_chunk(st, ci, chunks[ci], got, c2w, fx_ratio, out_dir)
                if r:
                    recs.append(r)
                for i in chunks[ci]:
                    got.pop(i, None)
    missing = sum(v for v in left.values() if v > 0)
    os.makedirs(os.path.dirname(done), exist_ok=True)
    json.dump(recs, open(done + ".tmp", "w"))
    os.replace(done + ".tmp", done)
    nf = sum(r["num_frames"] for r in recs)
    return (f"ok:{len(recs)} frames:{nf} chunks:{len(chunks)} bad:{nbad} missing:{missing} {time.time() - t0:.0f}s",
            recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--out_street", required=True)
    ap.add_argument("--out_aerial", required=True)
    ap.add_argument("--num_workers", type=int, default=16)
    ap.add_argument("--jpeg_q", type=int, default=95)
    ap.add_argument("--max_frames", type=int, default=300)
    ap.add_argument("--sets", default="", help="comma list of set keys (default: every ready set)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    sets = sets_in(a.raw, a.manifest)
    todo = [s for s in sets if s["ready"] and (not a.sets or s["key"] in a.sets.split(","))]
    print(f"[matrixcity] {len(todo)}/{len(sets)} sets ready -> {a.out_dir}", flush=True)
    with Pool(a.num_workers) as pool:
        for k, st in enumerate(todo, 1):
            try:
                msg, _ = build_set(st, a.raw, a.out_dir, pool, a.jpeg_q, a.max_frames)
            except Exception as e:  # noqa: BLE001
                msg = f"error:{type(e).__name__}:{str(e)[:120]}:{traceback.format_exc()[-300:]}"
            print(f"[matrixcity] {k}/{len(todo)} {st['key']} {msg}", flush=True)
    recs = []
    for f in sorted(glob.glob(os.path.join(a.out_dir, "_done", "*.json"))):
        recs += json.load(open(f))
    for path, src in ((a.out_street, "matrixcity"), (a.out_aerial, "matrixcityaerial")):
        rs = [r for r in recs if r["source"] == src]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".tmp", "w") as g:
            for r in rs:
                g.write(json.dumps(r) + "\n")
        os.replace(path + ".tmp", path)
        print(f"[matrixcity] DONE {src} records {len(rs)} frames {sum(r['num_frames'] for r in rs)} -> {path}", flush=True)


if __name__ == "__main__":
    main()
