"""ScanNet video depth / pose test set in the MonST3R / CUT3R layout (paper: 100 ScanNet-v2 test scenes x 90 frames).

ScanNet-v2 scans_test scene0707_00..scene0806_00 (100 scenes). From each .sens take the first 270 frames and keep
every 3rd one (frames 0, 3, .., 267 = 90 frames), exactly `sorted(frames)[:90*3:3]` of MonST3R prepare_scannet:
  <out>/<seq>/color_90/frame_XXXX.jpg   original sensor JPEG bytes (1296x968), not re-encoded
  <out>/<seq>/depth_90/frame_XXXX.png   uint16 depth in mm (640x480), as the ScanNet SensReader exports
  <out>/<seq>/pose_90.txt               one flattened 4x4 camera-to-world per line ("replica" format)
  <out>/<seq>/intrinsics.json           color / depth intrinsics (not used by the evaluation)
Every kept JPEG is fully decoded and every depth frame is zlib-decoded as an integrity check.

  python eval/geometry/prepare_scannet.py --sens_root <ScanNet>/scans_test --out <datas>/scannetv2
  python eval/geometry/prepare_scannet.py --sens_tar <...>/scans_test.tar --out <datas>/scannetv2
(--sens_root: <sens_root>/<seq>/<seq>.sens; --sens_tar: a tar with scans_test/<seq>/<seq>.sens, read in place.)
"""
import argparse
import io
import json
import os
import struct
import tarfile
import zlib

import numpy as np
from PIL import Image

N_KEEP, STRIDE = 90, 3
N_READ = N_KEEP * STRIDE
SEQS = [f"scene{i:04d}_00" for i in range(707, 807)]


def read_exact(f, n):
    b = f.read(n)
    if len(b) != n:
        raise EOFError(f"wanted {n} bytes, got {len(b)}")
    return b


def parse_sens(f, n_read):
    """Header + the first n_read frames of a ScanNet .sens stream (sequential reads only)."""
    def u(fmt, n):
        return struct.unpack(fmt, read_exact(f, n))
    version, = u("I", 4)
    assert version == 4, version
    strlen, = u("Q", 8)
    read_exact(f, strlen)
    mats = [np.asarray(u("f" * 16, 64), dtype=np.float64).reshape(4, 4) for _ in range(4)]
    ctype, dtype = u("i", 4)[0], u("i", 4)[0]
    cw, ch, dw, dh = [u("I", 4)[0] for _ in range(4)]
    shift, = u("f", 4)
    nframes, = u("Q", 8)
    assert ctype == 2 and dtype == 1, ("expected jpeg color + zlib_ushort depth", ctype, dtype)
    assert nframes >= n_read, ("too few frames in scene", nframes)
    head = dict(intrinsic_color=mats[0].tolist(), extrinsic_color=mats[1].tolist(),
                intrinsic_depth=mats[2].tolist(), extrinsic_depth=mats[3].tolist(),
                color_wh=[cw, ch], depth_wh=[dw, dh], depth_shift=shift, num_frames=nframes)
    frames = []
    for _ in range(n_read):
        c2w = np.asarray(u("f" * 16, 64), dtype=np.float64).reshape(4, 4)
        u("Q", 8)
        u("Q", 8)
        cs, = u("Q", 8)
        ds, = u("Q", 8)
        color = read_exact(f, cs)
        depth = read_exact(f, ds)
        frames.append((c2w, color, depth))
    return head, frames


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sens_root", help="dir with <seq>/<seq>.sens of the ScanNet-v2 test scans")
    g.add_argument("--sens_tar", help="scans_test.tar holding scans_test/<seq>/<seq>.sens")
    ap.add_argument("--out", required=True, help="output dir, normally <datas>/scannetv2")
    a = ap.parse_args()
    root = os.path.abspath(a.out)
    os.makedirs(root, exist_ok=True)
    tf = tarfile.open(a.sens_tar, mode="r:") if a.sens_tar else None
    bad = []
    for seq in SEQS:
        dest = os.path.join(root, seq)
        done = os.path.join(dest, "_complete.json")
        if os.path.exists(done):
            continue
        if tf is not None:
            f = tf.extractfile(tf.getmember(f"scans_test/{seq}/{seq}.sens"))
        else:
            f = open(os.path.join(a.sens_root, seq, f"{seq}.sens"), "rb")
        head, frames = parse_sens(f, N_READ)
        f.close()
        keep = frames[:N_READ:STRIDE]
        assert len(keep) == N_KEEP
        os.makedirs(os.path.join(dest, "color_90"), exist_ok=True)
        os.makedirs(os.path.join(dest, "depth_90"), exist_ok=True)
        rows, n_bad_pose, valid_px = [], 0, []
        for k, (c2w, color, depth) in enumerate(keep):
            img = Image.open(io.BytesIO(color))
            assert img.format == "JPEG" and img.size == tuple(head["color_wh"]), (img.format, img.size)
            img.load()  # full decode: raises on truncated / corrupt data
            with open(os.path.join(dest, "color_90", f"frame_{k:04d}.jpg"), "wb") as fo:
                fo.write(color)
            d = np.frombuffer(zlib.decompress(depth), dtype=np.uint16).reshape(head["depth_wh"][1], head["depth_wh"][0])
            q = os.path.join(dest, "depth_90", f"frame_{k:04d}.png")
            Image.fromarray(d.astype(np.uint16)).save(q)
            assert np.array_equal(np.asarray(Image.open(q)), d)
            valid_px.append(int((d > 0).sum()))
            if not np.isfinite(c2w).all():
                n_bad_pose += 1
            rows.append(" ".join(repr(float(x)) for x in c2w.reshape(-1)))
        with open(os.path.join(dest, "pose_90.txt"), "w") as fo:
            fo.write("\n".join(rows) + "\n")
        with open(os.path.join(dest, "intrinsics.json"), "w") as fo:
            json.dump(head, fo, indent=1)
        with open(done, "w") as fo:
            json.dump(dict(seq=seq, n_frames=N_KEEP, source_frames=list(range(0, N_READ, STRIDE)),
                           n_nonfinite_gt_pose=n_bad_pose, min_valid_depth_px=min(valid_px)), fo)
        if n_bad_pose:
            bad.append(seq)
        print(seq, "ok", "bad_pose=", n_bad_pose, "min_valid_px=", min(valid_px), flush=True)
    print("DONE", len(SEQS), "sequences; scenes with non-finite GT poses:", bad, flush=True)


if __name__ == "__main__":
    main()
