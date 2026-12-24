"""Extract the CA-1M frames Stream3D-1M's training annotations reference (ca1m_ego_motion_estimation_train_noeval.json)
from the CA-1M train capture tars ($USPACE_DATA_ROOT/CA-1M/archives/train/ca1m-train-<video>.tar, member
<video>/<ts>.wide/image.png, copied verbatim = the bench's CA-1M frame format) into
$USPACE_S3D_FRAMES/ca1m/<video>/<ts>.png (default $USPACE_DATA_ROOT/stream3d_frames, the frame root the training reads).
The annotation file is read from $USPACE_DATA_ROOT/Stream3D-1M-Dataset/. USPACE_DATA_ROOT defaults to <repo>/data.
Resumable (existing frames skipped), parallel over videos. CPU only.

    python3 scene_recon/semantic/extract_s3d_ca1m_train.py [--num_workers 32] [--count_only]
"""
import argparse
import collections
import json
import os
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

DATA_ROOT = os.environ.get("USPACE_DATA_ROOT",
                           os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")))
ANNO = os.path.join(DATA_ROOT, "Stream3D-1M-Dataset", "ca1m_ego_motion_estimation_train_noeval.json")
TARS = os.path.join(DATA_ROOT, "CA-1M", "archives", "train")
OUT = os.environ.get("USPACE_S3D_FRAMES", os.path.join(DATA_ROOT, "stream3d_frames"))


def one(args):
    vid, names = args
    out_dir = os.path.join(OUT, "ca1m", vid)
    os.makedirs(out_dir, exist_ok=True)
    want = {n[:-4] for n in names if not os.path.exists(os.path.join(out_dir, n))}
    if not want:
        return vid, len(names), 0, 0, "skip"
    tar = os.path.join(TARS, f"ca1m-train-{vid}.tar")
    if not os.path.exists(tar):
        return vid, len(names), 0, len(want), "ERR:no tar"
    written = 0
    try:
        with tarfile.open(tar) as tf:
            for m in tf:
                parts = m.name.split("/")
                if len(parts) == 3 and parts[2] == "image.png" and parts[1].endswith(".wide"):
                    ts = parts[1][:-5]
                    if ts in want:
                        tmp = os.path.join(out_dir, f".{ts}.png.tmp")
                        with open(tmp, "wb") as fo:
                            fo.write(tf.extractfile(m).read())
                        os.replace(tmp, os.path.join(out_dir, f"{ts}.png"))
                        written += 1
        miss = len(want) - written
        return vid, len(names), written, miss, "ok" if miss == 0 else f"ERR:{miss} missing"
    except Exception as e:  # noqa: BLE001
        return vid, len(names), written, len(want) - written, f"ERR:{type(e).__name__}:{e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_workers", type=int, default=32)
    ap.add_argument("--count_only", action="store_true")
    a = ap.parse_args()
    req = collections.defaultdict(set)
    for r in json.load(open(ANNO)):
        for p in r["images"]:
            ds, vid, name = p.split("/")
            assert ds == "ca1m"
            req[vid].add(name)
    n = sum(len(v) for v in req.values())
    have = sum(1 for v in req if os.path.exists(os.path.join(TARS, f"ca1m-train-{v}.tar")))
    print(f"[ca1m-train] videos {len(req)} (tars present {have}), frames {n}", flush=True)
    if a.count_only:
        return
    t0 = time.time()
    tot = errs = 0
    work = sorted((v, sorted(s)) for v, s in req.items())
    with ProcessPoolExecutor(max_workers=a.num_workers) as ex:
        futs = [ex.submit(one, w) for w in work]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            tot += r[2]
            errs += str(r[-1]).startswith("ERR")
            if i % 50 == 0 or str(r[-1]).startswith("ERR") or i == len(work):
                print(f"[ca1m-train] {i}/{len(work)} {r} | written {tot} | errors {errs} | {time.time() - t0:.0f}s", flush=True)
    print(f"[ca1m-train] DONE written {tot} scene_errors {errs} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
