"""Pre-extract the frames the official VSI-Bench protocol would feed for each VSI-590K training video: 32 frames at
np.linspace(0, n-1, 32, dtype=int) (fewer if the video is shorter), decord (= spatial_eval/common/video.py), JPEG q95,
plus meta.json {n_frames, fps, indices}. Training then reads JPEGs only (no video decoder in the job image).

    python3 scene_recon/semantic/extract_vsi590k_frames.py [--num_workers 32]

Input: $USPACE_VSI_ROOT (default $USPACE_DATA_ROOT/VSI-590K) with vsi_590k_noeval.jsonl; output: $USPACE_VSI_F32 (default
$USPACE_DATA_ROOT/VSI-590K_f32), the frame root the training reads (semantic/data.py). USPACE_DATA_ROOT defaults to
<repo>/data.
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

DATA_ROOT = os.environ.get("USPACE_DATA_ROOT",
                           os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")))
VSI = os.environ.get("USPACE_VSI_ROOT", os.path.join(DATA_ROOT, "VSI-590K"))
OUT = os.environ.get("USPACE_VSI_F32", os.path.join(DATA_ROOT, "VSI-590K_f32"))
NF = 32


def one(rel):
    stem = os.path.splitext(rel)[0]
    d = os.path.join(OUT, stem)
    meta_p = os.path.join(d, "meta.json")
    if os.path.exists(meta_p):
        return rel, "skip"
    try:
        import decord
        from PIL import Image
        vr = decord.VideoReader(os.path.join(VSI, rel), num_threads=2)
        n, fps = len(vr), float(vr.get_avg_fps())
        idx = np.linspace(0, n - 1, min(NF, n), dtype=int).tolist()
        arr = vr.get_batch(idx).asnumpy()
        os.makedirs(d, exist_ok=True)
        for k, a in enumerate(arr):
            Image.fromarray(a).save(os.path.join(d, f"{k:02d}.jpg"), quality=95)
        tmp = meta_p + ".tmp"
        json.dump({"video": rel, "n_frames": n, "fps": fps, "indices": idx, "h": int(arr.shape[1]), "w": int(arr.shape[2])},
                  open(tmp, "w"))
        os.replace(tmp, meta_p)
        return rel, "ok"
    except Exception as e:  # noqa: BLE001
        return rel, f"ERR:{type(e).__name__}:{e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_workers", type=int, default=32)
    ap.add_argument("--reverse", action="store_true", help="process the list in reverse (second worker host)")
    a = ap.parse_args()
    vids = set()
    for line in open(f"{VSI}/vsi_590k_noeval.jsonl"):
        r = json.loads(line)
        if r.get("video"):
            vids.add(r["video"])
    vids = sorted(vids)
    if a.reverse:
        vids = vids[::-1]
    print(f"[vsi-f32] {len(vids)} videos", flush=True)
    t0 = time.time()
    n_ok = n_err = 0
    with ProcessPoolExecutor(max_workers=a.num_workers) as ex:
        futs = [ex.submit(one, v) for v in vids]
        for i, f in enumerate(as_completed(futs), 1):
            rel, st = f.result()
            n_ok += st in ("ok", "skip")
            n_err += st.startswith("ERR")
            if st.startswith("ERR") or i % 200 == 0 or i == len(vids):
                print(f"[vsi-f32] {i}/{len(vids)} ok {n_ok} err {n_err} {time.time() - t0:.0f}s | {rel} {st}", flush=True)
    print(f"[vsi-f32] DONE ok {n_ok} err {n_err} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
