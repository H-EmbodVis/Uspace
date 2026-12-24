"""Prepare the FULL official offline evaluation inputs of VSI-Bench and MindCube-Tiny once (CPU), so inference needs
neither the official repositories nor a video decoder:
  * VSI-Bench (5,130 Q): the official thinking-in-space prompt (vsibench_doc_to_text with the yaml's
    lmms_eval_specific_kwargs, via spatial_eval.bench.vsibench), 32 frames at np.linspace(0, n-1, 32, dtype=int)
    decoded with decord (= spatial_eval/common/video.py) and stored LOSSLESS (PNG), timestamps idx / fps, system
    prompt "You are a helpful assistant.", max_new_tokens 16 -- exactly the messages vsibench.run_item builds.
  * MindCube-Tiny (1,050 Q): the mindcube.run_item messages (official raw_qa prompt, views 1..N), max_new_tokens 1024,
    image max_pixels 480^2 (official engine).
Each line: {"qid", "bench", "messages", "max_new_tokens", "budgets", "rec"} (rec = the extra fields run_item writes).

    python scene_recon/semantic/prep_offline_full.py [--out_dir <USPACE_SPATIAL_DATA>/prepared] [--num_workers 32]
Writes <out_dir>/vsibench_full_v1.jsonl, <out_dir>/mindcube_tiny_v1.jsonl and the frames under <out_dir>/vsibench_f32png/.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.environ.get("SE_CODE_DIR") or os.path.join(REPO, "eval"))
from spatial_eval.common.paths import PREPARED  # noqa: E402

OUT = PREPARED
PNG = os.path.join(OUT, "vsibench_f32png")


def extract(args):
    path, rel, nf, png = args
    d = os.path.join(png, os.path.splitext(rel)[0])
    meta_p = os.path.join(d, "meta.json")
    if os.path.exists(meta_p):
        return rel, "skip"
    import decord
    import numpy as np
    from PIL import Image
    vr = decord.VideoReader(path, num_threads=1)          # = spatial_eval.common.video.video_info
    n, fps = len(vr), float(vr.get_avg_fps())
    idx = np.linspace(0, n - 1, min(nf, n), dtype=int).tolist()   # = uniform_indices(n, min(32, n))
    vr = decord.VideoReader(path, num_threads=4)          # = read_frames
    arr = vr.get_batch(list(map(int, idx))).asnumpy()
    os.makedirs(d, exist_ok=True)
    for k, a in enumerate(arr):
        Image.fromarray(a).save(os.path.join(d, f"{k:02d}.png"))
    chk = np.asarray(Image.open(os.path.join(d, "00.png")).convert("RGB"))
    assert (chk == arr[0]).all(), "PNG round trip changed pixels"
    tmp = meta_p + ".tmp"
    json.dump({"video": rel, "n_frames": n, "fps": fps, "indices": idx}, open(tmp, "w"))
    os.replace(tmp, meta_p)
    return rel, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_workers", type=int, default=32)
    ap.add_argument("--out_dir", default=PREPARED)
    a = ap.parse_args()
    global OUT, PNG
    OUT = os.path.abspath(a.out_dir)
    PNG = os.path.join(OUT, "vsibench_f32png")
    os.makedirs(OUT, exist_ok=True)
    from spatial_eval.bench import vsibench as V, mindcube as M
    vo = V.default_opts()
    items = V.load_items(vo)
    vids = sorted({(os.path.join(vo["video_root"], it["dataset"], it["scene_name"] + ".mp4"),
                    f"{it['dataset']}/{it['scene_name']}.mp4") for it in items})
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.num_workers) as ex:
        futs = [ex.submit(extract, (p, r, vo["num_frames"], PNG)) for p, r in vids]
        for i, f in enumerate(as_completed(futs), 1):
            rel, st = f.result()
            if i % 50 == 0 or i == len(futs):
                print(f"[prep] frames {i}/{len(futs)} {time.time() - t0:.0f}s", flush=True)
    U = V.official_utils()
    rows = []
    for it in items:
        doc = {k: v for k, v in it.items() if k != "qid"}
        prompt = U.vsibench_doc_to_text(doc, V.LMMS_KW)
        stem = f"{doc['dataset']}/{doc['scene_name']}"
        meta = json.load(open(os.path.join(PNG, stem, "meta.json")))
        frames = [os.path.join(PNG, stem, f"{k:02d}.png") for k in range(len(meta["indices"]))]
        ts = [i / meta["fps"] for i in meta["indices"]]
        msgs = [{"role": "system", "content": vo["system_prompt"]},
                {"role": "user", "content": [{"type": "video", "video": frames, "timestamps": ts},
                                             {"type": "text", "text": prompt}]}]
        rows.append({"qid": it["qid"], "bench": "vsibench", "messages": msgs, "max_new_tokens": vo["max_new_tokens"],
                     "budgets": {}, "rec": {"gt": doc["ground_truth"], "question_type": doc["question_type"],
                                            "n_frames": len(frames), "video_fps": meta["fps"],
                                            "video_frames": meta["n_frames"]}})
    with open(os.path.join(OUT, "vsibench_full_v1.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    mo = M.default_opts()
    mrows = []
    for it in M.load_items(mo):
        imgs = [os.path.join(mo["image_root"], p) for p in it["images"]]
        content = [{"type": "image", "image": p} for p in imgs] + [{"type": "text", "text": it["prompt"]}]
        mrows.append({"qid": it["qid"], "bench": "mindcube", "messages": [{"role": "user", "content": content}],
                      "max_new_tokens": mo["max_new_tokens"], "budgets": {"image_max_pixels": mo["image_max_pixels"]},
                      "rec": {"gt": it["gt_answer"], "n_images": len(imgs)}})
    with open(os.path.join(OUT, "mindcube_tiny_v1.jsonl"), "w") as f:
        for r in mrows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[prep] vsibench {len(rows)} | mindcube {len(mrows)} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
