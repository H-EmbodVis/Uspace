"""Build the compact training indices of the semantic stream (Stream3D-1M + OST-Bench train, *_noeval only).

Stream3D-1M: one JSON line per QA whose frames all exist on disk (data_process/stream3d_frames/<ds>/<scene>/...).
  The `images` list of a sample is frames 0..n-1 of the scene at 1 fps (ScanNet step 30, ScanNet++ step 60); the
  question is asked at frame q = num_question_frames - 1 and answered at a = num_answer_frames - 1 = n - 1
  (forward questions: a > q; backward / realtime: a == q). Stored as a frame-number progression when uniform.
OST-Bench train: one line per scan (system prompt + turns with image paths / prompt / answer).
Each output gets an `.offsets.npy` (byte offset of every line) so a DataLoader worker reads lines lazily.

    python3 scene_recon/semantic/build_index.py [--out_dir $USPACE_DATA_ROOT/uspace_index/language/index] [--tag v1]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import time

import numpy as np

# Raw-data layout under $USPACE_DATA_ROOT (docs/DATA.md).
DATA_ROOT = os.environ.get("USPACE_DATA_ROOT", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")))
INDEX_ROOT = os.path.join(DATA_ROOT, "uspace_index")
S3D_DIR = os.path.join(DATA_ROOT, "Stream3D-1M-Dataset")
S3D_FRAMES = os.environ.get("USPACE_S3D_FRAMES", os.path.join(DATA_ROOT, "stream3d_frames"))
OST_DIR = os.path.join(DATA_ROOT, "OST-Bench")
BLOCKLIST = os.path.join(INDEX_ROOT, "eval_blocklist_v1.json")

NUM_RE = re.compile(r"(\d+)\.(jpg|png)$")


def s3d_files():
    """The Stream3D-1M training lists to use (noeval where the blocklist made one), from the blocklist JSON."""
    bl = json.load(open(BLOCKLIST))
    out = []
    for k, v in bl["training_lists"].items():
        if not k.startswith("stream3d_1m:"):
            continue
        p = v.get("noeval_path") or v["path"]
        out.append((k.split(":", 1)[1], p, v.get("md5_out") or v.get("md5_in")))
    return sorted(out)


def write_lines(path, rows):
    offs = []
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        for r in rows:
            offs.append(f.tell())
            f.write((json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    os.replace(tmp, path)
    np.save(path[:-len(".jsonl")] + ".offsets.npy", np.asarray(offs, dtype=np.int64))
    return len(offs)


def build_s3d(out_path, datasets=("scannet", "scannetpp")):
    listing = {}

    def scene_files(ds, scene):
        key = (ds, scene)
        if key not in listing:
            d = os.path.join(S3D_FRAMES, ds, scene)
            listing[key] = set(os.listdir(d)) if os.path.isdir(d) else set()
        return listing[key]

    rows, stats = [], collections.Counter()
    per_type = collections.Counter()
    for name, path, md5 in s3d_files():
        ds = name.split("_", 1)[0]
        if ds not in datasets:
            stats[f"skip_file_{name}"] += 1
            continue
        t0 = time.time()
        data = json.load(open(path))
        for r in data:
            stats["seen"] += 1
            imgs = r["images"]
            n = len(imgs)
            q = int(r["num_question_frames"]) - 1
            a = int(r["num_answer_frames"]) - 1
            if a != n - 1 or not (0 <= q <= a):
                stats["bad_qa_index"] += 1
                continue
            if r["question_mode"] in ("backward", "realtime") and q != a:
                stats["bad_mode_qa"] += 1
                continue
            scene = r["scene_id"]
            have = scene_files(ds, scene)
            names = [p.rsplit("/", 1)[-1] for p in imgs]
            if not all(x in have for x in names):
                stats["missing_frames"] += 1
                continue
            nums = []
            for p in names:
                m = NUM_RE.search(p)
                nums.append(int(m.group(1)) if m else -1)
            row = {"ds": ds, "scene": scene, "n": n, "q": q, "a": a, "mode": r["question_mode"],
                   "qtype": r["question_type"], "ttype": r["test_type"], "Q": r["question_for_test"],
                   "A": str(r["answer_for_test"]), "qt": float(r["question_time"]),
                   "at": float(r["answer_for_test_time"]), "fps": float(r.get("sampling_fps", 1.0) or 1.0),
                   "qid": r["question_id"], "src": name}
            steps = {b - a_ for a_, b in zip(nums, nums[1:])}
            prefix = imgs[0].rsplit("/", 1)[0]
            if -1 not in nums and len(steps) <= 1 and nums[0] == 0:
                row["f0"] = nums[0]
                row["step"] = steps.pop() if steps else 0
                row["dir"] = prefix
                row["fmt"] = "{:05d}.jpg" if ds == "scannet" else "frame_{:06d}.jpg"
                if row["fmt"].format(nums[-1]) != names[-1]:
                    row.pop("f0"), row.pop("step"), row.pop("fmt")
                    row["imgs"] = imgs
                    stats["explicit_imgs"] += 1
            else:
                row["imgs"] = imgs
                stats["explicit_imgs"] += 1
            rows.append(row)
            per_type[(ds, r["question_mode"], r["question_type"])] += 1
        stats[f"rows_{name}"] = len(data)
        print(f"[s3d] {name}: {len(data)} rows, kept so far {len(rows)} ({time.time() - t0:.0f}s)", flush=True)
        del data
    n = write_lines(out_path, rows)
    return n, stats, per_type


def build_ost(out_path):
    path = f"{OST_DIR}/OST_bench_train_noeval.json"
    data = json.load(open(path))
    img_dir = f"{OST_DIR}/img_train"
    rows, stats = [], collections.Counter()
    for r in data:
        turns = []
        ok = True
        for t in r["user_message"]:
            for p in t["image_paths"]:
                if not os.path.exists(os.path.join(img_dir, p)):
                    ok = False
                    break
            if not ok:
                break
            turns.append({"imgs": t["image_paths"], "prompt": t["prompt"], "answer": str(t["answer"]),
                          "type": t.get("type")})
        if not ok:
            stats["missing_frames"] += 1
            continue
        rows.append({"scan": r["scan_id"], "system": r.get("system_prompt", ""), "turns": turns})
    n = write_lines(out_path, rows)
    stats["scans"] = n
    return n, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.join(INDEX_ROOT, "language", "index"))
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--only", default="s3d,ost")
    ap.add_argument("--s3d_datasets", default="scannet,scannetpp",
                    help="Stream3D-1M sources to index (v1: scannet,scannetpp; v2 adds ca1m once its frames exist)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    report = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "blocklist": BLOCKLIST}
    if "ost" in a.only:
        p = os.path.join(a.out_dir, f"ost_train_noeval_{a.tag}.jsonl")
        n, st = build_ost(p)
        report["ost"] = {"path": p, "n": n, "stats": dict(st)}
        print("[ost]", n, dict(st), flush=True)
    if "s3d" in a.only:
        p = os.path.join(a.out_dir, f"s3d_train_noeval_{a.tag}.jsonl")
        n, st, pt = build_s3d(p, datasets=tuple(a.s3d_datasets.split(",")))
        report["s3d"] = {"path": p, "n": n, "stats": dict(st), "files": s3d_files(),
                         "per_type": {"|".join(k): v for k, v in sorted(pt.items())}}
        print("[s3d]", n, dict(st), flush=True)
    json.dump(report, open(os.path.join(a.out_dir, f"INDEX_{a.tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
