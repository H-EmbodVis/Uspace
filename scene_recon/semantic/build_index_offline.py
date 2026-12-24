"""Index (offline spatial QA, *noeval*) of the language corpus: VSI-590K, SPAR-7M, MindCube-train.

  vsi      $USPACE_DATA_ROOT/VSI-590K/vsi_590k_noeval.jsonl (blocklist v1 applied). Video rows use the 32 frames
           pre-extracted by extract_vsi590k_frames.py (= the official VSI-Bench eval sampling); image rows the image.
           Text = the human turn without the "<image>" placeholder and without "These are frames of a video."
  spar     $USPACE_DATA_ROOT/SPAR-7M/spar-dataset-train.parquet, images under SPAR-7M-RGBD/. Only rows WITHOUT
           drawn visual prompts (red/green/blue point / bbox, bbox_list, point_list empty) -- the markers would have
           to be rendered onto the images; <= 32 images; scene-level blocklist v1 (scannet room, scannetpp scene,
           mp3d house for rxr); every image present. Reservoir sample of --spar_max rows.
  mindcube MindCube_train_noeval -> official raw_qa prompts (MindCube/MindCube_train_noeval_raw_qa.jsonl),
           target = grounded_output ("<answer>X. ...</answer>", MindCube's SFT target format).

    python3 scene_recon/semantic/build_index_offline.py [--tag v3] [--spar_max 300000]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys
import time

import numpy as np

# Raw-data layout under $USPACE_DATA_ROOT (docs/DATA.md).
DATA_ROOT = os.environ.get("USPACE_DATA_ROOT", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")))
INDEX_ROOT = os.path.join(DATA_ROOT, "uspace_index")
G = DATA_ROOT
F32 = os.environ.get("USPACE_VSI_F32", os.path.join(DATA_ROOT, "VSI-590K_f32"))
SPAR_ROOT = os.path.join(G, "SPAR-7M-RGBD")
MC_PROMPTS = os.path.join(DATA_ROOT, "MindCube", "MindCube_train_noeval_raw_qa.jsonl")
ANN = ("red_point", "green_point", "blue_point", "red_bbox", "green_bbox", "blue_bbox", "yellow_bbox", "bbox_list",
       "point_list")
RE_SCAN = re.compile(r"(scene\d{4})_(\d{2})")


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


def clean_vsi_text(t):
    t = t.replace("<image>\n", "").replace("<image>", "")
    t = t.replace("These are frames of a video.\n", "")
    return t.strip()


def build_vsi(out):
    rows, st = [], collections.Counter()
    meta_ok = {}
    for line in open(f"{G}/VSI-590K/vsi_590k_noeval.jsonl"):
        r = json.loads(line)
        st["seen"] += 1
        conv = r["conversations"]
        if len(conv) != 2:
            st["skip_multiturn"] += 1
            continue
        q, a = clean_vsi_text(conv[0]["value"]), conv[1]["value"]
        if r.get("video"):
            v = r["video"]
            stem = os.path.splitext(v)[0]
            if stem not in meta_ok:
                meta_ok[stem] = os.path.exists(os.path.join(F32, stem, "meta.json"))
            if not meta_ok[stem]:
                st["skip_no_frames"] += 1
                continue
            rows.append({"src": "vsi", "sub": v.split("/")[0], "kind": "video", "media": stem, "q": q, "a": a,
                         "qt": r.get("question_type")})
        else:
            im = r["image"]
            rows.append({"src": "vsi", "sub": im.split("/")[0], "kind": "image", "media": im, "q": q, "a": a,
                         "qt": r.get("question_type")})
        st[f"kept_{rows[-1]['sub']}_{rows[-1]['kind']}"] += 1
    return write_lines(out, rows), dict(st)


def spar_keys(paths):
    out = set()
    for p in paths:
        parts = p.split("/")
        if len(parts) < 4 or parts[0] != "spar":
            continue
        src = parts[1]
        if src == "scannet":
            m = RE_SCAN.search(p)
            if m:
                out.add(("scannet_room", m.group(1)))
        elif src == "scannetpp":
            out.add(("scannetpp", parts[3]))
        elif src == "rxr":
            out.add(("mp3d_house", parts[3]))
    return out


def build_spar(out, U, max_rows, seed=0):
    import pyarrow.parquet as pq
    f = pq.ParquetFile(f"{G}/SPAR-7M/spar-dataset-train.parquet")
    rng = random.Random(seed)
    st = collections.Counter()
    blocked_ids = collections.defaultdict(set)
    res = []
    n_elig = 0
    cols = ["id", "qa_type", "image", "qa_format", "question", "answer", "split"] + list(ANN)
    for rg in range(f.num_row_groups):
        for r in f.read_row_group(rg, columns=cols).to_pylist():
            st["seen"] += 1
            ims = r["image"] or []
            src = ims[0].split("/")[1] if ims and ims[0].startswith("spar/") else "other"
            if any(r.get(k) for k in ANN):
                st["skip_visual_prompt"] += 1
                continue
            if not (1 <= len(ims) <= 32):
                st["skip_n_images"] += 1
                continue
            if r["question"].count("<image>") != len(ims):
                st["skip_placeholder_mismatch"] += 1
                continue
            hs = [k for k in spar_keys(ims) if k[1] in U.get(k[0], ())]
            if hs:
                st[f"blocked_{src}"] += 1
                for ns, i in hs:
                    blocked_ids[ns].add(i)
                continue
            n_elig += 1
            st[f"eligible_{src}"] += 1
            row = {"src": "spar", "sub": src, "qa_type": r["qa_type"], "fmt": r["qa_format"], "images": ims,
                   "q": r["question"], "a": str(r["answer"]), "id": r["id"]}
            if len(res) < max_rows:
                res.append(row)
            else:
                j = rng.randrange(n_elig)
                if j < max_rows:
                    res[j] = row
    # image existence per scene directory (listed once)
    listing = {}
    kept = []
    for row in res:
        ok = True
        for p in row["images"]:
            d, fn = os.path.split(p)
            if d not in listing:
                full = os.path.join(SPAR_ROOT, d)
                listing[d] = set(os.listdir(full)) if os.path.isdir(full) else set()
            if fn not in listing[d]:
                ok = False
                break
        if ok:
            kept.append(row)
        else:
            st["sampled_missing_images"] += 1
    rng.shuffle(kept)
    st["sampled"] = len(res)
    st["kept"] = len(kept)
    st.update({f"kept_{k}": v for k, v in collections.Counter(r["sub"] for r in kept).items()})
    return write_lines(out, kept), dict(st), {k: sorted(v) for k, v in blocked_ids.items()}


def build_mindcube(out):
    rows = []
    for line in open(MC_PROMPTS):
        r = json.loads(line)
        rows.append({"src": "mindcube", "images": r["images"], "prompt": r["input_prompt"],
                     "a": r["grounded_output"], "gt": r["gt_answer"], "id": r["id"]})
    return write_lines(out, rows), {"rows": len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.join(INDEX_ROOT, "language", "index"))
    ap.add_argument("--tag", default="v3")
    ap.add_argument("--spar_max", type=int, default=300000)
    ap.add_argument("--only", default="mindcube,vsi,spar")
    a = ap.parse_args()
    bl = json.load(open(os.path.join(INDEX_ROOT, "eval_blocklist_v1.json")))
    U = {k: set(v) for k, v in bl["union"]["ids"].items()}
    rep_p = os.path.join(a.out_dir, f"INDEX_{a.tag}_offline.json")
    rep = json.load(open(rep_p)) if os.path.exists(rep_p) else {}
    rep["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    for name in a.only.split(","):
        t0 = time.time()
        p = os.path.join(a.out_dir, f"{name}_train_noeval_{a.tag}.jsonl")
        if name == "mindcube":
            n, st = build_mindcube(p)
            rep[name] = {"path": p, "n": n, "stats": st}
        elif name == "vsi":
            n, st = build_vsi(p)
            rep[name] = {"path": p, "n": n, "stats": st}
        elif name == "spar":
            n, st, blk = build_spar(p, U, a.spar_max)
            rep[name] = {"path": p, "n": n, "stats": st, "blocked_ids": blk,
                         "blocked_id_counts": {k: len(v) for k, v in blk.items()}}
        print(f"[index-{a.tag}] {name}: {rep[name]['n']} rows ({time.time() - t0:.0f}s) {json.dumps(rep[name]['stats'])[:800]}",
              flush=True)
        json.dump(rep, open(rep_p, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
