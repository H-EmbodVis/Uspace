#!/usr/bin/env python3
"""Small data subset for the single-GPU training smoke test (configs/train/uspace_smoke.yaml).

Reads the full training index named by configs/train/geometry_mix.txt and configs/train/semantic_mix.json (with
${USPACE_DATA_ROOT} substituted; docs/DATA.md) and writes <out> (default $USPACE_DATA_ROOT/uspace_index/smoke/):
  geometry/<source>_smoke_train.jsonl   the first --geom_records records of a few geometry lists (lines unchanged)
  language/index/<name>_smoke.jsonl     the index rows used by the subset corpus (+ .offsets.npy)
  language/corpus_smoke.jsonl           the first --corpus_rows rows of the full corpus, re-pointed at the subset
  language/corpus_smoke.stats.json      indexes
The smoke configs (configs/train/smoke/*) reference exactly these files. Every line is copied verbatim, so the
subset reads the same image / depth files as the full index.

    USPACE_DATA_ROOT=/data/uspace python data_process/make_smoke_subset.py
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CFG = os.path.join(REPO, "configs", "train")
# (name in the smoke list, suffix of the list path in geometry_mix.txt): npz-packed, raw-file and co-visibility sources
SMOKE_GEOMETRY = (
    ("scannet", "scannet_split/scene_recon_scannet_train_noeval.jsonl"),
    ("uco3d", "uco3d_split/scene_recon_uco3d_train.jsonl"),
    ("hypersim", "hypersim_split/scene_recon_hypersim_train.jsonl"),
    ("tartanair", "tartanair_split/scene_recon_tartanair_train.jsonl"),
)


def render(text, root):
    return text.replace("${USPACE_DATA_ROOT}", root).replace("$USPACE_DATA_ROOT", root)


def geometry_lists(path, root):
    """List paths of a geometry_mix.txt file (weights and comments dropped)."""
    out = []
    for line in render(open(path).read(), root).splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.append(line.rsplit("@", 1)[0] if "@" in os.path.basename(line) else line)
    return out


def head_lines(path, n):
    out = []
    with open(path, "rb") as f:
        for line in f:
            if line.strip():
                out.append(line if line.endswith(b"\n") else line + b"\n")
                if len(out) >= n:
                    break
    return out


def write_index(path, lines):
    offs, off = [], 0
    with open(path, "wb") as f:
        for line in lines:
            offs.append(off)
            f.write(line)
            off += len(line)
    np.save(path[:-len(".jsonl")] + ".offsets.npy", np.asarray(offs, dtype=np.int64))


def read_rows(path, wanted):
    """{line number: raw line} of the wanted line numbers of an index jsonl (offsets file if present)."""
    offp = path[:-len(".jsonl")] + ".offsets.npy"
    out = {}
    with open(path, "rb") as f:
        if os.path.isfile(offp):
            offs = np.load(offp)
            for k in sorted(wanted):
                f.seek(int(offs[k]))
                out[k] = f.readline()
        else:
            for k, line in enumerate(f):
                if k in wanted:
                    out[k] = line
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", default=os.environ.get("USPACE_DATA_ROOT"))
    ap.add_argument("--geometry_mix", default=os.path.join(CFG, "geometry_mix.txt"))
    ap.add_argument("--semantic_mix", default=os.path.join(CFG, "semantic_mix.json"))
    ap.add_argument("--out", default=None, help="output dir (default <data_root>/uspace_index/smoke)")
    ap.add_argument("--geom_records", type=int, default=8)
    ap.add_argument("--corpus_rows", type=int, default=200)
    a = ap.parse_args()
    if not a.data_root:
        raise SystemExit("set USPACE_DATA_ROOT or --data_root")
    root = os.path.abspath(a.data_root)
    out = a.out or os.path.join(root, "uspace_index", "smoke")
    os.makedirs(os.path.join(out, "geometry"), exist_ok=True)
    os.makedirs(os.path.join(out, "language", "index"), exist_ok=True)

    lists = geometry_lists(a.geometry_mix, root)
    for name, suffix in SMOKE_GEOMETRY:
        src = [p for p in lists if p.endswith("/" + suffix)]
        if len(src) != 1:
            raise SystemExit(f"{suffix}: {len(src)} matching lists in {a.geometry_mix}")
        lines = head_lines(src[0], a.geom_records)
        with open(os.path.join(out, "geometry", f"{name}_smoke_train.jsonl"), "wb") as f:
            f.writelines(lines)
        print(f"[geometry] {name}: {len(lines)} records of {src[0]}")

    cfg = json.loads(render(open(a.semantic_mix).read(), root))
    src_index = {s["name"]: s["index"] for s in cfg["sources"]}
    rows = []
    with open(cfg["corpus"]) as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= a.corpus_rows:
                break
    wanted = collections.defaultdict(set)              # original index path -> line numbers
    for p in src_index.values():                       # every source index gets a (non-empty) subset file
        wanted[p].add(0)
    for r in rows:
        wanted[src_index[r["src"]]].add(int(r["line"]))
    remap, new_path = {}, {}
    for p, ks in wanted.items():
        got = read_rows(p, ks)
        order = sorted(ks)
        stem = re.sub(r"\.jsonl$", "", os.path.basename(p))
        q = os.path.join(out, "language", "index", f"{stem}_smoke.jsonl")
        write_index(q, [got[k] for k in order])
        remap[p] = {k: i for i, k in enumerate(order)}
        new_path[p] = q
        print(f"[language] {os.path.basename(p)}: {len(order)} rows")
    corpus = os.path.join(out, "language", "corpus_smoke.jsonl")
    per = collections.Counter(r["src"] for r in rows)
    with open(corpus, "w") as f:
        for uid, r in enumerate(rows):
            p = src_index[r["src"]]
            f.write(json.dumps({"uid": uid, "src": r["src"], "line": remap[p][int(r["line"])]}) + "\n")
    stats = {"version": 1, "n": len(rows), "seed": 0, "note": "smoke subset (data_process/make_smoke_subset.py)",
             "sources": {}}
    for name in per:
        p = src_index[name]
        stats["sources"][name] = {"index": new_path[p], "n_index": len(remap[p]), "quota": per[name], "n": per[name]}
    json.dump(stats, open(corpus[:-len(".jsonl")] + ".stats.json", "w"), indent=1)
    print(f"[language] corpus {corpus}: {len(rows)} rows {dict(per)}")


if __name__ == "__main__":
    main()
