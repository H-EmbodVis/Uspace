#!/usr/bin/env python
"""
Train / held-out splits (+ optional caps) for the v12 NEW geometry sources (scene-centric,
wide-FoV, wide-baseline data). Writes ONLY new files:
    $USPACE_DATA_ROOT/scene_recon/<src>_split/scene_recon_<src>_{train,val}.jsonl
    $USPACE_DATA_ROOT/scene_recon/derived_v12/<src>_train_capped_<cap>.jsonl   (only when over the cap)
    $USPACE_DATA_ROOT/scene_recon/derived_v12/MANIFEST.txt
v10 / v11 / mix1 files are never touched. Deterministic, no RNG (sha1 orders).

Extractor outputs (records with absolute npz refs) live next to each dataset:
    <3DR>/<Name>/uspace_v12/scene_recon_<src>[_shardK].jsonl

LEAKAGE GATES (hard, per source; the build aborts on any hit):
  * every source: scenes in the eval blocklist ($USPACE_DATA_ROOT/uspace_index/eval_blocklist_v1.json; union ids of the
    matching namespace) are refused.
  * scannetpp_dslr: every scene must be in the iPhone scannetpp TRAIN source
    (scannetpp_scene_recon_full16/train/*.npz = official nvs_sem_train minus 8); nvs_sem_val /
    sem_test (= Stream3D-Bench 100 incl. VSI 50) are refused explicitly as well.

HELD-OUT RULES:
  * hypersim: official split (metadata_images_split_scene_v1.csv; test scenes never extracted); unit =
    Hypersim scene (all cameras of a scene share its split).
  * scannetpp_dslr: unit = scene; the first 20 scenes by sha1 go to val (diagnostics only; NOTE these
    scenes are still TRAIN scenes of the iPhone scannetpp source, so a val window is not scene-held-out
    for runs that also train on scannetpp; nvs_test scenes have no mesh -> no depth).

Usage (--verify needs the transformers 5.2 environment of the model):
    python3 data_process/nuscenes_scene_recon/make_v12_new_sources.py --only scannetpp_dslr [--verify 0]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from derived_index_utils import (  # noqa: E402
    check_out_path, data_root_default, iter_jsonl_lines, uspace_root, verify_with_dataset, write_lines_atomic)

DATA3DR = os.environ.get("USPACE_DATA_ROOT", "data")


def sha1_order(names) -> list[str]:
    return sorted(set(names), key=lambda n: hashlib.sha1(n.encode("utf-8")).hexdigest())


def md5_file(p: str) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# name: (input glob (absolute), held-out rule, held-out k, default cap, blocklist namespace or None)
SOURCES = {
    "scannetpp_dslr": (f"{DATA3DR}/scannetppv2/uspace_v12/scene_recon_scannetpp_dslr*.jsonl",
                       "sha1_scene", 20, 0, "scannetpp"),
    "hypersim": (f"{DATA3DR}/Hypersim/uspace_v12/scene_recon_hypersim*.jsonl", "field", 0, 0, None),
}


def unit_of(name: str, rec: dict) -> str:
    return rec["scene"].split("__")[0]  # scannetpp_dslr: scene; hypersim: ai_VVV_NNN (cameras share it)


def load_blocklist() -> dict:
    p = os.path.join(os.path.dirname(data_root_default()), "uspace_index", "eval_blocklist_v1.json")
    return json.load(open(p))["union"]["ids"]


def leak_gate(name: str, units: set, data_root: str) -> str:
    ns = SOURCES[name][4]
    ids = load_blocklist()
    msg = []
    if ns is not None:
        bl = set(ids.get(ns, []))
        hit = sorted(units & bl)
        if hit:
            raise SystemExit(f"[{name}] LEAK: {len(hit)} units in eval_blocklist_v1[{ns}]: {hit[:10]}")
        msg.append(f"blocklist[{ns}]={len(bl)} hits=0")
    if name == "scannetpp_dslr":
        tr = {f[:-4] for f in os.listdir(os.path.join(data_root, "scannetpp_scene_recon_full16", "train"))
              if f.endswith(".npz")}
        extra = sorted(units - tr)
        if extra:
            raise SystemExit(f"[{name}] {len(extra)} scenes are not iPhone-scannetpp train scenes: {extra[:10]}")
        sp = f"{DATA3DR}/scannetppv2/splits"
        bad = set()
        for fn in ("nvs_sem_val.txt", "sem_test.txt", "nvs_test.txt", "nvs_test_small.txt"):
            bad |= set(open(os.path.join(sp, fn)).read().split())
        hit = sorted(units & bad)
        if hit:
            raise SystemExit(f"[{name}] LEAK: {len(hit)} scenes in official val/test splits: {hit[:10]}")
        msg.append(f"subset of iPhone-train ({len(tr)}) ok; official val/test hits=0")
    return "; ".join(msg)


def split_source(name: str, data_root: str, cap: int, manifest: list) -> list[str]:
    pattern, rule, k_heldout, _, _ = SOURCES[name]
    files = sorted(p for p in glob.glob(pattern) if not p.endswith(".partial"))
    if not files:
        print(f"[{name}] no input files ({pattern}); skipped")
        return []
    lines = [ln for f in files for ln in iter_jsonl_lines(f)]
    recs = [json.loads(ln) for ln in lines]
    order = sorted(range(len(recs)), key=lambda i: recs[i]["scene"])
    if len({recs[i]["scene"] for i in order}) != len(order):
        raise SystemExit(f"[{name}] duplicate scene names across {len(files)} input files")
    bad_src = {r.get("source") for r in recs} - {name}
    if bad_src:
        raise SystemExit(f"[{name}] records with source {bad_src}")
    units = [unit_of(name, r) for r in recs]
    gate = leak_gate(name, set(units), data_root)
    print(f"[{name}] leak gate: {gate}")
    if rule == "sha1_scene":
        uo = sha1_order(units)
        val_units = set(uo[:k_heldout])
        rule_txt = f"unit=scene; first {k_heldout} of {len(uo)} by sha1 -> val; {gate}"
    elif rule == "field":  # official split field (record "split" in {train, val}); test never extracted
        if any(r.get("split") not in ("train", "val") for r in recs):
            raise SystemExit(f"[{name}] records with split outside train/val")
        val_units = {u for u, r in zip(units, recs) if r["split"] == "val"}
        if val_units & {u for u, r in zip(units, recs) if r["split"] == "train"}:
            raise SystemExit(f"[{name}] unit in both official splits")
        rule_txt = f"official split field (val units {len(val_units)}); {gate}"
    else:
        raise SystemExit(f"unknown rule {rule}")
    is_val = [u in val_units for u in units]
    out_dir = os.path.join(data_root, f"{name}_split")
    check_out_path(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    written, tr_units = [], set()
    for split in ("train", "val"):
        sel = [i for i in order if is_val[i] == (split == "val")]
        if split == "train":
            tr_units = {units[i] for i in sel}
        op = os.path.join(out_dir, f"scene_recon_{name}_{split}.jsonl")
        check_out_path(op)
        write_lines_atomic(op, [lines[i] for i in sel])
        nf = sum(recs[i]["num_frames"] for i in sel)
        print(f"[{name}] {split:5s}: {len(sel):6d} records, {len({units[i] for i in sel}):5d} units, "
              f"{nf:8d} frames -> {op}")
        manifest.append((os.path.relpath(op, data_root), len(sel), md5_file(op),
                         ",".join(files)[:300], len(recs), rule_txt))
        written.append(op)
    assert not (tr_units & val_units), f"{name}: unit in both splits"

    if cap and cap > 0:
        tr = os.path.join(out_dir, f"scene_recon_{name}_train.jsonl")
        tl = list(iter_jsonl_lines(tr))
        if len(tl) > cap:
            stride = math.ceil(len(tl) / cap)
            kept = [ln for nr, ln in enumerate(tl, 1) if nr % stride == 1][:cap]
            dd = os.path.join(data_root, "derived_v12")
            check_out_path(dd)
            os.makedirs(dd, exist_ok=True)
            op = os.path.join(dd, f"{name}_train_capped_{cap}.jsonl")
            check_out_path(op)
            write_lines_atomic(op, kept)
            print(f"[{name}] capped train {len(tl)} -> {len(kept)} (stride {stride}) -> {op}")
            manifest.append((os.path.relpath(op, data_root), len(kept), md5_file(op),
                             os.path.relpath(tr, data_root), len(tl), f"stride={stride} NR%{stride}==1 head {cap}"))
            written.append(op)
    return written


def write_manifest(data_root: str, rows: list):
    dd = os.path.join(data_root, "derived_v12")
    check_out_path(dd)
    os.makedirs(dd, exist_ok=True)
    mp = os.path.join(dd, "MANIFEST.txt")
    old = {}
    if os.path.exists(mp):
        for ln in open(mp):
            if ln.strip() and not ln.startswith("#") and not ln.startswith("file\t"):
                old[ln.split("\t")[0]] = ln.rstrip("\n")
    for r in rows:
        old[r[0]] = "\t".join(str(x) for x in r)
    hdr = ["# uspace v12 new-source indices (make_v12_new_sources.py); deterministic, no RNG.",
           f"# updated {time.strftime('%Y-%m-%d %H:%M:%S %z')}  USPACE_DATA_ROOT={data_root}",
           "file\trecords\tmd5\tinput\tinput_records\trule"]
    write_lines_atomic(mp, hdr + [old[k] for k in sorted(old)])
    print(f"[v12] manifest -> {mp}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=data_root_default())
    ap.add_argument("--only", nargs="+", choices=sorted(SOURCES), default=sorted(SOURCES))
    ap.add_argument("--cap", nargs="*", default=[], help="override caps, e.g. megadepth=4000")
    ap.add_argument("--verify", type=int, default=0)
    a = ap.parse_args()
    caps = {k: v[3] for k, v in SOURCES.items()}
    for c in a.cap:
        k, v = c.split("=")
        caps[k] = int(v)
    rows, written = [], []
    for name in a.only:
        written += split_source(name, a.data_root, caps[name], rows)
    if rows:
        write_manifest(a.data_root, rows)
    rc = 0
    if a.verify > 0 and written:
        n_fail = verify_with_dataset(written, a.verify)
        print(f"[v12] verify: {a.verify} random records x {len(written)} files, failures={n_fail}")
        rc = 3 if n_fail else 0
    sys.exit(rc)


if __name__ == "__main__":
    main()
