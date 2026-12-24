#!/usr/bin/env python
"""
Train / held-out splits + capped mix files for the v11 NEW geometry sources
(CA-1M train captures, WildRGBD, Dynamic Replica). Writes ONLY new files; the
existing derived/ files and MANIFEST.txt are never touched.

RULES (deterministic, no RNG):
  * ca1m: unit = ARKitScenes visit_id (rescans of one room share geometry; falls
    back to video_id when the visit is unknown). Sort units by sha1(unit) and hold
    out the first K (default 40 visits, ~4%). Bench note: these are all CA-1M
    official-TRAIN captures; Stream3D-Bench uses CA-1M val (0 overlap, checked).
  * wildrgbd: held-out candidates = scenes in the official per-category
    camera_eval_list `val` (record field split == "heldout"; ~30% of scenes, too
    many to withhold), unit = <category>/<scene>; hold out only the first 150
    candidate units by sha1, the rest of official val goes to train.
  * dynreplica: held out = the official `valid` split (record field split).
  * caps: the v9/v10 launcher rule (stride = ceil(total / cap), keep 1-based
    NR % stride == 1, head cap) applied to the sorted train file, so a cap spreads
    evenly over categories / captures.

INPUT  : $USPACE_DATA_ROOT/scene_recon/ca1m_scene_recon/scene_recon_ca1m*.jsonl
         $USPACE_DATA_ROOT/scene_recon/wildrgbd_scene_recon/scene_recon_wildrgbd_*.jsonl
         $USPACE_DATA_ROOT/scene_recon/dynreplica_scene_recon/scene_recon_dynreplica*.jsonl
OUTPUT : $USPACE_DATA_ROOT/scene_recon/<src>_split/scene_recon_<src>_{train,val}.jsonl
         $USPACE_DATA_ROOT/scene_recon/derived_v11/<src>_train_capped_<cap>.jsonl  (only if over cap)
         $USPACE_DATA_ROOT/scene_recon/derived_v11/MANIFEST.txt

Usage:
    python3 data_process/nuscenes_scene_recon/make_v11_new_sources.py --only ca1m wildrgbd [--verify 3]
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
    check_out_path, data_root_default, iter_jsonl_lines, verify_with_dataset, write_lines_atomic)


def sha1_order(names) -> list[str]:
    return sorted(set(names), key=lambda n: hashlib.sha1(n.encode("utf-8")).hexdigest())


def md5_file(p: str) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


SOURCES = {
    # name: (input glob rel. to data_root, held-out rule, default cap)
    "ca1m": ("ca1m_scene_recon/scene_recon_ca1m*.jsonl", "visit_sha1", 4000),
    "wildrgbd": ("wildrgbd_scene_recon/scene_recon_wildrgbd_*.jsonl", "field", 4000),
    "dynreplica": ("dynreplica_scene_recon/scene_recon_dynreplica*.jsonl", "field", 0),
}


def unit_of(name: str, rec: dict) -> str:
    if name == "ca1m":
        return rec.get("visit_id") or f"video:{rec['video_id']}"
    if name == "wildrgbd":
        return f"{rec['category']}/{rec['scene'].split('__')[0]}"
    return rec["scene"].split("__")[0]


def split_source(name: str, data_root: str, k_heldout: int, field_k: int, cap: int,
                 manifest: list) -> list[str]:
    pattern, rule, _ = SOURCES[name]
    files = sorted(p for p in glob.glob(os.path.join(data_root, pattern)) if not p.endswith(".partial"))
    if not files:
        print(f"[{name}] no input files ({pattern}); skipped")
        return []
    lines = [ln for f in files for ln in iter_jsonl_lines(f)]
    recs = [json.loads(ln) for ln in lines]
    order = sorted(range(len(recs)), key=lambda i: recs[i]["scene"])
    if len({recs[i]["scene"] for i in order}) != len(order):
        raise SystemExit(f"[{name}] duplicate scene names across {len(files)} input files")
    units = [unit_of(name, r) for r in recs]
    if rule == "visit_sha1":
        uo = sha1_order(units)
        val_units = set(uo[:k_heldout])
        is_val = [u in val_units for u in units]
        rule_txt = f"unit=visit_id(video_id fallback); first {k_heldout} of {len(uo)} units by sha1"
    else:
        off = [r.get("split") in ("heldout", "valid", "val") for r in recs]
        off_units = sha1_order(u for u, v in zip(units, off) if v)
        k = len(off_units) if field_k <= 0 else min(field_k, len(off_units))
        val_units = set(off_units[:k])
        is_val = [u in val_units for u in units]
        rule_txt = (f"official held-out field; first {k} of {len(off_units)} official-val units by sha1 "
                    f"(rest of official val -> train)")
    out_dir = os.path.join(data_root, f"{name}_split")
    check_out_path(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    written = []
    tr_units = set()
    for split in ("train", "val"):
        sel = [i for i in order if is_val[i] == (split == "val")]
        if split == "train":
            tr_units = {units[i] for i in sel}
        op = os.path.join(out_dir, f"scene_recon_{name}_{split}.jsonl")
        check_out_path(op)
        write_lines_atomic(op, [lines[i] for i in sel])
        nf = sum(recs[i]["num_frames"] for i in sel)
        nu = len({units[i] for i in sel})
        print(f"[{name}] {split:5s}: {len(sel):6d} records, {nu:5d} units, {nf:8d} frames -> {op}")
        manifest.append((os.path.relpath(op, data_root), len(sel), md5_file(op),
                         ",".join(os.path.relpath(f, data_root) for f in files)[:200], len(recs), rule_txt))
        written.append(op)
    assert not (tr_units & val_units), f"{name}: unit in both splits"

    if cap and cap > 0:
        tr = os.path.join(out_dir, f"scene_recon_{name}_train.jsonl")
        tl = list(iter_jsonl_lines(tr))
        if len(tl) > cap:
            stride = math.ceil(len(tl) / cap)
            kept = [ln for nr, ln in enumerate(tl, 1) if nr % stride == 1][:cap]  # stride >= 2 here
            dd = os.path.join(data_root, "derived_v11")
            check_out_path(dd)
            os.makedirs(dd, exist_ok=True)
            op = os.path.join(dd, f"{name}_train_capped_{cap}.jsonl")
            check_out_path(op)
            write_lines_atomic(op, kept)
            print(f"[{name}] capped train {len(tl)} -> {len(kept)} (stride {stride}) -> {op}")
            manifest.append((os.path.relpath(op, data_root), len(kept), md5_file(op),
                             os.path.relpath(tr, data_root), len(tl), f"stride={stride} NR%{stride}==1 head {cap}"))
            written.append(op)
        else:
            print(f"[{name}] train {len(tl)} <= cap {cap}: no capped file (use the split file)")
    return written


def write_manifest(data_root: str, rows: list):
    dd = os.path.join(data_root, "derived_v11")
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
    hdr = ["# uspace v11 new-source indices (make_v11_new_sources.py); deterministic, no RNG.",
           f"# updated {time.strftime('%Y-%m-%d %H:%M:%S %z')}  USPACE_DATA_ROOT={data_root}",
           "file\trecords\tmd5\tinput\tinput_records\trule"]
    write_lines_atomic(mp, hdr + [old[k] for k in sorted(old)])
    print(f"[v11] manifest -> {mp}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=data_root_default())
    ap.add_argument("--only", nargs="+", choices=sorted(SOURCES), default=sorted(SOURCES))
    ap.add_argument("--ca1m_heldout_units", type=int, default=40)
    ap.add_argument("--field_heldout_units", nargs="*", default=[],
                    help="per-source cap on held-out units drawn from the official val, e.g. "
                         "wildrgbd=150 dynreplica=0 (0 = all official val); default wildrgbd=150")
    ap.add_argument("--cap", nargs="*", default=[], help="override caps, e.g. wildrgbd=4000 ca1m=0")
    ap.add_argument("--verify", type=int, default=3)
    a = ap.parse_args()
    caps = {k: v[2] for k, v in SOURCES.items()}
    for c in a.cap:
        k, v = c.split("=")
        caps[k] = int(v)
    field_k = {"wildrgbd": 150, "dynreplica": 0}
    for c in a.field_heldout_units:
        k, v = c.split("=")
        field_k[k] = int(v)
    rows, written = [], []
    for name in a.only:
        written += split_source(name, a.data_root, a.ca1m_heldout_units, field_k.get(name, 0), caps[name], rows)
    if rows:
        write_manifest(a.data_root, rows)
    rc = 0
    if a.verify > 0 and written:
        n_fail = verify_with_dataset(written, a.verify)
        print(f"[v11] verify: {a.verify} random records x {len(written)} files, failures={n_fail}")
        rc = 3 if n_fail else 0
    sys.exit(rc)


if __name__ == "__main__":
    main()
