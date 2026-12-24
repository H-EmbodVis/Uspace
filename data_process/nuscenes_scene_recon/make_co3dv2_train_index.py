#!/usr/bin/env python
"""
Build the leak-free CO3Dv2 TRAIN index for uspace and materialize
the exact v9 Co3D subset used by the v9 diagnostics.

WHY:
  * `extract_co3dv2_scene_recon.py` does not split train/test, so the v9 Co3D
    training data contained 71 of the 375 G2VLM CO3Dv2 relpose benchmark
    sequences. Every benchmark sequence is in CO3Dv2 `fewview_dev["test"]` and none
    is in `fewview_dev["train"]`, so filtering by the official train list removes
    the leak.
  * CO3Dv2 depth/translation units are per-sequence arbitrary (object-normalised),
    so every record gets `"is_metric": false` (SceneReconDataset record override).

INPUT  : $USPACE_DATA_ROOT/scene_recon/co3dv2_index_clean/scene_recon_<cat>.jsonl  (13232 seqs;
         the raw co3dv2_index minus 7 sequences with degenerate |t| > 1e4)
         $SU/data/Co3Dv2/archives/<cat>/set_lists/set_lists_fewview_dev.json
OUTPUT : $USPACE_DATA_ROOT/scene_recon/co3dv2_index_train/scene_recon_<cat>.jsonl
         $USPACE_DATA_ROOT/scene_recon/co3dv2_heldout.jsonl     (fewview_dev val/test sequences of every
         category, same per-record treatment; held-out windows for the diagnostics. It
         contains the benchmark sequences, so never train on it)
         $USPACE_DATA_ROOT/scene_recon/co3dv2_v9_subset.jsonl   (exact v9 subset: concat of
         co3dv2_index_clean/scene_recon_*.jsonl in sorted filename order, keep
         line NR % 3 == 1, first 5000 -> 4411 records; byte-identical to the v9
         launcher's awk cap and to /tmp/v9_bench/co3d_diag/co3d_train_subset.jsonl)

Per record (train index): keep iff its sequence id (the `\\d+_\\d+_\\d+` suffix of
`scene`) is in fewview_dev["train"] of its category; re-apply the
non-finite / max|t_w2c| > 1e4 drop; set "is_metric": false; rewrite relative paths
to absolute with the loader's rules (derived_index_utils.absolutize_record).

HARD CHECK: no sequence of the G2VLM CO3Dv2 relpose seq-id-map
($G2VLM_RECONS_ROOT/datasets/seq-id-maps/CO3Dv2_relpose_seq-id-map_seed42.json.full,
428 keys `<seq>` without category) may appear in the train index -> exit 2.

Usage:
    python3 data_process/nuscenes_scene_recon/make_co3dv2_train_index.py [--verify 3]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from derived_index_utils import (  # noqa: E402
    absolutize_record, check_out_path, data_root_default, dumps, iter_jsonl_lines,
    new_stats, raw_root, verify_with_dataset, write_lines_atomic)

SEQ_RE = re.compile(r"(\d+_\d+_\d+)$")
TRANS_SANE_MAX = 1e4


def find_set_list(co3d_root: str, cat: str, name: str) -> str | None:
    p = os.path.join(co3d_root, "archives", cat, "set_lists", name)
    if os.path.exists(p):
        return p
    # Layout fallback: search a few levels below the Co3Dv2 root (never the
    # whole tree: it holds ~400 multi-GB zips).
    for pat in (f"*/{cat}/set_lists/{name}", f"*/*/{cat}/set_lists/{name}", f"{cat}/set_lists/{name}"):
        hits = sorted(glob.glob(os.path.join(co3d_root, pat)))
        if hits:
            return hits[0]
    return None


def bad_translation(rec: dict) -> bool:
    for fr in rec["frames"]:
        e = np.asarray(fr["extrinsics_w2c"], dtype=np.float64)
        if not np.isfinite(e).all() or np.abs(e[:3, 3]).max() > TRANS_SANE_MAX:
            return True
    return False


def main():
    raw = raw_root()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=data_root_default(),
                    help="USPACE_DATA_ROOT (holds the co3dv2_index_clean symlink)")
    ap.add_argument("--src_dir", default="co3dv2_index_clean")
    ap.add_argument("--out_dir", default="co3dv2_index_train")
    ap.add_argument("--co3d_root", default=os.path.join(raw, "Co3Dv2"))
    ap.add_argument("--set_list", default="set_lists_fewview_dev.json")
    ap.add_argument("--recons_root", default=os.environ.get(
        "G2VLM_RECONS_ROOT", os.path.join(raw, "G2VLM", "eval_code", "recons")))
    ap.add_argument("--bench_map", default="datasets/seq-id-maps/CO3Dv2_relpose_seq-id-map_seed42.json.full")
    ap.add_argument("--heldout", default="co3dv2_heldout.jsonl",
                    help="file name under data_root for the held-out (fewview_dev val/test) records ('' = skip)")
    ap.add_argument("--v9_subset", default="co3dv2_v9_subset.jsonl",
                    help="file name under data_root for the exact v9 subset ('' = skip)")
    ap.add_argument("--v9_stride", type=int, default=3)
    ap.add_argument("--v9_max", type=int, default=5000)
    ap.add_argument("--verify", type=int, default=3,
                    help="load N random records per written jsonl through SceneReconDataset (0 = skip)")
    args = ap.parse_args()

    src_dir = os.path.join(args.data_root, args.src_dir)
    out_dir = os.path.join(args.data_root, args.out_dir)
    src_files = sorted(glob.glob(os.path.join(src_dir, "scene_recon_*.jsonl")))
    if not src_files:
        raise SystemExit(f"no scene_recon_*.jsonl under {src_dir}")
    bench_path = os.path.join(args.recons_root, args.bench_map)
    bench = {SEQ_RE.search(k).group(1) for k in json.load(open(bench_path))}
    print(f"[co3d-train] src={src_dir} ({len(src_files)} categories)  bench seqs={len(bench)} ({bench_path})")

    check_out_path(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    check_out_path(out_dir)

    stats = new_stats()
    written, leaked, rows, heldout_lines = [], [], [], []
    tot = {"clean": 0, "train": 0, "test_or_val": 0, "unlisted": 0, "bad_t": 0, "kept": 0, "bench_in_clean": 0}
    for sf in src_files:
        cat = os.path.basename(sf)[len("scene_recon_"):-len(".jsonl")]
        sl_path = find_set_list(args.co3d_root, cat, args.set_list)
        if sl_path is None:
            raise SystemExit(f"[co3d-train] no {args.set_list} for category {cat} under {args.co3d_root}")
        sl = json.load(open(sl_path))
        train_seqs = {e[0] for e in sl["train"]}
        heldout = {e[0] for k in sl if k != "train" for e in sl[k]}
        assert not (train_seqs & heldout), f"{cat}: set list train/held-out overlap"
        c = {"clean": 0, "train": 0, "test_or_val": 0, "unlisted": 0, "bad_t": 0, "kept": 0, "bench_in_clean": 0}
        out_lines = []
        for line in iter_jsonl_lines(sf):
            rec = json.loads(line)
            c["clean"] += 1
            m = SEQ_RE.search(rec["scene"])
            if m is None or rec["scene"] != f"{cat}_{m.group(1)}":
                raise SystemExit(f"[co3d-train] unexpected scene name {rec['scene']!r} in {sf}")
            seq = m.group(1)
            c["bench_in_clean"] += seq in bench
            if seq not in train_seqs:
                c["test_or_val" if seq in heldout else "unlisted"] += 1
                if seq in heldout and not bad_translation(rec):
                    rec["is_metric"] = False
                    absolutize_record(rec, sf, stats)
                    heldout_lines.append(dumps(rec))
                continue
            c["train"] += 1
            if bad_translation(rec):
                c["bad_t"] += 1
                continue
            rec["is_metric"] = False
            absolutize_record(rec, sf, stats)
            out_lines.append(dumps(rec))
            if seq in bench:
                leaked.append(rec["scene"])
        c["kept"] = len(out_lines)
        op = os.path.join(out_dir, os.path.basename(sf))
        check_out_path(op)
        write_lines_atomic(op, out_lines)
        written.append(op)
        for k in tot:
            tot[k] += c[k]
        rows.append((cat, c))

    print("category        clean  in_train  heldout  unlisted  bad_t  kept  (bench seqs in clean)")
    for cat, c in rows:
        print(f"{cat:14s} {c['clean']:6d} {c['train']:9d} {c['test_or_val']:8d} {c['unlisted']:9d} "
              f"{c['bad_t']:6d} {c['kept']:5d}  ({c['bench_in_clean']})")
    print(f"{'TOTAL':14s} {tot['clean']:6d} {tot['train']:9d} {tot['test_or_val']:8d} {tot['unlisted']:9d} "
          f"{tot['bad_t']:6d} {tot['kept']:5d}  ({tot['bench_in_clean']})")
    print(f"[co3d-train] wrote {len(written)} files ({tot['kept']} records) -> {out_dir}")
    print(f"[co3d-train] relative paths rewritten: {stats['rewritten']} (unresolved: {stats['unresolved']})")

    rc = 0
    if leaked:
        print(f"[co3d-train] HARD CHECK FAILED: {len(leaked)} benchmark sequences in the train index: {leaked[:10]}")
        rc = 2
    else:
        print(f"[co3d-train] HARD CHECK OK: 0 of {len(bench)} CO3Dv2 relpose benchmark sequences in the train index")

    if args.heldout:
        ho_path = os.path.join(args.data_root, args.heldout)
        check_out_path(ho_path)
        write_lines_atomic(ho_path, heldout_lines)
        written.append(ho_path)
        print(f"[co3d-heldout] {len(heldout_lines)} fewview_dev val/test records (is_metric=false) -> {ho_path}")

    if args.v9_subset:
        sub_path = os.path.join(args.data_root, args.v9_subset)
        check_out_path(sub_path)
        lines = []
        for sf in src_files:  # sorted filename order == the launcher's `cat scene_recon_*.jsonl`
            lines += list(iter_jsonl_lines(sf))
        keep = [ln for i, ln in enumerate(lines, 1) if i % args.v9_stride == 1][: args.v9_max]
        sstats = new_stats()
        out = []
        for ln in keep:  # verbatim unless a relative path has to be absolutized
            rec = json.loads(ln)
            out.append(dumps(rec) if absolutize_record(rec, src_files[0], sstats) else ln)
        write_lines_atomic(sub_path, out)
        written.append(sub_path)
        print(f"[co3d-v9-subset] {len(lines)} clean records -> NR%{args.v9_stride}==1, first {args.v9_max}: "
              f"{len(out)} records -> {sub_path} (relative paths rewritten: {sstats['rewritten']})")

    if args.verify > 0:
        n_fail = verify_with_dataset(written, args.verify)
        print(f"[co3d-train] verify: {args.verify} random records x {len(written)} files, failures={n_fail}")
        rc = rc or (3 if n_fail else 0)
    sys.exit(rc)


if __name__ == "__main__":
    main()
