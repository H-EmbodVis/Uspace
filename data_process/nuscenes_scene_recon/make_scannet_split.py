#!/usr/bin/env python
"""
Split the ScanNet-v2 scene-recon index into the OFFICIAL train / val scenes.

WHY: extract_scannet_scene_recon.py indexes every extracted scan without a split,
so the v9 training mix (scannet_scene_recon/scene_recon_scannet.jsonl, 1782
segment records) also contained the official val scans. v10 trains on the
official train split and keeps val for held-out diagnostics.

INPUT  : $USPACE_DATA_ROOT/scene_recon/scannet_scene_recon/scene_recon_scannet.jsonl
         $SU/data/ScanNet-v2/metadata/scannetv2_{train,val}.txt   (1201 / 312 scans)
OUTPUT : $USPACE_DATA_ROOT/scene_recon/scannet_split/scene_recon_scannet_train.jsonl
         $USPACE_DATA_ROOT/scene_recon/scannet_split/scene_recon_scannet_val.jsonl
         $USPACE_DATA_ROOT/scene_recon/scannet_split/scene_recon_scannet_unassigned.jsonl
           (records whose scan is in neither list; never used for training)

A record is assigned by the scan id `sceneXXXX_YY` found in its `scene` field
(e.g. "scene0005_00__seg00" -> scene0005_00). Records are copied verbatim unless a
relative path has to be absolutized with the loader's rules
(derived_index_utils.absolutize_record).

Usage:
    python3 data_process/nuscenes_scene_recon/make_scannet_split.py [--verify 3]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from derived_index_utils import (  # noqa: E402
    absolutize_record, check_out_path, data_root_default, dumps, iter_jsonl_lines,
    new_stats, raw_root, verify_with_dataset, write_lines_atomic)

SCAN_RE = re.compile(r"(scene\d{4}_\d{2})")


def read_list(path: str) -> set[str]:
    with open(path) as f:
        return {ln.strip() for ln in f if ln.strip()}


def main():
    raw = raw_root()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=data_root_default())
    ap.add_argument("--src", default="scannet_scene_recon/scene_recon_scannet.jsonl")
    ap.add_argument("--out_dir", default="scannet_split")
    ap.add_argument("--meta_dir", default=os.path.join(raw, "ScanNet-v2", "metadata"))
    ap.add_argument("--verify", type=int, default=3,
                    help="load N random records per written jsonl through SceneReconDataset (0 = skip)")
    args = ap.parse_args()

    src = os.path.join(args.data_root, args.src)
    out_dir = os.path.join(args.data_root, args.out_dir)
    train_ids = read_list(os.path.join(args.meta_dir, "scannetv2_train.txt"))
    val_ids = read_list(os.path.join(args.meta_dir, "scannetv2_val.txt"))
    assert not (train_ids & val_ids), "official train/val lists overlap"
    print(f"[scannet-split] src={src}  official scans: train {len(train_ids)}, val {len(val_ids)}")

    check_out_path(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    check_out_path(out_dir)

    stats = new_stats()
    buckets = {"train": [], "val": [], "unassigned": []}
    scans = {"train": set(), "val": set(), "unassigned": set()}
    frames = Counter()
    for line in iter_jsonl_lines(src):
        rec = json.loads(line)
        m = SCAN_RE.search(rec["scene"])
        scan = m.group(1) if m else None
        split = "train" if scan in train_ids else "val" if scan in val_ids else "unassigned"
        buckets[split].append(dumps(rec) if absolutize_record(rec, src, stats) else line)
        scans[split].add(scan or rec["scene"])
        frames[split] += len(rec["frames"])

    written = []
    for split, lines in buckets.items():
        op = os.path.join(out_dir, f"scene_recon_scannet_{split}.jsonl")
        check_out_path(op)
        write_lines_atomic(op, lines)
        written.append(op)
        print(f"[scannet-split] {split:10s}: {len(lines):5d} records, {len(scans[split]):5d} scans, "
              f"{frames[split]:7d} frames -> {op}")
    n_tot = sum(len(v) for v in buckets.values())
    print(f"[scannet-split] total {n_tot} records; official scans with no record: "
          f"train {len(train_ids - scans['train'])}, val {len(val_ids - scans['val'])}")
    if scans["unassigned"]:
        print(f"[scannet-split] unassigned scans (excluded from train): {sorted(scans['unassigned'])[:20]}")
    print(f"[scannet-split] relative paths rewritten: {stats['rewritten']} (unresolved: {stats['unresolved']})")

    rc = 0
    if args.verify > 0:
        n_fail = verify_with_dataset([p for p, k in zip(written, buckets) if buckets[k]], args.verify)
        print(f"[scannet-split] verify: {args.verify} random records per non-empty file, failures={n_fail}")
        rc = 3 if n_fail else 0
    sys.exit(rc)


if __name__ == "__main__":
    main()
