#!/usr/bin/env python
"""
Held-out splits for the two v9 sources that had none: TartanAir and BlendedMVS.

WHY: v9 trained on every TartanAir / BlendedMVS record, so neither source had
held-out windows for the in-domain eval or the frozen diagnostics manifests.
v10 holds out whole environments / scenes (never single trajectories, which would
leak the same geometry into train).

RULE (deterministic, no RNG): sort the unit names by sha1(name).hexdigest() and
hold out the first K.
  * TartanAir: unit = environment name, the path component before `Data_<diff>`
    in the frame paths (asserted equal to the `<env>_` prefix of `scene`);
    K = 8 of 74.
  * BlendedMVS: unit = the native scene id = the dataset directory holding
    `blended_images/` (asserted equal to `scene` minus its "blendedmvs_" prefix);
    K = 12 of 113.

INPUT  : $USPACE_DATA_ROOT/scene_recon/tartanair_index/scene_recon_tartanair.jsonl
         $USPACE_DATA_ROOT/scene_recon/blendedmvs_index/scene_recon_blendedmvs.jsonl
OUTPUT : $USPACE_DATA_ROOT/scene_recon/tartanair_split/scene_recon_tartanair_{train,val}.jsonl
         $USPACE_DATA_ROOT/scene_recon/blendedmvs_split/scene_recon_blendedmvs_{train,val}.jsonl
Records are copied verbatim unless a relative path has to be absolutized with the
loader's rules (derived_index_utils.absolutize_record; both sources store absolute
paths today).

Usage:
    python3 data_process/nuscenes_scene_recon/make_heldout_splits.py [--verify 3]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from derived_index_utils import (  # noqa: E402
    absolutize_record, check_out_path, data_root_default, dumps, iter_jsonl_lines,
    new_stats, verify_with_dataset, write_lines_atomic)


def sha1_order(names) -> list[str]:
    return sorted(set(names), key=lambda n: hashlib.sha1(n.encode("utf-8")).hexdigest())


def tartanair_unit(rec: dict) -> str:
    parts = rec["frames"][0]["image"].replace("\\", "/").split("/")
    k = next(i for i, p in enumerate(parts) if p.startswith("Data_"))
    env = parts[k - 1]
    if not rec["scene"].startswith(env + "_"):
        raise SystemExit(f"[tartanair] env {env!r} from the path does not prefix scene {rec['scene']!r}")
    return env


def blendedmvs_unit(rec: dict) -> str:
    parts = rec["frames"][0]["image"].replace("\\", "/").split("/")
    sid = parts[parts.index("blended_images") - 1]
    if rec["scene"] != f"blendedmvs_{sid}":
        raise SystemExit(f"[blendedmvs] scene id {sid!r} from the path does not match scene {rec['scene']!r}")
    return sid


SPLITS = {
    # name: (src jsonl rel. to data_root, out dir, out prefix, unit fn, n_heldout)
    "tartanair": ("tartanair_index/scene_recon_tartanair.jsonl", "tartanair_split",
                  "scene_recon_tartanair", tartanair_unit, 8),
    "blendedmvs": ("blendedmvs_index/scene_recon_blendedmvs.jsonl", "blendedmvs_split",
                   "scene_recon_blendedmvs", blendedmvs_unit, 12),
}


def split_one(name: str, data_root: str, n_heldout: int | None) -> list[str]:
    src_rel, out_rel, prefix, unit_fn, k_default = SPLITS[name]
    k = k_default if n_heldout is None else n_heldout
    src = os.path.join(data_root, src_rel)
    out_dir = os.path.join(data_root, out_rel)
    lines = list(iter_jsonl_lines(src))
    recs = [json.loads(ln) for ln in lines]
    units = [unit_fn(r) for r in recs]
    order = sha1_order(units)
    if k >= len(order):
        raise SystemExit(f"[{name}] cannot hold out {k} of {len(order)} units")
    val_units = set(order[:k])
    print(f"[{name}] src={src}: {len(recs)} records, {len(order)} units; "
          f"held out (first {k} by sha1): {order[:k]}")

    check_out_path(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    check_out_path(out_dir)
    stats = new_stats()
    buckets = {"train": [], "val": []}
    nunits = {"train": set(), "val": set()}
    nframes = {"train": 0, "val": 0}
    for ln, rec, u in zip(lines, recs, units):
        split = "val" if u in val_units else "train"
        buckets[split].append(dumps(rec) if absolutize_record(rec, src, stats) else ln)
        nunits[split].add(u)
        nframes[split] += len(rec["frames"])
    written = []
    for split, out in buckets.items():
        op = os.path.join(out_dir, f"{prefix}_{split}.jsonl")
        check_out_path(op)
        write_lines_atomic(op, out)
        written.append(op)
        print(f"[{name}] {split:5s}: {len(out):5d} records, {len(nunits[split]):4d} units, "
              f"{nframes[split]:8d} frames -> {op}")
    assert not (nunits["train"] & nunits["val"]), f"{name}: unit in both splits"
    assert len(buckets["train"]) + len(buckets["val"]) == len(recs)
    print(f"[{name}] relative paths rewritten: {stats['rewritten']} (unresolved: {stats['unresolved']})")
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=data_root_default())
    ap.add_argument("--only", nargs="+", choices=sorted(SPLITS), default=sorted(SPLITS))
    ap.add_argument("--verify", type=int, default=3,
                    help="load N random records per written jsonl through SceneReconDataset (0 = skip)")
    args = ap.parse_args()

    written = []
    for name in args.only:
        written += split_one(name, args.data_root, None)
    rc = 0
    if args.verify > 0:
        n_fail = verify_with_dataset(written, args.verify)
        print(f"[heldout] verify: {args.verify} random records x {len(written)} files, failures={n_fail}")
        rc = 3 if n_fail else 0
    sys.exit(rc)


if __name__ == "__main__":
    main()
