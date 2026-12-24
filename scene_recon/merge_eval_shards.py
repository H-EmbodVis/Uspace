"""Merge per-shard eval JSONs from eval_scene_recon.py --num_shards N back into
one report with the EXACT same schema and values a single-process run produces.

Pose / cambrian-pose: shards dump raw per-scene metric dicts
(pose_per_scene / pose_cambrian_aligned_per_scene), so concatenating the lists
and re-running the same avg/ratio_stats aggregation reproduces the single-run
numbers exactly (percentiles included).

Depth: per-frame rows are not dumped, but every aggregate is a plain mean over
frames, so a frame-count-weighted mean of the shard aggregates is exact.

v10: shards also dump per-window rows of the new
metric families (v10_per_scene) and of the identity-rotation baseline
(identity_per_scene); their per-source aggregates are rebuilt from the rows with
the SAME functions eval_scene_recon.py uses (they live here, torch-free, and the
eval imports them), so merged == single-run. The macro-average rows (mean over
sources) and the run metadata (geom_norm, v10_config, pad_short, record_list,
to_metric labels, metric_anchor, depth_normalizer, load) are carried over.

Usage:
    python merge_eval_shards.py --shards shard_0.json shard_1.json ... --out merged.json
"""
import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np


def avg(dicts, key):
    vals = [d[key] for d in dicts if not np.isnan(d.get(key, np.nan))]
    return float(np.mean(vals)) if vals else float("nan")


def ratio_stats(dicts, key):
    vals = np.array([d[key] for d in dicts if np.isfinite(d.get(key, np.nan))], dtype=np.float64)
    if vals.size == 0:
        return {}
    return {
        f"{key}_mean": float(vals.mean()),
        f"{key}_median": float(np.median(vals)),
        f"{key}_p10": float(np.percentile(vals, 10)),
        f"{key}_p90": float(np.percentile(vals, 90)),
        f"{key}_acc_0.9_1.1": float(((vals >= 0.9) & (vals <= 1.1)).mean() * 100),
        f"{key}_acc_0.8_1.2": float(((vals >= 0.8) & (vals <= 1.2)).mean() * 100),
        f"{key}_under_0.8": float((vals < 0.8).mean() * 100),
        f"{key}_over_1.2": float((vals > 1.2).mean() * 100),
    }


# ----------------------------------------------------------------------------
# Legacy per-source tables (unchanged keys / values).
# ----------------------------------------------------------------------------
def pose_table(d):
    return {
        "scenes": len(d),
        "rotMed": avg(d, "rot_deg_med"), "RRA@5": avg(d, "RRA@5"), "RRA@15": avg(d, "RRA@15"),
        "tAng": avg(d, "trans_ang_mean"), "RTA@5": avg(d, "RTA@5"), "RTA@15": avg(d, "RTA@15"),
        "ATE": avg(d, "ATE"),
        "metric_len_ratio": avg(d, "metric_len_ratio"),
        "metric_end_ratio": avg(d, "metric_end_ratio"),
        "pred_metric_len": avg(d, "pred_metric_len"),
        "gt_metric_len": avg(d, "gt_metric_len"),
        "pred_scale": avg(d, "pred_scale"),
        "gt_scale": avg(d, "gt_scale"),
        "scale_ratio": avg(d, "scale_ratio"),
        **ratio_stats(d, "scale_ratio"),
        **ratio_stats(d, "metric_len_ratio"),
        **ratio_stats(d, "metric_end_ratio"),
    }


def cambrian_table(d):
    return {
        "scenes": len(d),
        "ATE_m": avg(d, "ATE_m"),
        "RPE_T_m": avg(d, "RPE_T_m"),
        "RPE_R_deg": avg(d, "RPE_R_deg"),
    }


# ----------------------------------------------------------------------------
# v10 metric families (per-window rows -> per-source aggregates).
#   * turning-frame rotation: pooled over frames (sums in the rows);
#   * depth families: frame-weighted means (per-window frame count + means);
#   * scale / trajectory endpoints: mean (+ median, count) over windows with a
#     finite value.
# ----------------------------------------------------------------------------
V10_DEPTH_FAMILIES = ("metric_causal", "metric_offline", "metric_causal_oraclemask",
                      "metric_offline_oraclemask", "norm", "si")
V10_DEPTH_STATS = ("AbsRel", "RMSE", "d1")
V10_WINDOW_KEYS = (
    "rot_deg_med_u", "RRA@5_u", "RRA@15_u",
    "ATE_u", "ATE_metric", "ATE_se3_m_causal", "ATE_se3_m_offline",
    "abs_log_len_ratio_causal", "abs_log_len_ratio_offline",
    "scale_err_f0", "scale_err_last", "scale_err_f7", "scale_err_f15", "scale_err_f31",
    "traj_scale_err",
    "sig_hat_gtfree", "sig_hat_oracle", "log_sig_ratio_gtfree_oracle",   # anchor ckpts
)
IDENTITY_WINDOW_KEYS = ("rot_deg_med_u", "rot_deg_mean_u", "RRA@5_u", "RRA@15_u")


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _turn_agg(rows, out):
    tn = sum(int(r.get("turn_n", 0)) for r in rows)
    out["turn_frames"] = tn
    out["turn_windows"] = sum(1 for r in rows if int(r.get("turn_n", 0)) > 0)
    if tn > 0:
        out["turn_rot_deg_mean"] = float(sum(r.get("turn_rot_sum", 0.0) for r in rows) / tn)
        out["turn_RRA@5"] = float(100.0 * sum(r.get("turn_hits5", 0) for r in rows) / tn)
        out["turn_RRA@15"] = float(100.0 * sum(r.get("turn_hits15", 0) for r in rows) / tn)
    else:
        out["turn_rot_deg_mean"] = out["turn_RRA@5"] = out["turn_RRA@15"] = float("nan")


def _window_mean_agg(rows, keys, out):
    for k in keys:
        vals = np.array([r[k] for r in rows if _finite(r.get(k))], dtype=np.float64)
        out[k] = float(vals.mean()) if vals.size else float("nan")
        out[f"{k}_median"] = float(np.median(vals)) if vals.size else float("nan")
        out[f"{k}_n"] = int(vals.size)


def aggregate_v10(rows):
    """Per-source aggregate of eval_scene_recon.window_v10 rows."""
    out = {"windows": len(rows),
           "metric_windows": sum(1 for r in rows if r.get("is_metric")),
           "geom_ok_windows": sum(1 for r in rows if r.get("geom_ok", True)),
           "unique_frames": int(sum(int(r.get("n_unique", 0)) for r in rows))}
    _turn_agg(rows, out)
    _window_mean_agg(rows, V10_WINDOW_KEYS, out)
    for fam in V10_DEPTH_FAMILIES:
        n = sum(int(r.get(f"depth_{fam}_n", 0)) for r in rows)
        out[f"depth_{fam}_frames"] = n
        for st in V10_DEPTH_STATS:
            key = f"depth_{fam}_{st}"
            out[key] = (float(sum(int(r[f"depth_{fam}_n"]) * r[key] for r in rows
                                  if int(r.get(f"depth_{fam}_n", 0)) > 0) / n) if n > 0 else float("nan"))
    return out


def aggregate_identity(rows):
    """Per-source aggregate of the identity-rotation baseline rows."""
    out = {"windows": len(rows)}
    _turn_agg(rows, out)
    _window_mean_agg(rows, IDENTITY_WINDOW_KEYS, out)
    return out


def macro_row(table):
    """Macro average (each source weight 1) of every numeric key of a {source: {key: val}} table;
    NaN entries are skipped per key."""
    keys = []
    for row in table.values():
        for k, v in row.items():
            if k not in keys and isinstance(v, (int, float)) and not isinstance(v, bool):
                keys.append(k)
    out = {"n_sources": len(table)}
    for k in keys:
        vals = [row[k] for row in table.values() if _finite(row.get(k))]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out


def finish_report(report, pose_acc, camb_acc, v10_acc=None, ident_acc=None):
    """Fill the per-source tables, per-scene lists and macro rows of `report` from the
    per-scene accumulators (source -> list of dicts). `report["depth"]` (the legacy
    frame-mean table) must already be filled by the caller."""
    for src in sorted(pose_acc):
        report["pose"][src] = pose_table(pose_acc[src])
        report["pose_per_scene"][src] = pose_acc[src]
    for src in sorted(camb_acc):
        report["pose_cambrian_aligned"][src] = cambrian_table(camb_acc[src])
        report["pose_cambrian_aligned_per_scene"][src] = camb_acc[src]
    if v10_acc:
        report["v10"] = {src: aggregate_v10(v10_acc[src]) for src in sorted(v10_acc)}
        report["v10_per_scene"] = {src: v10_acc[src] for src in sorted(v10_acc)}
    if ident_acc:
        report["identity"] = {src: aggregate_identity(ident_acc[src]) for src in sorted(ident_acc)}
        report["identity_per_scene"] = {src: ident_acc[src] for src in sorted(ident_acc)}
    macro = {}
    for name in ("pose", "pose_cambrian_aligned", "depth", "v10", "identity"):
        if report.get(name):
            macro[name] = macro_row(report[name])
    report["macro"] = macro
    return report


# Metadata keys copied from the first shard into the merged report.
META_KEYS = ("ckpt", "frames", "timestamp", "jsonl", "geom_norm", "v10_config", "pad_short",
             "record_list", "to_metric", "identity_baseline", "legacy_depth_definition",
             "traj_anchor", "metric_anchor", "depth_normalizer", "turn_frame_deg", "depth_cap_m",
             "load", "selfnorm_train_mask", "eval_code", "inputs", "evo_version", "exclude_overlap",
             "legacy_overlap_warning")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    reports = [json.load(open(p)) for p in args.shards]
    base = reports[0]
    for p, r in zip(args.shards[1:], reports[1:]):
        for k in ("ckpt", "geom_norm", "pad_short", "record_list", "frames", "metric_anchor", "load",
                  "evo_version", "exclude_overlap"):
            if r.get(k) != base.get(k):
                print(f"[merge] WARNING: shard {p} has {k}={r.get(k)!r} != {base.get(k)!r}")
        # shards scored by different code (a tree edited mid-job) are not one evaluation
        ca = (base.get("eval_code") or {}).get("scoring_sha256")
        cb = (r.get("eval_code") or {}).get("scoring_sha256")
        if ca != cb:
            raise SystemExit(f"[merge] shard {p} was scored by other code (eval_code.scoring_sha256 "
                             f"{cb} != {ca} of {args.shards[0]}): re-run the job from one code version")

    pose_acc = defaultdict(list)
    camb_acc = defaultdict(list)
    v10_acc = defaultdict(list)
    ident_acc = defaultdict(list)
    depth_acc = defaultdict(list)  # src -> list of (frames, aggregate dict)
    for r in reports:
        for src, rows in r.get("pose_per_scene", {}).items():
            pose_acc[src] += rows
        for src, rows in r.get("pose_cambrian_aligned_per_scene", {}).items():
            camb_acc[src] += rows
        for src, rows in r.get("v10_per_scene", {}).items():
            v10_acc[src] += rows
        for src, rows in r.get("identity_per_scene", {}).items():
            ident_acc[src] += rows
        for src, agg in r.get("depth", {}).items():
            depth_acc[src].append((agg["frames"], agg))

    report = {k: base[k] for k in META_KEYS if k in base}
    report["merged_from_shards"] = len(reports)
    report.update({"pose": {}, "pose_cambrian_aligned": {}, "depth": {},
                   "pose_per_scene": {}, "pose_cambrian_aligned_per_scene": {}})
    for src in sorted(depth_acc):
        rows = depth_acc[src]
        total = sum(n for n, _ in rows)
        if total == 0:
            continue

        def wmean(key):
            return float(sum(n * a[key] for n, a in rows) / total)

        report["depth"][src] = {
            "frames": total,
            "AbsRel": wmean("AbsRel"), "RMSE": wmean("RMSE"), "d1": wmean("d1"),
            "AbsRel_si": wmean("AbsRel_si"), "d1_si": wmean("d1_si"),
        }
    finish_report(report, pose_acc, camb_acc, v10_acc, ident_acc)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    n_scenes = sum(v["scenes"] for v in report["pose"].values())
    print(f"[merge] {len(reports)} shards, {n_scenes} scenes -> {args.out}")


if __name__ == "__main__":
    main()
