"""Collect every geometry number of one model into the column order of paper Tab. 1 and the supplementary
video-geometry table, and compare with the published Uspace rows.

  python eval/geometry/collect.py --out_dir outputs/geometry --name uspace [--expect 4b|9b]

Reads (all under --out_dir, as written by scripts/eval_geometry.sh):
  monodepth/{sintel,nyu-v2}-metric.csv                    mono depth, per-image scale alignment (harness)
  mv_recon/{ETH3D,7scenes-dense}-metric.csv               native point maps, row <name>_predpose_causal (harness)
  scores/<name>_co3d51.json                               Co3Dv2 all 51 (score_co3d51.py)
  scores/videodepth/<ds>-metric-scale&shift-<name>.csv    video depth (score_video_depth.py)
  scores/scannet_pose_<name>.json                         ScanNet video pose (score_scannet_pose.py)
  relpose-distance/{sintel,tum}-metric.csv                Sintel / TUM-dynamics video pose (harness)
Writes scores/<name>_paper_geometry.{json,tsv}.
"""
import argparse
import csv
import json
import os
import os.path as osp

COLS = ["sintel_absrel", "sintel_d1", "nyu_absrel", "nyu_d1", "eth3d_acc", "eth3d_comp", "7sc_acc", "7sc_comp",
        "co3d51_rra30", "co3d51_rta30", "co3d51_auc30",
        "vd_scannet_absrel", "vd_scannet_d1", "vd_sintel_absrel", "vd_sintel_d1", "vd_kitti_absrel", "vd_kitti_d1",
        "vp_scannet_ate", "vp_scannet_rpe_r", "vp_sintel_ate", "vp_sintel_rpe_r", "vp_tum_ate", "vp_tum_rpe_r"]
# Values printed in the paper (Tab. 1 Uspace rows; Sintel video depth and TUM-dynamics from the supplementary
# video-geometry table).
PAPER = {
    "4b": [0.326, 0.568, 0.083, 0.928, 0.817, 0.847, 0.042, 0.029, 97.93, 94.11, 75.80,
           0.056, 0.964, 0.322, 0.590, 0.077, 0.944, 0.065, 0.767, 0.168, 0.699, 0.056, 0.669],
    "9b": [0.365, 0.568, 0.085, 0.923, 0.790, 0.718, 0.044, 0.028, 97.67, 93.88, 74.78,
           0.057, 0.967, 0.314, 0.567, 0.076, 0.941, 0.064, 0.772, 0.179, 0.699, 0.051, 0.625],
}


def csv_row(path, model):
    if not osp.isfile(path):
        return None
    rows = [r for r in csv.DictReader(open(path)) if r.get("model") == model]
    return rows[-1] if rows else None


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--expect", choices=sorted(PAPER), default=None, help="compare with the paper row")
    a = ap.parse_args()
    O, N = osp.abspath(a.out_dir), a.name
    SC = osp.join(O, "scores")
    r, src = {}, {}
    for ds, key in (("sintel", "sintel"), ("nyu-v2", "nyu")):
        p = osp.join(O, "monodepth", f"{ds}-metric.csv")
        v = csv_row(p, N)
        if v:
            r[f"{key}_absrel"], r[f"{key}_d1"] = num(v["Abs Rel"]), num(v["δ < 1.25"])
            src[f"mono_{key}"] = p
    for ds, key in (("ETH3D", "eth3d"), ("7scenes-dense", "7sc")):
        p = osp.join(O, "mv_recon", f"{ds}-metric.csv")
        v = csv_row(p, N + "_predpose_causal")
        if v:
            r[f"{key}_acc"], r[f"{key}_comp"] = num(v["Acc-mean"]), num(v["Comp-mean"])
            src[f"mv_{key}"] = p
    p = osp.join(SC, f"{N}_co3d51.json")
    if osp.isfile(p):
        d = json.load(open(p))
        assert d["n_sequences"] == 2508, d["n_sequences"]
        r.update(co3d51_rra30=d["metrics"]["rra30"], co3d51_rta30=d["metrics"]["rta30"],
                 co3d51_auc30=d["metrics"]["auc30"])
        src["co3d51"] = p
    for ds, key in (("scannetv2", "scannet"), ("sintel", "sintel"), ("kitti", "kitti")):
        p = osp.join(SC, "videodepth", f"{ds}-metric-scale&shift-{N}.csv")
        v = csv_row(p, N)
        if v:
            r[f"vd_{key}_absrel"], r[f"vd_{key}_d1"] = float(v["Abs Rel"]), float(v["δ < 1.25"])
            src[f"vd_{key}"] = p
    p = osp.join(SC, f"scannet_pose_{N}.json")
    if osp.isfile(p):
        ag = [x for x in json.load(open(p))["aggregates"] if x["model"] == N][0]
        assert ag["n_sequences"] == 100, ag
        r.update(vp_scannet_ate=ag["ATE"], vp_scannet_rpe_r=ag["RPE_rot"])
        src["vp_scannet"] = p
    for ds in ("sintel", "tum"):
        p = osp.join(O, "relpose-distance", f"{ds}-metric.csv")
        v = csv_row(p, N)
        if v:
            r[f"vp_{ds}_ate"], r[f"vp_{ds}_rpe_r"] = num(v["ATE"]), num(v["RPE rot"])
            src[f"vp_{ds}"] = p
    missing = [c for c in COLS if r.get(c) is None]
    os.makedirs(SC, exist_ok=True)
    ref = dict(zip(COLS, PAPER[a.expect])) if a.expect else {}
    # printed precision: 2 decimals for Co3Dv2 (percent), 3 for everything else
    ok = {c: round(r[c], 2 if c.startswith("co3d") else 3) == ref[c] for c in COLS if ref and r.get(c) is not None}
    with open(osp.join(SC, f"{N}_paper_geometry.json"), "w") as f:
        json.dump(dict(model=N, metrics=r, missing=missing, sources=src, paper=ref, match=ok), f, indent=1)
    lines = ["column\t" + N + (f"\tpaper_{a.expect}\tok" if ref else "")]
    for c in COLS:
        v = r.get(c)
        row = f"{c}\t{'' if v is None else round(v, 4)}"
        if ref:
            row += f"\t{ref[c]}\t{'' if v is None else ('yes' if ok[c] else 'NO')}"
        lines.append(row)
    open(osp.join(SC, f"{N}_paper_geometry.tsv"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("missing:", missing or "none")
    if ref:
        print(f"matching the paper: {sum(ok.values())}/{len(ok)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
