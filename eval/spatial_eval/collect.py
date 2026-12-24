"""Collect the Uspace row of paper Tab. 2 (spatial understanding) and of the per-category supplementary tables from the
score files of scripts/eval_spatial.sh, and compare them with the published rows.

    python eval/spatial_eval/collect.py --out_dir outputs/spatial [--expect 4b|9b]

Main columns (Tab. 2): OST-Bench Avg / State / Info / AO (official OST_evaluator: Overall / A_state / A_info / AO),
Stream3D-Bench Avg (mean of the 9 cells NA / MCA / OEA x Backward / Realtime / Forward, OEA judged with the "fallback"
template) / Bwd. / RT / Fwd. (mean of the 3 cells of a mode) / ATA (beta = alpha 0.5), VSI-Bench Avg / Num. / MC
(official aggregation: per-task mean, the three rel_direction levels averaged into one task; Num. = mean of the 4 MRA
tasks, MC = mean of the 4 accuracy tasks, Avg = mean of the 8 tasks), MindCube-Tiny Avg / Rot. / Among / Around.
Supplementary columns: VSI-Bench debiased + the 8 tasks, OST-Bench answer formats, the 9 Stream3D-Bench cells.
Writes <out_dir>/uspace_tab2.json. "ok" = the value rounded to one decimal equals the printed paper value.
"""
import argparse
import json
import os.path as osp
from collections import defaultdict

MAIN = ["ost_avg", "ost_state", "ost_info", "ost_ao", "s3d_avg", "s3d_bwd", "s3d_rt", "s3d_fwd", "s3d_ata",
        "vsi_avg", "vsi_num", "vsi_mc", "mc_avg", "mc_rot", "mc_among", "mc_around"]
NUM = ["object_counting", "object_abs_distance", "object_size_estimation", "room_size_estimation"]
MC = ["object_rel_distance", "object_rel_direction", "route_planning", "obj_appearance_order"]
SUPPL = (["vsi_debiased"] + [f"vsi_{t}" for t in NUM + MC]
         + ["ost_judgement", "ost_temporal", "ost_counting", "ost_estimation"]
         + [f"s3d_{m}_{t}" for m in ("bwd", "rt", "fwd") for t in ("na", "mca", "oea")])
PAPER = {  # Tab. 2 Uspace rows, then the supplementary VSI-Bench / OST-Bench / Stream3D-Bench tables (same column order)
    "4b": [65.9, 64.4, 80.6, 54.0, 67.5, 64.3, 67.4, 70.9, 96.1, 74.2, 74.5, 74.0, 88.8, 67.5, 95.2, 90.4,
           68.2, 76.2, 63.9, 77.3, 80.7, 75.8, 88.7, 45.4, 86.1,
           77.4, 51.7, 76.8, 52.7,
           57.0, 78.8, 57.1, 66.7, 71.2, 64.3, 61.8, 83.3, 67.7],
    "9b": [66.3, 62.6, 82.4, 54.9, 67.2, 63.6, 68.7, 69.3, 96.1, 74.0, 74.0, 74.1, 92.5, 82.5, 95.8, 92.4,
           67.6, 75.3, 62.8, 77.4, 80.4, 73.8, 89.9, 45.9, 86.7,
           77.7, 52.2, 76.8, 53.7,
           58.8, 78.3, 53.8, 64.7, 76.3, 65.1, 59.8, 81.8, 66.3],
}
COLS = MAIN + SUPPL


def vsi_split(path):
    per = defaultdict(list)
    for line in open(path):
        d = json.loads(line)
        s = d.get("MRA:.5:.95:.05")
        if s is None:
            s = d.get("accuracy")
        per[d["question_type"]].append(float(s))
    task = {k: 100 * sum(v) / len(v) for k, v in per.items()}
    rd = [task.pop(k) for k in ("object_rel_direction_easy", "object_rel_direction_medium", "object_rel_direction_hard")]
    task["object_rel_direction"] = sum(rd) / 3
    num = sum(task[k] for k in NUM) / 4
    mc = sum(task[k] for k in MC) / 4
    return (num + mc) / 2, num, mc, task


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--stream3d_dir", default=None, help="default <out_dir>/stream3d")
    ap.add_argument("--template", default="fallback")
    ap.add_argument("--expect", choices=sorted(PAPER), default=None)
    a = ap.parse_args()
    O = osp.abspath(a.out_dir)
    S = osp.abspath(a.stream3d_dir or osp.join(O, "stream3d"))
    r = {}
    p = osp.join(O, "ost", "score.json")
    if osp.isfile(p):
        s = json.load(open(p))["summary"]
        r.update(ost_avg=s["Overall"], ost_state=s["A_state"], ost_info=s["A_info"], ost_ao=s["AO"],
                 ost_judgement=s["Judgement"], ost_temporal=s["Temporal-loc"], ost_counting=s["Counting"],
                 ost_estimation=s["Estimation"])
    p = osp.join(O, "vsibench", "per_item_scored.jsonl")
    if osp.isfile(p):
        avg, num, mc, task = vsi_split(p)
        r.update(vsi_avg=avg, vsi_num=num, vsi_mc=mc, **{f"vsi_{k}": v for k, v in task.items()})
        s = json.load(open(osp.join(O, "vsibench", "score.json")))["summary"]
        r.update(vsi_overall_official=s["overall"], vsi_debiased=s["debiased_overall"])
    p = osp.join(O, "mindcube", "score.json")
    if osp.isfile(p):
        s = json.load(open(p))["summary"]
        r.update(mc_avg=s["overall"], mc_rot=s["rotation"], mc_among=s["among"], mc_around=s["around"])
    p = osp.join(S, "score.json")
    if osp.isfile(p):
        s = json.load(open(p))
        r["s3d_ata"] = s["ATA_alpha0.5"]
        for m, k in (("bwd", "Backward"), ("rt", "Realtime"), ("fwd", "Forward")):
            r[f"s3d_{m}_na"], r[f"s3d_{m}_mca"] = s["NA_MCA"][f"{k}_NA_avg"], s["NA_MCA"][f"{k}_MCA_avg"]
    p = osp.join(S, f"score_oea_{a.template}.json")
    if osp.isfile(p):
        s = json.load(open(p))
        for m, k in (("bwd", "Backward"), ("rt", "Realtime"), ("fwd", "Forward")):
            r[f"s3d_{m}_oea"] = s.get(f"{k}_OEA_avg")
        if s.get("Avg_9cells") is not None:
            r.update(s3d_avg=s["Avg_9cells"], s3d_bwd=s["mode_avg"]["Backward"], s3d_rt=s["mode_avg"]["Realtime"],
                     s3d_fwd=s["mode_avg"]["Forward"])
    ref = dict(zip(COLS, PAPER[a.expect])) if a.expect else {}
    missing = [c for c in COLS if r.get(c) is None]
    ok = {c: round(r[c], 1) == ref[c] for c in COLS if ref and r.get(c) is not None}
    json.dump(dict(metrics=r, missing=missing, paper=ref, match=ok), open(osp.join(O, "uspace_tab2.json"), "w"), indent=1)
    print("column\tvalue" + (f"\tpaper_{a.expect}\tok" if ref else ""))
    for c in COLS:
        if c == SUPPL[0]:
            print("# supplementary tables")
        v = r.get(c)
        row = f"{c}\t{'' if v is None else round(v, 2)}"
        if ref:
            row += f"\t{ref[c]}\t{'' if v is None else ('yes' if ok[c] else 'NO')}"
        print(row)
    print("missing:", missing or "none")
    if ref:
        print(f"matching the paper: {sum(ok.values())}/{len(ok)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
