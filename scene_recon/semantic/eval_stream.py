"""Streaming evaluation of Uspace on Stream3D-Bench (paper Tab. 2 "Stream3D-Bench" columns, incl. answer-timing
accuracy). The model is semantic.engine.StreamingUspace, driven frame by frame:

  one stream per question, frames at the benchmark rate (1 fps) from t=0; the question is attached to frame
  question_time; Silence is teacher-forced before it (no question pending); afterwards the model's own decision
  (Silence / Standby / Response) is committed every frame until it responds -> prediction + prediction_answer_time.
  If it is still silent at the last frame of the item, a Response is forced there (`forced` in the record).
  Questions of one video share the stream prefix (cache snapshot / restore).
Scores: official NA + MCA (Stream3D-VLM compute_score-NA+MCA.py), ATA with the official asymmetric rule
(compute_answer-timing-accuracy.py; alpha 0.5 = the paper's beta, also alpha 2.0 = the script default). The open-ended
(OEA) cells are judged afterwards by eval/spatial_eval/stream3d_judge.py (GPT-4o, "fallback" template).

    python -m semantic.eval_stream infer --bench stream3d --ckpt <camera_head.pt> --run_dir <dir> [--shard k/n] [--subset N]
    python -m semantic.eval_stream score --bench stream3d --run_dir <dir>
(run from scene_recon/; item loading and the official scorers come from the spatial_eval package, SE_CODE_DIR,
default <repo>/eval)
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import socket
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
EXP = os.environ.get("SE_CODE_DIR") or os.path.join(REPO, "eval")
if EXP not in sys.path:
    sys.path.insert(0, EXP)

from semantic.layout import RESPONSE, SILENCE, STANDBY, STATE_NAMES  # noqa: E402


def bench_mod(name):
    if name == "stream3d":
        from spatial_eval.bench import stream3d as B
    else:
        raise SystemExit(f"unknown bench {name}")
    return B


def select_items(bench, items, subset, seed=0):
    """Deterministic subset, stratified by (dataset, mode); whole-list order kept. subset 0 = all."""
    if not subset or subset >= len(items):
        return items
    rng = random.Random(seed)
    strata = collections.defaultdict(list)
    for it in items:
        strata[(it["dataset_type"], it["question_mode"])].append(it)
    keep = set()
    for k, xs in sorted(strata.items()):
        n = max(1, round(subset * len(xs) / len(items)))
        keep.update(x["qid"] for x in rng.sample(xs, min(n, len(xs))))
    return [it for it in items if it["qid"] in keep]


def open_rgb(p):
    from PIL import Image
    with Image.open(p) as im:
        return im.convert("RGB")


def run_s3d_video(eng, items, opts, frame_cache):
    """items: the questions of one video (same images list prefix). Returns one record per question."""
    root = opts["image_root"]
    fps = float(items[0].get("sampling_fps") or 1.0)
    imgs = max((it["images"] for it in items), key=len)
    by_q = collections.defaultdict(list)
    for it in items:
        by_q[int(it["num_question_frames"]) - 1].append(it)
    # as the official evaluate.py, no cap: frames keep coming until the model answers or the item's frames end
    # (opts wait_s: stop waiting wait_s seconds after the GT answer time instead; not used for the paper)
    wait_s = opts.get("wait_s")
    force_gt = bool(opts.get("force_at_gt", False))

    def frame(k):
        if k not in frame_cache:
            frame_cache[k] = open_rgb(os.path.join(root, imgs[k]))
        return frame_cache[k]

    recs = []
    eng.reset()
    last_q = max(by_q)
    for k in range(0, last_q + 1):
        if k in by_q:
            snap = eng.snapshot()
            for it in by_q[k]:
                eng.restore(snap)
                a_t = float(it["answer_for_test_time"])
                n_it = len(it["images"])
                k_end = n_it - 1 if wait_s is None else min(n_it - 1, int(math.floor((a_t + float(wait_s)) * fps + 1e-6)))
                k_gt = int(round(a_t * fps))
                pred = None
                forced = False
                decisions = []
                for kk in range(k, k_end + 1):
                    ev = eng.observe(frame(kk), kk / fps, it["question_for_test"] if kk == k else None)
                    st = ev["state"]
                    decisions.append((kk, STATE_NAMES[st][:3], round(ev["probs"][RESPONSE], 3)))
                    if force_gt:
                        st = RESPONSE if kk >= k_gt else (SILENCE if kk < k else STANDBY)
                    elif kk == k_end and st != RESPONSE:
                        st, forced = RESPONSE, True
                    if st == RESPONSE:
                        pred = (eng.commit(RESPONSE, max_new_tokens=opts.get("max_new_tokens", 64)), kk / fps)
                        break
                    eng.commit(st)
                recs.append({"qid": it["qid"], "pred": pred[0] if pred else "", "pred_time": pred[1] if pred else None,
                             "forced": forced, "gt": it["answer_for_test"], "question_type": it["question_type"],
                             "test_type": it["test_type"], "question_mode": it["question_mode"],
                             "dataset_type": it["dataset_type"], "question_time": it["question_time"],
                             "answer_time": it["answer_for_test_time"], "n_frames_video": len(imgs),
                             "decisions": decisions[-12:], "n_tok": eng.n_tok})
            eng.restore(snap)
        if k == last_q:
            break
        eng.observe(frame(k), k / fps, None)
        eng.commit(SILENCE)
    return recs


# ----------------------------------------------------------------------------------------------- infer
def cmd_infer(a):
    B = bench_mod(a.bench)
    opts = B.default_opts()
    opts.update(json.loads(a.opts) if a.opts else {})
    items = select_items(a.bench, B.load_items(opts), a.subset, a.seed)
    os.makedirs(a.run_dir, exist_ok=True)
    k, n = map(int, a.shard.split("/"))
    groups = collections.defaultdict(list)
    for it in items:
        groups[it["group"]].append(it)
    units = [groups[g] for g in sorted(groups)]
    mine = [u for i, u in enumerate(units) if i % n == k]
    out = os.path.join(a.run_dir, f"pred_shard{k:02d}of{n:02d}.jsonl")
    done = set()
    if os.path.exists(out):
        for line in open(out):
            try:
                done.add(json.loads(line)["qid"])
            except Exception:  # noqa: BLE001
                pass
    todo = [u for u in mine if not all(it["qid"] in done for it in u)]
    print(f"[sem-eval] {a.bench} shard {k}/{n}: {len(mine)} units ({sum(len(u) for u in mine)} q), "
          f"{len(todo)} to run | {socket.gethostname()}", flush=True)
    meta = {"bench": a.bench, "ckpt": a.ckpt, "init_state": a.init_state, "subset": a.subset, "seed": a.seed,
            "opts": opts, "n_items": len(items), "num_shards": n, "cmd": " ".join(sys.argv),
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    if not todo:
        return 0
    from semantic.engine import load_streaming
    eng, info = load_streaming(a.ckpt, code_root=a.code_root or REPO, attn_impl=a.attn_impl, init_state=a.init_state,
                               geometry=not a.no_geometry)
    meta["load"] = {k_: str(v) for k_, v in info.items()}
    if k == 0:
        json.dump(meta, open(os.path.join(a.run_dir, "run_meta.json"), "w"), indent=1)
    t0 = time.time()
    nq = 0
    with open(out, "a") as f:
        for i, u in enumerate(todo):
            t1 = time.time()
            try:
                recs = run_s3d_video(eng, u, opts, {})
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                recs = [{"qid": it["qid"], "error": f"{type(e).__name__}: {e}"} for it in u]
                import torch
                torch.cuda.empty_cache()
            for r in recs:
                r["sec"] = round((time.time() - t1) / max(len(recs), 1), 3)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            nq += len(recs)
            el = time.time() - t0
            print(f"[sem-eval] {a.bench} {k}/{n} unit {i + 1}/{len(todo)} q {nq} | {el / 60:.1f} min | "
                  f"{str(recs[-1].get('pred', recs[-1].get('error', '')))[:60]!r}", flush=True)
    print(f"[sem-eval] DONE {a.bench} shard {k}/{n} {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


# ----------------------------------------------------------------------------------------------- score
def load_recs(run_dir):
    recs = {}
    for fn in sorted(os.listdir(run_dir)):
        if fn.startswith("pred_shard") and fn.endswith(".jsonl"):
            for line in open(os.path.join(run_dir, fn)):
                try:
                    r = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                if "error" in r and r["qid"] in recs:
                    continue
                recs[r["qid"]] = r
    return recs


def ata_scores(rows, alpha):
    from spatial_eval.common.paths import OFFICIAL
    from spatial_eval.bench.stream3d import _load
    M = _load("s3d_ata", f"{OFFICIAL}/Stream3D-VLM/scripts/comput_metrics/compute_answer-timing-accuracy.py")
    out = []
    for r in rows:
        if r["prediction_answer_time"] is None:
            out.append(0.0)
            continue
        out.append(M.compute_time_metrics_asymmetric(float(r["prediction_answer_time"]), float(r["gt_answer_time"]),
                                                     float(r["gt_question_time"]), alpha=alpha)["score"])
    return out


def cmd_score(a):
    B = bench_mod(a.bench)
    meta = json.load(open(os.path.join(a.run_dir, "run_meta.json")))
    opts = B.default_opts()
    opts.update(meta.get("opts", {}))
    items = select_items(a.bench, B.load_items(opts), meta.get("subset"), meta.get("seed", 0))
    recs = load_recs(a.run_dir)
    ok = [recs[it["qid"]] for it in items if it["qid"] in recs and "error" not in recs[it["qid"]]]
    res = {"bench": a.bench, "run_dir": a.run_dir, "ckpt": meta.get("ckpt"), "init_state": meta.get("init_state"),
           "n_items": len(items), "n_scored": len(ok), "n_missing": sum(1 for it in items if it["qid"] not in recs),
           "n_errors": sum(1 for r in recs.values() if "error" in r)}
    by = {it["qid"]: it for it in items}
    rows = []
    for r in ok:
        it = by[r["qid"]]
        rows.append({"sample_id": it["qid"], "query": it["question_for_test"], "ground_truth": it["answer_for_test"],
                     "prediction": r["pred"], "question_time": it["question_time"],
                     "gt_question_time": it["question_time"], "gt_answer_time": it["answer_for_test_time"],
                     "prediction_answer_time": r["pred_time"], "test_type": it["test_type"],
                     "question_type": it["question_type"], "dataset_type": it["dataset_type"],
                     "scene_id": it["scene_id"], "forced": r.get("forced")})
    path = os.path.join(a.run_dir, "evaluate_results_official_schema.json")
    json.dump(rows, open(path, "w"), indent=1, ensure_ascii=False)
    from spatial_eval.common.paths import OFFICIAL
    from spatial_eval.bench.stream3d import _load
    M = _load("s3d_na_mca", f"{OFFICIAL}/Stream3D-VLM/scripts/comput_metrics/compute_score-NA+MCA.py")
    agg, detailed, _ = M.evaluate_predictions(path)
    res["NA_MCA"] = {k: 100 * float(v) for k, v in agg.items()}
    res["NA_MCA_detailed"] = {c: {k: 100 * float(v) for k, v in d.items()} for c, d in detailed.items()}
    n_oea = sum(1 for x in rows if x["question_type"] in M.OEA_QUESTION_TYPES)
    res["n_OEA_pending_judge"] = n_oea
    for alpha in (2.0, 0.5):
        s = ata_scores(rows, alpha)
        res[f"ATA_alpha{alpha:g}"] = 100 * sum(s) / max(len(s), 1)
        per_mode = collections.defaultdict(list)
        for r, x in zip(rows, s):
            per_mode[by[r["sample_id"]]["question_mode"]].append(x)
        res[f"ATA_alpha{alpha:g}_by_mode"] = {m: 100 * sum(v) / len(v) for m, v in sorted(per_mode.items())}
    res["forced_frac"] = sum(1 for r in ok if r.get("forced")) / max(len(ok), 1)
    lat = [r["pred_time"] - r["answer_time"] for r in ok if r.get("pred_time") is not None]
    res["timing"] = {"early_frac": sum(1 for x in lat if x < 0) / max(len(lat), 1),
                     "exact_frac": sum(1 for x in lat if x == 0) / max(len(lat), 1),
                     "late_frac": sum(1 for x in lat if x > 0) / max(len(lat), 1)}
    json.dump(res, open(os.path.join(a.run_dir, "score.json"), "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: v for k, v in res.items() if k != "NA_MCA_detailed"}, indent=1, default=str))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["infer", "score"])
    ap.add_argument("--bench", default="stream3d", choices=["stream3d"])
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--ckpt", help="<checkpoint>/camera_head.pt")
    ap.add_argument("--shard", default="0/1", help="k/n: this process runs videos i with i %% n == k")
    ap.add_argument("--subset", type=int, default=0, help=">0: stratified subset of N questions (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--opts", default="", help="JSON overrides of the benchmark options")
    ap.add_argument("--init_state", default="file", choices=["file"],
                    help="state head from the checkpoint's sem_state.pt (the paper setting)")
    ap.add_argument("--code_root", default=None, help="code root of the checkpoint (default: this repository)")
    ap.add_argument("--attn_impl", default=None)
    ap.add_argument("--no_geometry", action="store_true")
    a = ap.parse_args()
    return {"infer": cmd_infer, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
