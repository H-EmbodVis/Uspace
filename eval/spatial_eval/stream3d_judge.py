"""Stream3D-Bench OEA (open-ended answers): GPT-4o LLM-as-a-judge through any OpenAI-compatible endpoint (CPU only).

    cd eval && python -m spatial_eval.stream3d_judge --run_dir <dir with evaluate_results_official_schema.json> \
        [--template fallback|shipped|<path>] [--model gpt-4o] [--workers 16] [--limit N] [--cache_only]

API: OPENAI_API_KEY (required unless --cache_only), OPENAI_BASE_URL (optional, default api.openai.com).

Official code: hanxunyu/Stream3D-VLM @ 6a7929a1 scripts/comput_metrics/compute_score-OEA.py, imported as a module so
the prompt rendering, system message, decoding (temperature 0, max_tokens 200, streamed) and verdict parsing are the
official ones; only the OpenAI client (api_key / base_url left empty upstream) is filled in and the model name comes
from --model.
  * Template: the official script defaults to --template_path promp4eval.txt (cwd-relative). The repo ships that file in
    scripts/eval/ (strict: a single word "Correct" / "Incorrect"); when it is not found the script falls back to an
    inline lenient JSON template ("mentions the key keywords ... -> Correct"). `shipped` = scripts/eval/promp4eval.txt,
    `fallback` = the inline template. The paper numbers use `fallback` (it matches the published OEA magnitudes);
    always report the template with the number.
  * Score: per mode (Backward / Realtime / Forward) accuracy = correct / judged over all OEA questions of that mode
    (micro, as upstream). Upstream drops "Failed" (API / parse) samples from the denominator; we re-judge them up to
    --passes times and report n_failed (0 expected).
  * Avg_9cells = mean of the 6 NA / MCA cells in <run_dir>/score.json (eval_stream.py score) + the 3 OEA cells, the
    paper's Stream3D-Bench "Avg" (Tab. 2), with Bwd. / RT / Fwd. = the mean of the NA, MCA and OEA cells of that mode.
Judgements are cached in <run_dir>/oea_judge/<template>__<model>.jsonl (keyed by sample_id + prediction hash), so reruns
only judge new / changed predictions (--cache_only: never call the API). Output: <run_dir>/score_oea_<template>.json.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import threading
import time

from spatial_eval.common.paths import OFFICIAL

S3D_OFFICIAL = os.path.join(OFFICIAL, "Stream3D-VLM")
OEA_SCRIPT = os.path.join(S3D_OFFICIAL, "scripts/comput_metrics/compute_score-OEA.py")
SHIPPED_TEMPLATE = os.path.join(S3D_OFFICIAL, "scripts/eval/promp4eval.txt")
MODES = ("Backward", "Realtime", "Forward")


def _load_official():
    from spatial_eval.bench.stream3d import _load
    return _load("s3d_oea", OEA_SCRIPT)


def install_client(M, model, cache_only=False):
    """Fill the official module's empty client and hard-coded model with an OpenAI-compatible client + `model`;
    same decoding + retry as upstream."""
    if cache_only:
        def refuse(messages):
            raise RuntimeError("--cache_only: judgement not in the cache")
        M.call_gpt4o_api = refuse
        return
    from openai import OpenAI
    from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("set OPENAI_API_KEY (and OPENAI_BASE_URL for a non-OpenAI endpoint)")
    M.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url=os.environ.get("OPENAI_BASE_URL") or None,
                      timeout=120, max_retries=0)

    @retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(5),
           retry=retry_if_exception_type(Exception))
    def call(messages):
        response = M.client.chat.completions.create(model=model, messages=messages, max_tokens=200, temperature=0,
                                                    stream=True)
        full_content = ""
        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                full_content += chunk.choices[0].delta.content
        return full_content

    M.call_gpt4o_api = call


def resolve_template(M, name):
    if name == "shipped":
        return "shipped", M.load_template(SHIPPED_TEMPLATE)
    if name == "fallback":
        return "fallback", M.load_template("/nonexistent/promp4eval.txt")
    if not os.path.exists(name):
        sys.exit(f"template not found: {name}")
    return os.path.splitext(os.path.basename(name))[0], M.load_template(name)


def pred_hash(row):
    return hashlib.sha1(json.dumps([row.get("query"), row.get("ground_truth"), row.get("prediction")],
                                   ensure_ascii=False).encode()).hexdigest()[:16]


def load_cache(path):
    cache = {}
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("eval") in ("Correct", "Incorrect"):
                cache[(r["sample_id"], r["h"])] = r
    return cache


def judge_run(M, run_dir, tmpl_tag, template, model, workers, passes, limit=None):
    rows = json.load(open(os.path.join(run_dir, "evaluate_results_official_schema.json")))
    oea = [r for r in rows if r.get("question_type") in M.OEA_QUESTION_TYPES]
    if limit:
        oea = oea[:limit]
    cdir = os.path.join(run_dir, "oea_judge")
    os.makedirs(cdir, exist_ok=True)
    cpath = os.path.join(cdir, f"{tmpl_tag}__{model.replace('/', '_')}.jsonl")
    cache = load_cache(cpath)
    lock = threading.Lock()

    def one(r):
        s = {k: r.get(k) for k in ("sample_id", "question_type", "query", "ground_truth", "prediction")}
        s["prediction"] = "" if s["prediction"] is None else str(s["prediction"])
        s["ground_truth"] = "" if s["ground_truth"] is None else str(s["ground_truth"])
        _, ok, s = M.evaluate_single_sample(s, template)
        return {"sample_id": r["sample_id"], "h": pred_hash(r), "question_type": r["question_type"],
                "category": s["category"], "eval": s["eval"], "response": s["gpt4o_response"]}

    todo = [r for r in oea if (r["sample_id"], pred_hash(r)) not in cache]
    t0 = time.time()
    n_new = 0
    for p in range(passes):
        if not todo:
            break
        print(f"[stream3d_judge] pass {p}: judging {len(todo)} ({len(oea) - len(todo)} cached)", flush=True)
        with open(cpath, "a") as f, cf.ThreadPoolExecutor(max_workers=workers) as ex:
            for i, res in enumerate(ex.map(one, todo)):
                if res["eval"] in ("Correct", "Incorrect"):
                    cache[(res["sample_id"], res["h"])] = res
                    with lock:
                        f.write(json.dumps(res, ensure_ascii=False) + "\n")
                    n_new += 1
                if (i + 1) % 500 == 0:
                    print(f"  {i + 1}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
        todo = [r for r in oea if (r["sample_id"], pred_hash(r)) not in cache]
    judged = [cache[(r["sample_id"], pred_hash(r))] for r in oea if (r["sample_id"], pred_hash(r)) in cache]
    return oea, judged, len(todo), n_new, cpath


def summarize(M, run_dir, oea, judged, n_failed, tmpl_tag, model, cpath):
    stats = {m: {"correct": 0, "total": 0} for m in MODES}
    per_type = {}
    for j in judged:
        c = M.get_category(j["question_type"])
        ok = j["eval"] == "Correct"
        if c in stats:
            stats[c]["total"] += 1
            stats[c]["correct"] += ok
        t = per_type.setdefault(j["question_type"], [0, 0])
        t[0] += ok
        t[1] += 1
    cells = {f"{m}_OEA_avg": 100 * stats[m]["correct"] / stats[m]["total"] for m in MODES if stats[m]["total"]}
    tot = sum(s["total"] for s in stats.values())
    out = {"template": tmpl_tag, "judge_model": model, "n_oea": len(oea),
           "n_judged": len(judged), "n_failed": n_failed, **cells,
           "OEA_overall": 100 * sum(s["correct"] for s in stats.values()) / tot if tot else None,
           "OEA_by_type": {k: 100 * v[0] / v[1] for k, v in sorted(per_type.items())}, "stats": stats,
           "cache": cpath}
    sp = os.path.join(run_dir, "score.json")
    sc = json.load(open(sp)) if os.path.exists(sp) else {}
    na_mca = sc.get("summary") if "Backward_NA_avg" in (sc.get("summary") or {}) else sc.get("NA_MCA", {})
    six = [na_mca.get(f"{m}_{t}_avg") for m in MODES for t in ("NA", "MCA")]
    nine = six + [cells.get(f"{m}_OEA_avg") for m in MODES]
    out["NA_MCA_cells"] = {f"{m}_{t}_avg": na_mca.get(f"{m}_{t}_avg") for m in MODES for t in ("NA", "MCA")}
    out["Avg_9cells"] = sum(nine) / 9 if all(x is not None for x in nine) and n_failed == 0 else None
    if out["Avg_9cells"] is not None:
        out["mode_avg"] = {m: (na_mca[f"{m}_NA_avg"] + na_mca[f"{m}_MCA_avg"] + cells[f"{m}_OEA_avg"]) / 3
                           for m in MODES}
    out["scored"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run_dir", nargs="+", required=True)
    ap.add_argument("--template", default="fallback", help="fallback (paper) | shipped | path to a template file")
    ap.add_argument("--model", default="gpt-4o")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--passes", type=int, default=3, help="re-judge Failed samples up to this many passes")
    ap.add_argument("--limit", type=int, default=None, help="smoke: judge only the first N OEA rows (no score file)")
    ap.add_argument("--cache_only", action="store_true", help="only use cached judgements (no API calls)")
    a = ap.parse_args()
    M = _load_official()
    install_client(M, a.model, a.cache_only)
    tmpl_tag, template = resolve_template(M, a.template)
    for d in a.run_dir:
        oea, judged, n_failed, n_new, cpath = judge_run(M, d, tmpl_tag, template, a.model, a.workers,
                                                        1 if a.cache_only else a.passes, a.limit)
        out = summarize(M, d, oea, judged, n_failed, tmpl_tag, a.model, cpath)
        out["n_new_calls_this_run"] = n_new
        if a.limit:
            print(json.dumps({k: v for k, v in out.items() if k != "OEA_by_type"}, indent=1))
            continue
        json.dump(out, open(os.path.join(d, f"score_oea_{tmpl_tag}.json"), "w"), indent=1, ensure_ascii=False)
        print(json.dumps({k: out[k] for k in ("template", "n_oea", "n_judged", "n_failed", "Backward_OEA_avg",
                                              "Realtime_OEA_avg", "Forward_OEA_avg", "OEA_overall", "Avg_9cells",
                                              "mode_avg") if k in out}, indent=1), flush=True)


if __name__ == "__main__":
    main()
