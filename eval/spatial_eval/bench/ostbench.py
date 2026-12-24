"""OST-Bench, official multi-round protocol (HF rbler/OST-Bench @ 88dbc156: OST_bench.json 10,165 turns / 1,386 scans,
9,528 turns with a question; images in OST-Bench/image_upload/<scan_id>/).

Official code: OpenRobotLab/OST-Bench @ d393d393.
  dialogue grouping = models/QwenVL_baseline.prepare_data (imported): one scan = one multi-turn dialogue
  per turn (as QwenVL_baseline.Qwen2VL.chat): user content = [system_prompt text, <the turn's new images>, prompt],
     appended to the running history; the model's own previous answers stay in the history; apply_chat_template(...,
     add_vision_id=True). "There is no question for this turn" turns are fed too (as in the official loop).
  scoring = evaluation/OST_evaluator.py (imported: process_answer, OST_evaluator, collect_results; the 20-line
     __main__ aggregation loop is replicated verbatim in _official_eval below; the unmodified script is also run as a
     subprocess on the same per-scan JSON files and its stdout saved for cross-checking).
Deviations from the official Qwen2.5-VL runner:
  * image size: official Qwen2.5-VL processor min/max_pixels = 128*28*28 / 256*28*28, i.e. 128-256 visual tokens per
    image. Qwen3-VL has 16-px patches (32-px merged tokens); we keep the same TOKEN budget: 128*32*32 / 256*32*32.
  * decoding: official uses the checkpoint's generation_config (Qwen2.5-VL: top_k=1 ~ greedy, max_new_tokens 8192).
    Qwen3-VL's generation_config samples (T=0.7), so we decode greedily; max_new_tokens capped at 1024 (answers are
    a short JSON {answer, reason}).
"""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys

from spatial_eval.common.paths import OFFICIAL, OST_DIR

NAME = "ostbench"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _official_prepare_data(raw):
    """models/QwenVL_baseline.prepare_data, loaded from source without the module's model imports."""
    src = open(f"{OFFICIAL}/OST-Bench/models/QwenVL_baseline.py").read()
    start = src.index("def prepare_data(")
    end = src.index("if __name__ == '__main__':")
    ns = {}
    exec(compile(src[start:end], "QwenVL_baseline.prepare_data", "exec"), ns)  # noqa: S102  (official function)
    return ns["prepare_data"](raw)


def default_opts():
    return {"anno": f"{OST_DIR}/OST_bench.json", "image_root": f"{OST_DIR}/image_upload",
            "min_pixels": 128 * 32 * 32, "max_pixels": 256 * 32 * 32, "max_new_tokens": 1024,
            "add_vision_id": True}


def load_items(opts):
    raw = json.load(open(opts["anno"]))
    scans = _official_prepare_data(raw)
    items = []
    for sid in sorted(scans):  # official: sorted(all_scan_data.keys())
        d = scans[sid]
        items.append({"qid": sid, "scan_id": sid, "system_prompt": d["system_prompt"], "turns": d["user_message"]})
    return items


def run_item(model, it, opts):
    """One scan = one multi-round dialogue (official loop: process_data + Qwen2VL.chat)."""
    history = []
    turns_out = []
    for t in it["turns"]:
        imgs = [os.path.join(opts["image_root"], p) for p in t["image_paths"]]
        for p in imgs:
            assert os.path.exists(p), f"Image {p} does not exist"
        content = [{"type": "text", "text": it["system_prompt"]}]
        content += [{"type": "image", "image": p, "min_pixels": opts["min_pixels"], "max_pixels": opts["max_pixels"]}
                    for p in imgs]
        content.append({"type": "text", "text": t["prompt"]})
        history.append({"role": "user", "content": content})
        resp = model.generate(history, max_new_tokens=opts["max_new_tokens"],
                              chat_template_kwargs={"add_vision_id": opts["add_vision_id"]})
        history.append({"role": "assistant", "content": resp})
        o = {k: v for k, v in t.items()}
        o["response"] = resp
        turns_out.append(o)
    return {"qid": it["qid"], "scan_id": it["scan_id"], "system_prompt": it["system_prompt"],
            "user_message": turns_out, "pred": turns_out[-1]["response"]}


def _official_eval(ev, result_dir, all_types=()):
    """Verbatim logic of OST_evaluator.py __main__ (functions imported from the official module)."""
    st_eval = ev.OST_evaluator()
    total_cnt, correct_cnt, samples = {}, {}, []
    for json_file in os.listdir(result_dir):
        samples.extend(json.load(open(os.path.join(result_dir, json_file)))["user_message"])
    sum_ = 0
    for sample in samples:
        sample["response"] = str(sample["response"])
        if len(sample["response"]) > 0:
            sample["pred"] = ev.process_answer(sample["response"])
        sample = st_eval.evaluation(sample)
        typ = sample["type"]
        if "metric" not in sample.keys():
            continue
        if typ not in total_cnt:
            total_cnt[typ] = 0
            correct_cnt[typ] = 0
        total_cnt[typ] += 1
        correct_cnt[typ] += sample["metric"]
        sum_ += 1
    static_results = {k: correct_cnt[k] / total_cnt[k] for k in total_cnt.keys()}
    # partial runs (smoke) miss some types and the official collect_results raises KeyError: missing types -> NaN
    # (no effect on a full run, where every type is present)
    static_for_collect = dict(static_results)
    for t in all_types:
        static_for_collect.setdefault(t, float("nan"))
    full_dict, overall_dict = ev.collect_results(static_for_collect)
    return sum_, static_results, full_dict, overall_dict, total_cnt


def score(records, opts, run_dir, items=None):
    rdir = os.path.join(run_dir, "ost_results")  # official layout: one <scan_id>.json per dialogue
    os.makedirs(rdir, exist_ok=True)
    for f in os.listdir(rdir):
        os.remove(os.path.join(rdir, f))
    for r in records:
        json.dump({"scan_id": r["scan_id"], "system_prompt": r["system_prompt"], "user_message": r["user_message"]},
                  open(os.path.join(rdir, f"{r['scan_id']}.json"), "w"), indent=1, ensure_ascii=False)
    ev = _load("ost_official_evaluator", f"{OFFICIAL}/OST-Bench/evaluation/OST_evaluator.py")
    all_types = sorted({x["type"] for x in json.load(open(opts["anno"]))} - set(ev.skip_type))
    n, static, full, overall, cnt = _official_eval(ev, rdir, all_types)
    # unmodified official script, for cross-checking
    p = subprocess.run([sys.executable, "OST_evaluator.py", "--output_dir", rdir],
                       cwd=f"{OFFICIAL}/OST-Bench/evaluation", capture_output=True, text=True)
    open(os.path.join(run_dir, "official_evaluator_stdout.txt"), "w").write(p.stdout + "\n" + p.stderr[-3000:])
    pct = {k: 100 * v for k, v in overall.items()}
    return {"summary": {"Overall": pct["Overall"], "A_state": pct["A_state"], "A_info": pct["A_info"], "AO": pct["AO"],
                        "Judgement": pct["Judgement"], "Temporal-loc": pct["Temporal-loc"],
                        "Counting": pct["Counting"], "Estimation": pct["Estimation"], "n_scored_turns": n,
                        "n_scans": len(records)},
            "official_overall": overall, "official_full": full, "per_type": static, "per_type_count": cnt}
