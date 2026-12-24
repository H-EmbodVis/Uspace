"""MindCube-Tiny (1,050 Qs), official raw_qa setting.

Prompts: generated once with the official pipeline (MindCube @ b8b7062a: scripts/data_processing.py full_pipeline ->
scripts/generate_prompts.py --task raw_qa) into <prepared>/mindcube/MindCube_tinybench_raw_qa.jsonl (`input_prompt`
field; commands in docs/EVAL.md).
Inference: as the official Qwen engine (src/inference/engines/qwen_engine.py): one user turn = images + input_prompt,
image max_pixels 480*480, greedy decoding. Image order: the engine inserts every image item at content position 0
(content order N..1), but all image placeholders are identical and the processor fills them with the image list in
its original order, so the model effectively sees image 1..N -- which is what we feed (opts image_order="listed").
image_order="reversed" (N..1) is only an ablation.
Scoring: official src/evaluation/evaluator.py `evaluate(jsonl, task)` on a jsonl with id / gt_answer / answer fields
(task "cogmap" is run_evaluation.py's default; for raw_qa outputs its answer accuracy equals the "basic" task's).
"""
from __future__ import annotations

import json
import os
import sys

from spatial_eval.common.paths import MINDCUBE_DIR, OFFICIAL, PREPARED

NAME = "mindcube"
PROMPTS = os.path.join(PREPARED, "mindcube", "MindCube_tinybench_raw_qa.jsonl")


def default_opts():
    return {"prompts": PROMPTS, "image_root": MINDCUBE_DIR, "image_max_pixels": 480 * 480,
            "image_order": "listed", "max_new_tokens": 1024}


def load_items(opts):
    items = []
    for line in open(opts["prompts"]):
        d = json.loads(line)
        items.append({"qid": d["id"], "prompt": d["input_prompt"], "images": d["images"], "gt_answer": d["gt_answer"],
                      "question": d["question"]})
    return items


def run_item(model, it, opts):
    imgs = [os.path.join(opts["image_root"], p) for p in it["images"]]
    if opts["image_order"] in ("reversed", "official_reversed"):  # "official_reversed" = old misnomer of "reversed"
        imgs = imgs[::-1]
    content = [{"type": "image", "image": p} for p in imgs] + [{"type": "text", "text": it["prompt"]}]
    out = model.generate([{"role": "user", "content": content}], max_new_tokens=opts["max_new_tokens"])
    return {"qid": it["qid"], "pred": out, "gt": it["gt_answer"], "n_images": len(imgs)}


def score(records, opts, run_dir, items=None):
    sys.path.insert(0, f"{OFFICIAL}/MindCube")
    from src.evaluation.evaluator import evaluate  # official
    qa = {it["qid"]: it for it in items}
    path = os.path.join(run_dir, "official_eval_input.jsonl")
    with open(path, "w") as f:
        for r in records:
            it = qa[r["qid"]]
            f.write(json.dumps({"id": r["qid"], "question": it["question"], "gt_answer": it["gt_answer"],
                                "answer": r["pred"]}, ensure_ascii=False) + "\n")
    res = {}
    for task in ("cogmap", "basic"):
        out = os.path.join(run_dir, f"official_eval_{task}.json")
        r = evaluate(path, task, out)
        res[task] = r["results"]
    b = res["basic"]
    summary = {"overall": 100 * b["gen_cogmap_accuracy"], "total": b["total"]}
    for s, v in b["settings"].items():
        if v.get("total"):
            summary[s] = 100 * v["gen_cogmap_correct"] / v["total"]
            summary[f"{s}_n"] = v["total"]
    summary["overall_cogmap_task"] = 100 * res["cogmap"]["gen_cogmap_accuracy"]
    summary.update(_yes_no_block(records, qa))
    return {"summary": summary, "official": res}


def _yes_no_block(records, qa):
    """Diagnostic: MindCube-Tiny Among has 157 two-option Yes/No questions ("... turn left/right and move
    forward, will I get closer to X?") whose GT is "Yes" in 156; a model's yes-rate on that block dominates Among.
    Reported for every run: accuracy and yes-rate on the block, and Among accuracy without it (official extractor)."""
    import re
    from src.evaluation.core.extractors import extract_answer  # official
    blk, rest = [], []
    for r in records:
        if not r["qid"].lower().startswith("among"):
            continue
        q = qa[r["qid"]]["question"]
        opts = dict(re.findall(r"(?:^|\s)([A-E])\.\s*(Yes|No)\b", q))
        n_opt = len(re.findall(r"(?:^|\s)([A-E])\.\s", q))
        e = extract_answer(r["pred"])
        if n_opt == 2 and set(opts.values()) == {"Yes", "No"}:
            blk.append((e == qa[r["qid"]]["gt_answer"], opts.get(e) == "Yes", opts.get(qa[r["qid"]]["gt_answer"]) == "Yes"))
        else:
            rest.append(e == qa[r["qid"]]["gt_answer"])
    out = {"among_yesno_n": len(blk)}
    if blk:
        out.update(among_yesno_acc=100 * sum(b[0] for b in blk) / len(blk),
                   among_yesno_pred_yes_rate=100 * sum(b[1] for b in blk) / len(blk),
                   among_yesno_gt_yes_rate=100 * sum(b[2] for b in blk) / len(blk))
    if rest:
        out.update(among_excl_yesno_acc=100 * sum(rest) / len(rest), among_excl_yesno_n=len(rest))
    return out
