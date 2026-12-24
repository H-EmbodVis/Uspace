"""VSI-Bench (original, 5,130 Qs; HF nyu-visionx/VSI-Bench @ 3a6a1cf9) + VSI-Bench-Debiased (2,362-Q subset, same run).

Official code: vision-x-nyu/thinking-in-space @ 51e089c3, lmms_eval/tasks/vsibench/{vsibench.yaml,utils.py}.
  prompt  = utils.vsibench_doc_to_text(doc, default lmms_eval_specific_kwargs)  (imported, not re-implemented)
  decode  = yaml generation_kwargs: max_new_tokens 16, greedy
  scoring = utils.vsibench_process_results + utils.vsibench_aggregate_results (imported; macro avg over 8 tasks,
            rel_direction = mean of easy/medium/hard). Debiased = same aggregation restricted to test_debiased ids.
Frames (main setting, opts sampling="uniform"): lmms-eval leaves frame sampling to the model wrapper. We follow the upstream lmms-eval qwen3_vl wrapper
(lmms_eval 0.7.3 models/simple/qwen3_vl.py: max_num_frames=32, system prompt "You are a helpful assistant.") and the
thinking-in-space frame convention np.linspace(0, n-1, N, dtype=int); frames are passed with their real timestamps.
`num_frames` is an option (default 32; VSI paper Tab. 8 uses 32 for open-source models).
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys

from spatial_eval.common.paths import OFFICIAL, VSI_DIR
from spatial_eval.common.video import read_frames, uniform_indices, video_info

NAME = "vsibench"
_UTILS = None


def official_utils():
    global _UTILS
    if _UTILS is None:
        path = f"{OFFICIAL}/thinking-in-space/lmms_eval/tasks/vsibench/utils.py"
        spec = importlib.util.spec_from_file_location("tis_vsibench_utils", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["tis_vsibench_utils"] = mod
        spec.loader.exec_module(mod)
        _UTILS = mod
    return _UTILS


# default lmms_eval_specific_kwargs of thinking-in-space vsibench.yaml
LMMS_KW = {"pre_prompt": "", "mca_post_prompt": "Answer with the option's letter from the given choices directly.",
           "na_post_prompt": "Please answer the question using a single word or phrase."}


def default_opts():
    # sampling "uniform": num_frames evenly spaced frames (main setting). sampling "qwen_fps": the Qwen3-VL repo's own
    # video-eval settings (evaluation/VideoMME/infer_instruct.sh: fps 2, 4..512 frames, min/max/total pixels below) --
    # used only as a sanity check against the 59.3 printed in the Qwen3-VL report (frame count not stated there).
    return {"sampling": "uniform", "num_frames": 32, "system_prompt": "You are a helpful assistant.",
            "max_new_tokens": 16, "video_root": VSI_DIR, "fps": 2, "min_frames": 4, "max_frames": 512,
            "min_pixels": 3584, "max_pixels": 401408, "total_pixels": 19267584}


def load_items(opts):
    items = []
    for line in open(f"{VSI_DIR}/test.jsonl"):
        d = json.loads(line)
        d["qid"] = str(d["id"])
        items.append(d)
    return items


def run_item(model, it, opts):
    U = official_utils()
    doc = {k: v for k, v in it.items() if k != "qid"}
    prompt = U.vsibench_doc_to_text(doc, LMMS_KW)
    path = os.path.join(opts["video_root"], doc["dataset"], doc["scene_name"] + ".mp4")
    n, fps = video_info(path)
    video = {"type": "video"}
    if opts.get("sampling", "uniform") == "uniform":
        idx = uniform_indices(n, min(opts["num_frames"], n))
    else:  # "qwen_fps": Qwen3-VL repo evaluation/VideoMME/dataset_utils.extract_video_frames_with_timestamps
        import torch
        nf = round(n / fps) * opts["fps"]
        nf = min(max(nf, opts["min_frames"]), opts["max_frames"], n // 2 * 2)
        idx = torch.linspace(0, n - 1, nf).round().long().clamp(0, n - 1).tolist()
        video.update(min_pixels=opts["min_pixels"], max_pixels=opts["max_pixels"], total_pixels=opts["total_pixels"])
    frames = read_frames(path, idx)
    video.update(video=frames, timestamps=[i / fps for i in idx])
    msgs = []
    if opts.get("system_prompt"):
        msgs.append({"role": "system", "content": opts["system_prompt"]})
    msgs.append({"role": "user", "content": [video, {"type": "text", "text": prompt}]})
    out = model.generate(msgs, max_new_tokens=opts["max_new_tokens"])
    return {"qid": it["qid"], "pred": out, "gt": doc["ground_truth"], "question_type": doc["question_type"],
            "n_frames": len(idx), "video_fps": fps, "video_frames": n}


def _aggregate(U, items_by_qid, records):
    docs = []
    for r in records:
        doc = {k: v for k, v in items_by_qid[r["qid"]].items() if k != "qid"}
        docs.append(U.vsibench_process_results(doc, [r["pred"]])["vsibench_score"])
    res = U.vsibench_aggregate_results(docs)
    return {k: v for k, v in res.items() if not k.startswith("tabulated")}, docs


def score(records, opts, run_dir, items=None):
    import pandas as pd
    U = official_utils()
    by = {it["qid"]: it for it in items}
    full, docs = _aggregate(U, by, records)
    deb_ids = set(str(i) for i in pd.read_parquet(f"{VSI_DIR}/test_debiased.parquet")["id"])
    deb_recs = [r for r in records if r["qid"] in deb_ids]
    debiased, _ = _aggregate(U, by, deb_recs) if deb_recs else ({}, None)
    with open(os.path.join(run_dir, "per_item_scored.jsonl"), "w") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False, default=str) + "\n")
    return {"summary": {"overall": full["overall"], "debiased_overall": debiased.get("overall"),
                        "n_debiased_scored": len(deb_recs), "n_debiased_total": len(deb_ids)},
            "official": full, "official_debiased": debiased}
