"""Stream3D-Bench (HF JonnyYu828/Stream3D-Bench @ 35d05074, stream3d_bench.json: 10,000 Qs / 518 videos, 1 fps):
item loading and the official-module loader used by scene_recon/semantic/eval_stream.py (Uspace's streaming protocol)
and eval/spatial_eval/stream3d_judge.py.

Frames: <Stream3D-Bench>/frames (extracted by eval/spatial_eval/prepare_stream3d_frames.py, VERIFY.json there), or
USPACE_STREAM3D_FRAMES. Official code: hanxunyu/Stream3D-VLM @ 6a7929a1.
  * NA + MCA: scripts/comput_metrics/compute_score-NA+MCA.py `evaluate_predictions` (imported) on a file in the
    official evaluate.py output schema (prediction / ground_truth / question_type / query / question_time ...).
    Cells: {Backward, Realtime, Forward} x {NA, MCA}, each the mean over question types.
  * ATA: scripts/comput_metrics/compute_answer-timing-accuracy.py `compute_time_metrics_asymmetric` (imported).
  * OEA (GPT-4o judge, compute_score-OEA.py): eval/spatial_eval/stream3d_judge.py on the same results file.
Of the default_opts below, Uspace's streaming run (eval_stream.py) uses bench_json, image_root, datasets and
max_new_tokens (512, the official evaluate.py default); system_prompt, video_total_pixels and query_time_template belong
to the offline adaptation for non-streaming models and are only recorded in run_meta.json.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys

from spatial_eval.common.paths import OFFICIAL, S3D_DIR, S3D_FRAMES

NAME = "stream3d"


def default_opts():
    return {"bench_json": f"{S3D_DIR}/stream3d_bench.json", "image_root": S3D_FRAMES,
            "system_prompt": "You are a helpful assistant.", "max_new_tokens": 512,
            "video_total_pixels": 24576 * 32 * 32, "query_time_template":
                "This question is asked at {t:g} seconds into the video.\n{q}",
            "datasets": "scannet,scannetpp,ca1m"}


def load_items(opts):
    data = json.load(open(opts["bench_json"]))
    keep = set(opts["datasets"].split(","))
    items = []
    for r in data:
        if r["dataset_type"] not in keep:
            continue
        items.append({"qid": r["question_id"], "group": f"{r['dataset_type']}/{r['scene_id']}", **r})
    items.sort(key=lambda x: (x["group"], x["question_id"]))
    return items


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod
