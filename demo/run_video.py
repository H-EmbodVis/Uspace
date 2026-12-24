#!/usr/bin/env python3
"""Run Uspace causally over a video (or an image folder) and write its outputs.

    python demo/run_video.py --video clip.mp4 --fps 1 --max_frames 32 --out outputs/clip \\
        --question "4: How far is the sofa from me?" --question "10: Where is the door relative to me now?"

Writes to --out: depth/<k>.png (uint16 millimetres), depth_vis/<k>.jpg (frame | depth), poses.json (c2w, K, FoV,
scale per frame), trajectory_tum.txt, cloud.ply, scene.glb (cloud + camera path), answers.json (answers with their
times + the per-frame state decisions).

Weights: --ckpt (default env USPACE_CKPT, else Catalan258/Uspace-4B) and --base_model (default env USPACE_BASE_MODEL,
else the id recorded in the checkpoint).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))


def parse_question(s):
    if ":" not in s:
        raise argparse.ArgumentTypeError(f"--question expects 'SECONDS: text', got {s!r}")
    t, q = s.split(":", 1)
    return float(t), q.strip()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="video file")
    src.add_argument("--frames", help="directory of images (sorted by name; frame k at k / fps seconds)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=1.0, help="sampling rate (the streaming QA protocol uses 1)")
    ap.add_argument("--max_frames", type=int, default=64)
    ap.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    ap.add_argument("--question", action="append", type=parse_question, default=[],
                    help="'SECONDS: question' (repeatable)")
    ap.add_argument("--questions_json", help="JSON list of {\"t\": seconds, \"question\": text}")
    ap.add_argument("--layout", choices=("auto", "turn", "plain"), default="auto",
                    help="auto: turn (chat turns + state tokens) with questions, plain (geometry protocol) without")
    ap.add_argument("--shared_stream", action="store_true",
                    help="all questions in one stream (default: each question on its own fork, benchmark protocol)")
    ap.add_argument("--max_wait", type=float, default=None, help="force an answer this many seconds after a question")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--base_model", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--fast", action="store_true", help="merged LoRA + folded state tokens")
    ap.add_argument("--graph", action="store_true", help="--fast + CUDA-graph engine (the latency setting of the paper)")
    ap.add_argument("--max_pixels", type=int, default=262144)
    ap.add_argument("--voxel", type=float, default=0.02, help="point-cloud voxel size (m)")
    ap.add_argument("--max_depth", type=float, default=None, help="drop points beyond this depth (m)")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads for torch (CPU runs on shared machines)")
    ap.add_argument("--stub", action="store_true", help="synthetic engine, no weights (pipeline / export test)")
    args = ap.parse_args(argv)
    if args.threads:
        import torch
        torch.set_num_threads(args.threads)

    from uspace_infer.export import save_outputs

    qs = list(args.question)
    if args.questions_json:
        with open(args.questions_json) as f:
            qs += [(float(x["t"]), str(x["question"])) for x in json.load(f)]
    if args.stub:
        from uspace_infer.testing import stub_pipeline
        pipe = stub_pipeline(fast=args.fast)
    else:
        from uspace_infer import UspacePipeline
        pipe = UspacePipeline.from_pretrained(args.ckpt, base_model=args.base_model, device=args.device,
                                             fast=args.fast, graph=args.graph, max_pixels=args.max_pixels)
        print(f"[uspace] loaded in {pipe.info['load_s']} s on {pipe.device} (LoRA {pipe.info['load']['lora']})",
              flush=True)

    def log(kind, x):
        if kind == "frame":
            extra = f" state={x.state}" if x.state else ""
            extra += f" ANSWER: {x.answer}" if x.answer else ""
            print(f"[uspace] frame {x.index:3d} t={x.time:6.2f}s depth {x.depth.shape[1]}x{x.depth.shape[0]} "
                  f"mean {float(x.depth[x.depth > 0].mean()) if (x.depth > 0).any() else 0:.2f} m "
                  f"pos {x.c2w[:3, 3].round(3).tolist()} {x.latency_s * 1000:.0f} ms{extra}", flush=True)
        elif kind == "question":
            print(f"[uspace] Q@{x.asked_t}s {x.question!r} (shared stream, waiting for the model)", flush=True)
        else:
            print(f"[uspace] Q@{x.asked_t}s {x.question!r} -> @{x.answer_t}s{' (forced)' if x.forced else ''}: "
                  f"{x.answer}", flush=True)

    source = args.video or args.frames
    res = pipe.run_video(source, fps=args.fps, max_frames=args.max_frames, questions=qs, layout=args.layout,
                         isolate_questions=not args.shared_stream, start_s=args.start, callback=log,
                         max_wait_s=args.max_wait)
    paths = save_outputs(res, args.out, voxel=args.voxel, max_depth=args.max_depth)
    print(json.dumps({"frames": len(res.frames), "seconds": res.info["seconds"], "outputs": paths}, indent=1))


if __name__ == "__main__":
    main()
