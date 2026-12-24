#!/usr/bin/env python3
"""Uspace interactive demo (Gradio; runs locally or as a Hugging Face Space).

    python demo/app.py [--ckpt <release dir | hf id>] [--port 7860] [--share]
    python demo/app.py --stub          # UI only: synthetic engine, no weights, no GPU

Upload a video (or pick an example), choose the sampling rate and the number of frames, optionally add timed
questions ("SECONDS: question", one per line), and run. Uspace reads the frames causally, one at a time, and for each
frame outputs a camera pose and a metric depth map; questions are attached to the frame shown at their time and the
model decides after every frame whether to stay silent or to answer.

Environment: USPACE_CKPT, USPACE_BASE_MODEL (weights), USPACE_DEMO_MAX_FRAMES (UI cap, default 128),
USPACE_DEMO_CPU_MAX_FRAMES (cap without a GPU, default 4), USPACE_DEMO_FAST=1 (merged LoRA + folded state tokens).
"""
from __future__ import annotations

import argparse
import glob
import inspect
import json
import os
import shutil
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402

from uspace_infer.export import build_scene, colorize_depth, save_outputs  # noqa: E402

ORANGE = "#FF6900"
MAX_FRAMES = int(os.environ.get("USPACE_DEMO_MAX_FRAMES", 128))
CPU_MAX_FRAMES = int(os.environ.get("USPACE_DEMO_CPU_MAX_FRAMES", 4))
EXAMPLES_DIR = os.path.join(HERE, "examples")

_PIPE = None
_PIPE_ERR = None
_LOCK = threading.Lock()
_ARGS = argparse.Namespace(ckpt=None, base_model=None, device=None, stub=False, fast=False, graph=False)

try:  # Hugging Face ZeroGPU Spaces
    import spaces  # type: ignore
    _gpu = spaces.GPU(duration=180)
except Exception:  # noqa: BLE001
    def _gpu(fn):
        return fn


# ------------------------------------------------------------------------------------------------ model
def get_pipeline():
    global _PIPE, _PIPE_ERR
    with _LOCK:
        if _PIPE is None and _PIPE_ERR is None:
            try:
                if _ARGS.stub:
                    from uspace_infer.testing import stub_pipeline
                    _PIPE = stub_pipeline()
                else:
                    from uspace_infer import UspacePipeline
                    _PIPE = UspacePipeline.from_pretrained(
                        _ARGS.ckpt, base_model=_ARGS.base_model, device=_ARGS.device,
                        fast=_ARGS.fast or os.environ.get("USPACE_DEMO_FAST") == "1",
                        graph=_ARGS.graph or os.environ.get("USPACE_DEMO_GRAPH") == "1")
            except Exception as exc:  # noqa: BLE001
                _PIPE_ERR = f"{type(exc).__name__}: {exc}"
        if _PIPE is None:
            raise gr.Error(f"Could not load Uspace: {_PIPE_ERR}")
        return _PIPE


def has_gpu():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


def device_note():
    if _ARGS.stub:
        return "**Stub mode**: a synthetic engine produces the outputs (no model weights are loaded)."
    if has_gpu() or (_ARGS.device or "").startswith("cuda"):
        return ""
    return (f"**No GPU detected.** Uspace-4B runs on CPU only for testing (tens of seconds per frame); "
            f"runs are capped at {CPU_MAX_FRAMES} frames. Use a GPU with >= 24 GB for the full demo.")


# ------------------------------------------------------------------------------------------------ helpers
def parse_questions(text):
    """'SECONDS: question' per line (also 'SECONDS | question'); blank lines and '#' comments ignored."""
    out = []
    for i, line in enumerate((text or "").splitlines()):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        sep = ":" if ":" in line else ("|" if "|" in line else None)
        if sep is None:
            raise gr.Error(f"Question line {i + 1}: expected 'SECONDS: question', got {line!r}")
        t, q = line.split(sep, 1)
        try:
            out.append((float(t.strip().rstrip("s")), q.strip()))
        except ValueError:
            raise gr.Error(f"Question line {i + 1}: {t.strip()!r} is not a time in seconds") from None
    return out


def to_display(p):
    """OpenCV world (x right, y down, z forward) -> display (x right, y forward, z up)."""
    p = np.asarray(p, np.float64)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1)


def scene_figure(frames, voxel=0.03, max_depth=None, max_points=60000):
    import plotly.graph_objects as go
    fig = go.Figure()
    if frames:
        P, C, _, lines = build_scene(frames, voxel=voxel, max_depth=max_depth, max_points=max_points)
        if len(P):
            D = to_display(P)
            col = [f"rgb({r},{g},{b})" for r, g, b in C]
            fig.add_trace(go.Scatter3d(x=D[:, 0], y=D[:, 1], z=D[:, 2], mode="markers", name="points",
                                       marker=dict(size=1.6, color=col), hoverinfo="skip"))
        cams = to_display(np.stack([f.c2w[:3, 3] for f in frames]))
        fig.add_trace(go.Scatter3d(x=cams[:, 0], y=cams[:, 1], z=cams[:, 2], mode="lines+markers", name="camera",
                                   line=dict(color=ORANGE, width=5), marker=dict(size=2.5, color=ORANGE),
                                   text=[f"t={f.time:.1f}s" for f in frames], hoverinfo="text"))
        if len(lines):
            seg = to_display(lines[-8:])            # frustum of the latest camera (4 rays + 4 edges)
            xs, ys, zs = [], [], []
            for a, b in seg:
                xs += [a[0], b[0], None]
                ys += [a[1], b[1], None]
                zs += [a[2], b[2], None]
            fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", name="current view",
                                       line=dict(color=ORANGE, width=3), hoverinfo="skip"))
    fig.update_layout(scene=dict(aspectmode="data", xaxis=dict(visible=False), yaxis=dict(visible=False),
                                 zaxis=dict(visible=False), camera=dict(eye=dict(x=-1.2, y=-1.6, z=1.1))),
                      margin=dict(l=0, r=0, t=0, b=0), height=480, showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig


def side_by_side(fr):
    return np.concatenate([fr.image, colorize_depth(fr.depth)], 1)


def qa_messages(records, now_frame=None):
    """Chat messages of the QA records as seen at frame `now_frame` (None = end of the clip): a question appears at
    its frame, its answer only once the stream has reached the answer frame (the benchmark protocol runs each
    question on a fork ahead of the displayed stream); until then the model's per-frame decisions are shown."""
    msgs = []
    for r in sorted(records, key=lambda x: (x.asked_frame if x.asked_frame is not None else 1 << 30)):
        if r.asked_frame is None or (now_frame is not None and r.asked_frame > now_frame):
            continue
        msgs.append({"role": "user", "content": f"[{r.asked_t:.1f} s] {r.question}"})
        seen = [d for d in r.decisions if now_frame is None or d[0] <= now_frame]
        if r.answer is not None and (now_frame is None or r.answer_frame <= now_frame):
            waited = (r.answer_t or 0) - (r.asked_t or 0)
            states = " / ".join(st for _, st, _ in seen[:-1][-6:])
            how = ("no response before the end of the clip, answer forced" if r.forced else
                   ("answered at once" if waited <= 0 else f"waited {waited:.0f} s: {states}"))
            msgs.append({"role": "assistant", "content": f"[{r.answer_t:.1f} s, {how}] {r.answer}"})
        else:
            states = " / ".join(st for _, st, _ in seen[-6:])
            msgs.append({"role": "assistant", "content": f"_{states} ... (watching)_"})
    return msgs


def _chatbot(**kw):
    if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
        kw["type"] = "messages"
    return gr.Chatbot(**kw)


def list_examples():
    """demo/examples/<name>.mp4 (+ optional <name>.json: {"fps": 1, "max_frames": 32, "questions": "3: ..."})."""
    rows = []
    for v in sorted(glob.glob(os.path.join(EXAMPLES_DIR, "*.mp4"))):
        meta = {}
        j = os.path.splitext(v)[0] + ".json"
        if os.path.isfile(j):
            with open(j) as f:
                meta = json.load(f)
        q = meta.get("questions", "")
        if isinstance(q, list):
            q = "\n".join(f"{x['t']}: {x['question']}" for x in q)
        rows.append([v, float(meta.get("fps", 1.0)), int(meta.get("max_frames", 32)), q])
    return rows


# ------------------------------------------------------------------------------------------------ run
@_gpu
def run(video, fps, max_frames, questions_text, protocol, voxel, max_depth, update_every):
    if not video:
        raise gr.Error("Upload a video or pick an example first.")
    qs = parse_questions(questions_text)
    pipe = get_pipeline()
    max_frames = int(max_frames)
    note = device_note()
    if str(pipe.device).startswith("cpu") and not _ARGS.stub and max_frames > CPU_MAX_FRAMES:
        max_frames = CPU_MAX_FRAMES
    isolate = protocol.startswith("Benchmark")
    out_dir = tempfile.mkdtemp(prefix="uspace_demo_")
    frames, gallery, records = [], [], []
    t0 = time.time()
    status = f"{note}\n\nRunning on `{pipe.device}` ..." if note else f"Running on `{pipe.device}` ..."
    yield status, None, [], scene_figure([]), [], None, None
    it = pipe.iter_video(video, fps=float(fps), max_frames=max_frames, questions=qs,
                         layout="turn" if qs else "plain", isolate_questions=isolate)
    result = None
    for kind, payload in it:
        if kind in ("question", "answer"):
            if all(r is not payload for r in records):
                records.append(payload)
            continue
        if kind == "done":
            result = payload
            break
        fr = payload
        frames.append(fr)
        img = side_by_side(fr)
        gallery.append((img, f"t = {fr.time:.1f} s"))
        msgs = qa_messages(records, now_frame=fr.index)
        n = len(frames)
        fig = gr.skip() if (n % max(1, int(update_every)) and n != max_frames) else scene_figure(
            frames, voxel=max(float(voxel), 0.03), max_depth=max_depth or None)
        yield (f"{status}\n\nframe {n} / <= {max_frames} | t = {fr.time:.1f} s | "
               f"{fr.latency_s * 1000:.0f} ms", img, gallery, fig, msgs, gr.skip(), gr.skip())
    if result is None:
        raise gr.Error("Inference stopped before the end of the clip.")
    paths = save_outputs(result, out_dir, voxel=float(voxel), max_depth=max_depth or None)
    zip_path = shutil.make_archive(out_dir + "_outputs", "zip", out_dir)
    lat = [f.latency_s for f in result.frames if f.latency_s]
    summary = (f"Done: {len(result.frames)} frames in {time.time() - t0:.1f} s on `{pipe.device}` "
               f"(median {1000 * float(np.median(lat)):.0f} ms per frame incl. answers).")
    yield (summary if not note else f"{note}\n\n{summary}", gr.skip(), gallery,
           scene_figure(result.frames, voxel=max(float(voxel), 0.03), max_depth=max_depth or None),
           qa_messages(result.qa), paths.get("glb"), [zip_path, paths["poses"], paths["answers"]])


# ------------------------------------------------------------------------------------------------ UI
DESCRIPTION = """
# Uspace: online spatial understanding and 3D reconstruction in one MLLM

Uspace reads a video **causally, one frame at a time**. For every frame it predicts a **camera pose** and a
**metric depth map**, and when you ask a question it decides after each frame whether to **stay silent** or to
**answer now**. Questions are attached to the frame shown at their time stamp (`SECONDS: question`).

[Code](https://github.com/H-EmbodVis/Uspace) | [Uspace-4B](https://huggingface.co/Catalan258/Uspace-4B) | [Uspace-9B](https://huggingface.co/Catalan258/Uspace-9B)
"""


def build_demo():
    with gr.Blocks(title="Uspace demo") as demo:
        gr.Markdown(DESCRIPTION)
        note = device_note()
        status = gr.Markdown(note)
        with gr.Row():
            with gr.Column(scale=4):
                video = gr.Video(label="Input video", sources=["upload"])
                with gr.Row():
                    fps = gr.Slider(0.5, 4, value=1.0, step=0.5, label="Frames per second",
                                    info="1 fps = the streaming QA protocol of the paper")
                    max_frames = gr.Slider(2, MAX_FRAMES, value=32, step=1, label="Max frames")
                questions = gr.Textbox(label="Timed questions (optional)", lines=4,
                                       placeholder="3: How far is the sofa from me?\n"
                                                   "8: Where is the door relative to me now?")
                protocol = gr.Radio(["Live (one shared stream)", "Benchmark (each question on its own stream)"],
                                    value="Live (one shared stream)", label="Question protocol")
                with gr.Accordion("Reconstruction settings", open=False):
                    voxel = gr.Slider(0.005, 0.1, value=0.02, step=0.005, label="Voxel size (m)")
                    max_depth = gr.Slider(0, 30, value=0, step=0.5, label="Max depth (m, 0 = no cap)")
                    update_every = gr.Slider(1, 16, value=4, step=1, label="Update the 3D view every N frames")
                run_btn = gr.Button("Run Uspace", variant="primary")
                ex = list_examples()
                if ex:
                    gr.Examples(ex, inputs=[video, fps, max_frames, questions], label="Examples")
                else:
                    gr.Markdown("_No bundled examples: put `name.mp4` (+ optional `name.json`) in `demo/examples/`._")
            with gr.Column(scale=6):
                current = gr.Image(label="Current frame | predicted depth", interactive=False)
                with gr.Tabs():
                    with gr.Tab("3D reconstruction"):
                        plot = gr.Plot(label="Fused point cloud and camera path (grows with the stream)")
                    with gr.Tab("Frames"):
                        gallery = gr.Gallery(label="Frame | depth", columns=4, height=420)
                    with gr.Tab("glTF"):
                        model3d = gr.Model3D(label="scene.glb (points + camera path)", height=420)
                chat = _chatbot(label="Questions and answers (with the time they were given)", height=320)
                files = gr.File(label="Downloads", file_count="multiple")
        run_btn.click(run, inputs=[video, fps, max_frames, questions, protocol, voxel, max_depth, update_every],
                      outputs=[status, current, gallery, plot, chat, model3d, files])
    return demo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--base_model", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--fast", action="store_true", help="merged LoRA + folded state tokens")
    ap.add_argument("--graph", action="store_true", help="--fast + CUDA-graph engine")
    ap.add_argument("--stub", action="store_true", help="synthetic engine (UI development, no weights)")
    ap.add_argument("--preload", action="store_true", help="load the model before serving")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    for k, v in vars(args).items():
        setattr(_ARGS, k, v)
    if args.preload:
        get_pipeline()
    build_demo().queue(max_size=8).launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
