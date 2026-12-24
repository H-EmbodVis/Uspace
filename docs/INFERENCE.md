# Inference, API and demo

Uspace reads a video causally, one frame at a time. For every frame it outputs a camera pose (from the `<camera>`
token of that frame), a metric depth map (DPT head), and, when a question is pending, a decision to stay silent,
keep watching, or answer now. This page covers the Python API (`uspace_infer/`), the command-line runner
(`demo/run_video.py`) and the web demo (`demo/app.py`).

`uspace_infer` is a thin layer over the evaluation code in `scene_recon/` and `model/`. The model is loaded by the same
loader as every number in the paper, and frames go through the same streaming engine as the streaming benchmarks.
Nothing in `uspace_infer` re-implements the network.

## Install

Python 3.10 or newer, PyTorch 2.5 or newer (the paper runs used 2.6.0), and the exact Transformers / PEFT versions Uspace
was trained with.

```bash
git clone https://github.com/H-EmbodVis/Uspace && cd Uspace
pip install -r demo/requirements.txt      # model stack (transformers 5.2.0, peft 0.19.1) + demo extras
```

On a GPU machine also install the Gated-DeltaNet kernels of Qwen3.5 (`pip install flash-linear-attention==0.4.2`, the
version used for training and evaluation). Without them Transformers falls back to a slower PyTorch implementation
with the same outputs up to bf16 numerics. Do not install them on a machine without a GPU: Transformers would then
call the Triton kernels on CPU tensors.

If PEFT fails with `Found an incompatible version of torchao`, an old `torchao` (< 0.16) is installed. Uninstall or
upgrade it; Uspace does not use it.

## Weights

| Model | Weights | Base MLLM |
|---|---|---|
| Uspace-4B | [`Catalan258/Uspace-4B`](https://huggingface.co/Catalan258/Uspace-4B) | `Qwen/Qwen3.5-4B` |
| Uspace-9B | [`Catalan258/Uspace-9B`](https://huggingface.co/Catalan258/Uspace-9B) | `Qwen/Qwen3.5-9B` |

The weights are self-contained full models (nothing else is downloaded at load time):

| File | Content | dtype |
|---|---|---|
| `llm/` | the base MLLM with the trained LoRA (rank 16, alpha 32, every linear layer) merged into the weights and the trained vision encoder + merger baked in, plus the base tokenizer / processor files | bf16 |
| `heads.safetensors` | `<camera>` embeddings, camera projector, camera head, StreamLink, scale head, DPT depth head | fp32 |
| `state_head.safetensors` | the three state-token embeddings (Silence / Standby / Response) | fp32 |
| `config.json` | model config, streaming settings (system prompt, timestamp format), `lora.merged = true` | |

The LoRA was trained and evaluated in fp32 on top of the bf16 base; merging casts the fp32 update back to bf16, so
the published weights match the `fast=True` configuration (below) rather than bit-exactly the evaluation runs behind
the paper tables -- differences show up at most in the last printed decimal. For a merged checkpoint
`USPACE_BASE_MODEL` / `base_model=` must not be set: the LLM is part of the checkpoint itself.

Environment variables:

| Variable | Meaning | Default |
|---|---|---|
| `USPACE_CKPT` | release directory or Hugging Face id of the Uspace weights | [`Catalan258/Uspace-4B`](https://huggingface.co/Catalan258/Uspace-4B) |
| `USPACE_BASE_MODEL` | base MLLM for a *training* checkpoint or an adapter-style export (unused and ignored for the published merged weights) | the id in `config.json` |
| `USPACE_CACHE` | where a release directory is unpacked into the loader's layout | `~/.cache/uspace` |
| `HF_HOME`, `HF_HUB_OFFLINE` | standard Hugging Face cache / offline switches | |

A training checkpoint (`<run>/checkpoints/step_N/` with `camera_head.pt`, `lora_stepN/`, `vit_stepN.safetensors`,
`sem_state.pt`) loads directly as well. The published format is produced in two steps -- an adapter-style export
(only the trained tensors, LoRA unmerged) and the merge into the full model:

```bash
python tools/export_checkpoint.py <run>/checkpoints/step_N --dry_run              # list tensors and sizes
python tools/export_checkpoint.py <run>/checkpoints/step_N --out /tmp/Uspace-4B-adapter --verify
python tools/merge_release.py /tmp/Uspace-4B-adapter --base <local Qwen3.5-4B dir> --out weights/Uspace-4B --verify
```

`--base_model` of the export takes the Hugging Face id written into `config.json` (default: inferred from the
checkpoint, `Qwen/Qwen3.5-4B` or `Qwen/Qwen3.5-9B`). The adapter-style directory also loads directly (with the base
model downloaded or taken from `USPACE_BASE_MODEL`) and keeps the fp32 LoRA exactly as trained.

The export drops the optimizer and trainer state, RNG states and the fp32 copy of the vision encoder, removes
training-only config entries (data paths, optimizer settings) and refuses to write a config that still contains
local paths. `--verify` of both tools reloads every written tensor and compares it bit-exactly with what it should
be (the source checkpoint; base + fp32 LoRA delta, cast to bf16, for the merge).

## Python API

```python
from uspace_infer import UspacePipeline

pipe = UspacePipeline.from_pretrained("Catalan258/Uspace-4B")       # or a local release / training checkpoint
sess = pipe.session()                                         # one causal stream

for k, frame in enumerate(frames):                             # PIL image, HxWx3 uint8 array or image path
    if k == 4:
        sess.ask("How far is the sofa from me?")               # attached to the next frame
    out = sess.add_frame(frame, t=float(k))                    # t in seconds
    out.depth        # (H, W) float32, metric z-depth in metres
    out.c2w          # (4, 4) camera-to-world, OpenCV axes (x right, y down, z forward), metres
    out.intrinsics   # (3, 3) pinhole K of the depth map, from the predicted field of view
    out.state        # "silence" / "standby" / "response" (the model's decision after this frame)
    out.answer       # answer text when the model responded at this frame, else None
sess.finish()                                                  # a still-pending question gets a forced answer
print(sess.qa)                                                 # questions with answers and answer times
```

`from_pretrained(ckpt, base_model=None, device=None, fast=False, graph=False, attn_impl=None, max_pixels=262144,
max_new_tokens=512)`:

* `device`: `"cuda"` when available, else `"cpu"` (tens of seconds per frame; for tests only).
* `fast=True`: the Silence / Standby token of a frame folded into the next frame's forward pass (one LLM pass per
  frame instead of two); for an adapter-style or training checkpoint the fp32 LoRA is also merged into the bf16
  weights at load time (the published weights already ship merged). The default (`False`) is the evaluation
  configuration.
* `graph=True`: `fast=True` plus the graph engine (`uspace_infer/graph/`), which replays the per-frame path as CUDA
  graphs. This is the configuration of the latency numbers in the paper; see
  [Hardware, memory and latency](#hardware-memory-and-latency).
* `max_pixels`: per-frame pixel budget of the image processor (training and evaluation: 512 x 512).
* `max_new_tokens`: answer length cap; decoding stops at `<|im_end|>` (512 is the Stream3D-Bench setting).

`FrameResult` fields: `index`, `time`, `image` (the input resized to the depth resolution), `depth`, `depth_raw`
(normalised DPT output), `c2w`, `w2c`, `intrinsics`, `fov` (vertical, horizontal; radians), `scale` (metric scale of
this frame), `metric`, `state`, `state_probs`, `committed`, `question`, `answer`, `latency_s`. Uspace has no confidence
head (`confidence` is always `None`); `valid_mask()` gives the pixels the point-cloud fusion keeps.

Conventions:

* Depth maps and intrinsics are at the model's input resolution: the frame resized to the pixel budget with each
  side a multiple of 32 (e.g. 576 x 416 for a 640 x 480 video). Resize the depth (bilinear) and scale `K` if you need
  the original resolution.
* The world frame is the first camera as predicted by the model (its pose is the identity up to small numerical
  offsets). Poses are in metres.
* Metric scale follows the evaluation protocol: depth and translation are predicted up to the scale of the first
  frame, normalised by a statistic of the first frame's own prediction, and every frame t is converted to metres with
  its own predicted scale s_t. Nothing depends on later frames.

### Streaming protocol

Frames are processed strictly causally with a KV cache (the Gated-DeltaNet layers of Qwen3.5 carry their state
across frames), and StreamLink keeps its own per-layer cache of past frames. Every output of frame t depends only on
frames 0..t. Two token layouts are available:

* `layout="plain"`: frames and `<camera>` tokens only. This is the protocol of the geometry benchmarks (paper
  Tab. 1). `run_video` uses it when no question is given.
* `layout="turn"` (session default): one chat turn per frame with its timestamp, the question appended to the turn of
  the frame at which it is asked, and a state token after every frame. This is the protocol of the streaming QA
  benchmarks. Geometry is predicted in both layouts; the numbers differ slightly because the context differs.

While no question is pending, Silence is committed after every frame (as in the benchmarks). Once a question is
pending, the model's own decision is committed each frame until it answers; the answer is then decoded greedily.
`session(max_wait_s=...)` forces an answer that many seconds after the question; `finish()` forces one at the end of
the stream. A session keeps one pending question at a time; later questions wait until it is answered.

Timestamps: the model sees each frame's time relative to the start of the stream (`session(t0=...)`, `run_video(...,
start_s=...)`), rounded to 0.1 s, as in training and evaluation. Questions are plain text. The streaming QA
benchmarks sample frames at 1 fps.

### Whole videos

```python
res = pipe.run_video("clip.mp4", fps=1.0, max_frames=64,
                     questions=[(4.0, "How far is the sofa from me?"), (10.0, "Where is the door relative to me now?")])
res.frames        # FrameResult per frame
res.qa            # QARecord per question: asked_t, answer, answer_t, forced, per-frame decisions
points, colors, frame_idx = res.point_cloud(voxel=0.02)
```

`source` is a video file (sampled at `fps`), a directory of images (frame k at `start_s + k / fps`) or a list of
images. `isolate_questions=True` (default) is the benchmark protocol: the main stream commits Silence on every frame,
and each question runs on its own fork of the stream from its frame until the model answers, so questions never see
each other. `isolate_questions=False` runs all questions in one shared stream (live behaviour). `iter_video` is the
generator version (yields `("frame", FrameResult)`, `("question", QARecord)`, `("answer", QARecord)`, then
`("done", VideoResult)`).

### Point clouds and export

```python
from uspace_infer import fuse, write_ply, write_glb, camera_lines, save_outputs

P, C, F = fuse(res.frames, voxel=0.02, max_depth=None)   # unproject + filter + voxel downsample
write_ply("cloud.ply", P, C)
write_glb("scene.glb", P, C, lines=camera_lines([f.c2w for f in res.frames]))
save_outputs(res, "outputs/clip")                          # everything below at once
```

Fusion uses the rules of the paper's qualitative figures: each frame's metric depth is unprojected with its predicted
intrinsics and pose, flying pixels are dropped (3 x 3 depth range above 8 % of the depth), isolated points are removed
(fewer than 6 points in the 3 x 3 x 3 neighbourhood of 3 cm voxels), and the cloud is voxel-downsampled keeping the
earliest frame per voxel. No pose or depth is refined, so the cloud is the model's causal output. The `.glb` holds the
points and the camera path with frustums (y and z flipped into glTF's y-up frame) and opens in any glTF viewer.

## Command line

```bash
python demo/run_video.py --video clip.mp4 --fps 1 --max_frames 64 --out outputs/clip \
    --question "4: How far is the sofa from me?" --question "10: Where is the door relative to me now?"
python demo/run_video.py --frames path/to/images --fps 1 --out outputs/scene      # geometry only (plain layout)
```

Outputs in `--out`: `depth/<k>.png` (uint16, millimetres), `depth_vis/<k>.jpg` (frame and coloured depth),
`poses.json` (per frame c2w, K, field of view, scale), `trajectory_tum.txt` (TUM format, camera-to-world),
`cloud.ply`, `scene.glb` (points + camera path) and `answers.json` (answers with their times and the per-frame
decisions). Other flags: `--shared_stream`, `--max_wait`, `--layout`, `--fast`, `--graph`, `--voxel`, `--max_depth`, `--ckpt`,
`--base_model`, `--device`, `--threads` (CPU), `--stub` (synthetic engine, no weights).

## Web demo

```bash
python demo/app.py                                   # weights from USPACE_CKPT / Catalan258/Uspace-4B
python demo/app.py --ckpt Catalan258/Uspace-9B --port 7860 --preload
python demo/app.py --stub                            # UI only: synthetic engine, no weights, no GPU
```

The server listens on `127.0.0.1` by default. Use `--host 0.0.0.0` only when network access is intended.
The published checkpoints include the base model. Omit `--base_model` when loading them.

Upload a video (or pick an example), choose the sampling rate and the number of frames, and optionally add timed
questions, one per line as `SECONDS: question`. The page shows the current frame next to its depth map, the fused
point cloud and camera path growing with the stream, a gallery of all frames, the final `scene.glb`, and the
questions with their answers (or the model's Silence / Standby decisions while it waits) at the times they happen.
"Live" runs all questions in one stream; "Benchmark" runs each question on its own fork, as in the evaluation.
Outputs can be downloaded as a zip.

Without a GPU the page says so and caps runs at `USPACE_DEMO_CPU_MAX_FRAMES` frames (default 4). Other settings:
`USPACE_DEMO_MAX_FRAMES` (slider maximum, default 128), `USPACE_DEMO_FAST=1` (same as `--fast`),
`USPACE_DEMO_GRAPH=1` (same as `--graph`).

Examples: put `name.mp4` (and optionally `name.json` with fps, max_frames and questions) in `demo/examples/`; see
`demo/examples/README.md`. No clips are bundled.

Hugging Face Space: create a Gradio Space from this repository with `app_file: demo/app.py` in the Space README's
front matter, copy `demo/requirements.txt` to the repository root as `requirements.txt` (adding
`flash-linear-attention==0.4.2` for GPU hardware), set `USPACE_CKPT` to the weights repository, and pick GPU hardware. On ZeroGPU hardware the `spaces` package is detected and the run function
requests a GPU for each run.

## Hardware, memory and latency

Uspace-4B runs in bf16 on one GPU. There are three configurations of the same weights:

| `from_pretrained(...)` | What changes | Use |
|---|---|---|
| default | one extra LLM pass for the state token (a training checkpoint also keeps its LoRA unmerged, fp32) | the evaluation configuration of every benchmark number |
| `fast=True` | LoRA merged into the bf16 weights (a no-op for the published weights), state token folded into the next frame's turn | one LLM pass per frame |
| `graph=True` | `fast=True` + the per-frame path replayed as CUDA graphs | the latency configuration of the paper |

**Graph engine** (`uspace_infer/graph/`). The streaming engine is bound by kernel launches on the host: a frame issues
a few thousand small CUDA kernels whose GPU time is about half of the wall time. `graph=True` installs three wrappers
on the loaded engine, without changing the model:

* the language-model pass of a frame turn runs as one CUDA graph on a static stream state (fixed-capacity K / V
  buffers with FlashAttention-2's KV-cache kernel, in-place Gated-DeltaNet states);
* the vision encoder, StreamLink and the merger of a frame run as one CUDA graph, with StreamLink's anchor, window
  and camera keys in fixed buffers;
* the camera head keeps a KV cache per refinement iteration and block and processes only the new frame's token,
  instead of recomputing all past frames.

The depth head, the scale head and answer decoding stay on the standard path. Outputs agree with `fast=True` up to
bf16 / fp32 rounding: on a 90-frame stream the state decisions are identical and depth differs by 0.1% on average;
a greedy answer token can differ where the two best tokens are within one bf16 step. Graphs are captured the first
time a turn length or a KV capacity is seen (about 0.3 s each): the first two frames of a process, and one frame
every 8,192 tokens (about 32 frames) when the KV buffers grow. Streams can be forked as usual
(`session.snapshot()` / `restore()`, `run_video(..., isolate_questions=True)`); snapshots must be restored in LIFO
order. Requirements: a CUDA GPU and the "turn" layout (sessions in the "plain" layout run the standard path). Two
optional packages are used when installed: `flash-attn` (2.7.4.post1 in the paper runs; without it the language-model
graph falls back to an explicit attention whose scores cost a few GiB on long streams) and `liger-kernel==0.8.4`
(fused RMSNorm / SwiGLU kernels).

Per-frame latency and peak GPU memory of the paper (Fig. "Efficiency along a stream": 640 x 480 frames, batch 1, one
H100 GPU, `graph=True` with both optional packages), after 32 / 90 / 360 streamed frames:

| Streamed frames | 32 | 90 | 360 |
|---|---|---|---|
| Per-frame latency, Uspace-4B (ms) | 31 | 33 | 40 |
| Per-frame latency, Stream3D-VLM-4B (ms) | 158 | 152 | 228 |
| Peak GPU memory, Uspace-4B (GiB) | 11 | 11 | 14 |

With `fast=True` and no graphs the same frames take 84 / 90 ms after 32 / 90 frames. The latency at 360 frames is
the median over the surrounding frames, which leaves out the capture frames. `tools/time_stream.py` reproduces the measurement on
your hardware and checks the graph engine against the standard path:

```bash
# seqs.json: [{"seq": "name", "files": ["frame0.png", ...]}, ...]; the first sequence is the warm-up
python tools/time_stream.py --ckpt Catalan258/Uspace-4B --seqs seqs.json --out timing.json
python tools/time_stream.py --ckpt Catalan258/Uspace-4B --seqs seqs.json --out eager.json --no_graph
python tools/time_stream.py --ckpt Catalan258/Uspace-4B --frames_dir <images> --check \
    --check_qa "How far is the sofa from me?@8"
```

Latency covers everything a frame costs while no question is pending: vision encoder, StreamLink, the LLM pass over
the frame's turn, depth, pose and the state decision; frame decoding and preprocessing are outside the timer. Answers
add one decoding step per generated token. `FrameResult.latency_s` of the Python API additionally includes
preprocessing and the copy of the outputs to the CPU. Memory grows slowly with the stream because the full-attention
layers keep a KV cache of all past tokens, so plan for a 24 GB GPU for long streams. Uspace-9B was not profiled; its
weights are a bit more than twice as large.

On a CPU a frame takes about 8 s with 16 threads (PyTorch fallbacks, bf16); use it only to test an installation, and
cap the threads (`--threads`) on a shared machine.
