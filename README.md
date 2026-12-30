<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.svg">
    <img src="assets/logo.svg" alt="Uspace" height="38" align="left">
  </picture>
  <img src="assets/logo_xiaomi.svg" alt="Xiaomi" height="38" align="right">
  <img src="assets/logo_hust.svg" alt="Huazhong University of Science and Technology" height="38" align="right">
  <br clear="both">
</p>

---

<div align="center">

# One Native MLLM to Unify Streaming Spatial Reasoning and Reconstruction

[![Paper](https://img.shields.io/badge/Paper-003366?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.41456)
[![Project Page](https://img.shields.io/badge/Project%20Page-2F5F8A?style=for-the-badge&logo=googlehome&logoColor=white)](https://h-embodvis.github.io/Uspace/)
[![Model Weights](https://img.shields.io/badge/Model%20Weights-477E9D?style=for-the-badge&logo=huggingface&logoColor=white)](#model-zoo)
[![License](https://img.shields.io/badge/License-Apache%202.0-D9692B?style=for-the-badge&logo=apache&logoColor=white)](#license)

[Inference](docs/INFERENCE.md) · [Training](docs/TRAINING.md) · [Data](docs/DATA.md) · [Evaluation](docs/EVAL.md) · [Citation](#citation)

</div>

---

## 🔍 Overview

Answering spatial questions about a video stream requires understanding its geometry, and recovering depth and camera pose makes this understanding explicit. Yet 3D reconstruction models recover geometry without reasoning, whereas MLLMs output no or only partial geometry, or rely on a separate 3D module. **Uspace unifies the two in one model**: prediction heads decode per-frame depth and camera pose directly from the MLLM's hidden states, while the model draws on the same states to answer questions as frames arrive.

<p align="center">
  <img src="assets/fig1.webp" width="100%" alt="Uspace predicts the depth and camera pose of each incoming frame and answers spatial questions once it has seen enough; the per-frame geometry accumulates into a 3D reconstruction (paper Fig. 1)">
</p>

<p align="center"><em>Uspace predicts the depth and camera pose of each incoming frame and answers spatial questions once it has seen enough (left); the per-frame geometry accumulates into a 3D reconstruction (bottom right). Top right: Uspace-4B against other MLLMs that output geometry.</em></p>

### ✨ Key Idea

Uspace keeps the MLLM's own 2D vision encoder and adds **StreamLink**, a lightweight component that links each incoming frame to the past frames before its tokens enter the LLM. The MLLM (Qwen3.5-4B / Qwen3.5-9B) is trained in a single stage in which every update combines explicit geometric supervision (36 datasets) with spatial instruction data, so no external geometry module is needed at inference.

<p align="center">
  <img src="assets/method.webp" width="100%" alt="Uspace architecture (Fig. 2). StreamLink connects each frame to the anchor frame, recent frames and camera tokens. The LLM processes frames, camera queries and dialogue in one causal stream to predict depth, camera pose, scale and text.">
</p>

### 📊 Highlights

* **3D reconstruction.** Uspace-4B matches CUT3R on Co3Dv2 camera pose estimation and achieves higher video depth accuracy on KITTI (δ₁ of 0.944 vs. 0.883).
* **Spatial reasoning.** With the same weights, Uspace-4B scores **74.2** on VSI-Bench, 19.8 points higher than Qwen3.5-4B.
* **Streaming inference.** Uspace-4B achieves **96.1%** answer-timing accuracy on Stream3D-Bench. On a single H100, [per-frame latency](docs/INFERENCE.md#hardware-memory-and-latency) ranges from **31 to 40 ms** across the tested stream lengths, including depth and pose prediction.

<a id="model-zoo"></a>

## 🏗️ Model Zoo

| **Model** | **HuggingFace** | **Co3Dv2 AUC@30** | **KITTI video depth δ1** | **VSI-Bench** | **OST-Bench** | **Stream3D-Bench Avg / ATA** | **MindCube-Tiny** |
|---|---|---|---|---|---|---|---|
| Uspace-4B | [🤗 Link](https://huggingface.co/Catalan258/Uspace-4B) | 75.80 | 0.944 | 74.2 | 65.9 | 67.5 / 96.1 | 88.8 |
| Uspace-9B | [🤗 Link](https://huggingface.co/Catalan258/Uspace-9B) | 74.78 | 0.941 | 74.0 | 66.3 | 67.2 / 96.1 | 92.5 |

The weights are self-contained full models: the base MLLM with the trained LoRA merged in and the trained
vision encoder baked in (`llm/`), plus the Uspace heads, StreamLink and state tokens
(`tools/export_checkpoint.py` + `tools/merge_release.py`). All columns of paper Tab. 1 and Tab. 2 and how to reproduce
them: [docs/EVAL.md](docs/EVAL.md).

## 🛠️ Install

```bash
git clone https://github.com/H-EmbodVis/Uspace && cd Uspace
pip install -r requirements.txt                 # model stack: transformers 5.2.0, peft 0.19.1, qwen-vl-utils 0.0.14
pip install flash-linear-attention==0.4.2       # GPU only: Gated-DeltaNet kernels of Qwen3.5
```

Extras: `requirements-train.txt` (training, data preparation), `requirements-eval.txt` (benchmarks),
`demo/requirements.txt` (web demo). Python 3.10 or newer; the paper runs used Python 3.12, PyTorch 2.6.0 and CUDA 12.4.

## 🚀 Quick Start

```python
from uspace_infer import UspacePipeline

pipe = UspacePipeline.from_pretrained("Catalan258/Uspace-4B")   # self-contained: no separate base-model download
sess = pipe.session()                                     # one causal stream
for k, frame in enumerate(frames):                         # PIL images, HxWx3 uint8 arrays or image paths
    if k == 4:
        sess.ask("How far is the sofa from me?")           # attached to the next frame
    out = sess.add_frame(frame, t=float(k))                # t in seconds
    out.depth, out.c2w, out.intrinsics                     # metric depth (m), camera-to-world, K
    out.state, out.answer                                  # silence / standby / response, answer text
sess.finish()
print(sess.qa)
```

Whole videos from the command line (depth maps, poses, TUM trajectory, `cloud.ply`, `scene.glb`, answers):

```bash
python demo/run_video.py --video clip.mp4 --fps 1 --max_frames 64 --out outputs/clip \
    --question "4: How far is the sofa from me?"
```

Web demo: `python demo/app.py` (`--stub` runs the interface without weights). `graph=True` in `from_pretrained`
(`--graph` on the command line) replays the per-frame path as CUDA graphs, the configuration of the paper's latency
numbers. Details, the streaming protocol and latency: [docs/INFERENCE.md](docs/INFERENCE.md).

## 📚 Documentation

The training scripts and configurations are available. The original training indexes and some preprocessing tools are not included. See [Training data](docs/DATA.md) for details.

| Topic | |
|---|---|
| Inference, Python API, CLI, web demo | [docs/INFERENCE.md](docs/INFERENCE.md) |
| Training (configs of the paper runs, launcher, smoke test, resume) | [docs/TRAINING.md](docs/TRAINING.md) |
| Training data (geometry lists, language corpus, test-scene exclusion) | [docs/DATA.md](docs/DATA.md) |
| Evaluation (every number of Tab. 1 / Tab. 2 and the supplementary tables) | [docs/EVAL.md](docs/EVAL.md) |

Repository layout:

```
model/          Uspace model code on the Qwen3.5 backbone (StreamLink: model/qwen35/geo_context.py), camera / depth heads
scene_recon/    trainer, data pipeline, streaming engine (semantic/engine.py), benchmark inference (bench/)
uspace_infer/    Python inference API (graph/: CUDA-graph engine for the per-frame path)
demo/           command-line runner and Gradio demo
eval/           geometry harness overlay, scorers, spatial benchmark adapters
configs/        training configs of the paper runs
data_process/   dataset extractors and index tools
scripts/        train.sh, eval_geometry.sh, eval_spatial.sh
tools/          checkpoint export, inference self-test, per-frame latency (time_stream.py)
```

Run `python tools/selftest_infer.py` to check the inference API on CPU with a synthetic engine.

## 🌟 Community Projects

* **[uspace-mlx](https://github.com/vanch007/uspace-mlx)** — Pure Apple Silicon MLX port of Uspace-4B (zero PyTorch, CUDA, or Triton at runtime; Apache-2.0). Supports BF16, 8-bit, and 4-bit inference on macOS unified memory with verified PyTorch numerical parity (`0.314%–0.318%` depth error on BF16/8-bit + FP32 heads) and `375–407 ms/frame` streaming latency on M3 Max 128GB. See [#3](https://github.com/H-EmbodVis/Uspace/issues/3) for full benchmarks and the `ResidualConvUnit` in-place ReLU parity note.

## 👍 Acknowledgement

Uspace builds on [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-4B) (backbone and processor); `model/*qwen3_vl.py`
are modified copies of the Qwen3-VL implementation in [Transformers](https://github.com/huggingface/transformers).
The camera head and the pose losses are adapted from [VGGT](https://github.com/facebookresearch/vggt), vendored from
the copy in the Cambrian-P code base (`model/vggt_imports/`). The
geometry benchmarks are scored with the reconstruction evaluation harness of
[G²VLM](https://github.com/InternRobotics/G2VLM). The Qwen3.5 linear-attention layers run on
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention). We thank the authors of VSI-Bench
(thinking-in-space), MindCube, OST-Bench and Stream3D-Bench for their benchmarks and official evaluation code, and the
authors of every training dataset listed in [docs/DATA.md](docs/DATA.md).

<a id="license"></a>

## 📜 License

Original Uspace code is licensed under [Apache 2.0](LICENSE). The bundled VGGT components and G²VLM evaluation
overlay have separate non-commercial licenses. See [Third-party notices](THIRD_PARTY_NOTICES.md) for their terms.
Model weights and datasets are subject to their respective licenses.

<a id="citation"></a>

## 📖 Citation

```bibtex
@misc{guan2026uspace,
  title         = {One Native {MLLM} to Unify Streaming Spatial Reasoning and Reconstruction},
  author        = {Guan, Yiran and Wang, Cheng and Liu, Yuhan and Fu, Pei and
                   Luo, Zhenbo and Luan, Jian and Liang, Dingkang and Bai, Xiang},
  year          = {2026},
  eprint        = {2612.41456},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.41456}
}
```
