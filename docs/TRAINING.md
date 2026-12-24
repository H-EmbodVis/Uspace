# Training

Uspace is trained in a single stage that mixes geometry windows (camera pose + depth supervision) with spatial and
general language samples. `scripts/train.sh` launches `scene_recon/train_scene_recon.py` with a config from
`configs/train/`:

| Config | Model | Base weights | Paper setup |
|---|---|---|---|
| `configs/train/uspace_4b.yaml` | Uspace-4B | `Qwen/Qwen3.5-4B` | 8 nodes x 8 GPUs (80 GB), 41,459 steps |
| `configs/train/uspace_9b.yaml` | Uspace-9B | `Qwen/Qwen3.5-9B` | 8 nodes x 8 GPUs (80 GB), 41,459 steps |
| `configs/train/uspace_smoke.yaml` | smoke test | `Qwen/Qwen3.5-4B` | 1 GPU, 20 steps |

The released configs hold exactly the effective hyper-parameters of the two paper runs (checked flag by flag against
the runs' recorded argument namespaces).

## Environment

The paper runs used:

| Package | Version |
|---|---|
| Python | 3.12 |
| PyTorch | 2.6.0 (CUDA 12.4) |
| transformers | 5.2.0 |
| tokenizers | 0.22.2 |
| peft | 0.19.1 |
| accelerate | 1.4.0 |
| safetensors | 0.6.2 |
| numpy | 2.1.2 |
| flash-attn | 2.7.4.post1 |
| liger-kernel | 0.8.4 (`--fast_kernels`: RMSNorm / SwiGLU kernels) |
| fla-core, flash-linear-attention | 0.4.2 (Gated-DeltaNet kernels of Qwen3.5) |
| einops | 0.8.1 |
| qwen-vl-utils | 0.0.14 (offline video / multi-image inputs) |
| PyYAML | any (`scripts/train.sh`) |

```bash
pip install -r requirements-train.txt          # core pins + fla 0.4.2, liger-kernel 0.8.4, data-preparation extras
pip install flash-attn==2.7.4.post1 --no-build-isolation
```

Without `fla` the Qwen3.5 linear-attention layers fall back to a PyTorch implementation that is 25-100x slower; the
trainer logs a warning in that case.

**fla autotune patch.** The paper runs pinned the autotune configurations of one fla kernel to avoid out-of-memory
errors during Triton autotuning on long sequences: in `fla/ops/common/chunk_o.py`, the `@triton.autotune` of
`chunk_bwd_kernel_dqkwg` uses `for num_warps in [4]` / `for num_stages in [2]` instead of
`for num_warps in NUM_WARPS` / `for num_stages in [2, 3, 4]`. It only restricts the launch configuration (same
math). Apply it with

```bash
F=$(python -c "import fla.ops.common.chunk_o as m; print(m.__file__)")
python - "$F" <<'EOF'
import re, sys
p = sys.argv[1]; s = open(p).read()
i = s.index("def chunk_bwd_kernel_dqkwg"); j = s.rindex("@triton.autotune", 0, i)
head = s[j:i].replace("for num_warps in NUM_WARPS", "for num_warps in [4]").replace(
    "for num_stages in [2, 3, 4]", "for num_stages in [2]")
open(p, "w").write(s[:j] + head + s[i:])
EOF
```

## Base weights

`model.base` of the config (a HuggingFace id) is used unless `USPACE_BASE_CKPT` is set (a local copy works too).
The paper runs used `Qwen/Qwen3.5-4B` at revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` and `Qwen/Qwen3.5-9B` at
revision `c2022362`. The camera / scale / depth heads, StreamLink and the state-token head are initialised in the
trainer (StreamLink blocks are copies of the last four vision-encoder blocks); there is no other pretrained component.

## Data

Prepare `$USPACE_DATA_ROOT` with geometry lists, co-visibility graphs, the language corpus and its indexes, plus images and depth maps. The original index bundle is unavailable. See [DATA.md](DATA.md) for the layout and reproduction limits. Use `DRY_RUN=1` to inspect the launch commands without these files.

## Commands

The launcher reads the topology from the environment, renders the config into `$OUT_DIR/config/` (the exact
`launch[.node<r>].sh` it runs, the rendered data files and the merged config) and logs to
`$OUT_DIR/train.node<rank>.log`.

**Uspace-4B** (paper setup: 8 nodes x 8 GPUs; run on every node with the same `OUT_DIR` on shared storage):

```bash
export USPACE_DATA_ROOT=/data/uspace
NNODES=8 NODE_RANK=<0..7> MASTER_ADDR=<host of node 0> MASTER_PORT=29500 OUT_DIR=/shared/runs/uspace_4b \
    bash scripts/train.sh configs/train/uspace_4b.yaml
```

**Uspace-9B**: the same with `configs/train/uspace_9b.yaml`.

**Smoke test** (one GPU, a few minutes; checks the whole training path including checkpointing):

```bash
python data_process/make_smoke_subset.py            # once: $USPACE_DATA_ROOT/uspace_index/smoke/
NPROC_PER_NODE=1 OUT_DIR=/tmp/uspace_smoke bash scripts/train.sh configs/train/uspace_smoke.yaml
```

Expected: one `step` log line per step with finite losses, `checkpoints/step_10` and `step_20`, and
`camera_head_final.pt`, `lora_final/`, `vit_final.safetensors` in the run directory.

**Dry run**: `DRY_RUN=1 bash scripts/train.sh <config>` prints the rendered launch script without touching GPUs or
data. Extra arguments after the config are appended to the trainer command line (the last occurrence of a flag
wins), e.g. `bash scripts/train.sh configs/train/uspace_4b.yaml --save_every 1000`.

Multi-node runs use torchrun's static rendezvous; set `NCCL_SOCKET_IFNAME` / `NCCL_IB_*` for your cluster as usual.
Before a large multi-node start you can pre-build the geometry-list index cache once
(`python scene_recon/record_store.py --build <lists...>` with the same `USPACE_RECORD_INDEX_DIR`); otherwise every node
builds it on its first start.

## Schedule and fewer GPUs

There is no fixed step count: one epoch traverses the 995K-sample language corpus exactly once, and
`--sem_mix_schedule 0.95:0.3` assigns each rank-step either one language sample or one geometry step of 64 frames,
with the geometry share falling linearly from 95% to 30% (mean 62.5%). With world size `W` the run has
`ceil(995000 / (0.375 W))` optimizer steps: 41,459 at `W = 64`, of which about 1.66M per-GPU geometry steps.

The trainer has no gradient accumulation, so a smaller cluster changes the effective batch (`W` samples per step)
and the step count (`W = 8`: 331,667 steps). The recipe was only run at `W = 64`. If you train on fewer GPUs, a
reasonable starting point is to keep the learning rates and scale the step-based settings by `64 / W`
(`warmup_steps`, `vit_lr_delay_steps`, `vit_lr_warmup_steps`, `save_every`, `trainer_state_every`), e.g. with
extra flags after the config. This has not been validated.

The per-GPU memory does not depend on `W` (64 frames per geometry step and GPU, `--frames_budget_per_rank`).

## Time and memory

| | Uspace-4B | Uspace-9B |
|---|---|---|
| Hardware | 64 x 80 GB GPUs (8 nodes) | 64 x 80 GB GPUs (8 nodes) |
| Wall time | 58.6 h | 81.3 h |
| Throughput at the end of training | ~0.20 steps/s | ~0.14 steps/s |

GPU memory is capped at 74 GB per process (`USPACE_MAX_GPU_MEM_GB`; drop it on GPUs with a different size). The
data loaders (16 workers per GPU) used up to ~280 GB of host memory per 8-GPU node. Trainable parameters of the 4B
model: ViT 334M, camera heads 221M, StreamLink 55M, depth head 35M, LoRA 30M, scale head 1M.

## Checkpoints

Every `save_every` (700) steps the trainer writes `$OUT_DIR/checkpoints/step_<N>/`:

| File | Content |
|---|---|
| `camera_head.pt` | camera tokens, projector, camera head (with StreamLink), scale and depth heads, and the run config (fp32) |
| `lora_step<N>/` | the LoRA adapter (PEFT format) |
| `vit_step<N>.safetensors`, `vit_fp32_step<N>.safetensors` | trained ViT + merger (bf16 copy for inference, fp32 master) |
| `trainer_state.pt` | optimizer, LR scheduler, step / epoch counters (only the newest `keep_last_trainer_states`) |
| `sem_state.pt` | the state-token head of the language stream |
| `rng_rank<r>.pt` | per-rank RNG states, for an exact resume |
| `COMPLETE` | written last; only complete step directories are resumed from |

`$OUT_DIR` also holds links `camera_head_step<N>.pt`, `lora_step<N>`, `vit_step<N>.safetensors` and the `*_final`
versions of the last step, `run_info.json` (arguments, environment, package versions, data list checksums), the
TensorBoard logs (`tb/`, or `$TENSORBOARD_LOG_PATH/tb`) and the launch files. Sizes for the 4B model: 1.2 GB heads,
117 MB LoRA, 0.6 + 1.3 GB ViT, 5.1 GB trainer state per step.

To turn a step directory into the release format used for inference, see [INFERENCE.md](INFERENCE.md)
(`tools/export_checkpoint.py`).

## Resume

```bash
RESUME_FROM=$OUT_DIR/checkpoints/step_<N> bash scripts/train.sh configs/train/uspace_4b.yaml
# or RESUME_FROM=$OUT_DIR: the newest complete step directory
```

Use the same config, topology and `OUT_DIR` (multi-node: set `RESUME_FROM` on every node). Weights, optimizer, LR
schedule, the position in the epoch plan and every rank's RNG continue exactly; the trainer refuses to resume into a
run directory that already holds later steps, and refuses changed run-defining arguments unless `--resume_force` is
given (then use a new `OUT_DIR`).
