"""
Uspace trainer: one-stage joint training of streaming geometry (per-frame camera pose + dense depth) and spatial
language on a Qwen3.5 base (see docs/TRAINING.md; launch with scripts/train.sh).

A plain DDP loop (not TRL / SFTTrainer): the batches mix multi-frame geometry windows with camera / depth labels and
language samples, which the stock SFT collators do not support.

Main pieces (every option defaults to off / the legacy behaviour; the released recipe is configs/train/uspace_4b.yaml):
  * Trainable set: camera tokens + projector + camera head, scale head, DPT depth head (--train_depth_head), a LoRA
    adapter on the LLM (--use_lora), the ViT + merger (--train_vit) and StreamLink (--geo_context, code name
    GeoContext: model/qwen35/geo_context.py). --master_fp32 keeps fp32 master weights under a bf16 autocast forward.
  * One AdamW with one param group per module family (per-group lr, per-group gradient clipping with
    --clip_grad_mode per_group --clip_max_norms) and a LambdaLR (linear warmup, constant, final linear decay).
  * Geometry windows: per-source sampling profiles (--sampling_profile, --source_sampling), power-of-2 window sizes
    with a fixed frame budget per rank-step (--frames_budget --frames_pow2 --frames_budget_per_rank).
  * Language: --semantic_cfg (scene_recon/semantic/trainer_hooks.py) with a fixed corpus traversed once; the share of
    geometry rank-steps follows --sem_mix_schedule G0:G1 (ScheduledMixBatchSampler).
  * Checkpoints under <output_dir>/checkpoints/step_<N>/ (heads, LoRA, ViT, optimizer state, per-rank RNG); resume
    with --resume_from; run record run_info.json; TensorBoard under ${TENSORBOARD_LOG_PATH:-<output_dir>}/tb.

Usage:
    # the released recipe (multi-node: see scripts/train.sh)
    bash scripts/train.sh configs/train/uspace_4b.yaml
    # ... and continue it after an interruption
    RESUME_FROM=<out>/checkpoints/step_<N> bash scripts/train.sh configs/train/uspace_4b.yaml

Env: USPACE_BASE_ARCH=qwen3_5 and USPACE_BASE_CKPT (base weights; scripts/train.sh sets both), USPACE_MAX_GPU_MEM_GB
(per-process GPU memory cap), DDP_TIMEOUT_SEC, TENSORBOARD_LOG_PATH, CODE_SNAPSHOT_DIR (optional read-only code copy,
recorded in run_info.json). USPACE_TRAIN_DEVICE=cpu is a TEST-ONLY mode (the CPU unit tests run the real main() with a
tiny model, DDP over gloo); never use it for training.
"""
import argparse
import datetime
import hashlib
import json
import math
import gc
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import time
import warnings

# Repo layout: scene_recon/ sits one level under the repo root, which holds the `model` package.
PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT)
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from record_store import sampling_key

# NOTE: the model / processor / dataset imports live inside main(). The helpers in
# this file (param groups, LR schedule, fp32 master cast, run record, resume
# state) can be tested on CPU without importing Transformers.

# Base VLM weights (a local directory or a HuggingFace id). With USPACE_BASE_ARCH=qwen3_5 and no USPACE_BASE_CKPT the
# Qwen3.5 default of model.qwen35 is used instead.
CKPT = os.environ.get("USPACE_BASE_CKPT", "Qwen/Qwen3.5-4B")
DEFAULT_JSONL = os.path.join(PROJECT, "data_process/nuscenes_scene_recon/nuscenes_scene_recon/scene_recon.jsonl")
# The git checkout recorded in run_info.json when the run is launched from a read-only code copy (CODE_SNAPSHOT_DIR,
# whose SNAPSHOT_INFO.json pins the code it actually ran); default: this repository.
USPACE_GIT_ROOT = os.environ.get("USPACE_ROOT", PROJECT)

# Geometry config keys -> legacy default. Each key is a CLI flag of the same
# name, is written to model.config under exactly this name, and is recorded in
# every checkpoint config. A key missing from an old checkpoint means this legacy
# default (except "scale_head_type": "linear_pool" iff the checkpoint has a
# camera_scale_head, else none; new checkpoints store None when no head exists).
V10_CONFIG_DEFAULTS = {
    "geom_norm": "traj",
    "anchor_stat": "median",
    "anchor_max_range_m": 80.0,
    "anchor_min_valid": 256,
    "depth_pred_selfnorm": False,
    "anchor_selfnorm_mask": "gt",
    "depth_scale_reg": 0.0,
    "scale_head_type": "linear_pool",
    "scale_head_hidden": 512,
    "scale_head_bias_init": 1.25,
    "scale_metric_only": False,
    "depth_loss_type": "silog",
    "depth_silog_lambda": 0.5,
    "quat_sign_invariant": False,
    "weight_rel_rot": 0.0,
    "weight_rel_tdir": 0.0,
    "rel_tdir_min_baseline": 0.05,
    "rel_tdir_tau": 0.1,
    "rel_tdir_pred_min_norm": 0.05,
    "sampling_profile": "legacy",
    "frames": 32,
    "pad_short": True,
    "master_fp32": False,
}

# Optimizer param groups, in this order: camera tokens + projector + camera head;
# depth head; scale head; LLM (the LoRA adapter, or every LLM weight with
# --unfreeze_llm). Each gets its own lr (--lr_<group>, default --lr).
PARAM_GROUP_ORDER = ("heads", "depth", "scale", "lora")

# Per-step loss terms that get rank-merged means in the log: name -> ModelOutput attr.
LOSS_TERMS = (
    ("total", "loss"),
    ("depth", "depth_loss"),
    ("camera", "camera_loss"),
    ("T", "camera_loss_T"),
    ("R", "camera_loss_R"),
    ("FL", "camera_loss_FL"),
    ("scale", "camera_scale_loss"),
    ("relR", "camera_loss_relR"),
    ("relT", "camera_loss_relT"),
    ("dscale", "depth_scale_reg_loss"),
)

MAX_GRAD_NORM = 1.0
# --clip_grad_mode: joint | per_group | camera_tokens (see clip_gradients).
CLIP_MODES = ("joint", "per_group", "camera_tokens")
# Clip groups = the param groups with the camera tokens split off "heads".
CLIP_GROUP_NAMES = ("camera_tokens", "heads", "depth", "scale", "lora")
# --train_vit (vit_train.py): the ViT + patch merger is its own param / clip
# group, outside PARAM_GROUP_ORDER (flag absent: groups, lr record and checkpoint config unchanged).
VIT_GROUP = "vit"
# --geo_context (StreamLink, model/qwen35/geo_context.py): the GeoContext copied ViT blocks and
# its new parameters are two param / clip groups outside PARAM_GROUP_ORDER (flag absent: nothing changes).
GC_BLOCK_GROUP, GC_NEW_GROUP, GC_CAM_GROUP = "gc_blocks", "gc_new", "gc_cam"
# gc_cam = cam_out alone: its gradient comes through the <camera> input row, whose RMSNorm Jacobian (~1/rms of a near-
# zero row) makes it orders of magnitude larger than the rest of GC (measured: 2.4e7 at step 0, then ~1e2)
GC_GROUPS = (GC_BLOCK_GROUP, GC_NEW_GROUP, GC_CAM_GROUP)
GC_DEFAULT_LR_BLOCKS = 2e-5
GC_SUB_ARGS = ("layers", "window", "sinks", "copy_from", "cam_inject", "aux_pose", "aux_weight")


def train_device_type():
    """"cuda" (always, for real training) or "cpu" (USPACE_TRAIN_DEVICE=cpu: the
    test-only CPU dry run of main(); DDP then uses gloo)."""
    d = os.environ.get("USPACE_TRAIN_DEVICE", "cuda").strip().lower() or "cuda"
    if d not in ("cuda", "cpu"):
        raise SystemExit(f"USPACE_TRAIN_DEVICE must be cuda or cpu, got {d!r}")
    return d


def ddp_setup():
    """Initialize torch.distributed if launched under torchrun; else single-process."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if train_device_type() == "cpu":  # test-only CPU dry run
            dist.init_process_group(backend="gloo", timeout=datetime.timedelta(
                seconds=int(os.environ.get("DDP_TIMEOUT_SEC", "3600"))))
            return rank, world_size, local_rank, True
        # Raise the collective watchdog timeout well above the default: a periodic
        # rank-0 checkpoint save (torch.save ~513MB + LoRA to network storage) can park rank 0
        # outside collectives for a while, during which the other ranks wait at the
        # next step's collective. The default (600s here) was too tight and aborted
        # the whole job at the step-500 save boundary. Combined with the post-save
        # barrier below and TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC in the launcher.
        dist.init_process_group(
            backend="nccl",
            timeout=datetime.timedelta(
                seconds=int(os.environ.get("DDP_TIMEOUT_SEC", "3600"))
            ),
        )
        torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank, True
    return 0, 1, 0, False


def is_main(rank):
    return rank == 0


def set_loader_worker_threads(n, worker_id):
    """--loader_worker_threads: a DataLoader worker's cv2 / torch intra-op thread cap (8 ranks x 16 workers share
    one node's cores with the host-bound training processes)."""
    import cv2
    cv2.setNumThreads(n)
    torch.set_num_threads(n)


def move_batch(batch, device, dtype):
    out = {}
    for k, v in batch.items():
        if k == "pose_scales":
            out[k] = torch.as_tensor(v, dtype=torch.float32, device=device)
        elif isinstance(v, torch.Tensor):
            out[k] = v.to(device)
            if k in ("pixel_values", "pixel_values_videos"):
                out[k] = out[k].to(dtype)
        elif (isinstance(v, (list, tuple)) and len(v) > 0
              and all(t is None or isinstance(t, torch.Tensor) for t in v)
              and any(isinstance(t, torch.Tensor) for t in v)):
            # Per-sample tensor lists (pixel_depth_labels, camera_pose_labels,
            # teacher_*, and the frame_ids / anchor_mask / anchor_raynorm) keep
            # their dtype; None entries (no GT for that sample) pass through.
            out[k] = [None if t is None else t.to(device) for t in v]
        else:
            out[k] = v
    return out


# ============================================================================
# CLI
# ============================================================================
def str2bool(v):
    """argparse type for bool flags that accept both `--flag` and `--flag False`."""
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("1", "true", "t", "yes", "y", "on"):
        return True
    if s in ("0", "false", "f", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {v!r}")


def _add_bool(ap, name, default, help):
    ap.add_argument(name, type=str2bool, nargs="?", const=True, default=default,
                    metavar="BOOL", help=help + f" (bare flag = True; default {default})")


def build_arg_parser():
    ap = argparse.ArgumentParser(
        description="uspace scene-reconstruction trainer (see the module docstring).")
    ap.add_argument("--jsonl", type=str, default=DEFAULT_JSONL,
                    help="scene_recon.jsonl path(s). Comma-separate to MIX datasets, "
                         "e.g. nuscenes/scene_recon.jsonl,mp3d_scene_recon/scene_recon.jsonl")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=0, help="if >0, overrides epochs (total optimizer steps)")
    ap.add_argument("--frames", type=int, nargs="+", default=[16],
                    help="window size(s): single int (fixed) or multiple ints (e.g. 8 16 24 32) "
                         "for variable-frame training (random per sample). Variable mode disabled "
                         "when --sample_manifest is active (uses smallest value for alignment).")
    ap.add_argument("--min_interval", type=int, default=1, help="min temporal stride (online sampling)")
    ap.add_argument("--max_interval", type=int, default=3, help="max temporal stride (online sampling)")
    ap.add_argument("--max_pixels", type=int, default=260000,
                    help="per-frame ViT pixel cap (~512x288 -> ~256 tokens/frame)")
    ap.add_argument("--lr", type=float, default=2e-4,
                    help="base lr; the default of every --lr_<group> below")
    ap.add_argument("--batch_size", type=int, default=1, help="per-GPU batch size")
    ap.add_argument("--camera_loss_weight", type=float, default=1.0)
    ap.add_argument("--depth_loss_weight", type=float, default=1.0)
    # Per-component pose-loss weights. The quaternion residual is numerically
    # much smaller than the (scale-normalized) translation residual, so with
    # equal weights the rotation gradient gets swamped and the head collapses to
    # quat=[0,0,0,1] (no rotation). Up-weighting rotation fixes this (Cambrian-P
    # exposes these weights for the same reason).
    ap.add_argument("--weight_trans", type=float, default=1.0)
    ap.add_argument("--weight_rot", type=float, default=15.0)
    ap.add_argument("--weight_focal", type=float, default=0.5)
    ap.add_argument("--scale_loss_weight", type=float, default=0.0,
                    help="weight for supervising predicted log metric trajectory scale from pose_scales")
    ap.add_argument("--scale_loss_type", choices=["l1", "l2"], default="l1")
    ap.add_argument("--train_depth_head", action="store_true")
    # ===== Dual-stream streaming (StreamVGGT-style) =====
    ap.add_argument("--enable_stream_attn", action="store_true",
                    help="overlay inter-frame-causal visual mask + language-attends-only-"
                         "keyframes onto the causal mask; also flips rec_camera_causal_attn "
                         "on for the pose head. Per-frame <camera> geometry queries are "
                         "exempt from the keyframe rule (they must see their own frame).")
    ap.add_argument("--keyframe_stride", type=int, default=1,
                    help="K: visual frames with (frame_in_sample %% K == 0) are keyframes; "
                         "only their visual tokens are visible to language tokens (K=1 => all)")
    ap.add_argument("--attn_impl", choices=["sdpa", "flash_attention_2"], default="sdpa",
                    help="LLM / ViT attention kernels. flash_attention_2 needs the stream mask to be "
                         "trivial (--keyframe_stride 1, no --stream_intra_frame_bidirectional): the "
                         "overlays are then skipped exactly (model/stream_mask.stream_mask_is_trivial)")
    ap.add_argument("--stream_intra_frame_bidirectional", action="store_true",
                    help="ALSO relax intra-frame visual attention to bidirectional "
                         "(StreamVGGT block-causal). Default OFF: measured to hurt depth "
                         "(scannetpp d1 85.0->73.8) because it departs from Qwen3-VL's "
                         "causal pretraining. Kept as an A/B switch.")
    ap.add_argument("--sample_manifest", type=str, default=None,
                    help="fixed-sampling manifest: freezes each scene's frame indices for "
                         "reproducible windows. Leave unset for normal RANDOM window sampling "
                         "(different window per scene each epoch -> real multi-epoch diversity).")
    # ===== OST-Bench semantic-only streaming (outer interleaved layout) =====
    ap.add_argument("--dataset_kind", choices=["scene_recon", "ostbench"],
                    default="scene_recon",
                    help="scene_recon (default, geometry) or ostbench (multi-turn "
                         "semantic-only: language CE on assistant answers, geometry "
                         "heads loaded but frozen). Keeps 20+ existing scripts intact.")
    ap.add_argument("--ostbench_json", type=str, default=None,
                    help="path to OST_bench_train.json (used when --dataset_kind ostbench)")
    ap.add_argument("--ostbench_img_root", type=str, default=None,
                    help="extraction root CONTAINING img_train/ (ostbench)")
    ap.add_argument("--ostbench_max_turns", type=int, default=None,
                    help="truncate each scan to this many turns (ostbench; smoke uses 4)")
    ap.add_argument("--unfreeze_llm", action="store_true",
                    help="full fine-tune the LLM (mutually exclusive with --use_lora)")
    # Stage-2: train the LLM with a LoRA adapter (heads stay fully trainable).
    # Cheaper than full --unfreeze_llm and the recommended joint-phase recipe.
    ap.add_argument("--use_lora", action="store_true",
                    help="wrap model.model.language_model with a peft LoRA adapter "
                         "(stage-2 joint training; heads remain fully trainable)")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--lora_target", type=str,
                    default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
                    help="comma-separated LoRA target module names on the LLM")
    ap.add_argument("--init_from", type=str, default=None,
                    help="warm-start heads from a stage-1 camera_head_*.pt before training")
    ap.add_argument("--init_lora_from", type=str, default=argparse.SUPPRESS, metavar="LORA_DIR",
                    help="with --init_from: also warm-start the LLM LoRA adapter from a saved adapter dir "
                         "(<run>/checkpoints/step_N/lora_stepN), e.g. to continue a stage-1 run under a new "
                         "sequence layout, which --resume_from refuses. Needs --use_lora; every LoRA "
                         "tensor of the model must be in the file. Ignored on a resume")
    ap.add_argument("--grad_checkpointing", action="store_true", default=True)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--prefetch_factor", type=int, default=4,
                    help="batches each worker prefetches ahead (DataLoader). Higher "
                         "hides storage read + per-frame decode latency for the "
                         "VGGT-style indices. Only used when num_workers>0.")
    ap.add_argument("--log_every", type=int, default=5)
    ap.add_argument("--save_every", type=int, default=500, help="save trainable-head ckpt every N steps")
    ap.add_argument("--output_dir", type=str, default="./scene_recon_ckpt")
    ap.add_argument("--tensorboard", action="store_true", default=True,
                    help="write TensorBoard scalars (rank 0) to <tb_dir>. On by default.")
    ap.add_argument("--no_tensorboard", dest="tensorboard", action="store_false",
                    help="disable TensorBoard logging")
    ap.add_argument("--tb_dir", type=str, default=None,
                    help="TensorBoard log dir (default: ${TENSORBOARD_LOG_PATH:-<output_dir>}/tb); "
                         "rank 0 copies it to <output_dir>/tb at every save and at the end")
    ap.add_argument("--seed", type=int, default=0,
                    help="seeds torch (seed+rank, as before), python/numpy RNGs and the "
                         "DistributedSampler shuffle (seed 0 = the legacy data order)")

    # ===== Geometry / scale / loss config keys (legacy defaults) =====
    g = ap.add_argument_group("Geometry / scale / loss config")
    g.add_argument("--geom_norm", choices=["traj", "anchor"], default="traj",
                   help="traj: legacy trajectory-scale pose normalization (depth in meters); "
                        "anchor: depth + translations divided by the frame-0 anchor "
                        "statistic sigma0 (forces the causal camera trunk, needs mlp_frame)")
    g.add_argument("--anchor_stat", choices=["median", "mean", "cell_median"], default="median",
                   help="sigma0 statistic over frame-0 ray distances (anchor mode). The predicted-depth "
                        "self-normalizer uses it with gradient: mean spreads that gradient over every "
                        "selected pixel, median / cell_median put it on one or two pixels")
    g.add_argument("--anchor_max_range_m", type=float, default=80.0,
                   help="cap (m) on the ray distances used for sigma0 (metric samples only)")
    g.add_argument("--anchor_min_valid", type=int, default=256,
                   help="min valid frame-0 pixels for sigma0; fewer -> redraw, then fallback")
    _add_bool(g, "--depth_pred_selfnorm", False,
              "normalize the predicted depth by its own frame-0 statistic (differentiable) "
              "(always on in anchor mode)")
    g.add_argument("--depth_scale_reg", type=float, default=0.0,
                   help="weak depth-unit regulariser (anchor mode): weight of |log stat_GT(pred "
                        "frame 0) - log sigma0| on metric, geom_ok samples (Uspace: 0.05; 0 = off)")
    g.add_argument("--anchor_selfnorm_mask", choices=["gt", "pred_grid"], default="gt",
                   help="pixels of that statistic (anchor mode): gt = the collator's GT anchor_mask "
                        "(inference has no such mask); pred_grid = the GT-free statistic "
                        "the eval / bench metric outputs use (stride-2 grid of the prediction, "
                        "predicted-FoV rays, cap on the predicted metric distance)."
                        )
    g.add_argument("--scale_head_type", choices=["linear_pool", "mlp_frame"], default="linear_pool",
                   help="linear_pool: legacy Linear on the mean-pooled camera tokens; "
                        "mlp_frame: causal per-frame MLP (log sigma0 per frame)")
    g.add_argument("--scale_head_hidden", type=int, default=512)
    g.add_argument("--scale_head_bias_init", type=float, default=1.25,
                   help="mlp_frame last-layer bias (initial log scale)")
    _add_bool(g, "--scale_metric_only", False,
              "supervise the scale head on metric sources only")
    g.add_argument("--depth_loss_type", choices=["silog", "log_l1"], default="silog")
    g.add_argument("--depth_silog_lambda", type=float, default=0.5)
    _add_bool(g, "--quat_sign_invariant", False,
              "per-frame min(|q^-q|, |q^+q|) quaternion loss")
    g.add_argument("--weight_rel_rot", type=float, default=0.0,
                   help="weight of the pairwise geodesic relative-rotation loss")
    g.add_argument("--weight_rel_tdir", type=float, default=0.0,
                   help="weight of the pairwise relative-translation-direction loss")
    g.add_argument("--rel_tdir_min_baseline", type=float, default=0.05)
    g.add_argument("--rel_tdir_tau", type=float, default=0.1)
    g.add_argument("--rel_tdir_pred_min_norm", type=float, default=0.05)
    g.add_argument("--sampling_profile", choices=["legacy", "v10", "v11"], default="legacy",
                   help="per-source window sampling profile (dataset_scene_recon)")
    g.add_argument("--source_sampling", type=str, default=None,
                   help="optional per-source override merged onto the profile: a JSON "
                        "string or a path to a JSON file ({source: {field: value}})")
    _add_bool(g, "--pad_short", True,
              "pad windows of short scenes by repeating the last frame (False: n=min(n,total))")
    _add_bool(g, "--master_fp32", False,
              "fp32 trainable params (incl. LoRA) + bf16 autocast forward; the frozen "
              "backbone stays bf16")

    # ===== Optimization / run management =====
    o = ap.add_argument_group("Optimization / checkpointing")
    o.add_argument("--lr_lora", type=float, default=None, help="LLM / LoRA group lr (default --lr)")
    o.add_argument("--lr_heads", type=float, default=None,
                   help="camera tokens + projector + camera head lr (default --lr)")
    o.add_argument("--lr_depth", type=float, default=None, help="depth head lr (default --lr)")
    o.add_argument("--lr_scale", type=float, default=None, help="scale head lr (default --lr)")
    o.add_argument("--warmup_steps", type=int, default=0,
                   help="linear lr warmup over the first N optimizer steps (0 = off)")
    o.add_argument("--decay_frac", type=float, default=0.0,
                   help="linear decay to 0 over the last FRAC of the steps (0 = constant)")
    o.add_argument("--resume_from", type=str, default=None,
                   help="resume from <out>/checkpoints/step_<N> (or a run dir: its newest "
                        "complete step_<N>): heads, LoRA, optimizer, scheduler, step, "
                        "sampler epoch and per-rank RNG")
    _add_bool(o, "--log_grad_norms", False,
              "also log per-param-group pre-clip grad norms every log step")
    o.add_argument("--keep_last_trainer_states", type=int, default=0,
                   help="if >0, keep trainer_state.pt (optimizer state, ~2.3 GB with "
                        "--master_fp32) only in the newest K step dirs; heads + LoRA are "
                        "always kept. 0 = keep all")
    o.add_argument("--resume_force", action="store_true",
                   help="resume even when the run-defining args (RESUME_CHECK_KEYS) or the code "
                        "snapshot series differ from the checkpointed run (logged)")
    o.add_argument("--clip_grad_mode", choices=list(CLIP_MODES), default="joint",
                   help="joint: one clip_grad_norm_(all trainable, 1.0). per_group: "
                        "clip every clip group (camera_tokens, heads, depth, scale, lora) on its "
                        "own, at --clip_max_norms (default 1.0 each: calibrate it, measured group "
                        "norms are >> 1). camera_tokens: clip only the camera tokens (at "
                        "--clip_max_norms camera_tokens=..., default 1.0), no clip elsewhere. "
                        "Uspace: per_group")
    o.add_argument("--clip_max_norms", type=str, default="",
                   help="per-group max norms for --clip_grad_mode per_group / camera_tokens, e.g. "
                        "'camera_tokens=2,heads=20,depth=5,scale=30,lora=15' (unlisted groups: 1.0 "
                        "in per_group, unclipped in camera_tokens mode). Calibrate with "
                        "scene_recon/diagnostics/grad_norm_stats.py on a probe's TensorBoard")
    o.add_argument("--keep_trainer_states_at", type=str, default="",
                   help="comma list of steps whose trainer_state.pt --keep_last_trainer_states never "
                        "prunes, e.g. 6000 = the branch point of an 8k schedule inside a 16k run "
                        "(both schedules are identical before (1 - decay_frac) * 8000)")
    # DPT initialization and warmup
    # default=SUPPRESS: unless given, the attribute is absent, so vars(args) -- the checkpoint's
    # train_args, run_info, the resume check -- is unchanged for every run that does not use them.
    q = ap.add_argument_group("Qwen3.5 port (USPACE_BASE_ARCH=qwen3_5 only): DPT inputs / depth warm-up")
    q.add_argument("--dpt_taps", choices=["llm", "vit"], default=argparse.SUPPRESS,
                   help="DPT inputs 0-2: llm (default: LLM layers 7/15/23) | vit (ViT blocks "
                        "5/11/17 through DepthVLM's DeepStack mergers, trainable, depth group)")
    q.add_argument("--dpt_llm_fuse", choices=["none", "gated"], default=argparse.SUPPRESS,
                   help="with --dpt_taps vit: none (default) | gated (+ g_i * Linear(final-norm LLM "
                        "layer 7/15/23), g_i zero-initialised; depth group)")
    q.add_argument("--dpt_llm_gate_init", type=float, default=argparse.SUPPRESS,
                   help="with --dpt_llm_fuse gated, initial value of every LLM-fuse gate "
                        "entry (absent = 0 = zero init)")
    q.add_argument("--aug_degrade", type=float, default=argparse.SUPPRESS,
                   help="probability that a TRAINING window gets RGB-only degradation "
                        "(motion / defocus blur, gamma / gain / haze; dataset_scene_recon."
                        "degrade_window); GT depth / poses untouched; absent = 0 = off")
    q.add_argument("--depth_warmup", action="store_true", default=argparse.SUPPRESS,
                   help="depth warm-up stage: only the depth head (+ its vit taps) trains; no LoRA, "
                        "camera / scale heads frozen (set their loss weights to 0 yourself; "
                        "train_ablation.sh WARMUP_DEPTH_STEPS does)")
    q.add_argument("--init_depth_from", type=str, default=argparse.SUPPRESS,
                   help="camera_head*.pt whose depth_head (incl. vit taps) initialises this run's "
                        "depth head (strict; ignored on --resume_from)")
    # ===== Language stream (scene_recon/semantic) =====
    # default=SUPPRESS: absent unless given, so vars(args) / train_args / the resume check are unchanged.
    sg = ap.add_argument_group("Semantic stream (Streamo-style state tokens + QA mixed with the geometry windows)")
    sg.add_argument("--semantic_cfg", type=str, default=argparse.SUPPRESS,
                    help="JSON config of the semantic stream (scene_recon/semantic/trainer_hooks.py); off if absent")
    sg.add_argument("--sem_mix_schedule", default=argparse.SUPPRESS, metavar="G0:G1",
                    help="epoch-mode mixed training with a DYNAMIC geometry / language ratio (one stage, "
                         "geometry-heavy early, language-heavy late; ScheduledMixBatchSampler): the share of rank-steps "
                         "that train geometry moves linearly from G0 (first step) to G1 (last step). Every corpus record "
                         "trains exactly once; the step count follows from the corpus size, world size and the mean "
                         "share. A geometry rank-step = one --frames_budget_per_rank rank-step (k = budget // n windows "
                         "of the rank's pow2 window n); with prob p_geom_turn (semantic_cfg) one window with the "
                         "streaming turn layout instead. Needs --semantic_cfg (a corpus) --frames_budget "
                         "--frames_budget_per_rank. Absent = off")
    ap.add_argument("--ddp_bf16_grads", action="store_true", default=argparse.SUPPRESS,
                    help="DDP gradient all-reduce in bf16 (torch bf16_compress_hook; halves the traffic, lossy "
                         "averaging); absent = fp32 all-reduce")
    # ===== sharded optimizer + checkpoint cadence (default-off, SUPPRESS) =====
    zg = ap.add_argument_group("ZeRO-1 / checkpoint cadence")
    zg.add_argument("--zero1", action="store_true", default=argparse.SUPPRESS,
                    help="ZeRO-1: torch ZeroRedundancyOptimizer(AdamW) -- the Adam state (and its update) is sharded "
                         "over the DDP ranks; params / grads / clipping / lr schedule unchanged. The optimizer state is "
                         "saved per rank (optim_rank<r>.pt + zero1.json); a resume needs the same world size (or "
                         "scene_recon/tools/consolidate_zero1.py). Single process: plain AdamW")
    zg.add_argument("--trainer_state_every", type=int, default=argparse.SUPPRESS,
                    help="write the resume state (trainer_state.pt, optimizer shards, fp32 ViT weights) only every "
                         "N steps (+ the final step); heads / eval files keep the --save_every cadence. Absent = every "
                         "save")
    fg = ap.add_argument_group("Geometry freezing")
    fg.add_argument("--freeze_geometry", action="store_true", default=argparse.SUPPRESS,
                    help="camera tokens / projector / camera, scale and depth heads stay frozen (not trainable, off "
                         "the DDP grad list, as --dataset_kind ostbench). Needs --semantic_cfg with p_sem >= 1 (no "
                         "geometry windows). With --geo_context also set --freeze_gc")
    # ===== ViT training + dynamic frame counts (vit_train.py; default-off, SUPPRESS) =====
    sv = ap.add_argument_group("Trained ViT + merger, dynamic frames (vit_train.py)")
    sv.add_argument("--stop_at_step", type=int, default=argparse.SUPPRESS, metavar="N",
                    help="stop after the periodic checkpoint of step N (a multiple of --save_every, < --steps); the LR "
                         "schedule stays the one of --steps; no final save (step_N is the last checkpoint)")
    sv.add_argument("--geom_video_rep2", action="store_true", default=argparse.SUPPRESS,
                    help="geometry windows in the GeoVR video format (rep2: one video per window, every frame x2 = one "
                         "frame per temporal patch, its own timestamp; SceneReconCollator video_rep2). With --geo_context "
                         "and with --semantic_cfg (plain geometry windows rep2, stream-turn geometry windows "
                         "stay per-frame images); recorded in the ckpt config, every "
                         "Table-1 loader feeds the same format")
    sv.add_argument("--train_vit", action="store_true", default=argparse.SUPPRESS,
                    help="train the ViT + its 2x2 patch merger (model.model.visual) in param / clip group vit; saved as "
                         "vit_step<N>.safetensors (bf16, eval) + vit_fp32_step<N>.safetensors (fp32 master, resume). "
                         "Needs --master_fp32; with --dpt_taps vit the DPT ViT taps pass gradients into the ViT")
    sv.add_argument("--lr_vit", type=float, default=argparse.SUPPRESS,
                    help="--train_vit: lr of group vit (default 1e-5)")
    sv.add_argument("--train_vit_from_block", type=int, default=argparse.SUPPRESS,
                    help="--train_vit: freeze patch / position embedding + ViT blocks 0..N-1 (default 0 = all train; "
                         "N = #blocks: mergers only)")
    sv.add_argument("--vit_lr_delay_steps", type=int, default=argparse.SUPPRESS,
                    help="--train_vit: the vit group's lr is 0 for the first N optimizer steps (fresh heads settle "
                         "first; the param set / DDP graph stay static), then ramps linearly over "
                         "--vit_lr_warmup_steps (default 0 = no delay)")
    sv.add_argument("--vit_lr_warmup_steps", type=int, default=argparse.SUPPRESS,
                    help="--train_vit: linear ramp of the vit lr after the delay (default 1000 with a delay, else 0); "
                         "multiplies the global schedule")
    sv.add_argument("--frames_range", type=int, nargs=2, metavar=("LO", "HI"), default=argparse.SUPPRESS,
                    help="window size uniform over the integers LO..HI (LO >= 2), replaces --frames; per sample "
                         "unless --frames_sync_step")
    sv.add_argument("--frames_sync_step", action="store_true", default=argparse.SUPPRESS,
                    help="variable frames (--frames_range or a --frames list): ONE window size per optimizer step, the "
                         "same on every DDP rank (drawn from (seed, global step) by the sampler); sparse / covis "
                         "window sizes are capped at it")
    sv.add_argument("--frames_budget", type=int, default=argparse.SUPPRESS, metavar="F",
                    help="token-budget batching (needs --frames_sync_step, --batch_size 1): the step of window size n "
                         "carries k = clamp(F // n, 1, --frames_budget_max_bs) samples per rank (same k on every "
                         "rank), so short-window steps pack several samples; losses stay per-frame / per-pair means "
                         "over the step's batch. F >= the largest window size")
    sv.add_argument("--frames_budget_max_bs", type=int, default=argparse.SUPPRESS, metavar="K",
                    help="--frames_budget: at most K samples per rank per step (absent = no cap beyond F // n)")
    sv.add_argument("--frames_budget_per_rank", action="store_true", default=argparse.SUPPRESS,
                    help="--frames_budget: every rank draws its OWN window size per step (from (seed, rank, step); "
                         "VGGT-style) instead of one for all ranks, and k follows that rank's n; an epoch ends when "
                         "the first rank runs out of samples (all ranks keep stepping together)")
    sv.add_argument("--frames_budget_k_table", type=str, default=argparse.SUPPRESS, metavar="N:K,...",
                    help="--frames_budget: samples per rank for each window size n, e.g. a cost-balanced table "
                         "(every candidate n listed, k >= 1; --frames_budget_max_bs still "
                         "caps it) instead of clamp(F // n, 1, K)")
    sv.add_argument("--frames_pow2", action="store_true", default=argparse.SUPPRESS,
                    help="--frames_budget: window sizes are powers of 2. Each step's draw m (uniform over the "
                         "candidates, synced or per rank as before) becomes 2**round(log2 m) clipped to [LO, HI], so "
                         "U[2,32] -> 2:1 4:3 8:6 16:11 32:10 (/31) and frames-heavy windows keep their share; with a "
                         "power-of-2 F every rank-step carries k = F // n samples = exactly F frames (no short "
                         "rank). Needs power-of-2 LO, HI and F, no k table, --frames_budget_max_bs absent or >= F // LO")
    sv.add_argument("--frames_pow2_mass", type=str, default=argparse.SUPPRESS, metavar="N:W,...",
                    help="--frames_pow2: integer weights of the power-of-2 window sizes, e.g. 2:1,4:2,8:3,16:10,32:15 "
                         "(Uspace: windows biased to n >= 16) instead of the log2 rounding of U[LO, HI] "
                         "(= 2:1,4:3,8:6,16:11,32:10 for 2..32). Each listed n is a power of 2 in [LO, HI], LO and HI "
                         "listed, W >= 1; unlisted sizes are never drawn. Same seed-determined draw (synced or per rank)")
    sv.add_argument("--exact_window", action="store_true", default=argparse.SUPPRESS,
                    help="needs --frames_sync_step: every training sample has exactly its step's window size n "
                         "frames, as in VGGT / Cambrian-P / G2VLM: covis and sparse windows draw n frames (not "
                         "U[kmin, n] / U[sparse_min, sparse_max]), and a window still short of n (a record with fewer "
                         "frames, a covis anchor with fewer linked frames) repeats random frames of it, each copy "
                         "next to its original (pair losses already drop repeated frame ids). Training dataset only: "
                         "the SceneReconDataset class and eval are unchanged")
    sv.add_argument("--window_no_pad", action="store_true", default=argparse.SUPPRESS,
                    help="needs --exact_window: the step's window size n is an upper bound -- "
                         "covis / sparse windows still draw min(n, available) frames, but a window short of n "
                         "is fed as is instead of repeating frames (no copies)")
    # ===== StreamLink = GeoContext (model/qwen35/geo_context.py; default-off, SUPPRESS) =====
    gx = ap.add_argument_group("GeoContext: streaming sink + window + camera-memory blocks before the ViT merger")
    gx.add_argument("--geo_context", action="store_true", default=argparse.SUPPRESS,
                    help="Qwen3.5 only: GeoContext blocks (copies of ViT blocks) between the ViT and its 2x2 merger, "
                         "zero-init output; GC camera token added to the <camera> LLM input rows; GC aux camera "
                         "loss. Groups gc_blocks (--lr_gc_blocks) and gc_new (--lr_gc). Without --use_lora the LLM "
                         "stays frozen")
    for _k, _t, _h in (("layers", int, "number of GC blocks (default 4)"),
                       ("window", int, "sliding window W in frames, incl. the current one (default 8)"),
                       ("sinks", int, "learnable sink registers (default 4)"),
                       ("copy_from", int, "first ViT block copied into GC (default 20 = blocks 20..23)"),
                       ("cam_inject", int, "1 = add the GC camera token to the <camera> input rows (default 1)"),
                       ("aux_pose", int, "1 = aux pose head + loss on the GC camera tokens (default 1)"),
                       ("aux_weight", float, "aux camera loss weight (default 0.3)")):
        gx.add_argument(f"--geo_context_{_k}", type=_t, default=argparse.SUPPRESS, help=f"--geo_context: {_h}")
    gx.add_argument("--lr_gc_blocks", type=float, default=argparse.SUPPRESS,
                    help=f"--geo_context: lr of group gc_blocks (the copied blocks; default {GC_DEFAULT_LR_BLOCKS:g})")
    gx.add_argument("--lr_gc", type=float, default=argparse.SUPPRESS,
                    help="--geo_context: lr of groups gc_new (out_proj, sinks, queries, role bias, aux head) and "
                         "gc_cam (cam_out; own clip group); default --lr_heads")
    gx.add_argument("--freeze_gc", action="store_true", default=argparse.SUPPRESS,
                    help="the GeoContext (loaded with --init_from) runs but does not train (no gc_* groups); "
                         "requires --geo_context")
    # ===== Training-only fast path (scene_recon/fastpath.py; default-off, SUPPRESS) =====
    fk = ap.add_argument_group("Fast path: training-only kernels / DDP / loader settings (eval code untouched)")
    fk.add_argument("--fast_kernels", action="store_true", default=argparse.SUPPRESS,
                    help="Qwen3.5 only: Liger RMSNorm + SwiGLU, FLA triton causal conv1d in the Gated-DeltaNet layers, "
                         "PEFT keeps bf16 activations under autocast, host-list _iter_visual_frames (fastpath.py). Same "
                         "math, bf16-rounding-level differences; eval / bench never use it")
    fk.add_argument("--ddp_no_find_unused", action="store_true", default=argparse.SUPPRESS,
                    help="DDP find_unused_parameters=False: no per-step autograd-graph traversal (DDP raises if a "
                         "trainable parameter ever gets no gradient)")
    fk.add_argument("--loader_worker_threads", type=int, default=argparse.SUPPRESS,
                    help="cap cv2 / torch intra-op threads in each DataLoader worker (default: library defaults)")
    fk.add_argument("--fast_lora", action="store_true", default=argparse.SUPPRESS,
                    help="needs --fast_kernels: PEFT LoRA delta as "
                         "base(x).addmm_(A(dropout(x)), (scaling * B)^T): no elementwise scale / add pass over the "
                         "activation (fastpath.apply_fast_lora); bf16-ulp differences, same dropout")
    fk.add_argument("--lazy_records", action="store_true", default=argparse.SUPPRESS,
                    help="SceneReconDataset(lazy_records=True): records keep their top-level fields and read `frames` "
                         "from the jsonl when sampled (scene_recon/record_store.py; ~0.5 KB per record instead of the "
                         "parsed frames, start from the cached index); same items for the same RNG. Pre-build the "
                         "index with record_store.py --build before a multi-node start")
    fk.add_argument("--fused_adamw", action="store_true", default=argparse.SUPPRESS,
                    help="torch.optim.AdamW(fused=True): one fused kernel per parameter chunk instead of the foreach "
                         "implementation (not with --zero1)")
    return ap


def parse_args(argv=None):
    return build_arg_parser().parse_args(argv)


def validate_args(args):
    if getattr(args, "loader_worker_threads", 1) < 1:
        raise SystemExit("--loader_worker_threads must be >= 1")
    if getattr(args, "fast_lora", False) and not getattr(args, "fast_kernels", False):
        raise SystemExit("--fast_lora needs --fast_kernels (it relies on the PEFT input cast being off)")
    if getattr(args, "fused_adamw", False) and getattr(args, "zero1", False):
        raise SystemExit("--fused_adamw: not with --zero1 (ZeroRedundancyOptimizer builds its own AdamW)")
    if args.use_lora and args.unfreeze_llm:
        raise SystemExit("--use_lora and --unfreeze_llm are mutually exclusive")
    if args.geom_norm == "anchor" and args.scale_head_type == "linear_pool":
        raise SystemExit("--geom_norm anchor needs --scale_head_type mlp_frame "
                         "(linear_pool + anchor is not supported)")
    if not 0.0 <= args.decay_frac <= 1.0:
        raise SystemExit(f"--decay_frac must be in [0, 1], got {args.decay_frac}")
    if getattr(args, "init_lora_from", None):
        if not (args.init_from and args.use_lora):
            raise SystemExit("--init_lora_from needs --init_from and --use_lora")
        if not os.path.isdir(args.init_lora_from):
            raise SystemExit(f"--init_lora_from: no adapter dir {args.init_lora_from}")
    if args.warmup_steps < 0:
        raise SystemExit(f"--warmup_steps must be >= 0, got {args.warmup_steps}")
    if args.prefetch_factor < 1:
        raise SystemExit(f"--prefetch_factor must be >= 1, got {args.prefetch_factor}")
    parse_clip_max_norms(args.clip_max_norms)       # raises on a malformed spec
    if getattr(args, "freeze_geometry", False) and not getattr(args, "semantic_cfg", None):
        raise SystemExit("--freeze_geometry is for language-only runs: needs --semantic_cfg (p_sem >= 1)")
    if hasattr(args, "trainer_state_every"):
        if args.trainer_state_every <= 0:
            raise SystemExit(f"--trainer_state_every must be > 0, got {args.trainer_state_every}")
        if args.save_every > 0 and args.trainer_state_every % args.save_every:
            raise SystemExit(f"--trainer_state_every {args.trainer_state_every} must be a multiple of --save_every "
                             f"{args.save_every}")
    parse_step_list(args.keep_trainer_states_at)
    validate_sampling_args(args)
    validate_gc_args(args)


def validate_gc_args(args):
    """Validate StreamLink and window settings before training."""
    if hasattr(args, "stop_at_step") and (args.stop_at_step <= 0 or args.save_every <= 0
                                           or args.stop_at_step % args.save_every):
        raise SystemExit(f"--stop_at_step {args.stop_at_step}: must be > 0 and a multiple of --save_every "
                         f"{args.save_every}")
    # --geo_context works with rep2 (GeoContext takes the rep2 video batch: one vision block per frame, sizes from
    # video_grid_thw), and with --semantic_cfg: plain geometry windows go rep2, the stream-turn
    # geometry windows stay per-frame images (MixedStreamCollator image twin).
    if getattr(args, "geom_video_rep2", False) and args.dataset_kind != "scene_recon":
        raise SystemExit("--geom_video_rep2: scene_recon geometry windows only (--dataset_kind scene_recon)")
    if getattr(args, "freeze_gc", False) and not getattr(args, "geo_context", False):
        raise SystemExit("--freeze_gc needs --geo_context (the GeoContext of the --init_from checkpoint)")
    sub = [k for k in GC_SUB_ARGS if hasattr(args, f"geo_context_{k}")] + [
        k for k in ("lr_gc_blocks", "lr_gc") if hasattr(args, k)]
    if not getattr(args, "geo_context", False):
        if sub:
            raise SystemExit(f"--geo_context_* / --lr_gc_blocks / --lr_gc need --geo_context (got {sub})")
        return
    if args.dataset_kind != "scene_recon" or getattr(args, "depth_warmup", False) or (
            getattr(args, "semantic_cfg", None) and getattr(args, "ddp_no_find_unused", False)):
        raise SystemExit("--geo_context: --dataset_kind scene_recon, no --depth_warmup, and with --semantic_cfg no "
                         "--ddp_no_find_unused (a batch without frames leaves GC out of the DDP graph; mixed runs "
                         "keep find_unused_parameters)")
    if args.unfreeze_llm or (getattr(args, "freeze_geometry", False) and not getattr(args, "freeze_gc", False)):
        raise SystemExit("--geo_context requires a frozen LLM and --freeze_gc when freezing geometry")
    if not args.master_fp32:
        raise SystemExit("--geo_context needs --master_fp32")
    try:
        from model.qwen35.geo_context import normalize_geo_context_cfg
        normalize_geo_context_cfg(gc_cfg_from_args(args))
    except ValueError as exc:
        raise SystemExit(str(exc))
    for k in ("lr_gc_blocks", "lr_gc"):
        if float(getattr(args, k, 0.0)) < 0:
            raise SystemExit(f"--{k} must be >= 0")


def gc_cfg_from_args(args):
    """--geo_context sub-flags -> the geo_context config dict (absent keys = defaults); None without the flag."""
    if not getattr(args, "geo_context", False):
        return None
    return {k: getattr(args, f"geo_context_{k}") for k in GC_SUB_ARGS if hasattr(args, f"geo_context_{k}")} or True


def validate_sampling_args(args):
    """--train_vit / --frames_range / --frames_sync_step (all absent = nothing checked, nothing changed)."""
    vit_only = ("lr_vit", "train_vit_from_block", "vit_lr_delay_steps", "vit_lr_warmup_steps")
    if getattr(args, "train_vit", False):
        if not args.master_fp32:
            raise SystemExit("--train_vit needs --master_fp32 (fp32 master weights; a bf16 ViT does not move at 1e-5)")
        if args.dataset_kind != "scene_recon" or getattr(args, "depth_warmup", False):
            raise SystemExit("--train_vit needs --dataset_kind scene_recon and no --depth_warmup")
        for k in ("train_vit_from_block", "vit_lr_delay_steps", "vit_lr_warmup_steps"):
            if int(getattr(args, k, 0)) < 0:
                raise SystemExit(f"--{k} must be >= 0, got {getattr(args, k)}")
        if float(getattr(args, "lr_vit", 0.0)) < 0:
            raise SystemExit(f"--lr_vit must be >= 0, got {args.lr_vit}")
    elif any(hasattr(args, k) for k in vit_only):
        raise SystemExit("--lr_vit / --train_vit_from_block / --vit_lr_delay_steps / --vit_lr_warmup_steps need "
                         "--train_vit")
    if hasattr(args, "frames_range"):
        lo, hi = (int(x) for x in args.frames_range)
        if not 2 <= lo <= hi:
            raise SystemExit(f"--frames_range: need 2 <= LO <= HI (no single-frame windows), got {lo} {hi}")
        if len(args.frames) > 1:
            raise SystemExit("--frames_range replaces --frames: do not pass a --frames list too")
    if getattr(args, "frames_sync_step", False):
        if len(effective_frames(args)) < 2:
            raise SystemExit("--frames_sync_step needs variable frames: --frames_range LO HI or a --frames list")
        if args.dataset_kind != "scene_recon" or getattr(args, "semantic_cfg", None):
            raise SystemExit("--frames_sync_step: geometry-only runs (--dataset_kind scene_recon, no --semantic_cfg: "
                             "the semantic data wrapper does not pass the per-step frame count)")
    if hasattr(args, "frames_budget") or hasattr(args, "frames_budget_max_bs"):
        if not hasattr(args, "frames_budget"):
            raise SystemExit("--frames_budget_max_bs needs --frames_budget")
        if not (getattr(args, "frames_sync_step", False) or hasattr(args, "sem_mix_schedule")):
            raise SystemExit("--frames_budget needs --frames_sync_step (one window size per step on every rank) or "
                             "--sem_mix_schedule (its sampler gives every geometry rank-step its window size)")
        if args.batch_size != 1:
            raise SystemExit("--frames_budget sets the per-step batch itself: keep --batch_size 1")
        if args.sample_manifest:
            raise SystemExit("--frames_budget: not with --sample_manifest (it disables variable frames)")
        if int(args.frames_budget) < max(effective_frames(args)):
            raise SystemExit(f"--frames_budget {args.frames_budget} < the largest window size "
                             f"{max(effective_frames(args))}")
        if int(getattr(args, "frames_budget_max_bs", 1)) < 1:
            raise SystemExit(f"--frames_budget_max_bs must be >= 1, got {args.frames_budget_max_bs}")
    if hasattr(args, "frames_budget_per_rank") and not hasattr(args, "frames_budget"):
        raise SystemExit("--frames_budget_per_rank needs --frames_budget")
    if hasattr(args, "frames_budget_k_table"):
        if not hasattr(args, "frames_budget"):
            raise SystemExit("--frames_budget_k_table needs --frames_budget")
        try:
            parse_k_table(args.frames_budget_k_table, effective_frames(args))
        except ValueError as exc:
            raise SystemExit(f"--frames_budget_k_table: {exc}")
    if hasattr(args, "frames_pow2"):
        if not hasattr(args, "frames_budget"):
            raise SystemExit("--frames_pow2 needs --frames_budget")
        if hasattr(args, "frames_budget_k_table"):
            raise SystemExit("--frames_pow2: not with --frames_budget_k_table (k = F // n fills every rank-step)")
        fr = effective_frames(args)
        lo, hi, F = min(fr), max(fr), int(args.frames_budget)
        if not all(is_pow2(v) for v in (lo, hi, F)):
            raise SystemExit(f"--frames_pow2: smallest / largest window and --frames_budget must be powers of 2, got "
                             f"{lo} / {hi} / {F}")
        if hasattr(args, "frames_budget_max_bs") and int(args.frames_budget_max_bs) < F // lo:
            raise SystemExit(f"--frames_pow2: --frames_budget_max_bs {args.frames_budget_max_bs} < F // LO = "
                             f"{F // lo} would leave short-window rank-steps below F frames")
    if hasattr(args, "frames_pow2_mass"):
        if not hasattr(args, "frames_pow2"):
            raise SystemExit("--frames_pow2_mass needs --frames_pow2")
        try:
            parse_pow2_mass(args.frames_pow2_mass, effective_frames(args))
        except ValueError as exc:
            raise SystemExit(f"--frames_pow2_mass: {exc}")
    if hasattr(args, "sem_mix_schedule"):
        try:
            parse_mix_schedule(args.sem_mix_schedule)
        except ValueError as exc:
            raise SystemExit(f"--sem_mix_schedule: {exc}")
        if not getattr(args, "semantic_cfg", None):
            raise SystemExit("--sem_mix_schedule needs --semantic_cfg (epoch mode: a semantic_cfg with a 'corpus')")
        if not (hasattr(args, "frames_budget") and getattr(args, "frames_budget_per_rank", False)):
            raise SystemExit("--sem_mix_schedule needs --frames_budget --frames_budget_per_rank (a geometry "
                             "rank-step = one per-rank budget step)")
        if hasattr(args, "frames_budget_k_table"):
            raise SystemExit("--sem_mix_schedule: not with --frames_budget_k_table")
        if args.sample_manifest:
            raise SystemExit("--sem_mix_schedule: not with --sample_manifest")
    if hasattr(args, "exact_window"):
        if not (getattr(args, "frames_sync_step", False)
                or hasattr(args, "sem_mix_schedule")):
            raise SystemExit("--exact_window needs --frames_sync_step or --sem_mix_schedule (the "
                             "sampler hands every "
                             "sample its window size)")
        if args.sample_manifest:
            raise SystemExit("--exact_window: not with --sample_manifest (fixed frame indices)")
    if hasattr(args, "window_no_pad") and not hasattr(args, "exact_window"):
        raise SystemExit("--window_no_pad needs --exact_window")


def effective_frames(args):
    """Window-size candidates of this run: LO..HI of --frames_range, else --frames (list as given)."""
    if hasattr(args, "frames_range"):
        lo, hi = (int(x) for x in args.frames_range)
        return list(range(lo, hi + 1))
    return list(args.frames)


def _frames_rng(seed, global_step):
    return random.Random(sampling_key(f"frames/{int(seed)}/{int(global_step)}"))


def frames_for_step(seed, global_step, choices):
    """--frames_sync_step: the window size of optimizer step `global_step` (same on every rank / worker: a private
    Random seeded by (seed, step) without consuming the global RNG)."""
    return _frames_rng(seed, global_step).choice(sorted(set(int(c) for c in choices)))


def parse_clip_max_norms(spec):
    """--clip_max_norms 'name=float,...' -> {name: float} (names: CLIP_GROUP_NAMES)."""
    out = {}
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise SystemExit(f"--clip_max_norms: expected name=value, got {part!r}")
        k, v = (x.strip() for x in part.split("=", 1))
        if k not in CLIP_GROUP_NAMES + (VIT_GROUP,) + GC_GROUPS:
            raise SystemExit(f"--clip_max_norms: unknown group {k!r} (one of "
                             f"{CLIP_GROUP_NAMES + (VIT_GROUP,) + GC_GROUPS})")
        try:
            out[k] = float(v)
        except ValueError:
            raise SystemExit(f"--clip_max_norms: {k}={v!r} is not a number")
        if not out[k] > 0:
            raise SystemExit(f"--clip_max_norms: {k} must be > 0, got {out[k]}")
    return out


def parse_step_list(spec):
    """'6000,12000' -> {6000, 12000}."""
    out = set()
    for part in (spec or "").split(","):
        part = part.strip()
        if part:
            try:
                out.add(int(part))
            except ValueError:
                raise SystemExit(f"expected a comma list of step numbers, got {spec!r}")
    return out


def clip_max_norm_map(mode, spec, groups, default=None):
    """{clip group: max norm} for clip_gradients. per_group: --clip_max_norms, else the
    default (MAX_GRAD_NORM); camera_tokens: the tokens at their value (default MAX_GRAD_NORM),
    every other group unclipped (inf) unless listed."""
    default = MAX_GRAD_NORM if default is None else default
    given = parse_clip_max_norms(spec)
    out = {}
    for g in groups:
        if mode == "camera_tokens" and g != "camera_tokens":
            out[g] = given.get(g, math.inf)
        else:
            out[g] = given.get(g, default)
    return out


def parse_source_sampling(spec):
    """--source_sampling: None, a JSON string, or a path to a JSON file -> dict|None."""
    if not spec:
        return None
    if os.path.isfile(spec):
        with open(spec) as f:
            return json.load(f)
    return json.loads(spec)


def lr_for_group(args, name):
    v = getattr(args, f"lr_{name}", None)
    return args.lr if v is None else v


def v10_config_from_args(args):
    """The geometry config key values this run uses (effective values, e.g. anchor mode always
    self-normalizes the predicted depth)."""
    vals = {k: getattr(args, k) for k in V10_CONFIG_DEFAULTS if k != "frames"}
    frames = effective_frames(args)     # = args.frames unless --frames_range
    vals["frames"] = frames[0] if len(frames) == 1 else list(frames)
    if args.geom_norm == "anchor":
        vals["depth_pred_selfnorm"] = True
    return vals


def apply_v10_config(config, args):
    """Write the geometry config keys onto model.config under their exact names."""
    vals = v10_config_from_args(args)
    for k, v in vals.items():
        setattr(config, k, v)
    return vals


def checkpoint_config(config, args, with_scale_head, total_steps=None):
    """The `config` dict saved inside every camera_head*.pt (read by eval/bench)."""
    cfg = {
        "rec_embed_dim": config.rec_embed_dim,
        "rec_camera_trunk_depth": config.rec_camera_trunk_depth,
        "camera_token_id": config.camera_token_id,
        # Dual-stream streaming flags — persist so eval can restore the exact
        # mask/causal regime the checkpoint was trained under.
        "enable_stream_attn": getattr(config, "enable_stream_attn", False),
        "keyframe_stride": getattr(config, "keyframe_stride", 1),
        "stream_intra_frame_bidirectional": getattr(
            config, "stream_intra_frame_bidirectional", False
        ),
        "rec_camera_causal_attn": getattr(config, "rec_camera_causal_attn", False),
    }
    # Geometry config keys (exact names). scale_head_type is None when the run has no
    # scale head, so a loader never builds a random one.
    for k, d in V10_CONFIG_DEFAULTS.items():
        cfg[k] = getattr(config, k, d)
    if not with_scale_head:
        cfg["scale_head_type"] = None
    # Training-side settings, for the record.
    cfg.update({
        "rec_camera_num_iterations": getattr(config, "rec_camera_num_iterations", 4),
        "rec_camera_loss_weight_trans": getattr(config, "rec_camera_loss_weight_trans", None),
        "rec_camera_loss_weight_rot": getattr(config, "rec_camera_loss_weight_rot", None),
        "rec_camera_loss_weight_focal": getattr(config, "rec_camera_loss_weight_focal", None),
        "rec_camera_scale_loss_weight": getattr(config, "rec_camera_scale_loss_weight", 0.0),
        "rec_camera_scale_loss_type": getattr(config, "rec_camera_scale_loss_type", "l1"),
        "camera_loss_weight": getattr(config, "camera_loss_weight", None),
        "depth_loss_weight": getattr(config, "depth_loss_weight", None),
        "depth_head_type": getattr(config, "depth_head_type", None),
        "source_sampling": parse_source_sampling(args.source_sampling),
        "optim": {
            "type": "AdamW", "weight_decay": 0.0, "clip_grad_norm": MAX_GRAD_NORM,
            "clip_grad_mode": getattr(args, "clip_grad_mode", "joint"),
            "clip_max_norms": getattr(args, "clip_max_norms", ""),
            "lr": args.lr, **{f"lr_{n}": lr_for_group(args, n) for n in PARAM_GROUP_ORDER},
            "warmup_steps": args.warmup_steps, "decay_frac": args.decay_frac,
            "total_steps": total_steps, "batch_size": args.batch_size,
        },
        "train_args": dict(vars(args)),
    })
    # Qwen3.5 base: only non-default bases add keys, so the
    # Qwen3-VL checkpoint config is unchanged.
    if getattr(config, "uspace_base_arch", "qwen3_vl") != "qwen3_vl":
        cfg.update({
            "base_arch": config.uspace_base_arch,
            "base_ckpt": getattr(config, "_name_or_path", None),
            "dpt_tap_layers": list(getattr(config, "dpt_tap_layers", []) or []),
            "dpt_tap_norm": getattr(config, "dpt_tap_norm", None),
            "depth_init": getattr(config, "uspace_depth_init", None),
            "distill_teacher": getattr(config, "uspace_distill_teacher", None),
            "distill_loss_weight": getattr(config, "distill_loss_weight", 0.0),
        })
        # DPT-input switches: only when used, so configs without them are unchanged
        if getattr(config, "dpt_taps", "llm") != "llm":
            cfg.update({
                "dpt_taps": config.dpt_taps,
                "dpt_vit_layers": list(getattr(config, "dpt_vit_layers", []) or []),
                "dpt_llm_fuse": getattr(config, "dpt_llm_fuse", "none"),
            })
            if getattr(config, "dpt_llm_gate_init", 0.0):   # only when non-zero
                cfg["dpt_llm_gate_init"] = float(config.dpt_llm_gate_init)
        if float(getattr(args, "aug_degrade", 0.0)) > 0:      # only when on
            cfg["aug_degrade"] = float(args.aug_degrade)
        if getattr(config, "geo_context", None):      # GeoContext: only when on (eval rebuilds it from this)
            cfg["geo_context"] = dict(config.geo_context)
        if getattr(args, "depth_warmup", False):
            cfg["depth_warmup"] = True
        if getattr(args, "init_depth_from", None):
            cfg["init_depth_from"] = args.init_depth_from
    return cfg


def state_dict_sha256(sd):
    """sha256 over the fp32 bytes of a state dict's tensors, in sorted key order (shows
    that a depth head was restored exactly)."""
    import hashlib
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


# ============================================================================
# Optimizer: param groups, LR schedule, fp32 master weights, grad norms
# ============================================================================
def cast_params_to_fp32(params):
    """Cast floating-point params to fp32 IN PLACE (`p.data = p.data.float()`), so
    every Parameter object — and with it the `trainable` list, the optimizer and
    the DDP wrap built from it — stays valid. Returns the number of tensors cast."""
    n, seen = 0, set()
    for p in params:
        if id(p) in seen:
            continue
        seen.add(id(p))
        if p.is_floating_point() and p.dtype != torch.float32:
            p.data = p.data.float()
            n += 1
    return n


def build_param_groups(groups, lrs):
    """groups: {name: [Parameter]}; lrs: {name: lr}. Returns AdamW param-group dicts
    (tagged with "name") in PARAM_GROUP_ORDER, then any other names; empty groups
    are dropped and a parameter listed twice stays in its first group only."""
    names = [n for n in PARAM_GROUP_ORDER if n in groups]
    names += [n for n in groups if n not in PARAM_GROUP_ORDER]
    out, seen = [], set()
    for name in names:
        ps = []
        for p in groups[name]:
            if id(p) in seen or not p.requires_grad:
                continue
            seen.add(id(p))
            ps.append(p)
        if ps:
            out.append({"params": ps, "lr": float(lrs[name]), "name": name})
    return out


def make_lr_lambda(total_steps, warmup_steps=0, decay_frac=0.0):
    """LambdaLR multiplier for optimizer step s (0-based): linear warmup (s+1)/W over
    the first W=warmup_steps steps, then 1, then a linear decay to 0 over the last
    D=round(decay_frac*total_steps) steps ((total-s)/D, so the last step still
    trains at 1/D). warmup 0 + decay 0 = the legacy constant lr."""
    total = max(1, int(total_steps))
    warm = max(0, int(warmup_steps))
    n_decay = min(total, int(round(float(decay_frac) * total))) if decay_frac > 0 else 0
    decay_start = total - n_decay

    def lr_lambda(s):
        f = 1.0
        if warm > 0 and s < warm:
            f = min(f, (s + 1) / warm)
        if n_decay > 0 and s >= decay_start:
            f = min(f, max(0.0, (total - s) / n_decay))
        return f

    return lr_lambda


def make_scheduler(opt, lr_lambda):
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def set_scheduler_lrs(opt, sched, lr_lambda):
    """After loading optimizer + scheduler state, put every group at
    base_lr * lr_lambda(last_epoch) (the lr the next step must use)."""
    lams = lr_lambda if isinstance(lr_lambda, (list, tuple)) else [lr_lambda] * len(opt.param_groups)
    for g, base, lam in zip(opt.param_groups, sched.base_lrs, lams):   # list: one lambda per group (--train_vit delay)
        g["lr"] = base * lam(sched.last_epoch)
    sched._last_lr = [g["lr"] for g in opt.param_groups]


@torch.no_grad()
def grad_norms_by_group(opt):
    """Pre-clip L2 grad norm per param group: {name: float}. Groups whose params
    all have no grad this step are omitted."""
    names, norms = [], []
    for g in opt.param_groups:
        gs = [p.grad for p in g["params"] if p.grad is not None]
        if not gs:
            continue
        per = torch.stack([torch.linalg.vector_norm(t.detach(), 2, dtype=torch.float32)
                           .to(gs[0].device) for t in gs])
        names.append(g.get("name", f"group{len(names)}"))
        norms.append(torch.linalg.vector_norm(per, 2))
    if not norms:
        return {}
    vals = torch.stack([n.to(norms[0].device) for n in norms]).tolist()
    return dict(zip(names, vals))


def clip_coef_from_norm(total_norm, max_norm=MAX_GRAD_NORM):
    """The factor clip_grad_norm_ applied (1 = not clipped; max_norm inf = never clipped)."""
    tn = float(total_norm)
    if not math.isfinite(tn):
        return float("nan")
    if math.isinf(max_norm):
        return 1.0
    return min(1.0, max_norm / (tn + 1e-6))


def build_clip_groups(groups, camera_tokens=None):
    """--clip_grad_mode per_group: {name: [params]} in PARAM_GROUP_ORDER, with the
    camera tokens split off the heads group (their gradient, amplified by the LLM's input
    RMSNorm at the 1e-6 init, dominates the heads group otherwise)."""
    out = {}
    tok = id(camera_tokens) if camera_tokens is not None else None
    for name in PARAM_GROUP_ORDER:
        ps = [p for p in groups.get(name, []) if p.requires_grad]
        if name == "heads" and tok is not None:
            if any(id(p) == tok for p in ps):
                out["camera_tokens"] = [p for p in ps if id(p) == tok]
            ps = [p for p in ps if id(p) != tok]
        if ps:
            out[name] = ps
    return out


@torch.no_grad()
def grad_norms_by_clip_group(clip_groups):
    """Pre-clip L2 grad norm per CLIP group ({name: float}; camera_tokens separate from the
    heads), whatever --clip_grad_mode is, so the clipping decision is measurable. Groups
    without any grad this step are omitted."""
    names, norms = [], []
    for name, ps in clip_groups.items():
        gs = [p.grad for p in ps if p.grad is not None]
        if not gs:
            continue
        per = torch.stack([torch.linalg.vector_norm(t.detach(), 2, dtype=torch.float32)
                           .to(gs[0].device) for t in gs])
        names.append(name)
        norms.append(torch.linalg.vector_norm(per, 2))
    if not norms:
        return {}
    vals = torch.stack([n.to(norms[0].device) for n in norms]).tolist()
    return dict(zip(names, vals))


def clip_gradients(trainable, clip_groups, mode="joint", max_norm=MAX_GRAD_NORM, max_norms=None):
    """Clip in place. Returns (pre-clip total norm tensor, {group: clip coef} or {}).
    joint: torch clip_grad_norm_ over every trainable param (the legacy behaviour).
    per_group / camera_tokens: clip_grad_norm_ per clip group at max_norms[group] (default
    max_norm; inf = measured, not clipped); the total is the norm over all groups' pre-clip
    norms (non-finite if any group is, so the step-skip rule is unchanged).

    Under AdamW a CONSTANT clip factor cancels in m / sqrt(v) (up to eps); what clipping
    changes is the step-to-step variation of the factor c_t: the joint clip re-weights
    every batch's contribution to every group by c_t = 1 / ||g_t|| (when it fires), and
    ||g_t|| is dominated by the camera tokens / camera head / scale head (500-step dev
    probe: p50 7.7 / 20.8 / 10.7 vs LoRA 1.4, depth 0.6). per_group at a calibrated max
    norm (a probe's post-warmup p95 per group) only clips outliers."""
    if mode == "joint":
        return torch.nn.utils.clip_grad_norm_(trainable, max_norm), {}
    if mode not in CLIP_MODES:
        raise ValueError(f"clip_grad_mode must be one of {CLIP_MODES}, got {mode!r}")
    max_norms = max_norms or {}
    norms, coefs = [], {}
    for name, ps in clip_groups.items():
        if not any(p.grad is not None for p in ps):
            continue
        mn = float(max_norms.get(name, max_norm))
        n = torch.nn.utils.clip_grad_norm_(ps, mn)
        norms.append(n.float().reshape(()))
        coefs[name] = clip_coef_from_norm(n, mn)
    if not norms:
        return torch.zeros(()), coefs
    dev = norms[0].device
    total = torch.linalg.vector_norm(torch.stack([x.to(dev) for x in norms]), 2)
    return total, coefs


# Run-defining args a resume must not silently change (geometry config keys, loss weights, lrs,
# schedule, seed, data, model): a mismatch refuses the resume unless --resume_force.
RESUME_CHECK_KEYS = (
    "geom_norm", "anchor_stat", "anchor_max_range_m", "anchor_min_valid", "depth_pred_selfnorm",
    "scale_head_type", "scale_head_hidden", "scale_head_bias_init", "scale_metric_only",
    "depth_loss_type", "depth_silog_lambda", "quat_sign_invariant", "weight_rel_rot",
    "weight_rel_tdir", "rel_tdir_min_baseline", "rel_tdir_tau", "rel_tdir_pred_min_norm",
    "sampling_profile", "source_sampling", "frames", "pad_short", "master_fp32",
    "camera_loss_weight", "depth_loss_weight", "scale_loss_weight", "scale_loss_type",
    "weight_trans", "weight_rot", "weight_focal",
    "lr", "lr_lora", "lr_heads", "lr_depth", "lr_scale", "steps", "epochs", "warmup_steps",
    "decay_frac", "seed", "batch_size", "min_interval", "max_interval", "max_pixels",
    "jsonl", "sample_manifest", "dataset_kind", "use_lora", "lora_r", "lora_alpha",
    "lora_dropout", "lora_target", "unfreeze_llm", "train_depth_head", "enable_stream_attn",
    "keyframe_stride", "stream_intra_frame_bidirectional", "clip_grad_mode",
    "anchor_selfnorm_mask", "clip_max_norms", "freeze_geometry",
    "train_vit", "lr_vit", "train_vit_from_block", "vit_lr_delay_steps", "vit_lr_warmup_steps", "frames_range",
    "frames_sync_step", "geo_context", "lr_gc_blocks", "lr_gc", "frames_budget", "frames_budget_max_bs",
    "frames_budget_per_rank", "exact_window", "frames_budget_k_table", "frames_pow2",
    "frames_pow2_mass", "window_no_pad", "sem_mix_schedule", "freeze_gc", "geom_video_rep2",
) + tuple(f"geo_context_{k}" for k in GC_SUB_ARGS)


def _canon(v):
    if isinstance(v, (list, tuple)):
        return [_canon(x) for x in v]
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def resume_mismatches(saved_args, args, saved_series=None, now_series=None, keys=RESUME_CHECK_KEYS):
    """{key: (checkpointed, now)} of the run-defining args that differ (keys absent from
    the checkpoint are skipped: older runs), plus "code_snapshot_series" when the snapshot
    series differs (None = not running from a snapshot)."""
    now = vars(args)
    diff = {}
    for k in keys:
        if k in saved_args and k in now and _canon(saved_args[k]) != _canon(now[k]):
            diff[k] = (saved_args[k], now[k])
    if saved_series != now_series:
        diff["code_snapshot_series"] = (saved_series, now_series)
    return diff


def current_snapshot_series(project_root):
    """Series id of the snapshot this code runs from (its SNAPSHOT_INFO.json), else None.
    No file re-hash (snapshot_record does that once for the run record)."""
    try:
        with open(os.path.join(project_root, "SNAPSHOT_INFO.json")) as f:
            return json.load(f).get("series_id")
    except (OSError, ValueError):
        return None


def run_snapshot_series(output_dir):
    """Snapshot series id recorded in <output_dir>/run_info.json (None if absent)."""
    p = os.path.join(output_dir, "run_info.json")
    try:
        with open(p) as f:
            return ((json.load(f).get("snapshot") or {}).get("series_id"))
    except (OSError, ValueError):
        return None


# ============================================================================
# Logging: per-rank (sum, count) accumulators merged across ranks at log steps
# ============================================================================
class StatAccumulator:
    """Running (sum, count) per key on this rank since the last log. merge() gathers
    every rank's dict (all_gather_object: key sets may differ per rank, e.g. a
    pair loss with no valid pair on one rank) and sums them. Non-finite values are
    not averaged in; they are counted under "nonfinite/<key>"."""

    def __init__(self):
        self.d = {}

    def add(self, key, value, count=1):
        if value is None:
            return
        v = float(value)
        if not math.isfinite(v):
            s = self.d.setdefault("nonfinite/" + key, [0.0, 0])
            s[0] += 1.0
            s[1] += 1
            return
        s = self.d.setdefault(key, [0.0, 0])
        s[0] += v
        s[1] += count

    def merge(self, ddp):
        local, self.d = self.d, {}
        if ddp:
            parts = [None] * dist.get_world_size()
            dist.all_gather_object(parts, local)
        else:
            parts = [local]
        merged = {}
        for part in parts:
            for k, (s, n) in part.items():
                m = merged.setdefault(k, [0.0, 0])
                m[0] += s
                m[1] += n
        return merged


def merged_mean(m, key):
    s = m.get(key)
    return s[0] / s[1] if s and s[1] > 0 else float("nan")


def merged_sum(m, key):
    s = m.get(key)
    return s[0] if s else float("nan")


def _scalar(x):
    """float of a 0-d tensor / number, or None."""
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        if x.numel() == 0:
            return None
        return float(x.detach().float().mean())
    return float(x)


def accumulate_step_stats(acc, out, batch_stats):
    """Per-step loss terms, valid counts (out.loss_counts) and batch-level data stats."""
    for name, attr in LOSS_TERMS:
        acc.add("loss/" + name, _scalar(getattr(out, attr, None)))
    counts = getattr(out, "loss_counts", None)
    if isinstance(counts, dict):
        for k, v in counts.items():
            c = _scalar(v)
            if c is not None:
                acc.add("count/" + k, c)
    sp = getattr(out, "camera_scale_pred", None)
    if sp is not None:
        acc.add("stat/predS", _scalar(sp))
    gc_last = batch_stats.pop("_gc_last", None) if isinstance(batch_stats, dict) else None
    if gc_last:     # GeoContext (absent otherwise): camera_head.geo_context.last of this forward
        acc.add("loss/gc_aux", _scalar(gc_last.get("aux_loss")))
        for k, v in (gc_last.get("stats") or {}).items():
            acc.add("stat/gc_" + k, _scalar(v))
    sig = getattr(out, "depth_sig_hat", None)
    if isinstance(sig, torch.Tensor) and sig.numel() > 0:
        sig = sig.detach().float()
        sig = sig[torch.isfinite(sig)]
        if sig.numel() > 0:
            acc.add("stat/sig_hat", float(sig.mean()))
    for k, (s, n) in batch_stats.items():
        acc.add(k, s, count=n)


def selfnorm_drift(out, pose_scales, is_metric, geom_ok):
    """(sum, count) of log(depth_sig_hat / sigma0) over the metric, geom_ok samples of an
    anchor batch: the unit of the self-normalised depth head relative to metres. The loss
    is invariant to that unit (differentiable statistic), so nothing pulls it back; a
    trend here is drift. (The raw batch mean of sig_hat swings 2-20 m with the source
    mix and cannot show it.) None outside anchor mode."""
    sig = getattr(out, "depth_sig_hat", None)
    if not isinstance(sig, torch.Tensor) or sig.numel() == 0 or pose_scales is None:
        return None
    sig = sig.detach().float().cpu().reshape(-1)
    ps = torch.as_tensor([float(x) for x in pose_scales], dtype=torch.float32).reshape(-1)
    n = min(sig.numel(), ps.numel())
    if n == 0:
        return None
    sig, ps = sig[:n], ps[:n]
    ok = torch.isfinite(sig) & (sig > 0) & torch.isfinite(ps) & (ps > 0)
    if is_metric is not None:
        ok &= torch.as_tensor(is_metric, dtype=torch.bool).reshape(-1)[:n]
    if geom_ok is not None:
        ok &= torch.as_tensor(geom_ok, dtype=torch.bool).reshape(-1)[:n]
    if not bool(ok.any()):
        return None
    return float(torch.log(sig[ok] / ps[ok]).sum()), int(ok.sum())


def batch_data_stats(batch):
    """Logging-only stats the collator attaches to a scene-recon batch:
    {key: (sum, count)}. Missing keys (legacy / OST-Bench batches) are skipped."""
    st = {}
    drf = batch.get("depth_removed_frac")
    if drf is not None:
        st["depth_removed_frac"] = (float(drf), 1)
    gok = batch.get("geom_ok")
    if isinstance(gok, torch.Tensor) and gok.numel() > 0:
        st["fallback_rate"] = (float((~gok.bool()).sum()), int(gok.numel()))
    ism = batch.get("is_metric")
    if isinstance(ism, torch.Tensor) and ism.numel() > 0:
        st["stat/metric_frac"] = (float(ism.bool().sum()), int(ism.numel()))
    return st


# ============================================================================
# Sampler with resume support
# ============================================================================
class ResumableDistributedSampler(DistributedSampler):
    """DistributedSampler that can drop the first `n` indices of the NEXT epoch's
    iteration (= the batches already consumed before a resume), without loading
    them. Works for world_size 1 too (num_replicas=1, rank=0 need no process group)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._skip = 0

    def skip_next_epoch(self, n):
        self._skip = max(0, int(n))

    def __iter__(self):
        idx = list(super().__iter__())
        if self._skip:
            idx = idx[self._skip:]
            self._skip = 0
        return iter(idx)


class StepSyncFramesSampler(ResumableDistributedSampler):
    """--frames_sync_step: yields (dataset index, n) where n = frames_for_step(seed, global step) is the window size
    of the optimizer step that index lands in. Every rank's sampler has the same per-epoch length and the same
    resume skip, so position p of epoch e is global step e * (num_samples // batch_size) + p // batch_size on every
    rank (drop_last loader, one optimizer step per batch): all ranks -- and all DataLoader workers, whatever batch
    they prefetch -- agree on n without communicating. SceneReconDataset.__getitem__ unpacks the pair."""

    def __init__(self, *a, frame_choices=(), batch_size=1, **kw):
        super().__init__(*a, **kw)
        self.frame_choices = sorted(set(int(c) for c in frame_choices))
        self.batch_size = max(1, int(batch_size))
        if len(self.frame_choices) < 2:
            raise ValueError("StepSyncFramesSampler needs >= 2 window-size candidates")

    def step_of(self, epoch, pos):
        return int(epoch) * (self.num_samples // self.batch_size) + int(pos) // self.batch_size

    def __iter__(self):
        skip = self._skip                     # positions already consumed this epoch (resume)
        for j, i in enumerate(super().__iter__()):
            yield int(i), frames_for_step(self.seed, self.step_of(self.epoch, skip + j), self.frame_choices)


# --exact_window: covis k and sparse K are drawn from [min(kmin, cap), min(kmax, cap)]; raising the lower bounds above
# any cap makes both draw the cap, i.e. the window size (covis: also <= covis_kmax and the linked rows).
EXACT_WINDOW_CFG = {"covis_kmin": 1 << 30, "sparse_min": 1 << 30, "sparse_max": 1 << 30}


def pad_window_exact(idxs, n, rng):
    """--exact_window: a window of fewer than n frame indices -> exactly n, repeating frames of it drawn uniformly
    with replacement (VGGT / G2VLM sample short sequences with replacement). Each copy goes right after its
    original, so the fed order (sorted, shuffled, covis anchor first) is kept and a copy reads as a paused camera.
    rng: random.Random-like; no draw when nothing is missing."""
    idxs = list(idxs)
    m = int(n) - len(idxs)
    if m <= 0 or not idxs:
        return idxs
    extra = [0] * len(idxs)
    for _ in range(m):
        extra[int(rng.random() * len(idxs)) % len(idxs)] += 1
    out = []
    for i, c in zip(idxs, extra):
        out.extend([i] * (1 + c))
    return out


def install_exact_window(ds, pad=True):
    """--exact_window on the TRAINING SceneReconDataset instance (class and eval unchanged, so the scoring code stamp
    does not move). Each call with a window size n (--frames_sync_step) runs the class sampler with EXACT_WINDOW_CFG
    over the source's table (covis: k = min(n, covis_kmax, linked rows), the anchor needs >= k // 2 linked frames
    else the index sampler; sparse: K = min(n, record frames)), then pad_window_exact fills what is still short of n
    (records with fewer than n frames, covis picks below n). Deterministic datasets and calls without n: unchanged.
    pad=False (--window_no_pad): same draw, the short window is returned as is (n is an upper bound)."""
    import random as _random
    cls = type(ds)

    def _cfg(scene):
        return {**cls._source_cfg(ds, scene), **EXACT_WINDOW_CFG}

    def _sample(total, scene=None, n_step=None):
        if ds.deterministic or n_step is None:
            return cls._sample_indices(ds, total, scene, n_step=n_step)
        ds._source_cfg = _cfg
        try:
            idxs = cls._sample_indices(ds, total, scene, n_step=n_step)
        finally:
            del ds._source_cfg
        return pad_window_exact(idxs, int(n_step), _random) if pad else idxs

    ds._sample_indices = _sample
    ds.exact_window = True
    ds.window_no_pad = not pad
    return ds


def parse_k_table(spec, choices):
    """--frames_budget_k_table "n:k,n:k,..." -> {n: k} with every window-size candidate listed and k >= 1."""
    table = {}
    for item in str(spec).replace(" ", "").split(","):
        if not item:
            continue
        n, sep, k = item.partition(":")
        if not sep:
            raise ValueError(f"entry {item!r} is not n:k")
        if int(n) in table:
            raise ValueError(f"window size {n} listed twice")
        table[int(n)] = int(k)
    missing = sorted(set(int(c) for c in choices) - set(table))
    if missing:
        raise ValueError(f"no k for window sizes {missing}")
    bad = {n: k for n, k in table.items() if k < 1}
    if bad:
        raise ValueError(f"k must be >= 1: {bad}")
    return table


def budget_batch_size(n, budget, max_bs=None):
    """--frames_budget: samples per rank in a step of window size n (>= 1)."""
    k = max(1, int(budget) // int(n))
    return min(k, int(max_bs)) if max_bs else k


def is_pow2(v):
    return int(v) >= 1 and int(v) & (int(v) - 1) == 0


def pow2_window(m, lo, hi):
    """--frames_pow2: window draw m -> the power of 2 nearest in log2 (ties up: 2**k * sqrt(2) is never an integer),
    clipped to [lo, hi]."""
    m = int(m)
    p = 1 << (m.bit_length() - 1)              # largest power of 2 <= m
    if p != m and m * m >= 2 * p * p:          # m >= p * sqrt(2): round up
        p <<= 1
    return min(max(p, int(lo)), int(hi))


def pow2_mass(choices):
    """--frames_pow2: {n: number of candidates mapped to n} (the window distribution, uniform draw)."""
    c = sorted(set(int(x) for x in choices))
    out = {}
    for m in c:
        n = pow2_window(m, c[0], c[-1])
        out[n] = out.get(n, 0) + 1
    return out


def parse_pow2_mass(spec, choices):
    """--frames_pow2_mass "n:w,..." -> {n: w}: every n a power of 2 in [LO, HI] of the candidates, LO and HI listed
    (the range stays what --frames_range says), integer w >= 1."""
    c = sorted(set(int(x) for x in choices))
    lo, hi, mass = c[0], c[-1], {}
    for item in str(spec).replace(" ", "").split(","):
        if not item:
            continue
        n, sep, w = item.partition(":")
        if not sep:
            raise ValueError(f"entry {item!r} is not n:w")
        n, w = int(n), int(w)
        if n in mass:
            raise ValueError(f"window size {n} listed twice")
        if not is_pow2(n) or not lo <= n <= hi:
            raise ValueError(f"window size {n} is not a power of 2 in [{lo}, {hi}]")
        if w < 1:
            raise ValueError(f"weight of {n} must be >= 1, got {w}")
        mass[n] = w
    if lo not in mass or hi not in mass:
        raise ValueError(f"LO {lo} and HI {hi} must be listed (got {sorted(mass)})")
    return mass


def _rank_step_hash(seed, rank, global_step):
    key = sampling_key(f"frames/{int(seed)}/rank{int(rank)}/{int(global_step)}")
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")


def frames_for_rank_step(seed, rank, global_step, choices):
    """--frames_budget_per_rank: the window size of `rank` in optimizer step `global_step`: a 64-bit blake2b hash of
    (seed, rank, step) picks a candidate (uniform; ~1 us, the plan walks every rank's steps); differs across ranks,
    consumes no global RNG."""
    c = sorted(set(int(x) for x in choices))
    return c[_rank_step_hash(seed, rank, global_step) % len(c)]


class TokenBudgetBatchSampler:
    """--frames_budget (a batch sampler): optimizer step s has window size n and k = budget_batch_size(n) samples.
    Synced (default): n = frames_for_step(seed, s), the same on every rank, as in StepSyncFramesSampler.
    per_rank (--frames_budget_per_rank): n = frames_for_rank_step(seed, rank, s), each rank its own n and k.
    pow2 (--frames_pow2): the drawn n becomes pow2_window(n, LO, HI) (same draw, so the plan stays seed-determined).
    Each rank walks its ResumableDistributedSampler permutation; an epoch ends (drop_last) at the first step whose
    k no longer fits -- per rank, at the first step where ANY rank's k no longer fits, so all ranks take the same
    number of steps. An epoch's plan (first global step, this rank's k per step) depends only on (seed, epoch,
    num_samples, num_replicas, rank), so every rank and every resume agrees on it without communicating.
    Yields lists of (dataset index, n)."""

    def __init__(self, base, frame_choices=(), budget=32, max_bs=None, per_rank=False, k_table=None, pow2=False,
                 pow2_mass=None):
        self.base = base                     # ResumableDistributedSampler: shuffle, seed, rank split
        self.seed = base.seed
        self.frame_choices = sorted(set(int(c) for c in frame_choices))
        if len(self.frame_choices) < 2:
            raise ValueError("TokenBudgetBatchSampler needs >= 2 window-size candidates")
        self.budget, self.max_bs = int(budget), (int(max_bs) if max_bs else None)
        self.per_rank = bool(per_rank)
        self.k_table = None if k_table is None else {int(n): int(k) for n, k in dict(k_table).items()}
        if self.k_table is not None and set(self.frame_choices) - set(self.k_table):
            raise ValueError(f"k_table lacks window sizes {sorted(set(self.frame_choices) - set(self.k_table))}")
        self.pow2 = bool(pow2)
        if self.pow2 and self.k_table is not None:
            raise ValueError("pow2 window sizes and a k table are exclusive")
        # --frames_pow2_mass: draw uniformly over the expanded list [n] * w (same seeded draw as the candidates)
        self.pow2_mass = None if pow2_mass is None else {int(n): int(w) for n, w in dict(pow2_mass).items()}
        if self.pow2_mass is not None and not self.pow2:
            raise ValueError("pow2_mass needs pow2")
        self._mass_draw = (None if self.pow2_mass is None else
                           [n for n in sorted(self.pow2_mass) for _ in range(self.pow2_mass[n])])
        self.epoch, self._skip_steps, self._plans = 0, 0, []

    def k_of(self, n):
        """Samples per rank in a step of window size n: the k table (--frames_budget_k_table, capped by max_bs), else
        budget_batch_size(n, budget, max_bs)."""
        if self.k_table is None:
            return budget_batch_size(n, self.budget, self.max_bs)
        k = self.k_table[int(n)]
        return min(k, self.max_bs) if self.max_bs else k

    def window(self, step, rank=None):
        """Window size of global step `step` (on `rank`, default this sampler's rank, when per_rank)."""
        if self._mass_draw is not None:
            if not self.per_rank:
                return _frames_rng(self.seed, step).choice(self._mass_draw)
            r = self.base.rank if rank is None else rank
            return self._mass_draw[_rank_step_hash(self.seed, r, step) % len(self._mass_draw)]
        if not self.per_rank:
            n = frames_for_step(self.seed, step, self.frame_choices)
        else:
            r = self.base.rank if rank is None else rank
            n = self.frame_choices[_rank_step_hash(self.seed, r, step) % len(self.frame_choices)]
        return pow2_window(n, self.frame_choices[0], self.frame_choices[-1]) if self.pow2 else n

    def plan(self, epoch):
        """(first global step, [this rank's k per step]) of `epoch`."""
        while len(self._plans) <= epoch:
            prev = self._plans[-1] if self._plans else (0, [])
            start = prev[0] + len(prev[1])
            m = self.base.num_samples
            fits = {}
            for r in (range(self.base.num_replicas) if self.per_rank else [None]):
                ks, pos = [], 0
                while True:
                    k = self.k_of(self.window(start + len(ks), r))
                    if pos + k > m:
                        break
                    ks.append(k)
                    pos += k
                fits[r] = ks
            steps = min(len(v) for v in fits.values())
            self._plans.append((start, fits[self.base.rank if self.per_rank else None][:steps]))
        return self._plans[epoch]

    def steps_in_epoch(self, epoch):
        return len(self.plan(epoch)[1])

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        self.base.set_epoch(epoch)

    def skip_next_epoch_steps(self, n):
        """Resume: the next epoch iteration starts after its first n steps (their samples are not loaded)."""
        self._skip_steps = max(0, int(n))

    def __len__(self):
        return self.steps_in_epoch(self.epoch)

    def __iter__(self):
        start, ks = self.plan(self.epoch)
        idx = list(iter(self.base))
        j0, self._skip_steps = self._skip_steps, 0
        pos = sum(ks[:j0])
        for j in range(j0, len(ks)):
            n = self.window(start + j)
            yield [(int(i), n) for i in idx[pos:pos + ks[j]]]
            pos += ks[j]


def parse_mix_schedule(spec):
    """--sem_mix_schedule "G0:G1" -> (g0, g1): geometry share of the rank-steps at the first / last step of the epoch,
    each in [0, 1), linear in between."""
    parts = str(spec).replace(" ", "").split(":")
    if len(parts) != 2:
        raise ValueError(f"expected G0:G1, got {spec!r}")
    g0, g1 = float(parts[0]), float(parts[1])
    if not (0.0 <= g0 < 1.0 and 0.0 <= g1 < 1.0):
        raise ValueError(f"shares must be in [0, 1), got {spec!r}")
    return g0, g1


def mix_lang_counts(n_sem, world, g0, g1):
    """Language rank-steps of every step under the linear geometry share g(u) = g0 + (g1 - g0) u (u = step / S):
    S = ceil(n_sem / (world (1 - mean g))) steps; step s gets round(n_sem Phi((s + 1) / S)) - round(n_sem Phi(s / S)),
    Phi = the normalised cumulative language density, so the counts sum to exactly n_sem."""
    gm = 0.5 * (g0 + g1)
    S = max(1, int(math.ceil(int(n_sem) / (int(world) * (1.0 - gm)))))
    u = np.arange(S + 1, dtype=np.float64) / S
    phi = ((1.0 - g0) * u + 0.5 * (g0 - g1) * u * u) / (1.0 - gm)
    cum = np.rint(int(n_sem) * phi).astype(np.int64)
    cum[0], cum[-1] = 0, int(n_sem)
    c = np.diff(cum)
    if c.min() < 0 or c.max() > int(world):
        raise ValueError(f"schedule {g0}:{g1}: {int(c.max())} language rank-steps in one step > world {world}")
    return c


class ScheduledMixBatchSampler:
    """--sem_mix_schedule G0:G1 (one-stage geometry + language training whose ratio moves from geometry-heavy to
    language-heavy; Uspace: 0.95:0.3). A batch sampler over an epoch-mode MixedStreamDataset; plan of epoch e is identical on
    every rank and every resume (a function of seed, e, world size, schedule, budget, window draw, p_turn, n_sem):
      * S steps (mix_lang_counts); step s has c_s language rank-steps, on the first c_s ranks of a seeded per-step
        rank permutation; the other ranks train geometry. Planned geometry share of step s = 1 - c_s / world.
      * language: a seeded permutation of the n_sem corpus records, consumed in plan order (step-major, rank-minor):
        every record exactly once, no padding (audit_sem_epoch).
      * geometry rank-step (rank r, step s) = one --frames_budget_per_rank rank-step: window n drawn by a blake2b hash
        of (seed, rank, global step) over the --frames_pow2_mass list (else the candidates, pow2-rounded with
        --frames_pow2), k = budget_batch_size(n) windows; with prob p_turn (same hash, other bytes) ONE window with
        the streaming turn layout instead (MixedStreamCollator geom_turn). Geometry slots are numbered by a running
        counter over the plan; slot c = dataset index n_sem + c (MixedStreamDataset: geom_perm[c % len], i.e. the
        weighted geometry list cycled in one fixed permutation = epochs over it, as the stage-1 sampler does).
    Yields per step: [i] (a language record) or [(n_sem + c, n, turn), ...] (k geometry windows)."""

    def __init__(self, ds, num_replicas, rank, seed, schedule, frame_choices, budget, pow2=False, pow2_mass=None,
                 max_bs=None, p_turn=0.0):
        if not getattr(ds, "epoch_mode", False):
            raise ValueError("ScheduledMixBatchSampler needs an epoch-mode MixedStreamDataset (a corpus)")
        self.n_sem, self.W, self.rank, self.seed = int(ds.n_sem), int(num_replicas), int(rank), int(seed)
        self.g0, self.g1 = (float(x) for x in schedule)
        self.frame_choices = sorted(set(int(c) for c in frame_choices))
        self.budget, self.max_bs = int(budget), (int(max_bs) if max_bs else None)
        self.pow2 = bool(pow2)
        self.pow2_mass = None if pow2_mass is None else {int(n): int(w) for n, w in dict(pow2_mass).items()}
        self._draw = (None if self.pow2_mass is None else
                      [n for n in sorted(self.pow2_mass) for _ in range(self.pow2_mass[n])])
        self.p_turn = float(p_turn)
        if not 0.0 <= self.p_turn <= 1.0:
            raise ValueError(f"p_turn {self.p_turn} not in [0, 1]")
        self.lang_counts = mix_lang_counts(self.n_sem, self.W, self.g0, self.g1)
        self.S = int(len(self.lang_counts))
        self.epoch, self._skip_steps, self._cache = 0, 0, (None, None)

    def _draws(self, gstep, rank):
        """(window n, turn) of geometry rank-step (global step, rank)."""
        key = sampling_key(f"mix/{self.seed}/rank{int(rank)}/{int(gstep)}")
        h = hashlib.blake2b(key, digest_size=16).digest()
        a, b = int.from_bytes(h[:8], "little"), int.from_bytes(h[8:], "little")
        if self._draw is not None:
            n = self._draw[a % len(self._draw)]
        else:
            n = self.frame_choices[a % len(self.frame_choices)]
            if self.pow2:
                n = pow2_window(n, self.frame_choices[0], self.frame_choices[-1])
        return int(n), bool(self.p_turn > 0 and b / 2.0 ** 64 < self.p_turn)

    def plan(self, epoch):
        """This rank's plan of `epoch`: dict of per-step arrays (is_lang, lang, n, k, turn, start) + "stats" (whole
        epoch, all ranks)."""
        if self._cache[0] == epoch:
            return self._cache[1]
        S, W = self.S, self.W
        g = np.random.default_rng([self.seed, 7121, int(epoch)])
        pos = np.argsort(np.argsort(g.random((S, W)), axis=1), axis=1)    # rank -> its place in the step's order
        is_lang = pos < self.lang_counts[:, None]
        lang = np.full((S, W), -1, dtype=np.int64)
        lang[is_lang] = g.permutation(self.n_sem)                         # row-major = step-major, rank-minor
        n = np.zeros((S, W), dtype=np.int32)
        k = np.zeros((S, W), dtype=np.int32)
        turn = np.zeros((S, W), dtype=bool)
        base = int(epoch) * S
        for s, r in zip(*np.nonzero(~is_lang)):
            nn, t = self._draws(base + int(s), int(r))
            n[s, r], turn[s, r] = nn, t
            k[s, r] = 1 if t else budget_batch_size(nn, self.budget, self.max_bs)
        start = (np.cumsum(k.ravel()) - k.ravel()).reshape(S, W)
        geo = ~is_lang
        frames = n.astype(np.int64) * k
        stats = {"steps": S, "world": W, "lang_rank_steps": int(is_lang.sum()), "geom_rank_steps": int(geo.sum()),
                 "turn_rank_steps": int(turn.sum()), "geom_windows": int(k.sum()),
                 "geom_frames_upper": int(frames.sum()), "geom_share_first": float(1 - self.lang_counts[0] / W),
                 "geom_share_last": float(1 - self.lang_counts[-1] / W),
                 "geom_share_mean": float(geo.mean())}
        r = self.rank
        p = {"is_lang": is_lang[:, r].copy(), "lang": lang[:, r].copy(), "n": n[:, r].copy(), "k": k[:, r].copy(),
             "turn": turn[:, r].copy(), "start": start[:, r].copy(), "stats": stats}
        self._cache = (epoch, p)
        return p

    def geom_share(self, step_in_epoch):
        """Planned geometry share of the rank-steps of a step of the epoch (logging)."""
        s = min(max(int(step_in_epoch), 0), self.S - 1)
        return 1.0 - float(self.lang_counts[s]) / self.W

    def steps_in_epoch(self, epoch):
        return self.S

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def skip_next_epoch_steps(self, n):
        """Resume: the next epoch iteration starts after its first n steps (their samples are not loaded)."""
        self._skip_steps = max(0, int(n))

    def __len__(self):
        return self.S

    def __iter__(self):
        p = self.plan(self.epoch)
        j0, self._skip_steps = self._skip_steps, 0
        for s in range(j0, self.S):
            if p["is_lang"][s]:
                yield [int(p["lang"][s])]
            else:
                c0, nn, t = int(p["start"][s]), int(p["n"][s]), bool(p["turn"][s])
                yield [(self.n_sem + c0 + j, nn, t) for j in range(int(p["k"][s]))]


def build_scheduled_mix_sampler(args, ds, sem_tr, world_size, rank, log):
    """--sem_mix_schedule: the sampler + its record in the run's semantic cfg (-> ckpt config "semantic")."""
    if not getattr(ds, "epoch_mode", False):
        raise SystemExit("--sem_mix_schedule needs an epoch-mode semantic_cfg (a 'corpus')")
    g0, g1 = parse_mix_schedule(args.sem_mix_schedule)
    fc = effective_frames(args)
    mass = parse_pow2_mass(args.frames_pow2_mass, fc) if hasattr(args, "frames_pow2_mass") else None
    t0 = time.time()
    try:
        sampler = ScheduledMixBatchSampler(ds, world_size, rank, args.seed, (g0, g1), fc, args.frames_budget,
                                           pow2=getattr(args, "frames_pow2", False), pow2_mass=mass,
                                           max_bs=getattr(args, "frames_budget_max_bs", None),
                                           p_turn=float(sem_tr.cfg.get("p_geom_turn", 0.0)))
    except ValueError as exc:
        raise SystemExit(f"--sem_mix_schedule: {exc}")
    st = sampler.plan(0)["stats"]
    sem_tr.cfg["_mix_schedule"] = {"schedule": [g0, g1], "budget": int(args.frames_budget),
                                   "pow2_mass": mass, "p_turn": sampler.p_turn, "epoch0": st}
    log(f"  [mix_schedule] geometry share of the rank-steps {g0:.2f} -> {g1:.2f} (linear; planned first "
        f"{st['geom_share_first']:.3f}, last {st['geom_share_last']:.3f}, mean {st['geom_share_mean']:.3f}) | "
        f"{st['steps']} steps x {st['world']} ranks: {st['lang_rank_steps']} language (= every corpus record once) + "
        f"{st['geom_rank_steps']} geometry rank-steps ({st['turn_rank_steps']} single-window turn, p_turn "
        f"{sampler.p_turn}; {st['geom_windows']} windows, <= {st['geom_frames_upper']} frames; budget "
        f"{args.frames_budget} per rank-step) | plan built in {time.time() - t0:.1f} s")
    return sampler


# ============================================================================
# Checkpoints: heads file, step dirs, legacy names, trainer state, RNG
# ============================================================================
def capture_rng_state():
    st = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        st["cuda"] = torch.cuda.get_rng_state()
    return st


def restore_rng_state(st):
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state(st["cuda"])


def has_scale_head(core):
    """True iff a camera_scale_head module is attached (the model never creates one
    itself; init_camera_scale_head may return None for scale_head_type none)."""
    return getattr(core, "camera_scale_head", None) is not None


def heads_state(core, step, ckpt_config, save_depth=False, lora_dir=None, extra=None):
    """The camera_head*.pt payload (the existing format that eval/bench load)."""
    ckpt = {
        "camera_tokens": core.camera_tokens.detach().cpu(),
        "camera_projector": core.camera_projector.state_dict(),
        "camera_head": core.camera_head.state_dict(),
        "step": step,
        "config": ckpt_config,
    }
    if has_scale_head(core):
        ckpt["camera_scale_head"] = core.camera_scale_head.state_dict()
    if save_depth:
        ckpt["depth_head"] = core.depth_head.state_dict()
    if lora_dir:
        ckpt["lora"] = True
        ckpt["lora_dir"] = lora_dir
    if extra:
        ckpt.update(extra)
    return ckpt


def save_heads(core, path, step, ckpt_config, save_depth=False, lora_dir=None, extra=None):
    """Save the trainable heads (the frozen backbone is unchanged, so skipped).

    Always saves the camera modules. If the depth head was trained
    (--train_depth_head), its weights are saved too — otherwise the trained
    depth head is silently lost and depth metrics can't be evaluated. A LoRA
    adapter (--use_lora) is saved by the caller next to this file and recorded as
    lora_dir. Params are saved in their training dtype (fp32 with --master_fp32;
    eval's load_state_dict converts into its bf16 model).
    """
    torch.save(heads_state(core, step, ckpt_config, save_depth=save_depth, lora_dir=lora_dir, extra=extra), path)


def _replace_link(target_rel, link_path):
    """Point link_path at target_rel (relative symlink), replacing an older link.
    Never replaces a real file/dir; falls back to a copy if symlinks fail."""
    if os.path.lexists(link_path) and not os.path.islink(link_path):
        print(f"[WARN] not replacing existing non-link {link_path}", flush=True)
        return
    tmp = f"{link_path}.tmp{os.getpid()}"
    try:
        if os.path.lexists(tmp):
            os.remove(tmp)
        os.symlink(target_rel, tmp)
        os.replace(tmp, link_path)
    except OSError as exc:
        src = os.path.join(os.path.dirname(link_path), target_rel)
        print(f"[WARN] symlink {link_path} failed ({exc}); copying instead", flush=True)
        if os.path.isdir(src):
            shutil.copytree(src, link_path, dirs_exist_ok=True)
        else:
            shutil.copy2(src, link_path)


def link_legacy_names(output_dir, step, final=False, has_lora=False):
    """Legacy names next to the run's step dirs, for eval/bench compatibility:
    camera_head_step<N>.pt + lora_step<N> (and camera_head_final.pt + lora_final
    for the final save), as relative symlinks into checkpoints/step_<N>/. Eval
    finds lora_<tag> next to the .pt it is given, so both layouts load."""
    rel = os.path.join("checkpoints", f"step_{step}")
    tags = [f"step{step}"] + (["final"] if final else [])
    for tag in tags:
        _replace_link(os.path.join(rel, "camera_head.pt"),
                      os.path.join(output_dir, f"camera_head_{tag}.pt"))
        if has_lora:
            _replace_link(os.path.join(rel, f"lora_step{step}"),
                          os.path.join(output_dir, f"lora_{tag}"))


def list_complete_step_dirs(output_dir):
    """[(N, path)] of checkpoints/step_<N> dirs that carry a COMPLETE marker, ascending."""
    ck = os.path.join(output_dir, "checkpoints")
    out = []
    if os.path.isdir(ck):
        for name in os.listdir(ck):
            m = re.fullmatch(r"step_(\d+)", name)
            d = os.path.join(ck, name)
            if m and os.path.isfile(os.path.join(d, "COMPLETE")):
                out.append((int(m.group(1)), d))
    return sorted(out)


def resolve_resume_dir(path):
    """--resume_from: a step dir (has trainer_state.pt) or a run dir (newest complete
    step dir that has a trainer_state.pt)."""
    path = os.path.abspath(path)
    if os.path.isfile(os.path.join(path, "trainer_state.pt")):
        return path
    cands = [d for _, d in list_complete_step_dirs(path)
             if os.path.isfile(os.path.join(d, "trainer_state.pt"))]
    if cands:
        return cands[-1]
    raise SystemExit(f"--resume_from {path}: no trainer_state.pt there and no complete "
                     f"checkpoints/step_<N>/ with one (expected <out>/checkpoints/step_<N>)")


RESUME_STATE_PREFIXES = ("optim_rank", "vit_fp32_step")


def prune_trainer_states(output_dir, keep_last, keep_at=(), stateful_only=False):
    """--keep_last_trainer_states K: delete trainer_state.pt (only that file) from all
    but the newest K complete step dirs, except the steps in keep_at
    (--keep_trainer_states_at: schedule branch points). Opt-in; heads, LoRA and RNG
    files stay. Resume-only companions go with it: fp32 ViT weights, ZeRO-1
    optimizer shards + zero1.json (--zero1). stateful_only (--trainer_state_every): count only
    step dirs that hold a trainer_state.pt, so the newest K RESUMABLE steps survive."""
    if keep_last <= 0:
        return []
    keep_at = {int(x) for x in (keep_at or ())}
    removed = []
    dirs = list_complete_step_dirs(output_dir)
    if stateful_only:
        dirs = [(n, d) for n, d in dirs if os.path.isfile(os.path.join(d, "trainer_state.pt"))]
    for n, d in dirs[:-keep_last]:
        if n in keep_at:
            continue
        p = os.path.join(d, "trainer_state.pt")
        if os.path.isfile(p):
            os.remove(p)
            removed.append(p)
        # resume-only companions (the bf16 eval files stay)
        for q in sorted(os.listdir(d)):
            if (q.startswith(RESUME_STATE_PREFIXES) and q.endswith((".safetensors", ".pt", ".index.json"))
                    or q == "zero1.json"):
                os.remove(os.path.join(d, q))
                removed.append(os.path.join(d, q))
    return removed


def save_trainer_state(path, opt, sched, step, epoch, step_in_epoch, extra=None, with_optimizer=True):
    """Optimizer + scheduler + loop counters (the per-rank RNG goes to rng_rank<r>.pt).
    `step` = optimizer steps completed = the next step index to run."""
    st = {
        "step": int(step),
        "epoch": int(epoch),
        "step_in_epoch": int(step_in_epoch),
        "sampler_epoch": int(epoch),
        "optimizer": opt.state_dict() if with_optimizer else None,   # None: --zero1 shards (optim_rank<r>.pt)
        "scheduler": sched.state_dict(),
        "time": time.time(),
    }
    if extra:
        st.update(extra)
    torch.save(st, path)


ZERO_SHARD = "optim_rank{}.pt"


def zero_gids(opt):
    """ZeRO-1: global optimizer index (Optimizer.state_dict numbering over opt.param_groups) of every parameter of
    this rank's local optimizer, per local group."""
    gid, i = {}, 0
    for g in opt.param_groups:
        for p in g["params"]:
            gid[id(p)] = i
            i += 1
    return [[gid[id(p)] for p in g["params"]] for g in opt.optim.param_groups]


def zero_meta(opt, world_size):
    """trainer_state.pt record of a ZeRO-1 run (offline consolidation needs the global groups)."""
    groups, i = [], 0
    for g in opt.param_groups:
        n = len(g["params"])
        groups.append(dict({k: v for k, v in g.items() if k != "params"}, params=list(range(i, i + n))))
        i += n
    return {"zero1": {"world_size": int(world_size), "param_groups": groups, "shard": ZERO_SHARD.format("<r>")}}


def save_zero_shard(step_dir, opt, rank, world_size, step):
    torch.save({"state": opt.optim.state_dict(), "gids": zero_gids(opt), "rank": int(rank),
                "world_size": int(world_size), "step": int(step)},
               os.path.join(step_dir, ZERO_SHARD.format(rank)))


def _load_zero_shard(path, st, opt, zero):
    z = st["zero1"]
    hint = (f"its optimizer state is sharded over {z['world_size']} ranks (--zero1): resume with --zero1 at world "
            f"size {z['world_size']}, or consolidate it first: python3 scene_recon/tools/consolidate_zero1.py "
            f"{os.path.dirname(path)}")
    if zero is None:
        raise SystemExit(f"[resume] {path}: {hint} (this launch: no --zero1 / single process)")
    if int(z["world_size"]) != int(zero["world_size"]):
        raise SystemExit(f"[resume] {path}: {hint} (this launch: world size {zero['world_size']})")
    sp = os.path.join(os.path.dirname(path), ZERO_SHARD.format(zero["rank"]))
    if not os.path.isfile(sp):
        raise SystemExit(f"[resume] missing optimizer shard {sp}")
    sh = torch.load(sp, map_location="cpu", weights_only=False)
    if sh["gids"] != zero_gids(opt):
        raise SystemExit(f"[resume] {sp}: the ZeRO-1 partition of this launch differs from the saved one (other "
                         f"trainable set / flags?)")
    try:
        opt.optim.load_state_dict(sh["state"])
    except ValueError as exc:
        raise SystemExit(f"[resume] optimizer shard {sp} does not match this rank's partition ({exc})")


def load_trainer_state(path, opt, sched, lr_lambda, base_lrs=None, zero=None):
    """Restore optimizer + scheduler state (and the lr of the next step). base_lrs
    ({group name: lr}, this launch's --lr_<group>) replace the checkpointed base lrs:
    opt / scheduler load_state_dict restore the OLD lr / initial_lr / base_lrs, which
    would silently ignore an lr changed with --resume_force. Returns the state dict;
    st["lr_changes"] lists {group: (old, new)}."""
    st = torch.load(path, map_location="cpu", weights_only=False)
    if st.get("optimizer") is None and "zero1" in st:     # --zero1 run: this rank's optimizer shard
        _load_zero_shard(path, st, opt, zero)
    else:
        try:
            opt.load_state_dict(st["optimizer"])          # also a full / consolidated state into ZeRO-1
        except ValueError as exc:
            raise SystemExit(f"[resume] optimizer state in {path} does not match this run's "
                             f"param groups ({exc}); resume with the same trainable set / flags")
    sched.load_state_dict(st["scheduler"])
    changes = {}
    if base_lrs:
        new_base = []
        for i, (g, old) in enumerate(zip(opt.param_groups, sched.base_lrs)):
            want = base_lrs.get(g.get("name", str(i)), old)
            if float(want) != float(old):
                changes[g.get("name", str(i))] = (float(old), float(want))
            g["initial_lr"] = float(want)
            new_base.append(float(want))
        sched.base_lrs = new_base
    set_scheduler_lrs(opt, sched, lr_lambda)
    st["lr_changes"] = changes
    return st


def sync_tree(src, dst):
    """Copy new/changed files of src into dst (rsync -a; Python fallback). Never deletes."""
    if not src or not os.path.isdir(src):
        return
    if os.path.realpath(src) == os.path.realpath(dst):
        return
    os.makedirs(dst, exist_ok=True)
    if shutil.which("rsync"):
        r = subprocess.run(["rsync", "-a", src.rstrip("/") + "/", dst.rstrip("/") + "/"],
                           capture_output=True, text=True, timeout=600)
        if r.returncode == 0:
            return
        print(f"[WARN] rsync {src} -> {dst} failed ({r.stderr.strip()[:200]}); "
              f"falling back to a Python copy", flush=True)
    for root, _, files in os.walk(src):
        rel = os.path.relpath(root, src)
        out_dir = os.path.join(dst, rel) if rel != "." else dst
        os.makedirs(out_dir, exist_ok=True)
        for fn in files:
            s, d = os.path.join(root, fn), os.path.join(out_dir, fn)
            try:
                ss = os.stat(s)
                if os.path.exists(d):
                    ds = os.stat(d)
                    if ds.st_size == ss.st_size and int(ds.st_mtime) >= int(ss.st_mtime):
                        continue
                shutil.copy2(s, d)
            except OSError as exc:
                print(f"[WARN] tb copy {s}: {exc}", flush=True)


def load_heads_into(core, sd, scale_head_type, log, what):
    """Load a camera_head*.pt payload into the (already built, already cast) heads.
    Values are copied into the existing params, so their dtype (fp32 master or
    bf16) is kept. A scale head is loaded only when the checkpoint's head type
    matches this run's (a Linear state dict cannot go into an mlp_frame head)."""
    with torch.no_grad():
        core.camera_tokens.data.copy_(
            sd["camera_tokens"].to(core.camera_tokens.device, core.camera_tokens.dtype))
    core.camera_projector.load_state_dict(sd["camera_projector"])
    if (getattr(core.camera_head, "geo_context", None) is not None
            and not any(k.startswith("geo_context.") for k in sd["camera_head"])):
        # GeoContext: --init_from a checkpoint without GC -> GC keeps its fresh init (ViT copies, zero output)
        res = core.camera_head.load_state_dict(sd["camera_head"], strict=False)
        bad = [k for k in res.missing_keys if not k.startswith("geo_context.")] + list(res.unexpected_keys)
        if bad:
            raise SystemExit(f"[{what}] camera_head keys differ: {bad[:5]}")
        log(f"  [{what}] checkpoint has no camera_head.geo_context: GC keeps its fresh init")
    else:
        core.camera_head.load_state_dict(sd["camera_head"])
    if "camera_scale_head" in sd:
        ck_type = (sd.get("config") or {}).get("scale_head_type") or "linear_pool"
        if not has_scale_head(core):
            log(f"  [{what}] checkpoint has a {ck_type} camera_scale_head but this run "
                f"builds none; skipped")
        elif ck_type != scale_head_type:
            log(f"  [{what}] WARNING: checkpoint scale head is {ck_type}, this run uses "
                f"{scale_head_type}; scale head left freshly initialized")
        else:
            core.camera_scale_head.load_state_dict(sd["camera_scale_head"])
    if "depth_head" in sd:
        core.depth_head.load_state_dict(sd["depth_head"])


def load_lora_into(peft_model, lora_dir):
    """Copy a saved adapter's weights into the live PeftModel (resume)."""
    from peft import set_peft_model_state_dict
    from peft.utils import load_peft_weights
    weights = load_peft_weights(lora_dir, device="cpu")
    res = set_peft_model_state_dict(peft_model, weights)
    unexpected = list(getattr(res, "unexpected_keys", []) or [])
    if unexpected:
        raise SystemExit(f"[resume] LoRA weights in {lora_dir} do not fit the adapter "
                         f"(unexpected keys, e.g. {unexpected[:3]})")
    return len(weights)


# ============================================================================
# Run record: run_info.json + code.diff
# ============================================================================
_ENV_PREFIXES = ("SCENE_RECON_", "USPACE_", "MASTER_", "NCCL_", "TORCH_NCCL_", "MLP_",
                 "PET_", "DEPTHLM_", "PYTORCH_", "CUDA_", "ANCHOR_", "OMP_", "GLOO_")
_ENV_KEYS = ("NNODES", "NODE_RANK", "WORLD_SIZE", "RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE",
             "TENSORBOARD_LOG_PATH", "CODE_SNAPSHOT_DIR", "ABLATION", "STEPS", "SEED",
             "NPROC_PER_NODE", "RESUME_FROM", "DDP_TIMEOUT_SEC", "CUBLAS_WORKSPACE_CONFIG",
             "STREAM_DISTILL_NO_GRAPH_FIX", "HOSTNAME", "SCALE_BIAS_INIT", "ALLOW_LIVE_TREE",
             "DATA_MIX", "PYTHONDONTWRITEBYTECODE", "OUT_ROOT", "FRAMES")
_ENV_SECRET = re.compile(r"(TOKEN|SECRET|PASSW|CREDENTIAL|_KEY$|^AK$|^SK$|ACCESS_KEY)", re.I)
_SNAPSHOT_SKIP_FILES = {"SNAPSHOT_INFO.json", "GIT_DIFF.patch"}
PACKAGES = ("torch", "transformers", "peft", "tokenizers", "numpy", "accelerate", "safetensors")


def env_subset(env):
    out = {}
    for k, v in env.items():
        if _ENV_SECRET.search(k):
            continue
        if k in _ENV_KEYS or k.startswith(_ENV_PREFIXES):
            out[k] = v
    return dict(sorted(out.items()))


def file_md5_lines(path, chunk=8 << 20):
    """(md5 hex, line count with `wc -l` semantics + an unterminated last line, bytes)."""
    h, n, size, last = hashlib.md5(), 0, 0, b""
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
            n += b.count(b"\n")
            size += len(b)
            last = b[-1:]
    if size and last != b"\n":
        n += 1
    return h.hexdigest(), n, size


def jsonl_records(paths):
    """md5 + line count of every training jsonl of the mix, in first-appearance
    order, with its multiplicity (comma-repeats upsample a source)."""
    order, repeat = [], {}
    for p in paths:
        if p not in repeat:
            order.append(p)
            repeat[p] = 0
        repeat[p] += 1
    recs = []
    for p in order:
        from record_store import split_weight        # "path@w" entries: weight w (SceneReconDataset)
        f, w = split_weight(p)
        rec = {"path": p, "realpath": os.path.realpath(f), "repeat": repeat[p], **({"weight": w} if w is not None else {})}
        try:
            rec["md5"], rec["lines"], rec["bytes"] = file_md5_lines(f)
        except OSError as exc:
            rec["error"] = str(exc)
        recs.append(rec)
    return recs


def package_versions(names=PACKAGES):
    from importlib import metadata
    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except Exception:
            out[n] = None
    return out


def _git(root, *a, timeout=120):
    try:
        r = subprocess.run(["git", "-C", root, *a], capture_output=True, text=True,
                           timeout=timeout)
    except Exception:
        return None, None
    return r.returncode, r.stdout


def git_record(root):
    rc, rev = _git(root, "rev-parse", "HEAD")
    if rc != 0:
        return {"root": root, "rev": None}
    _, status = _git(root, "status", "--porcelain")
    return {
        "root": root,
        "rev": rev.strip(),
        "dirty": bool(status and status.strip()),
        "status_porcelain": (status or "")[:20000],
    }


def write_code_diff(root, path, max_file_bytes=2 << 20):
    """`git diff HEAD` of the tracked files plus every untracked (non-ignored) file
    up to max_file_bytes as a new-file diff, so the patch reproduces the launched
    tree from HEAD. Returns the sha256 of the patch, or None without git."""
    rc, tracked = _git(root, "diff", "HEAD", "--binary")
    if rc != 0:
        return None
    parts = [tracked or ""]
    _, others = _git(root, "ls-files", "--others", "--exclude-standard", "-z")
    for rel in sorted(x for x in (others or "").split("\0") if x):
        full = os.path.join(root, rel)
        try:
            if not os.path.isfile(full) or os.path.getsize(full) > max_file_bytes:
                continue
        except OSError:
            continue
        _, d = _git(root, "diff", "--no-index", "--binary", "--", "/dev/null", rel)
        parts.append(d or "")
    text = "".join(parts)
    with open(path, "w") as f:
        f.write(text)
    return hashlib.sha256(text.encode()).hexdigest()


def _sha256_file(path, chunk=8 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def snapshot_tree_files(root):
    """[(relpath, sha256)] of a code snapshot, sorted by relpath. Same rule as the
    Python block in scripts/make_code_snapshot.sh (keep the two in sync; the unit
    test checks they agree): skip the top-level SNAPSHOT_INFO.json, GIT_DIFF.patch
    and yaml/, every __pycache__/ and *.pyc; symlinked dirs are not followed."""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = os.path.relpath(dirpath, root).replace(os.sep, "/")
        dirnames[:] = sorted(d for d in dirnames
                             if d != "__pycache__" and not (rel_dir == "." and d == "yaml"))
        for fn in filenames:
            rel = fn if rel_dir == "." else f"{rel_dir}/{fn}"
            if rel in _SNAPSHOT_SKIP_FILES or fn.endswith(".pyc"):
                continue
            out.append((rel, _sha256_file(os.path.join(dirpath, fn))))
    return sorted(out)


def tree_sha256(pairs):
    """sha256 over '<sha256>  <relpath>\\n' lines sorted by relpath."""
    h = hashlib.sha256()
    for rel, sha in sorted(pairs):
        h.update(f"{sha}  {rel}\n".encode())
    return h.hexdigest()


def snapshot_record(project_root, env):
    """Snapshot provenance when the code runs from scripts/make_code_snapshot.sh
    output: its SNAPSHOT_INFO.json (series id, git rev, diff sha), the file's own
    sha256, and a re-hash of the listed files against the recorded tree sha256."""
    cands = []
    if env.get("CODE_SNAPSHOT_DIR"):
        cands.append(env["CODE_SNAPSHOT_DIR"])
    cands.append(project_root)
    for d in cands:
        p = os.path.join(d, "SNAPSHOT_INFO.json")
        if not os.path.isfile(p):
            continue
        with open(p) as f:
            info = json.load(f)
        files = info.get("files") or []
        rehash, mismatched = [], []
        for ent in files:
            rel = ent.get("path")
            try:
                sha = _sha256_file(os.path.join(d, rel))
            except OSError:
                sha = None
            rehash.append((rel, sha or "MISSING"))
            if sha != ent.get("sha256"):
                mismatched.append(rel)
        return {
            "dir": os.path.abspath(d),
            "series_id": info.get("series_id"),
            "info_sha256": _sha256_file(p),
            "tree_sha256": info.get("tree_sha256"),
            "tree_verified": bool(files) and not mismatched
                             and tree_sha256(rehash) == info.get("tree_sha256"),
            "mismatched_files": mismatched[:50],
            "git_rev": info.get("git_rev"),
            "git_diff_sha256": info.get("git_diff_sha256"),
            "created": info.get("created"),
            "running_from_snapshot": os.path.realpath(d) == os.path.realpath(project_root),
        }
    return None


def collect_run_info(args, argv, jsonl_paths, project_root=PROJECT, git_root=None,
                     env=None, hostname=None, extra=None):
    """The run_info.json payload. git = the launched tree, or, when the code runs
    from a snapshot (which sits inside the live repo, so git there would describe
    the LIVE tree), the live tree `git_root` for reference only."""
    env = dict(os.environ if env is None else env)
    hostname = hostname or socket.gethostname()
    snap = snapshot_record(project_root, env)
    from_snapshot = bool(snap and snap.get("running_from_snapshot"))
    git = git_record((git_root or USPACE_GIT_ROOT) if from_snapshot else project_root)
    git["describes"] = ("live tree, reference only (the code is the snapshot)"
                        if from_snapshot else "the launched code tree")
    info = {
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "argv": list(argv),
        "args": dict(vars(args)),
        "hostname": hostname,
        "job_id": os.environ.get("USPACE_JOB_ID"),
        "project_root": project_root,
        "snapshot": snap,
        "git": git,
        "packages": package_versions(),
        "python": sys.version.split()[0],
        "env": env_subset(env),
        "jsonl": jsonl_records(jsonl_paths),
    }
    if extra:
        info.update(extra)
    return info


def write_run_info(output_dir, info, resume_step=None):
    """<out>/run_info.json (a resume writes run_info.resume_step<N>.json instead; a
    second launch into the same dir gets a timestamped name)."""
    if resume_step is not None:
        name = f"run_info.resume_step{resume_step}.json"
    elif os.path.exists(os.path.join(output_dir, "run_info.json")):
        name = f"run_info.{time.strftime('%Y%m%d_%H%M%S')}.json"
    else:
        name = "run_info.json"
    path = os.path.join(output_dir, name)
    with open(path + ".tmp", "w") as f:
        json.dump(info, f, indent=2, default=str)
    os.replace(path + ".tmp", path)
    return path


def main():
    args = parse_args()
    validate_args(args)
    argv = list(sys.argv)
    source_sampling = parse_source_sampling(args.source_sampling)

    rank, world_size, local_rank, ddp = ddp_setup()
    # torch seed per rank as before (DDP broadcasts rank 0's head init); the python
    # and numpy RNGs of the main process are seeded too. The DataLoader workers' base
    # seed comes from a dedicated generator (seed, rank, start step; see the loader
    # below), NOT the global torch RNG, whose state at that point depends on how many
    # draws the arm's head construction made (A0's Linear vs A1-A4's FrameScaleHead):
    # arms with the same seed and sampling profile therefore draw the same windows.
    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)
    np.random.seed((args.seed + rank) % (2 ** 32))
    dev_type = train_device_type()
    device = torch.device(f"cuda:{local_rank}") if dev_type == "cuda" else torch.device("cpu")
    dtype = torch.bfloat16
    main_proc = is_main(rank)

    def log(msg):
        if main_proc:
            print(msg, flush=True)

    # sched.step() runs every iteration, also when a non-finite grad norm skipped
    # opt.step(); torch warns if that happens on the very first step. Harmless.
    warnings.filterwarnings("ignore", message=r"Detected call of `lr_scheduler\.step\(\)`")

    # Dev-GPU guard: cap this process's share of the (shared) GPU so an oversized
    # smoke OOMs instead of starving a co-located job. Unset = no cap.
    mem_cap = os.environ.get("USPACE_MAX_GPU_MEM_GB")
    if mem_cap and device.type == "cuda":
        total_gb = torch.cuda.get_device_properties(device).total_memory / 2 ** 30
        frac = min(1.0, float(mem_cap) / total_gb)
        torch.cuda.set_per_process_memory_fraction(frac, device)
        log(f"=== GPU memory cap: {float(mem_cap):.1f} GB of {total_gb:.1f} GB "
            f"(fraction {frac:.3f}) ===")

    resume_dir = resolve_resume_dir(args.resume_from) if args.resume_from else None
    resume_sd = None
    resume_step_hint = 0    # the resumed step (seeds the DataLoader generator)
    if resume_dir is not None:
        if not os.path.isfile(os.path.join(resume_dir, "COMPLETE")):
            log(f"[WARN] resume dir {resume_dir} has no COMPLETE marker (save may have "
                f"been interrupted); trying anyway")
        resume_sd = torch.load(os.path.join(resume_dir, "camera_head.pt"),
                               map_location="cpu", weights_only=False)
        resume_step_hint = int(resume_sd.get("step") or 0)
        # Refuse a resume that would silently continue the run under other settings
        # (another arm's YAML, other STEPS / lrs, other code). Same files on every rank,
        # so every rank decides alike.
        saved_args = ((resume_sd.get("config") or {}).get("train_args")) or {}
        run_dir = os.path.dirname(os.path.dirname(resume_dir))   # <out>/checkpoints/step_<N>
        diff = resume_mismatches(saved_args, args, run_snapshot_series(run_dir),
                                 current_snapshot_series(PROJECT))
        from semantic.release_config import validate_checkpoint
        validate_checkpoint(saved_args, "resume")
        validate_checkpoint(resume_sd.get("config") or {}, "resume")
        if bool(saved_args.get("train_vit", False)) != bool(getattr(args, "train_vit", False)):
            raise SystemExit(f"[resume] refusing: checkpoint train_vit={bool(saved_args.get('train_vit', False))}, "
                             f"this launch {bool(getattr(args, 'train_vit', False))} (different trainable set)")
        if diff:
            msg = "; ".join(f"{k}: {a!r} -> {b!r}" for k, (a, b) in diff.items())
            if not args.resume_force:
                raise SystemExit(f"[resume] refusing: this launch differs from the checkpointed run "
                                 f"{resume_dir}: {msg} (pass --resume_force to continue anyway)")
            log(f"[WARN] [resume] --resume_force: continuing with changed settings: {msg}")
        # A resume into the SAME run dir from an older step (e.g. branching an 8k schedule off
        # step_6000 of a 16k run) would overwrite that run's later step dirs and its
        # camera_head_final.pt / lora_final links: it must write to a new --output_dir.
        later = [n for n, _ in list_complete_step_dirs(run_dir)
                 if n > int(resume_sd.get("step") or 0)]
        if later and os.path.realpath(args.output_dir) == os.path.realpath(run_dir):
            raise SystemExit(f"[resume] refusing: {resume_dir} is not the newest checkpoint of "
                             f"{run_dir} (later: step {later[:5]}); resuming into the same dir would "
                             f"overwrite them. Pass a new --output_dir (launcher: OUT_DIR=...)")
        if args.init_from:
            log(f"  [resume] --init_from {args.init_from} ignored: heads come from {resume_dir}")

    # Deferred heavy imports (see the note at the top of the file).
    from transformers import AutoProcessor
    from model.camera_head_wrapper import init_camera_head_modules
    from model.qwen35 import base_arch as _base_arch
    base_arch = _base_arch()   # USPACE_BASE_ARCH: qwen3_vl (default) | qwen3_5
    base_ckpt = CKPT
    if base_arch == "qwen3_vl":
        from model import Qwen3VLForConditionalGeneration
    else:
        # Qwen3.5 base (Uspace): K=1 only, DPT fed by LLM taps.
        from model.qwen35 import UspaceQwen35ForConditionalGeneration as Qwen3VLForConditionalGeneration
        from model.qwen35 import QWEN35_DEFAULT_CKPT
        if "USPACE_BASE_CKPT" not in os.environ:
            base_ckpt = QWEN35_DEFAULT_CKPT
        if args.enable_stream_attn and (args.keyframe_stride > 1 or args.stream_intra_frame_bidirectional):
            raise SystemExit("USPACE_BASE_ARCH=qwen3_5 supports K=1 only: --keyframe_stride 1 and no "
                             "--stream_intra_frame_bidirectional (linear attention takes no 4D mask)")

    # Qwen3.5 DPT-input variants (absent = off)
    q35_dpt_taps = getattr(args, "dpt_taps", "llm")
    q35_fuse = getattr(args, "dpt_llm_fuse", "none")
    q35_warm = bool(getattr(args, "depth_warmup", False))
    q35_init_depth = getattr(args, "init_depth_from", None)
    if base_arch != "qwen3_5" and (q35_dpt_taps != "llm" or q35_fuse != "none" or q35_warm
                                   or q35_init_depth):
        raise SystemExit("--dpt_taps / --dpt_llm_fuse / --depth_warmup / --init_depth_from need "
                         "USPACE_BASE_ARCH=qwen3_5")
    if q35_fuse != "none" and q35_dpt_taps != "vit":
        raise SystemExit("--dpt_llm_fuse gated needs --dpt_taps vit")
    q35_gate_init = float(getattr(args, "dpt_llm_gate_init", 0.0))
    if q35_gate_init != 0.0 and q35_fuse != "gated":
        raise SystemExit("--dpt_llm_gate_init needs --dpt_llm_fuse gated")
    if not 0.0 <= float(getattr(args, "aug_degrade", 0.0)) <= 1.0:
        raise SystemExit("--aug_degrade must be in [0, 1]")
    geo_ctx = gc_cfg_from_args(args)   # GeoContext (absent = off)
    if geo_ctx and base_arch != "qwen3_5":
        raise SystemExit("--geo_context needs USPACE_BASE_ARCH=qwen3_5")
    if q35_warm and (not args.train_depth_head or args.unfreeze_llm):
        raise SystemExit("--depth_warmup needs --train_depth_head and no --unfreeze_llm")
    if q35_init_depth and not os.path.isfile(q35_init_depth):
        raise SystemExit(f"--init_depth_from {q35_init_depth}: no such file")

    log(f"=== DDP: world_size={world_size}, rank={rank}, local_rank={local_rank} ===")
    log("=== Loading processor + model ===")
    processor = AutoProcessor.from_pretrained(base_ckpt)
    if (args.attn_impl.startswith("flash") and args.enable_stream_attn
            and (args.keyframe_stride > 1 or args.stream_intra_frame_bidirectional)):
        raise SystemExit("--attn_impl flash_attention_2 needs a trivial stream mask: --keyframe_stride 1 "
                         "and no --stream_intra_frame_bidirectional (flash attention cannot apply the overlays)")
    log(f"  attention: {args.attn_impl} (stream mask {'overlays' if args.enable_stream_attn and (args.keyframe_stride > 1 or args.stream_intra_frame_bidirectional) else 'plain causal'})")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        base_ckpt, dtype=dtype, attn_implementation=args.attn_impl,
    )
    model.config.enable_camera_head = True
    model.config.camera_loss_weight = args.camera_loss_weight
    model.config.depth_loss_weight = args.depth_loss_weight
    model.config.rec_camera_loss_weight_trans = args.weight_trans
    model.config.rec_camera_loss_weight_rot = args.weight_rot
    model.config.rec_camera_loss_weight_focal = args.weight_focal
    model.config.rec_camera_scale_loss_weight = args.scale_loss_weight
    model.config.rec_camera_scale_loss_type = args.scale_loss_type
    # Dual-stream streaming: enabling the LLM-side block-causal mask also turns on
    # the pose head's causal trunk (frame-t pose only attends frames <= t). Must be
    # set BEFORE init_camera_head_modules() which reads rec_camera_causal_attn.
    model.config.enable_stream_attn = args.enable_stream_attn
    model.config.keyframe_stride = args.keyframe_stride
    model.config.stream_intra_frame_bidirectional = args.stream_intra_frame_bidirectional
    if args.enable_stream_attn:
        model.config.rec_camera_causal_attn = True
    # Anchor mode is causal by construction (frame-t scale/pose may only use frames
    # <= t), so it always gets the causal camera trunk.
    if args.geom_norm == "anchor" and not getattr(model.config, "rec_camera_causal_attn", False):
        log("  [v10] geom_norm=anchor -> forcing rec_camera_causal_attn=True")
        model.config.rec_camera_causal_attn = True
    model.config.distill_loss_weight = 0.0  # uspace: no-distillation line
    if base_arch == "qwen3_5":
        from model.qwen35 import (DEPTHVLM_DEFAULT_CKPT, check_lora_targets, fast_kernel_status,
                                  load_depthvlm_depth_head, validate_qwen35_camera_token_id,
                                  validate_tap_layers)
        taps_env = os.environ.get("USPACE_QWEN35_DPT_TAPS")
        if taps_env:
            model.config.dpt_tap_layers = [int(x) for x in taps_env.split(",") if x.strip()]
        validate_tap_layers(model.config.dpt_tap_layers, model.config.text_config.num_hidden_layers)
        model.config.dpt_tap_norm = os.environ.get("USPACE_QWEN35_TAP_NORM", model.config.dpt_tap_norm)
        validate_qwen35_camera_token_id(model.config.camera_token_id, model.config.text_config.vocab_size)
        kern = fast_kernel_status()
        log(f"  [qwen3_5] base {base_ckpt} | camera_token_id {model.config.camera_token_id} | DPT inputs: "
            f"LLM layers {model.config.dpt_tap_layers} ({model.config.dpt_tap_norm}-normed) + last | "
            f"kernels {kern}")
        if device.type == "cuda" and not kern["fla_chunk_gated_delta_rule"]:
            log("  [qwen3_5] WARNING: no fla kernels -> torch Gated-DeltaNet fallback (~25-100x slower "
                "per linear-attention layer); set USPACE_QWEN35_PYDEPS or pip install fla-core==0.4.2")
        if args.use_lora and not check_lora_targets(args.lora_target.split(",")):
            log("  [qwen3_5] WARNING: --lora_target reaches no linear-attention module (24 of 32 layers); "
                "add in_proj_qkv,in_proj_z,out_proj")
        depth_init = os.environ.get("USPACE_QWEN35_DEPTH_INIT", DEPTHVLM_DEFAULT_CKPT)
        if depth_init and depth_init != "none":
            load_depthvlm_depth_head(model, depth_init, log)
        else:
            log("  [qwen3_5] depth_head randomly initialised (USPACE_QWEN35_DEPTH_INIT=none)")
        model.config.uspace_depth_init = depth_init
        if q35_dpt_taps != "llm":
            model.setup_dpt_taps(q35_dpt_taps, q35_fuse,
                                 merger_init=depth_init if depth_init and depth_init != "none" else None,
                                 log=log, gate_init=q35_gate_init)
        if geo_ctx:          # GeoContext: the camera_head assignment below attaches it (copies of the base ViT blocks)
            model.config.geo_context = geo_ctx
    v10_cfg = apply_v10_config(model.config, args)
    log("  [v10] config: " + " ".join(f"{k}={v}" for k, v in v10_cfg.items()))
    model.to(device, dtype)

    # ===== Heads =====
    # Construction order (camera modules, then the scale head) matches the legacy
    # code, so the legacy path consumes the same torch RNG draws.
    cam_tok, cam_proj, cam_head = init_camera_head_modules(model.config)
    model.camera_tokens = cam_tok
    model.camera_projector = cam_proj
    model.camera_head = cam_head
    if geo_ctx:
        _gcm = getattr(model.camera_head, "geo_context", None)
        if _gcm is None:
            raise SystemExit("[geo_context] camera_head.geo_context was not attached")
        log(f"  [geo_context] {model.config.geo_context} | {sum(p.numel() for p in _gcm.parameters()) / 1e6:.2f}M "
            f"params (blocks = ViT copies, zero-init output / camera injection)")
    init_sd = None
    init_vit = None          # a frozen stage-1 ViT (init / resume checkpoint with vit_train) -> its bf16 file
    if args.init_from and resume_sd is None:
        init_sd = torch.load(args.init_from, map_location="cpu", weights_only=False)
        from semantic.release_config import validate_checkpoint
        validate_checkpoint(init_sd.get("config") or {}, "init_from")
    want_scale_head = (args.scale_loss_weight > 0 or args.geom_norm == "anchor"
                       or (init_sd is not None and "camera_scale_head" in init_sd)
                       or (resume_sd is not None and "camera_scale_head" in resume_sd))
    if want_scale_head:
        # Factory (model/camera_head_wrapper.py): "linear_pool" = the legacy
        # nn.Linear(rec_embed_dim, 1); "mlp_frame" = the causal per-frame MLP.
        from model.camera_head_wrapper import init_camera_scale_head
        model.camera_scale_head = init_camera_scale_head(model.config)
    # Dtypes. The camera head and the scale head always live in fp32: the model runs
    # them in fp32 with autocast off, which needs fp32 weights.
    # Camera tokens + projector are bf16 as before unless --master_fp32 (then every
    # trainable param is cast to fp32 below). The frozen backbone stays bf16.
    head_dtype = torch.float32 if args.master_fp32 else dtype
    model.camera_tokens.data = model.camera_tokens.data.to(device, head_dtype)
    model.camera_projector.to(device, head_dtype)
    model.camera_head.to(device, torch.float32)
    if has_scale_head(model):
        model.camera_scale_head.to(device, torch.float32)

    # ===== Freezing strategy =====
    for p in model.parameters():
        p.requires_grad = False
    groups = {name: [] for name in PARAM_GROUP_ORDER}
    # OST-Bench semantic-only: geometry heads are LOADED (weights present) but
    # NOT trained. Leaving them out of `trainable` + requires_grad=False keeps them
    # off DDP's grad-expectation list, so the pure-language batch (no geometry GT,
    # heads never forward) can't deadlock the all-reduce. Only the LLM (LoRA) trains.
    geom_trainable = (args.dataset_kind != "ostbench") and not getattr(args, "freeze_geometry", False)
    if geom_trainable:
        model.camera_tokens.requires_grad = True
        groups["heads"].append(model.camera_tokens)
        for p in model.camera_projector.parameters():
            p.requires_grad = True; groups["heads"].append(p)
        for p in model.camera_head.parameters():
            p.requires_grad = True; groups["heads"].append(p)
        if has_scale_head(model):
            for p in model.camera_scale_head.parameters():
                p.requires_grad = True; groups["scale"].append(p)
        if args.train_depth_head:
            for p in model.depth_head.parameters():
                p.requires_grad = True; groups["depth"].append(p)
    if q35_warm:
        # depth warm-up: only the depth head (+ vit taps) trains; the camera / scale
        # heads still run (frozen, loss weight 0) and no LoRA adapter is created, so the LLM
        # forward builds no graph and no gradient checkpointing is needed.
        for name in ("heads", "scale"):
            for p in groups[name]:
                p.requires_grad = False
            groups[name] = []
        if args.use_lora:
            log("  [depth_warmup] --use_lora ignored: no LoRA adapter in the depth warm-up stage")
            args.use_lora = False
    if args.unfreeze_llm:
        for p in model.model.language_model.parameters():
            p.requires_grad = True; groups["lora"].append(p)
    if not geom_trainable and args.dataset_kind != "ostbench":
        log("  [freeze_geometry] geometry heads / camera tokens frozen")
    if args.use_lora:
        # Wrap ONLY the LLM with LoRA; the adapter params become the trainable
        # LLM set, heads (above) stay fully trainable. peft injects the adapter
        # in place, so model.model.language_model becomes a PeftModel.
        from peft import LoraConfig, get_peft_model
        # NOTE: no task_type. model.model.language_model is a Qwen3VLTextModel
        # (the text backbone, not a *ForCausalLM) and has no
        # prepare_inputs_for_generation; task_type="CAUSAL_LM" makes peft expect
        # that and crash. We only forward/train this submodule (generation, if
        # any, goes through the outer Qwen3VLForConditionalGeneration), so a
        # plain adapter injection is what we want.
        lconf = LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=[m.strip() for m in args.lora_target.split(",") if m.strip()],
        )
        model.model.language_model = get_peft_model(model.model.language_model, lconf)
        # peft creates the adapter in fp32 (autocast_adapter_dtype). The legacy
        # path re-casts it to bf16 with the LLM; --master_fp32 keeps it fp32.
        if args.master_fp32:
            model.model.language_model.to(device)
        else:
            model.model.language_model.to(device, dtype)
        for p in model.model.language_model.parameters():
            if p.requires_grad:
                groups["lora"].append(p)
    train_vit = bool(getattr(args, "train_vit", False))
    if train_vit:
        # --train_vit (vit_train.py): ViT + patch merger in their own group (lr --lr_vit, default 1e-5)
        from vit_train import DEFAULT_LR as VIT_DEFAULT_LR, trainable_params as vit_trainable_params
        groups[VIT_GROUP] = vit_trainable_params(model, int(getattr(args, "train_vit_from_block", 0)))
        for p in groups[VIT_GROUP]:
            p.requires_grad = True
        if q35_dpt_taps == "vit":   # the DPT ViT taps (ViT blocks 5/11/17) pass the depth gradient into the ViT
            model.model.__dict__["_uspace_vit_tap_grad"] = True
        log(f"  [train_vit] {len(groups[VIT_GROUP])} tensors / {sum(p.numel() for p in groups[VIT_GROUP]) / 1e6:.2f}M "
            f"params (group {VIT_GROUP}, ViT blocks >= {int(getattr(args, 'train_vit_from_block', 0))} + merger)"
            + (" | DPT ViT taps not detached" if q35_dpt_taps == "vit" else ""))
    if geo_ctx:
        # GeoContext lives in camera_head (save / load with it) but trains in its own two groups
        _gcm = model.camera_head.geo_context
        _blk = {id(p) for p in _gcm.blocks.parameters()}
        _all = {id(p) for p in _gcm.parameters()}
        groups["heads"] = [p for p in groups["heads"] if id(p) not in _all]
        _cam = {id(p) for p in _gcm.cam_out.parameters()} if _gcm.cam_out is not None else set()
        groups[GC_BLOCK_GROUP] = [p for p in _gcm.parameters() if id(p) in _blk]
        groups[GC_NEW_GROUP] = [p for p in _gcm.parameters() if id(p) not in _blk and id(p) not in _cam]
        groups[GC_CAM_GROUP] = [p for p in _gcm.parameters() if id(p) in _cam]
        if getattr(args, "freeze_gc", False):    # the stage-1 GC runs frozen (no gc_* groups)
            for p in _gcm.parameters():
                p.requires_grad = False
            for g in GC_GROUPS:
                groups[g] = []
            log(f"  [geo_context] --freeze_gc: {sum(p.numel() for p in _gcm.parameters()) / 1e6:.2f}M GC params frozen")
        for g in GC_GROUPS:
            for p in groups[g]:
                p.requires_grad = True
        log(f"  [geo_context] groups {GC_BLOCK_GROUP} {sum(p.numel() for p in groups[GC_BLOCK_GROUP]) / 1e6:.2f}M / "
            f"{GC_NEW_GROUP} {sum(p.numel() for p in groups[GC_NEW_GROUP]) / 1e6:.2f}M / "
            f"{GC_CAM_GROUP} {sum(p.numel() for p in groups[GC_CAM_GROUP]) / 1e6:.2f}M | LLM "
            + ("LoRA" if args.use_lora else "FROZEN (no adapter)"))
    sem_tr = None
    if getattr(args, "semantic_cfg", None):
        # semantic stream: state head (heads group) + embedding / hidden hooks + optional LoRA warm start
        from semantic.trainer_hooks import SemanticTrainer
        sem_tr = SemanticTrainer.build(args, model, processor, groups, device, log, load_lora_into,
                                       resume_dir=resume_dir)
    if getattr(args, "freeze_geometry", False):
        _sc = sem_tr.cfg
        if float(_sc.get("p_sem", 0.5)) < 1 and not ("geom_slots" in _sc and int(_sc["geom_slots"]) == 0):
            raise SystemExit("--freeze_geometry requires language-only sampling")
    group_lrs = {n: lr_for_group(args, n) for n in PARAM_GROUP_ORDER}
    extra_groups = []
    if train_vit:
        extra_groups.append(VIT_GROUP)
        group_lrs[VIT_GROUP] = float(getattr(args, "lr_vit", VIT_DEFAULT_LR))
    if geo_ctx:
        extra_groups.extend(g for g in GC_GROUPS if groups.get(g))
        group_lrs[GC_BLOCK_GROUP] = float(getattr(args, "lr_gc_blocks", GC_DEFAULT_LR_BLOCKS))
        group_lrs[GC_NEW_GROUP] = float(getattr(args, "lr_gc", lr_for_group(args, "heads")))
        group_lrs[GC_CAM_GROUP] = group_lrs[GC_NEW_GROUP]
    trainable = [p for name in PARAM_GROUP_ORDER for p in groups[name]]
    for g in extra_groups:
        trainable += list(groups[g])
    clip_groups = build_clip_groups(groups, getattr(model, "camera_tokens", None))
    for g in extra_groups:
        clip_groups[g] = [p for p in groups[g] if p.requires_grad]
    clip_max = (clip_max_norm_map(args.clip_grad_mode, args.clip_max_norms, list(clip_groups))
                if args.clip_grad_mode != "joint" else {})
    for g in extra_groups:
        if clip_max and g not in parse_clip_max_norms(args.clip_max_norms):
            clip_max[g] = MAX_GRAD_NORM if args.clip_grad_mode == "per_group" else math.inf
            log(f"[WARN] --clip_max_norms has no {g}: using {clip_max[g]:g}")
    if clip_max:
        log("  [clip] " + args.clip_grad_mode + ": " + " ".join(
            f"{k}={v:g}" for k, v in clip_max.items()))

    if args.master_fp32:
        # After heads + LoRA exist and before DDP: fp32 master weights for every
        # trainable param (pure-bf16 AdamW rounds lr*update below half an ulp to 0
        # for |w| >= 2^-6). The forward runs under bf16 autocast.
        n_cast = cast_params_to_fp32(trainable)
        log(f"  [master_fp32] cast {n_cast} trainable tensors to fp32; backbone stays bf16")
        if getattr(args, "freeze_geometry", False):
            # frozen geometry heads keep the dtype they have in a trainable run (fp32), so their forward (which
            # still runs on language batches, loss 0) is the same code path
            geo = [model.camera_tokens] + [p for m_ in (model.camera_projector, model.camera_head,
                                                        getattr(model, "camera_scale_head", None), model.depth_head)
                                           if m_ is not None for p in m_.parameters()]
            log(f"  [freeze_geometry] {cast_params_to_fp32(geo)} frozen geometry tensors cast to fp32")

    # Warm-start the heads from a stage-1 checkpoint (two-stage training): the
    # stage-1 run trains heads only; stage-2 restores them here, then jointly
    # trains LLM (LoRA) + heads. Loaded after the dtype cast, so fp32 heads stay
    # fp32. A resume restores everything from its step dir instead.
    if init_sd is not None:
        load_heads_into(model, init_sd, args.scale_head_type, log, "init_from")
        log(f"  [init_from] heads restored from {args.init_from} "
            f"(step {init_sd.get('step')}{', +depth_head' if 'depth_head' in init_sd else ''})")
        if (init_sd.get("config") or {}).get("vit_train"):
            # --train_vit: a trained-ViT checkpoint carries its ViT (+ merger) in vit_<tag>.safetensors; never continue
            # from its heads on the base ViT (whether or not this run trains the ViT)
            from vit_train import load_into as vit_load
            vf, n_vf, vf_dt = vit_load(model, args.init_from, init_sd, prefer_fp32=True)
            log(f"  [init_from] trained ViT ({n_vf} tensors, file {vf_dt}) from {vf}")
            from vit_train import resolve_file as vit_resolve
            init_vit = {"file": vit_resolve(args.init_from, init_sd), "n_tensors": n_vf, "from": args.init_from}
        if getattr(args, "init_lora_from", None):
            n_lora = load_lora_into(model.model.language_model, args.init_lora_from)
            n_have = sum(1 for n_, _ in model.model.language_model.named_parameters()
                         if ".lora_A." in n_ or ".lora_B." in n_)
            if n_lora != n_have:
                raise SystemExit(f"--init_lora_from {args.init_lora_from}: {n_lora} tensors in the file, the model "
                                 f"has {n_have} LoRA tensors")
            log(f"  [init_from] LoRA adapter ({n_lora} tensors) from {args.init_lora_from}")
    if resume_sd is not None:
        load_heads_into(model, resume_sd, args.scale_head_type, log, "resume")
        if args.use_lora:
            lora_dir = os.path.join(resume_dir, f"lora_step{resume_sd.get('step')}")
            if not os.path.isdir(lora_dir):
                lora_dir = resume_sd.get("lora_dir") or lora_dir
            n_lora = load_lora_into(model.model.language_model, lora_dir)
            log(f"  [resume] LoRA adapter ({n_lora} tensors) restored from {lora_dir}")
        if train_vit:
            from vit_train import load_into as vit_load
            vf, n_vf, vf_dt = vit_load(model, os.path.join(resume_dir, "camera_head.pt"), resume_sd, prefer_fp32=True)
            if vf_dt != "float32":
                raise SystemExit(f"[resume] train_vit: no fp32 master in {resume_dir} (only {vf}); resume from a step "
                                 f"with trainer state (--trainer_state_every cadence)")
            log(f"  [resume] ViT ({n_vf} tensors, file {vf_dt}) restored from {vf}")
        if not train_vit and (resume_sd.get("config") or {}).get("vit_train") and resume_sd.get("vit_file"):
            # the frozen stage-1 ViT recorded by the earlier run (never the base ViT under trained heads)
            from vit_train import load_into as vit_load
            vf, n_vf, vf_dt = vit_load(model, os.path.join(resume_dir, "camera_head.pt"), resume_sd)
            init_vit = {"file": vf, "n_tensors": n_vf, "from": (resume_sd.get("config") or {}).get("vit_train", {})
                        .get("from")}
            log(f"  [resume] frozen ViT ({n_vf} tensors, {vf_dt}) from {vf}")
        log(f"  [resume] heads restored from {resume_dir} (step {resume_sd.get('step')})")
    if q35_init_depth and resume_sd is None:
        dsd = torch.load(q35_init_depth, map_location="cpu", weights_only=False)
        if "depth_head" not in dsd:
            raise SystemExit(f"--init_depth_from {q35_init_depth} has no depth_head")
        src = dsd.get("config") or {}
        for k, mine in (("dpt_taps", q35_dpt_taps), ("dpt_llm_fuse", q35_fuse if q35_dpt_taps != "llm" else "none")):
            theirs = src.get(k) or ("llm" if k == "dpt_taps" else "none")
            if theirs != mine:
                raise SystemExit(f"--init_depth_from {q35_init_depth}: its {k}={theirs!r}, this run {mine!r}")
        sha_file = state_dict_sha256(dsd["depth_head"])
        sha_before = state_dict_sha256(model.depth_head.state_dict())
        model.depth_head.load_state_dict(dsd["depth_head"])   # strict; keeps this run's dtype
        sha_after = state_dict_sha256(model.depth_head.state_dict())
        log(f"  [init_depth_from] depth_head ({len(dsd['depth_head'])} tensors"
            f"{', incl. vit_taps' if any(k.startswith('vit_taps.') for k in dsd['depth_head']) else ''}) "
            f"restored from {q35_init_depth} (step {dsd.get('step')}): sha file {sha_file} | "
            f"live before {sha_before} -> after {sha_after} ({'MATCH' if sha_after == sha_file else 'MISMATCH'})")
        if sha_after != sha_file:
            raise SystemExit("[init_depth_from] restored depth head differs from the file")
        del dsd
    init_sd = resume_sd = None  # free the CPU copies (~1 GB with fp32 heads)

    if args.grad_checkpointing and (args.unfreeze_llm or args.use_lora or train_vit or geo_ctx):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    log(f"  trainable params: {n_train/1e6:.2f}M / {n_total/1e9:.2f}B ({100*n_train/n_total:.2f}%)")
    for name in PARAM_GROUP_ORDER:
        if groups[name]:
            dts = sorted({str(p.dtype).replace("torch.", "") for p in groups[name]})
            log(f"    group {name:5s}: {sum(p.numel() for p in groups[name])/1e6:8.2f}M "
                f"lr={lr_for_group(args, name):.3g} dtype={'/'.join(dts)}")
    for g in extra_groups:
        dts = sorted({str(p.dtype).replace("torch.", "") for p in groups[g]})
        log(f"    group {g}: {sum(p.numel() for p in groups[g])/1e6:8.2f}M "
            f"lr={group_lrs[g]:.3g} dtype={'/'.join(dts)} clip={clip_max.get(g, 'joint')}")

    if getattr(args, "fast_kernels", False):
        import fastpath
        fastpath.apply(model, log=log)
        if getattr(args, "fast_lora", False):
            fastpath.apply_fast_lora(model, log=log)

    # Wrap in DDP. Backbone is frozen, so most params get no grad -> need
    # find_unused_parameters=True (otherwise DDP errors on the unused frozen ones
    # that still sit in the autograd graph via the camera-head's hidden-state read).
    if ddp:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None,
                    find_unused_parameters=not getattr(args, "ddp_no_find_unused", False))
        if getattr(args, "ddp_bf16_grads", False):
            from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
            model.register_comm_hook(None, default_hooks.bf16_compress_hook)
            log("  [ddp] gradient all-reduce in bf16 (bf16_compress_hook)")
    core = model.module if ddp else model
    q35_vit_taps = getattr(core.depth_head, "vit_taps", None) if q35_fuse == "gated" else None

    # ===== Data =====
    num_workers = args.num_workers
    if args.dataset_kind == "ostbench":
        # Semantic-only multi-turn streaming: independent dataset + collator, no
        # geometry decode. LM CE only. training loop / optimizer / DDP reused.
        from dataset_scene_recon import OSTBenchDataset, OSTBenchCollator
        if not args.ostbench_json or not args.ostbench_img_root:
            raise SystemExit("--dataset_kind ostbench requires --ostbench_json and "
                             "--ostbench_img_root")
        if not (args.use_lora or args.unfreeze_llm):
            raise SystemExit("--dataset_kind ostbench trains the LLM only; pass "
                             "--use_lora (recommended) or --unfreeze_llm")
        ds = OSTBenchDataset(
            args.ostbench_json, args.ostbench_img_root,
            max_turns=args.ostbench_max_turns,
        )
        collator = OSTBenchCollator(processor, max_pixels=args.max_pixels)
        log(f"  [ostbench] {len(ds)} scans | max_turns={args.ostbench_max_turns}")
        data_files = [args.ostbench_json]
    else:
        from dataset_scene_recon import SceneReconDataset, SceneReconCollator
        jsonl_paths = [p.strip() for p in args.jsonl.split(",") if p.strip()]
        data_files = jsonl_paths
        # --frames is nargs="+": collapse a single value to int (fixed-frame mode),
        # keep a list of >=2 as variable-frame candidates.
        _fr = effective_frames(args)        # = args.frames unless --frames_range
        frames_arg = _fr[0] if len(_fr) == 1 else _fr
        if args.sample_manifest and len(_fr) > 1 and (hasattr(args, "frames_range") or
                                                     getattr(args, "frames_sync_step", False)):
            log(f"[WARN] ********** --sample_manifest DISABLES variable frames: --frames_range / --frames_sync_step "
                f"are ignored, every window uses the manifest's indices (window size {min(_fr)} where none) "
                f"**********")
        ds = SceneReconDataset(
            jsonl_paths if len(jsonl_paths) > 1 else jsonl_paths[0],
            frames=frames_arg,
            min_interval=args.min_interval, max_interval=args.max_interval,
            sample_manifest=args.sample_manifest,
            sampling_profile=args.sampling_profile,
            source_sampling=source_sampling,
            pad_short=args.pad_short,
            geom_norm=args.geom_norm,
            anchor_stat=args.anchor_stat,
            anchor_max_range_m=args.anchor_max_range_m,
            anchor_min_valid=args.anchor_min_valid,
            # anchor mode: redraw windows whose first frame has too little valid
            # depth for sigma0 (<= 3 tries) before the collator's fallback.
            require_anchor_depth=(args.geom_norm == "anchor"),
            **({"aug_degrade": float(args.aug_degrade)}               # --aug_degrade (absent = off)
               if float(getattr(args, "aug_degrade", 0.0)) > 0 else {}),
            **({"lazy_records": True} if getattr(args, "lazy_records", False) else {}),
        )
        if getattr(args, "exact_window", False):
            no_pad = bool(getattr(args, "window_no_pad", False))
            install_exact_window(ds, pad=not no_pad)
            if no_pad:
                log("  [frames] --exact_window --window_no_pad: n is an upper bound (covis / sparse draw min(n, "
                    "available)); a shorter window is fed as is, no repeated frames")
            else:
                log("  [frames] --exact_window: every sample has exactly its step's window size n (covis / sparse "
                    "draw n; a shorter window repeats random frames of it, copies next to their originals; VGGT-style)")
        collator = SceneReconCollator(
            processor, camera_token_id=core.config.camera_token_id, with_text_reply=False,
            max_pixels=args.max_pixels, teacher_provider=None,
            geom_norm=args.geom_norm,
            anchor_stat=args.anchor_stat,
            anchor_max_range_m=args.anchor_max_range_m,
            anchor_min_valid=args.anchor_min_valid,
            **({"video_rep2": True} if getattr(args, "geom_video_rep2", False) else {}),
        )
    if sem_tr is not None:
        if args.dataset_kind != "scene_recon":
            raise SystemExit("--semantic_cfg mixes into the scene_recon geometry windows (--dataset_kind scene_recon)")
        ds, collator = sem_tr.wrap_data(ds, collator)
    # Seeded per-epoch shuffle (seed 0 = the legacy DistributedSampler default). Also
    # used on a single GPU so a resume can skip the batches its epoch already used.
    budget_sampler = False
    if hasattr(args, "sem_mix_schedule"):
        # one-stage dynamic geometry / language ratio (ScheduledMixBatchSampler docstring); it batches itself
        sampler = build_scheduled_mix_sampler(args, ds, sem_tr, world_size, rank, log)
        budget_sampler = True
    elif hasattr(args, "frames_budget"):
        # token-budget batching: k(n) samples per rank in a step of window size n (TokenBudgetBatchSampler docstring)
        sampler = TokenBudgetBatchSampler(
            ResumableDistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed),
            frame_choices=effective_frames(args), budget=args.frames_budget,
            max_bs=getattr(args, "frames_budget_max_bs", None),
            per_rank=getattr(args, "frames_budget_per_rank", False),
            k_table=(parse_k_table(args.frames_budget_k_table, effective_frames(args))
                     if hasattr(args, "frames_budget_k_table") else None),
            pow2=getattr(args, "frames_pow2", False),
            pow2_mass=(parse_pow2_mass(args.frames_pow2_mass, effective_frames(args))
                       if hasattr(args, "frames_pow2_mass") else None))
        budget_sampler = True
        if sampler.pow2:
            _m = sampler.pow2_mass or pow2_mass(sampler.frame_choices)
            log(f"  [frames] --frames_pow2: window sizes " + " ".join(f"{n}:{c}" for n, c in sorted(_m.items()))
                + f" (/{sum(_m.values())}); k = {sampler.budget} // n -> every rank-step = {sampler.budget} frames: "
                + " ".join(f"{n}x{sampler.k_of(n)}" for n in sorted(_m)))
        _ks = [sampler.k_of(n) for n in sampler.frame_choices]
        _rule = ("--frames_budget_k_table" + (f" capped at {sampler.max_bs}" if sampler.max_bs else "")
                 if sampler.k_table is not None else f"clamp({sampler.budget} // n, 1, {sampler.max_bs or '-'})")
        log(f"  [frames] {'per-rank (each rank its own, VGGT-style)' if sampler.per_rank else 'step-synchronised'} "
            f"window size: uniform over {sampler.frame_choices[0]}.."
            f"{sampler.frame_choices[-1]}; token budget {sampler.budget} frames / step -> samples per rank "
            f"k(n) = {_rule}: " + " ".join(
                f"{n}:{k}" for n, k in zip(sampler.frame_choices, _ks)) + f" (mean {sum(_ks) / len(_ks):.2f})")
    elif getattr(args, "frames_sync_step", False):
        # one window size per optimizer step, equal on every rank (StepSyncFramesSampler docstring)
        sampler = StepSyncFramesSampler(ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed,
                                        frame_choices=effective_frames(args), batch_size=args.batch_size)
        log(f"  [frames] step-synchronised window size: uniform over {sampler.frame_choices[0]}.."
            f"{sampler.frame_choices[-1]} ({len(sampler.frame_choices)} values), drawn from (seed, global step)")
    else:
        sampler = ResumableDistributedSampler(ds, num_replicas=world_size, rank=rank,
                                              shuffle=True, seed=args.seed)
    # DataLoader tuning for the VGGT-style indices (Co3D/TartanAir/BlendedMVS read
    # + decode original files at runtime over network storage). With batch_size=1 and a
    # frozen backbone, each step's GPU compute is short, so the per-step cost is
    # dominated by reading + decoding `frames` images per sample. The default
    # (prefetch_factor=2, no pinned memory, workers torn down each epoch) leaves
    # the GPU waiting on I/O. Deepen the prefetch buffer, pin memory for faster
    # H2D copies, and keep workers alive across epochs. Guard the worker-only
    # kwargs so num_workers=0 still constructs.
    loader_kwargs = dict(
        batch_size=args.batch_size, sampler=sampler, shuffle=False,
        collate_fn=collator, num_workers=num_workers, drop_last=True,
        pin_memory=(device.type == "cuda"),
    )
    if budget_sampler:   # it batches itself (k varies per step)
        for k in ("batch_size", "sampler", "shuffle", "drop_last"):
            del loader_kwargs[k]
        loader_kwargs["batch_sampler"] = sampler
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = args.prefetch_factor
        loader_kwargs["persistent_workers"] = True
        if getattr(args, "loader_worker_threads", None):
            from functools import partial
            loader_kwargs["worker_init_fn"] = partial(set_loader_worker_threads, args.loader_worker_threads)
    # Worker base seed from its own generator (independent of the arm's head-init RNG
    # draws, see the seeding note at the top of main). A resume re-seeds it with the
    # start step, so the continuation does not replay the run's first windows (the data
    # order after a resume is not bit-identical to an uninterrupted run anyway).
    loader_gen = torch.Generator()
    loader_gen.manual_seed(int(args.seed) * 1_000_003 + rank * 7919 + resume_step_hint)
    loader_kwargs["generator"] = loader_gen
    loader = DataLoader(ds, **loader_kwargs)

    steps_per_epoch = len(loader)
    if steps_per_epoch == 0:
        raise SystemExit(f"dataset of {len(ds)} items gives 0 batches of {args.batch_size} "
                         f"per rank (world_size {world_size}); nothing to train on")
    total_steps = args.steps if args.steps > 0 else int(args.epochs * steps_per_epoch)
    log(f"  dataset: {len(ds)} sequences | steps/epoch={steps_per_epoch} | total_steps={total_steps}")

    # ===== Optimizer + LR schedule =====
    param_groups = build_param_groups(groups, group_lrs)
    use_zero = bool(getattr(args, "zero1", False)) and ddp
    zero_info = {"rank": rank, "world_size": world_size} if use_zero else None
    if use_zero:
        from torch.distributed.optim import ZeroRedundancyOptimizer
        opt = ZeroRedundancyOptimizer(param_groups, optimizer_class=torch.optim.AdamW, weight_decay=0.0)
        n_loc = sum(p.numel() for g in opt.optim.param_groups for p in g["params"])
        log(f"  [zero1] ZeroRedundancyOptimizer(AdamW) over {world_size} ranks: rank 0 holds the Adam state of "
            f"{n_loc / 1e6:.2f}M of {sum(p.numel() for g in param_groups for p in g['params']) / 1e6:.2f}M params")
    else:
        if getattr(args, "zero1", False):
            log("  [zero1] single process: plain AdamW (nothing to shard)")
        if getattr(args, "fused_adamw", False):
            opt = torch.optim.AdamW(param_groups, weight_decay=0.0, fused=True)
            log("  [fused_adamw] torch.optim.AdamW(fused=True)")
        else:
            opt = torch.optim.AdamW(param_groups, weight_decay=0.0)
    trainer_state_every = int(getattr(args, "trainer_state_every", 0) or 0)
    lr_lambda = make_lr_lambda(total_steps, args.warmup_steps, args.decay_frac)
    sched_lambda = lr_lambda
    vit_delay = int(getattr(args, "vit_lr_delay_steps", 0)) if train_vit else 0
    if train_vit and (vit_delay > 0 or hasattr(args, "vit_lr_warmup_steps")):
        # --vit_lr_delay_steps / --vit_lr_warmup_steps: one lambda per param group, the vit group's = the global
        # schedule x (0 during the delay, then a linear ramp). lr 0 with AdamW (weight_decay 0) leaves the ViT
        # bit-identical; its gradients are still computed (static DDP graph) and fill the Adam moments.
        from vit_train import DEFAULT_WARMUP_AFTER_DELAY, lr_multiplier
        vit_mult = lr_multiplier(vit_delay, int(getattr(args, "vit_lr_warmup_steps",
                                                        DEFAULT_WARMUP_AFTER_DELAY if vit_delay else 0)))
        sched_lambda = [(lambda s, _m=vit_mult: lr_lambda(s) * _m(s)) if g.get("name") == VIT_GROUP else lr_lambda
                        for g in opt.param_groups]
        log(f"  [train_vit] vit lr: 0 for steps < {vit_delay}, then a linear ramp over "
            f"{int(getattr(args, 'vit_lr_warmup_steps', DEFAULT_WARMUP_AFTER_DELAY if vit_delay else 0))} steps "
            f"(x the global schedule)")
    sched = make_scheduler(opt, sched_lambda)

    start_step, epoch, step_in_epoch, skipped_steps = 0, 0, 0, 0
    if resume_dir is not None:
        ts = load_trainer_state(os.path.join(resume_dir, "trainer_state.pt"), opt, sched, sched_lambda,
                                base_lrs=group_lrs, zero=zero_info)
        if ts.get("lr_changes"):
            log("  [resume] base lr changed (this launch's flags win): " + " ".join(
                f"{k} {a:.3g}->{b:.3g}" for k, (a, b) in ts["lr_changes"].items()))
        start_step = int(ts["step"])
        epoch = int(ts.get("sampler_epoch", ts.get("epoch", 0)))
        step_in_epoch = int(ts.get("step_in_epoch", 0))
        skipped_steps = int(ts.get("skipped_steps", 0))
        if step_in_epoch >= (sampler.steps_in_epoch(epoch) if budget_sampler else steps_per_epoch):
            epoch, step_in_epoch = epoch + 1, 0
        if int(ts.get("world_size", world_size)) != world_size:
            log(f"[WARN] resume: world_size {ts.get('world_size')} -> {world_size}; the "
                f"epoch's remaining data order is only approximately kept")
        log(f"  [resume] step {start_step}/{total_steps} | epoch {epoch} (+{step_in_epoch} "
            f"batches already used) | lr " + " ".join(
                f"{g['name']}={g['lr']:.3g}" for g in opt.param_groups))
        if start_step >= total_steps:
            log(f"[WARN] resume step {start_step} >= total_steps {total_steps}; nothing to train")

    if main_proc:
        os.makedirs(args.output_dir, exist_ok=True)

    ckpt_config = checkpoint_config(core.config, args, has_scale_head(core),
                                    total_steps=total_steps)
    if sem_tr is not None:
        ckpt_config["semantic"] = sem_tr.cfg_record()
    if train_vit:   # --train_vit: every loader reads the ViT file from this record (vit_train.py)
        from vit_train import DEFAULT_WARMUP_AFTER_DELAY as _VW, FORMAT as VIT_FORMAT
        _vd = int(getattr(args, "vit_lr_delay_steps", 0))
        ckpt_config["vit_train"] = {
            "format": VIT_FORMAT, "n_tensors": len(groups[VIT_GROUP]),
            "numel": sum(p.numel() for p in groups[VIT_GROUP]), "lr": group_lrs[VIT_GROUP],
            "from_block": int(getattr(args, "train_vit_from_block", 0)),
            "lr_delay_steps": _vd, "lr_warmup_steps": int(getattr(args, "vit_lr_warmup_steps", _VW if _vd else 0)),
            "dpt_tap_grad": q35_dpt_taps == "vit",
            "files": "vit_step<N>.safetensors (bf16, eval; full model names) + vit_fp32_step<N>.safetensors "
                     "(fp32 master: resume state, pruned with trainer_state)"}
    if hasattr(args, "frames_range") or getattr(args, "frames_sync_step", False):   # only when used
        ckpt_config["frames_sampling"] = {"candidates": effective_frames(args),
                                          "frames_range": list(getattr(args, "frames_range", []) or []) or None,
                                          "sync_step": bool(getattr(args, "frames_sync_step", False))}
        if hasattr(args, "frames_budget"):
            ckpt_config["frames_sampling"].update(budget=int(args.frames_budget),
                                                  budget_max_bs=getattr(args, "frames_budget_max_bs", None),
                                                  budget_per_rank=bool(getattr(args, "frames_budget_per_rank", False)))
            if getattr(args, "frames_pow2", False):
                ckpt_config["frames_sampling"]["pow2"] = True
            if hasattr(args, "frames_pow2_mass"):
                ckpt_config["frames_sampling"]["pow2_mass"] = parse_pow2_mass(args.frames_pow2_mass,
                                                                              effective_frames(args))
        if getattr(args, "exact_window", False):
            ckpt_config["frames_sampling"]["exact_window"] = True
            if getattr(args, "window_no_pad", False):
                ckpt_config["frames_sampling"]["window_no_pad"] = True
        if hasattr(args, "frames_budget_k_table"):
            ckpt_config["frames_sampling"]["budget_k_table"] = parse_k_table(args.frames_budget_k_table,
                                                                             effective_frames(args))
    if init_vit is not None and not train_vit:
        from vit_train import FORMAT as VIT_FORMAT
        ckpt_config["vit_train"] = {"format": VIT_FORMAT, "n_tensors": int(init_vit["n_tensors"]), "frozen": True,
                                    "from": init_vit.get("from"),
                                    "files": "frozen stage-1 ViT: the recorded vit_file (camera_head.pt key)"}
    if getattr(args, "freeze_gc", False):
        ckpt_config["freeze_gc"] = True
    if getattr(args, "geom_video_rep2", False):     # every Table-1 loader feeds this format (eval_scene_recon)
        ckpt_config["geom_video_rep2"] = True

    # ===== Run record (rank 0): run_info.json + code.diff =====
    if main_proc:
        snap_env = os.environ.get("CODE_SNAPSHOT_DIR")
        extra = {
            "world_size": world_size,
            "nnodes": int(os.environ.get("NNODES", "0") or 0) or None,
            "total_steps": total_steps,
            "steps_per_epoch": steps_per_epoch,
            "dataset_size": len(ds),
            "model_config": v10_cfg,
            "param_groups": {g["name"]: {"numel": sum(p.numel() for p in g["params"]),
                                         "lr": g["initial_lr"] if "initial_lr" in g else g["lr"]}
                             for g in opt.param_groups},
            "torch_cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "resume_from": resume_dir,
            "resume_step": start_step if resume_dir else None,
        }
        try:
            info = collect_run_info(args, argv, data_files, project_root=PROJECT,
                                    git_root=USPACE_GIT_ROOT, extra=extra)
            snap = info.get("snapshot")
            if snap is None or not snap.get("running_from_snapshot"):
                if snap_env:
                    log(f"[WARN] CODE_SNAPSHOT_DIR={snap_env} but this code runs from {PROJECT}")
                diff_name = ("code.diff" if resume_dir is None
                             else f"code.resume_step{start_step}.diff")
                info["git"]["diff_file"] = diff_name
                info["git"]["diff_sha256"] = write_code_diff(
                    PROJECT, os.path.join(args.output_dir, diff_name))
            elif not snap.get("tree_verified"):
                log(f"[WARN] code snapshot {snap.get('dir')} does not match its "
                    f"SNAPSHOT_INFO.json tree hash (mismatched: {snap.get('mismatched_files')})")
            path = write_run_info(args.output_dir, info,
                                  resume_step=start_step if resume_dir else None)
            log(f"=== run record: {path} (job {info.get('job_id')}, snapshot "
                f"{(snap or {}).get('series_id')}, git {(info['git'] or {}).get('rev')}) ===")
        except Exception as exc:  # the record must never kill a training run
            log(f"[WARN] run record failed: {type(exc).__name__}: {exc}")

    # TensorBoard (rank 0 only). Written to ${TENSORBOARD_LOG_PATH:-<output_dir>}/tb
    # (a cluster's TensorBoard viewer may read TENSORBOARD_LOG_PATH on local storage),
    # and copied to <output_dir>/tb at every save + at the end so the curves stay
    # with the checkpoints. View with: tensorboard --logdir <output_dir>/tb
    tb_writer = None
    tb_dir = None
    if main_proc and args.tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
            tb_dir = args.tb_dir or os.path.join(
                os.environ.get("TENSORBOARD_LOG_PATH") or args.output_dir, "tb")
            os.makedirs(tb_dir, exist_ok=True)
            tb_writer = SummaryWriter(log_dir=tb_dir,
                                      purge_step=start_step if resume_dir else None)
            log(f"=== TensorBoard: writing scalars to {tb_dir} ===")
        except Exception as exc:
            log(f"[WARN] TensorBoard disabled ({type(exc).__name__}: {exc})")
            tb_writer = None
    tb_mirror = os.path.join(args.output_dir, "tb")

    def save_vit_weights(step, step_dir, write_state):
        """--train_vit (rank 0): bf16 eval file (always) + fp32 master (resume state). Returns the camera_head.pt
        record."""
        from vit_train import file_name as vit_name, save as vit_save
        f16 = os.path.join(step_dir, vit_name(f"step{step}"))
        vit_save(core, groups[VIT_GROUP], f16, dtype=torch.bfloat16, step=step)
        f32 = None
        if write_state:
            f32 = os.path.join(step_dir, vit_name(f"step{step}", fp32=True))
            vit_save(core, groups[VIT_GROUP], f32, dtype=None, step=step)
        return {"vit_train": True, "vit_file": f16, "vit_fp32_file": f32}

    def save_ckpt(step, final=False):
        """Every rank writes its RNG; rank 0 writes heads (+LoRA) + trainer state.
        Only rank 0 writes the large files, but ALL ranks must synchronize here: the
        save (torch.save of the heads + optimizer state + LoRA to shared storage) blocks
        rank 0 outside any collective. Without the barrier the other ranks race
        ahead into the next step's DDP collectives and wait for rank 0; if the
        storage flush exceeds the watchdog timeout the job aborts. The barrier
        makes every rank wait for the write to finish before the next
        forward/backward, and its own wait is bounded by DDP_TIMEOUT_SEC."""
        step_dir = os.path.join(args.output_dir, "checkpoints", f"step_{step}")
        os.makedirs(step_dir, exist_ok=True)
        torch.save(capture_rng_state(), os.path.join(step_dir, f"rng_rank{rank}.pt"))
        # resume state (trainer_state.pt, optimizer shards, fp32 masters): every save, or with
        # --trainer_state_every N only every N steps + the final save
        write_state = final or trainer_state_every <= 0 or step % trainer_state_every == 0
        if use_zero and write_state:      # every rank its own optimizer shard, in parallel
            save_zero_shard(step_dir, opt, rank, world_size, step)
        if main_proc:
            lora_dir = None
            extra_weights = None
            if args.use_lora:
                lora_dir = os.path.join(step_dir, f"lora_step{step}")
                core.model.language_model.save_pretrained(lora_dir)
            if train_vit:
                extra_weights = save_vit_weights(step, step_dir, write_state)
            if init_vit is not None and not train_vit:
                extra_weights = dict(vit_train=True, vit_file=init_vit["file"], vit_fp32_file=None)
            save_heads(core, os.path.join(step_dir, "camera_head.pt"), step, ckpt_config,
                       save_depth=args.train_depth_head, lora_dir=lora_dir, extra=extra_weights)
            if sem_tr is not None:
                sem_tr.save(step_dir)
            if q35_warm:
                log(f"  [depth_warmup] saved depth_head sha {state_dict_sha256(core.depth_head.state_dict())} "
                    f"(step {step})")
            if write_state:
                save_trainer_state(
                    os.path.join(step_dir, "trainer_state.pt"), opt, sched, step, epoch,
                    step_in_epoch, extra=dict({
                        "world_size": world_size, "batch_size": args.batch_size,
                        "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
                        "skipped_steps": skipped_steps, "final": final, "args": dict(vars(args)),
                    }, **(zero_meta(opt, world_size) if use_zero else {})), with_optimizer=not use_zero)
                if use_zero:   # resumable_train.sh: a step is resumable only with world_size shards
                    with open(os.path.join(step_dir, "zero1.json"), "w") as f:
                        json.dump({"world_size": world_size, "shards": ZERO_SHARD.format("<r>"), "step": step}, f)
        if ddp:
            dist.barrier()
        if main_proc:
            with open(os.path.join(step_dir, "COMPLETE"), "w") as f:
                json.dump({"step": step, "final": final, "world_size": world_size,
                           "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
            link_legacy_names(args.output_dir, step, final=final, has_lora=args.use_lora)
            if train_vit:   # vit_<tag>.safetensors next to camera_head_<tag>.pt (the loaders resolve it there)
                from vit_train import file_name as vit_name
                rel = os.path.join("checkpoints", f"step_{step}")
                for tag in [f"step{step}"] + (["final"] if final else []):
                    _replace_link(os.path.join(rel, vit_name(f"step{step}")), os.path.join(args.output_dir, vit_name(tag)))
            if tb_writer is not None:
                tb_writer.flush()
                sync_tree(tb_dir, tb_mirror)
            pruned = prune_trainer_states(args.output_dir, args.keep_last_trainer_states,
                                          parse_step_list(args.keep_trainer_states_at),
                                          stateful_only=trainer_state_every > 0)
            extra = (" (+depth_head)" if args.train_depth_head else "") + \
                (" (+lora)" if args.use_lora else "") + \
                (" (+vit)" if train_vit else "") + \
                (" (no resume state)" if not write_state else (" (+zero1 shards)" if use_zero else "")) + \
                (f" (pruned {len(pruned)} old trainer_state.pt)" if pruned else "")
            print(f"  [save] {step_dir}{extra}", flush=True)
        if ddp:
            dist.barrier()

    if resume_dir is not None:
        # Per-rank RNG (python / numpy / torch / cuda) as of the save. The DataLoader
        # workers draw their seeds from the restored torch RNG when the loader
        # iterator starts, so window sampling after a resume is reproducible from
        # the checkpoint but NOT bit-identical to an uninterrupted run (the record
        # ORDER is: the sampler skips the batches this epoch already used). With
        # num_workers=0 (windows drawn in this process) the continuation is exact.
        rng_path = os.path.join(resume_dir, f"rng_rank{rank}.pt")
        if os.path.isfile(rng_path):
            restore_rng_state(torch.load(rng_path, map_location="cpu", weights_only=False))
        else:
            print(f"[WARN] rank {rank}: no {rng_path}; reseeding with seed+rank+step",
                  flush=True)
            torch.manual_seed(args.seed + rank + start_step)
            random.seed(args.seed + rank + start_step)
            np.random.seed((args.seed + rank + start_step) % (2 ** 32))

    log(f"=== Training: {total_steps} steps, lr={args.lr}, per-GPU bs={args.batch_size}, "
        f"frames={args.frames}, master_fp32={args.master_fp32} ===")
    # Copy-on-write guard: every rank holds the parsed jsonl records (~3.3x the json size), and a
    # full GC pass in a DataLoader worker writes the GC header of every container, so each of the num_workers workers
    # ends up with a private copy (observed: node memory 1.76 of 1.79 TB). Freezing the heap right before the workers
    # fork (first `iter(loader)` below; persistent workers fork once) keeps those pages shared
    # (measured: 207 -> 17 MiB per worker). Numerics unchanged; USPACE_GC_FREEZE=0 = off.
    if num_workers > 0 and os.environ.get("USPACE_GC_FREEZE", "1") != "0":
        gc.collect()
        gc.freeze()
        log(f"  [mem] gc.freeze() before the DataLoader workers fork: {gc.get_freeze_count()} objects frozen")
    model.train()
    step = start_step
    log_every = max(1, args.log_every)
    acc = StatAccumulator()
    t0 = time.time()
    t_last = time.time()
    stop_now = False
    while step < total_steps:
        sampler.set_epoch(epoch)
        if step_in_epoch > 0:
            if budget_sampler:
                sampler.skip_next_epoch_steps(step_in_epoch)
            else:
                sampler.skip_next_epoch(step_in_epoch * args.batch_size)
        for batch in loader:
            if step >= total_steps:
                break
            t_batch = time.time()
            sem_batch = batch.pop("sem", None) if sem_tr is not None else None
            if sem_tr is not None:   # joint_geo: per-frame camera-loss mask of a joint item (not a model input)
                sem_tr.begin_batch(batch)
            if sem_tr is not None:   # epoch-mode semantic corpus: which record / geometry slot this step used
                sem_tr.trace(step, batch.pop("sem_trace", None))
            batch_stats = batch_data_stats(batch)
            if budget_sampler:   # samples this step (n[... samples N] in the log line)
                batch_stats["count/samples"] = (float(len(batch["sources"])), 1)
            if hasattr(sampler, "geom_share"):   # --sem_mix_schedule: planned geometry share of this step
                batch_stats["mix/geom_share"] = (float(sampler.geom_share(step_in_epoch)), 1)
            drift_meta = (batch.get("pose_scales"), batch.get("is_metric"), batch.get("geom_ok"))
            batch = move_batch(batch, device, dtype)
            # Scene-recon batches carry no LM labels: keep the last position's logits only
            # (the full-sequence logits were ~2.5 GB at 32 frames and never used).
            fwd_kw = {} if batch.get("labels") is not None else {"logits_to_keep": 1}
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=args.master_fp32):
                out = model(**batch, **fwd_kw)
            loss = out.loss
            if sem_tr is not None:
                loss = sem_tr.add_loss(loss, sem_batch, acc, device, out=out)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            log_now = (step % log_every == 0)
            # per CLIP group (camera tokens apart from the heads) in every clip mode
            group_norms = grad_norms_by_clip_group(clip_groups) if (log_now and args.log_grad_norms
                                                                    and main_proc) else {}
            # Safety net: clip_grad_norm_ RETURNS the pre-clip total norm. If any
            # grad is NaN/Inf (e.g. a single corrupt GT pixel that slipped past the
            # loss-side filters), the norm is non-finite and opt.step() would smear
            # NaN into EVERY weight — one bad sample then permanently breaks the run
            # (all subsequent preds NaN). DDP all-reduces grads before this point, so
            # every rank sees the same norm and makes the same skip decision, staying
            # in lockstep. Skip the update on a non-finite norm instead of aborting.
            grad_norm, group_clip = clip_gradients(trainable, clip_groups, args.clip_grad_mode,
                                                   MAX_GRAD_NORM, max_norms=clip_max)
            # Guard opt.step() ONLY (do not `continue`): the loop below still needs
            # to run its step-counter increment and the rank-synchronized save_every
            # barrier, so skipping them would desync DDP ranks / stall the save. DDP
            # all-reduces grads before clipping, so every rank sees the same norm and
            # skips the SAME step in lockstep.
            finite = bool(torch.isfinite(grad_norm))
            # The isfinite() above synced with the GPU, so reading the loss terms
            # here costs no extra stall.
            if geo_ctx:
                batch_stats["_gc_last"] = core.camera_head.geo_context.last
            accumulate_step_stats(acc, out, batch_stats)
            drift = selfnorm_drift(out, *drift_meta)
            if drift is not None:
                acc.add("stat/log_sig_over_sigma0", drift[0], count=drift[1])
            del out, loss   # free the outputs before the next forward
            if finite:
                acc.add("grad/total_mean", float(grad_norm))
                opt.step()
            else:
                skipped_steps += 1
                log(f"[WARN] step {step}: non-finite grad norm ({float(grad_norm)}); "
                    f"skipping optimizer update (weights unchanged this step)")
            # The lr this step used (sched.step() below already sets the next one).
            lrs_used = {g.get("name", str(i)): g["lr"] for i, g in enumerate(opt.param_groups)}
            # The schedule follows the step counter, also on skipped updates.
            sched.step()
            t_end = time.time()
            acc.add("time/data_s", t_batch - t_last)
            acc.add("time/step_s", t_end - t_batch)
            t_last = t_end

            if log_now:
                m = acc.merge(ddp)   # collective: every rank reaches this at the same step
                if main_proc:
                    rate = (step - start_step + 1) / (time.time() - t0)
                    gn = float(grad_norm)
                    clip = (clip_coef_from_norm(gn) if not group_clip
                            else min(group_clip.values()))
                    v = {name: merged_mean(m, "loss/" + name) for name, _ in LOSS_TERMS}
                    lrs = lrs_used
                    lr_show = lrs.get("heads", next(iter(lrs.values())))
                    counts = " ".join(f"{k[6:]} {merged_sum(m, k):.0f}"
                                      for k in sorted(m) if k.startswith("count/"))
                    nonfin = sum(s for k, (s, _) in m.items() if k.startswith("nonfinite/"))
                    log(f"step {step:5d}/{total_steps} | total {v['total']:.4f} | "
                        f"depth {v['depth']:.4f} | camera {v['camera']:.4f} "
                        f"(T {v['T']:.4f} R {v['R']:.4f} FL {v['FL']:.4f} S {v['scale']:.4f} "
                        f"predS {merged_mean(m, 'stat/predS'):.3f}) | relR {v['relR']:.4f} "
                        f"relT {v['relT']:.4f} | gn {gn:.3f} clip {clip:.3f} | "
                        f"lr {lr_show:.3g} | rm {merged_mean(m, 'depth_removed_frac'):.4f} "
                        f"fb {merged_mean(m, 'fallback_rate'):.3f} | {rate:.2f} it/s"
                        + (f" | n[{counts}]" if counts else "")
                        + (f" | NONFINITE {nonfin:.0f}" if nonfin else "")
                        + (f" | skipped {skipped_steps}" if skipped_steps else ""))
                    if sem_tr is not None:
                        log(sem_tr.log_line(m, merged_mean))
                    if geo_ctx:
                        gcb = core.camera_head.geo_context
                        log(f"         gc aux {merged_mean(m, 'loss/gc_aux'):.4f} | delta/x "
                            f"{merged_mean(m, 'stat/gc_delta_ratio'):.3e} | cam inj/emb "
                            f"{merged_mean(m, 'stat/gc_cam_inject_ratio'):.3e} | |Z| "
                            f"{float(gcb.out_proj.weight.detach().norm()):.3e} | |Z_cam| "
                            f"{float(gcb.cam_out.weight.detach().norm()) if gcb.cam_out is not None else 0.0:.3e}")
                    q35_gate = {}
                    if q35_vit_taps is not None:
                        # gated fuse: is the DPT using the LLM features? (post-clip grads)
                        for i, r in enumerate(q35_vit_taps.gate_rms()):
                            q35_gate[f"stat/dpt_gate_rms_{i}"] = r
                        pg = [p.grad for p in q35_vit_taps.llm_proj.parameters() if p.grad is not None]
                        q35_gate["grad/dpt_fuse_proj"] = (float(torch.linalg.vector_norm(torch.stack(
                            [torch.linalg.vector_norm(g.float()) for g in pg]))) if pg else 0.0)
                        log(f"         dpt_gate_rms " + " ".join(
                            f"{q35_gate[f'stat/dpt_gate_rms_{i}']:.3e}" for i in range(3))
                            + f" | proj grad {q35_gate['grad/dpt_fuse_proj']:.3e}")

                    if tb_writer is not None:
                        # NaN = that term was inactive in the window; skip so the
                        # curve stays clean instead of gapping.
                        scalars = {f"loss/{k}": x for k, x in v.items()}
                        if geo_ctx:
                            scalars["loss/gc_aux"] = merged_mean(m, "loss/gc_aux")
                        for k in m:
                            if k.startswith(("count/", "nonfinite/")):
                                scalars[k] = merged_sum(m, k)
                            elif k.startswith(("stat/", "time/")) or k in (
                                    "depth_removed_frac", "fallback_rate", "grad/total_mean"):
                                scalars[k] = merged_mean(m, k)
                        scalars.update({f"lr/{k}": x for k, x in lrs.items()})
                        scalars.update({f"grad/{k}": x for k, x in group_norms.items()})
                        scalars["grad/total"] = gn
                        scalars["clip_coef"] = clip
                        scalars.update({f"clip_coef/{k}": x for k, x in group_clip.items()})
                        scalars["throughput/it_per_s"] = rate
                        scalars.update(q35_gate)
                        scalars["train/skipped_steps"] = float(skipped_steps)
                        for name, val in scalars.items():
                            if val is not None and not math.isnan(val):
                                tb_writer.add_scalar(name, val, step)

            step += 1
            step_in_epoch += 1
            # step = optimizer steps completed; checkpoints/step_<N> holds the
            # weights after N updates and resumes at step index N.
            if args.save_every > 0 and step % args.save_every == 0 and step < total_steps:
                save_ckpt(step)
                if getattr(args, "stop_at_step", 0) and step >= args.stop_at_step:
                    stop_now = True
                    break
            if step >= total_steps:
                break  # done mid-epoch: keep epoch / step_in_epoch for the final state
        else:
            epoch += 1  # the sampler ran out: next epoch
            step_in_epoch = 0
        if stop_now:
            break

    if stop_now:
        log(f"=== --stop_at_step {args.stop_at_step}: stopped after the checkpoint of step {step} (schedule of "
            f"{total_steps} steps); no final save ===")
    elif step > start_step or resume_dir is None:
        save_ckpt(step, final=True)
    else:
        log(f"=== nothing trained after resume (step {step}); final save skipped ===")
    if tb_writer is not None:
        tb_writer.close()
        if main_proc:
            sync_tree(tb_dir, tb_mirror)
    log(f"=== Training finished ({skipped_steps} skipped updates) ===")
    if ddp:
        # All ranks have completed training and rank 0 has already persisted the
        # final checkpoint.  NCCL teardown can still raise when a previous CUDA
        # OOM has left the context in an error state (joint20 hit this after its
        # final save).  That cleanup-only failure must not turn a completed
        # training run into a failed torchrun or prevent the next shell stage.
        try:
            dist.barrier()
        except Exception as exc:
            print(f"[WARN] final DDP barrier failed after checkpoint save: {exc}", flush=True)
        try:
            dist.destroy_process_group()
        except Exception as exc:
            print(f"[WARN] DDP teardown failed after checkpoint save: {exc}", flush=True)


if __name__ == "__main__":
    main()
