"""Trained ViT + patch merger (--train_vit in train_scene_recon.py; on in the released recipe).
Active only with --train_vit or a checkpoint whose config carries "vit_train"; nothing here runs otherwise.

Trainable set = every tensor of model.model.visual (patch_embed, pos_embed, all blocks, the 2x2 patch merger and,
on the Qwen3-VL base, its DeepStack mergers); with --train_vit_from_block N the patch embedding, the position
embedding and blocks 0..N-1 stay frozen (N = #blocks: merger only). Optimizer / clip group "vit" (--lr_vit).
The optional DPT ViT taps (depth_head.vit_taps) are depth-head modules, not part of this set.

Checkpoint (next to camera_head.pt in step_<N>/, tag links <out>/vit_<tag>.safetensors like lora_<tag>):
  vit_step<N>.safetensors        every trained ViT tensor under its full model name, bf16 (eval / inference);
  vit_fp32_step<N>.safetensors   fp32 master (--master_fp32), resume only; written on the --trainer_state_every
                                 cadence and pruned with trainer_state.pt.
Names are the full model names ("model.visual.blocks.0.attn.qkv.weight"), identical in the uspace model (with or
without the LoRA-wrapped LLM) and in HF Qwen3_5ForConditionalGeneration (offline chat).

Loaders refuse a checkpoint whose ViT file is missing or whose tensor count differs from the config record: a
trained-ViT checkpoint evaluated on the base ViT would silently score the wrong model.
"""
from __future__ import annotations

import os

import torch

try:
    from semantic.weight_io import index_path, load_named, save_named
except ImportError:          # imported with scene_recon/semantic itself on sys.path
    from weight_io import index_path, load_named, save_named  # noqa: F401

GROUP = "vit"
FORMAT = "uspace_vit_v1"
RESUME_PREFIX = "vit_fp32_step"
DEFAULT_LR = 1e-5
DEFAULT_WARMUP_AFTER_DELAY = 1000


def file_name(tag, fp32=False):
    """tag = "step<N>" / "final"."""
    return f"vit_{'fp32_' if fp32 else ''}{tag}.safetensors"


def visual_of(model):
    vis = getattr(getattr(model, "model", None), "visual", None)
    if vis is None or not hasattr(vis, "blocks"):
        raise RuntimeError("vit_train: model.model.visual (with .blocks) not found")
    return vis


def trainable_params(model, from_block=0):
    """[Parameter] of the trained ViT: all of model.model.visual, minus patch_embed / pos_embed / blocks[:from_block]
    when from_block > 0 (from_block = len(blocks): mergers only)."""
    vis = visual_of(model)
    nb = len(vis.blocks)
    if not 0 <= int(from_block) <= nb:
        raise ValueError(f"--train_vit_from_block {from_block}: the ViT has {nb} blocks (0..{nb})")
    if int(from_block) == 0:
        return list(vis.parameters())
    frozen = set()
    for m in [getattr(vis, "patch_embed", None), getattr(vis, "pos_embed", None)] + list(vis.blocks[:int(from_block)]):
        if m is not None:
            frozen.update(id(p) for p in m.parameters())
    return [p for p in vis.parameters() if id(p) not in frozen]


def lr_multiplier(delay_steps=0, warmup_steps=0):
    """Extra multiplier of the vit group's lr at optimizer step s (0-based), on top of the global schedule:
    0 for s < delay, then (s - delay + 1) / warmup up to 1 (warmup 0: 1 right after the delay)."""
    d, w = max(0, int(delay_steps)), max(0, int(warmup_steps))

    def mult(s):
        if s < d:
            return 0.0
        if w > 0:
            return min(1.0, (s - d + 1) / w)
        return 1.0
    return mult


def save(model, params, path, dtype=None, step=None):
    return save_named(model, params, path, dtype=dtype, extra_meta={"step": step, "uspace_kind": FORMAT})


def resolve_file(ckpt_path, sd, fp32=False):
    """vit[_fp32]_<tag>.safetensors next to camera_head*.pt (tag "final" for camera_head_final.pt, else step<N>),
    else the path recorded in the checkpoint. fp32: None if absent; bf16: FileNotFoundError."""
    d = os.path.dirname(os.path.abspath(ckpt_path))
    tags = (["final"] if "final" in os.path.basename(ckpt_path) else []) + [f"step{sd.get('step')}"]
    for tag in tags:
        p = os.path.join(d, file_name(tag, fp32))
        for cand in (p, index_path(p)):
            if os.path.isfile(cand):
                return cand
    rec = sd.get("vit_fp32_file" if fp32 else "vit_file")
    if rec and os.path.isfile(rec):
        return rec
    if fp32:
        return None
    raise FileNotFoundError(f"vit_train checkpoint {ckpt_path}: no {file_name(tags[0])} next to it "
                            f"(recorded {rec}); refusing to evaluate the base ViT in its place")


def is_vit_train(sd):
    return bool((sd.get("config") or {}).get("vit_train"))


@torch.no_grad()
def load_into(model, ckpt_path, sd, prefer_fp32=False):
    """Trained ViT tensors of a vit_train checkpoint into `model` (strict by name, every tensor must be a ViT
    tensor; fp32 master if prefer_fp32 and present). Checks the tensor count against the config record.
    Returns (path, n, file dtype)."""
    path = (resolve_file(ckpt_path, sd, fp32=True) if prefer_fp32 else None) or resolve_file(ckpt_path, sd)
    from safetensors import safe_open
    if not path.endswith(".index.json"):
        with safe_open(path, framework="pt") as f:
            bad = [k for k in f.keys() if ".visual." not in f".{k}"]
        if bad:
            raise RuntimeError(f"vit_train: {path} holds non-ViT tensors, e.g. {bad[:2]}")
    n, dt = load_named(model, path)
    want = ((sd.get("config") or {}).get("vit_train") or {}).get("n_tensors")
    if want is not None and int(want) != n:
        raise RuntimeError(f"vit_train checkpoint {ckpt_path}: {path} has {n} tensors, config records {want}")
    return path, n, dt


def attach_for_eval(model, ckpt_path, sd):
    """Eval / inference loader: the bf16 ViT file into the model (keeps each parameter's dtype). Returns the record
    (model.uspace_load["vit_train"])."""
    path, n, dt = load_into(model, ckpt_path, sd, prefer_fp32=False)
    print(f"[load] vit_train: {n} trained ViT tensors ({dt}) from {path}", flush=True)
    return {"file": path, "tensors": n, "file_dtype": dt}
