"""Uspace in the official OFFLINE protocols (VSI-Bench, MindCube-Tiny, OST-Bench multi-round chat): the whole input
is given before the question, with the benchmark's official prompts, frames and greedy decoding.

The model is run like the plain Qwen3.5 baseline (semantic/qwen35_chat.py = the spatial_eval Qwen3-VL-style chat
adapter: chat template, qwen_vl_utils frames / video pathway, sdpa, greedy, non-thinking): HF
Qwen3_5ForConditionalGeneration with the checkpoint's LoRA injected into the language model (unmerged fp32 adapter on
the bf16 base, as in training), plus the checkpoint's trained ViT, the per-frame <camera> rows of its training input
format (semantic/offline_camera.py: videos are fed as per-frame images with one <camera> per frame) and StreamLink
(semantic/offline_gc.py). The geometry heads are not used. With ckpt=None this is the plain base model.
Base weights: USPACE_BASE_CKPT, else the checkpoint config's base_ckpt, else Qwen/Qwen3.5-4B.
"""
from __future__ import annotations

import os

import torch


def lora_dir_of(ckpt):
    d = os.path.dirname(os.path.abspath(ckpt))
    sd = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    step = sd.get("step")
    cand = os.path.join(d, f"lora_step{step}")
    if os.path.isdir(cand):
        return cand, sd.get("config") or {}
    if sd.get("lora_dir") and os.path.isdir(sd["lora_dir"]):
        return sd["lora_dir"], sd.get("config") or {}
    raise FileNotFoundError(f"no LoRA dir next to {ckpt}")


def route_lora(chat, mode):
    """USPACE_LORA_ROUTE (isolation diagnostic; default unset = the usual path): the unmerged LoRA delta is applied only to the vision placeholder tokens (mode "vision": image /
    video pad ids) or to no token at all (mode "none" = the base weights through the same code path, a check that
    must reproduce the plain-model predictions). Every other token runs on the frozen base weights. The token mask
    comes from the input_ids of each top-level forward (prefill: the prompt; decoding: the new token = text)."""
    from peft.tuners.lora import LoraLayer
    cfg = chat.model.config
    vis = torch.tensor([int(cfg.image_token_id), int(cfg.video_token_id)])
    ctx = {"mask": None}

    def pre(mod, args, kwargs):
        ids = kwargs.get("input_ids")
        if ids is None and args:
            ids = args[0]
        if ids is None:
            raise RuntimeError("USPACE_LORA_ROUTE: forward without input_ids (inputs_embeds only) is not supported")
        m = torch.isin(ids, vis.to(ids.device)) if mode == "vision" else torch.zeros_like(ids, dtype=torch.bool)
        ctx["mask"] = m.unsqueeze(-1)

    def post(mod, inp, out):
        m = ctx["mask"]
        if m is None or out.shape[:-1] != m.shape[:-1]:
            raise RuntimeError(f"USPACE_LORA_ROUTE: LoRA output {tuple(out.shape)} does not match the token mask "
                               f"{None if m is None else tuple(m.shape)}")
        return out * m.to(out.dtype)

    chat.model.register_forward_pre_hook(pre, with_kwargs=True)
    n = 0
    for mod in chat.model.model.language_model.modules():
        if isinstance(mod, LoraLayer):
            for b in mod.lora_B.values():
                b.register_forward_hook(post)
                n += 1
    if n == 0:
        raise RuntimeError("USPACE_LORA_ROUTE: no LoRA layer found")
    return n


def build_uspace_offline_chat(ckpt=None, attn="sdpa", image_max_pixels=None, video_max_pixels=None,
                             video_total_pixels=None, bench=None):
    chat = _build_uspace_offline_chat(ckpt, attn=attn, image_max_pixels=image_max_pixels,
                                     video_max_pixels=video_max_pixels, video_total_pixels=video_total_pixels)
    if ckpt:   # semantic_cfg "offline_camera" / "vsi_video_as_images": inputs as in training (offline_camera.py)
        from semantic.offline_camera import attach_for_eval as _cam_attach
        _cam_attach(chat, torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True), bench=bench)
        # StreamLink checkpoints (config "geo_context"): it runs in evaluation as in training (offline_gc.py); others:
        # nothing attached
        from semantic.offline_gc import attach_for_eval as _gc_attach
        rec = _gc_attach(chat, ckpt)
        if rec is not None:
            chat.info["geo_context"] = {k: v for k, v in rec.items() if k != "stats"}
    return chat


def _build_uspace_offline_chat(ckpt=None, attn="sdpa", image_max_pixels=None, video_max_pixels=None,
                              video_total_pixels=None):
    from semantic.qwen35_chat import build_qwen35_chat
    # base weights = USPACE_BASE_CKPT, else the checkpoint's own config base_ckpt (written by the trainer), else the
    # 4B default (a 9B LoRA must not load onto the 4B base)
    base = os.environ.get("USPACE_BASE_CKPT")
    if not base and ckpt:
        base = (torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True).get("config") or {}).get("base_ckpt")
    kw = {"model_path": base} if base else {}
    print("[uspace-offline] base weights", base or "(qwen35_chat default)", flush=True)
    chat = build_qwen35_chat(attn=attn, image_max_pixels=image_max_pixels, video_max_pixels=video_max_pixels,
                             video_total_pixels=video_total_pixels, **kw)
    chat.name = "uspace_offline" if ckpt else "qwen35_4b"
    if ckpt:
        sd0 = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
        from semantic.release_config import validate_checkpoint
        validate_checkpoint(sd0.get("config") or {}, ckpt)
        if (sd0.get("config") or {}).get("lora_merged"):
            # merged full-weights release (uspace_infer.checkpoint.materialize): the LoRA and the trained ViT are
            # already in the base weights (config base_ckpt -> <release>/llm); nothing to attach
            del sd0
            chat.info.update({"model": "uspace_offline", "ckpt": os.path.abspath(ckpt), "lora_dir": None,
                              "lora_merged": True, "lora_merge": "merged full-weights release (llm/)",
                              "protocol": "official offline (same inputs as the Qwen3.5-4B baseline)"})
            print("[uspace-offline] merged full-weights checkpoint: LoRA and trained ViT already in the base "
                  "weights", flush=True)
            return chat
        del sd0
        from peft import PeftModel
        lora_dir, cfg = lora_dir_of(ckpt)
        if (cfg.get("base_arch") or "qwen3_vl") != "qwen3_5":
            raise ValueError(f"{ckpt}: offline chat supports Qwen3.5 uspace checkpoints only")
        lm = chat.model.model.language_model
        n_before = sum(1 for n, _ in lm.named_parameters() if "lora_" in n)
        chat.model.model.language_model = PeftModel.from_pretrained(lm, lora_dir, is_trainable=False)
        chat.model.eval()
        n_lora = sum(1 for n, _ in chat.model.model.language_model.named_parameters() if "lora_" in n)
        if n_before or n_lora == 0:
            raise RuntimeError(f"LoRA injection failed ({n_before} before, {n_lora} after)")
        dt = sorted({str(p.dtype) for n, p in chat.model.model.language_model.named_parameters() if "lora_" in n})
        # USPACE_OFFLINE_MERGE_LORA=1 (faster): merge the fp32 adapter into the bf16 base weights once
        # (W <- bf16(W + dW), one rounding). Default (unset / 0): unmerged, the paper setting.
        merged = os.environ.get("USPACE_OFFLINE_MERGE_LORA", "0") == "1"
        route = os.environ.get("USPACE_LORA_ROUTE", "")
        if route and (merged or route not in ("vision", "none")):
            raise ValueError(f"USPACE_LORA_ROUTE={route}: must be vision or none, with an unmerged LoRA")
        n_routed = route_lora(chat, route) if route else 0
        if merged:
            chat.model.model.language_model = chat.model.model.language_model.merge_and_unload()
            chat.model.eval()
            left = sum(1 for n, _ in chat.model.model.language_model.named_parameters() if "lora_" in n)
            if left:
                raise RuntimeError(f"LoRA merge left {left} lora tensors")
        chat.info.update({"model": "uspace_offline", "ckpt": os.path.abspath(ckpt), "lora_dir": lora_dir,
                          "lora_tensors": n_lora, "lora_dtype": dt, "lora_merged": merged,
                          "lora_merge": "bf16(W + dW) via peft merge_and_unload" if merged else None,
                          "protocol": "official offline (same inputs as the Qwen3.5-4B baseline)"})
        if route:
            chat.info.update({"lora_route": route, "lora_route_layers": n_routed,
                              "lora_route_note": "LoRA delta only on vision pad tokens" if route == "vision"
                              else "LoRA delta on no token (base model)"})
            print(f"[uspace-offline] USPACE_LORA_ROUTE={route}: {n_routed} LoRA layers routed", flush=True)
        how = "MERGED into bf16" if merged else "unmerged"
        print(f"[uspace-offline] LoRA {lora_dir}: {n_lora} tensors ({dt}), {how}", flush=True)
        if cfg.get("vit_train"):
            # S1 simple (--train_vit): the trained ViT + merger (bf16 file, same names as the uspace model)
            from vit_train import attach_for_eval as _vit_attach
            sd_v = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
            chat.info["vit_train"] = _vit_attach(chat.model, ckpt, sd_v)
            del sd_v
            chat.model.eval()
    return chat
