"""StreamLink (GeoContext) in the OFFLINE evaluation: a checkpoint trained with it (config "geo_context", weights
camera_head.geo_context.*) runs it in offline_chat exactly as in training; without it the evaluated model would not
be the trained model.

attach_for_eval(chat, ckpt) runs the checkpoint's GeoContext (model/qwen35/geo_context.py) on the ViT merger as in
training (UspaceQwen35 forward):
  * one GeoContextScope per top-level forward with vision inputs; frames per sample = <|vision_start|> count
    (geo_context.frames_per_sample: one GC frame per image, or per temporal group of a video);
  * with cfg "cam_inject" + the checkpoint's camera token id: + cam_out(c_t) on the <camera> row of frame t of the
    LLM input embeddings, after the visual scatter. The rows exist when offline_camera.attach_for_eval inserted them
    (semantic cfg "offline_camera"); without <camera> rows nothing is injected.
Hooks: forward pre / post hooks on the HF model + a pre-hook on its language model (attach AFTER the LoRA injection / merge, so the hook sits
on the final language-model module). Decode steps (no pixels) run without a scope. A checkpoint without
"geo_context" gets nothing (returns None). USPACE_GC_ABLATE (off / noinject) works as in training."""
from __future__ import annotations

import os

import torch


def attach_for_eval(chat, ckpt, sd=None, log=print):
    sd = sd if sd is not None else torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    cfg = sd.get("config") or {}
    if not cfg.get("geo_context"):
        return None
    from model.qwen35.geo_context import ABLATE_MODES, GeoContextScope, attach_geo_context, frames_per_sample
    mode = os.environ.get("USPACE_GC_ABLATE", "").strip().lower()
    if mode not in ABLATE_MODES:
        raise ValueError(f"USPACE_GC_ABLATE={mode!r}; expected one of {ABLATE_MODES}")
    m = chat.model
    m.config.geo_context = dict(cfg["geo_context"])
    holder = torch.nn.Module()
    holder.anchor = torch.nn.Parameter(torch.zeros(1, device=next(m.parameters()).device), requires_grad=False)
    gc = attach_geo_context(m, holder)
    gsd = {k[len("geo_context."):]: v for k, v in sd["camera_head"].items() if k.startswith("geo_context.")}
    gc.load_state_dict(gsd, strict=True)
    gc.eval()
    vis, lm = m.model.visual, m.model.language_model
    vs_id = int(m.config.vision_start_token_id)
    cam_id = cfg.get("camera_token_id")
    inject = bool(m.config.geo_context.get("cam_inject")) and cam_id is not None and mode != "noinject"
    stats = {"forwards": 0, "injected": 0}

    def pre(_mod, args, kw):
        vis.__dict__.pop("_uspace_gc_scope", None)
        pv, pi = kw.get("pixel_values_videos"), kw.get("pixel_values")
        if pv is None and pi is None:
            return None
        if pv is not None and pi is not None:
            raise RuntimeError("offline GC: images and videos in one forward (not supported, as in training)")
        ids = kw.get("input_ids", args[0] if args else None)
        if ids is None:
            raise RuntimeError("offline GC: a vision forward without input_ids")
        grid = kw["video_grid_thw"] if pv is not None else kw["image_grid_thw"]
        sc = GeoContextScope(gc, frames_per_sample(ids, vs_id), grid, mode)
        sc.__dict__["_ids"] = ids
        vis.__dict__["_uspace_gc_scope"] = sc
        return None

    def lm_pre(_mod, args, kw):
        sc = vis.__dict__.get("_uspace_gc_scope")
        if sc is None or not inject:
            return None
        emb, ids = kw.get("inputs_embeds"), sc.__dict__.get("_ids")
        if emb is None or tuple(emb.shape[:2]) != tuple(ids.shape):
            raise RuntimeError(f"offline GC: cannot inject (inputs_embeds {None if emb is None else tuple(emb.shape)}, "
                               f"input_ids {tuple(ids.shape)})")
        if not sc.ran:
            raise RuntimeError("offline GC: GeoContext did not run before the LLM")
        kw["inputs_embeds"] = sc.inject(emb, ids.to(emb.device), int(cam_id))
        sc.__dict__["_injected"] = True
        return args, kw

    def post(_mod, args, kw, out):
        sc = vis.__dict__.pop("_uspace_gc_scope", None)
        if sc is not None:
            if not sc.ran:
                raise RuntimeError("offline GC: GeoContext did not run on a vision forward")
            if inject and not sc.__dict__.get("_injected"):
                raise RuntimeError("offline GC: the <camera> injection did not run")
            stats["forwards"] += 1
            stats["injected"] += int(bool(sc.__dict__.get("_injected")) and
                                     "cam_inject_ratio" in (sc.stats or {}))
            if stats["forwards"] <= 2:
                st = sc.stats or {}
                log(f"[uspace-offline] GC ran: frames {sc.fps} delta_ratio "
                    f"{float(st['delta_ratio']) if 'delta_ratio' in st else float('nan'):.4g} cam_inject_ratio "
                    f"{float(st['cam_inject_ratio']) if 'cam_inject_ratio' in st else float('nan'):.4g}")
        return None

    m.register_forward_pre_hook(pre, with_kwargs=True)
    lm.register_forward_pre_hook(lm_pre, with_kwargs=True)
    m.register_forward_hook(post, with_kwargs=True)
    m.eval()
    rec = {"tensors": len(gsd), "cfg": dict(m.config.geo_context), "inject": inject,
           "camera_token_id": None if cam_id is None else int(cam_id), "ablate": mode or None, "stats": stats}
    log(f"[uspace-offline] GeoContext attached: {len(gsd)} tensors, inject {inject} (camera id {cam_id}), "
        f"ablate {mode or '-'}")
    return rec
