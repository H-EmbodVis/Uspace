"""Frame-by-frame incremental inference for uspace (KV cache + Gated-DeltaNet recurrent state).

uspace is trained / benchmarked with ONE forward over the whole window (K=1 streaming = plain
causal attention, `keyframe_stride 1`, causal intra-frame). This module feeds the SAME token
sequence one frame at a time and reuses the LLM state of the earlier frames, so a new frame costs
ViT(new frame) + LLM(new tokens only) + heads. It is a separate inference path: no model / scoring
file is edited, nothing changes for training or the benchmarks.

Token layout (SceneReconCollator, both bases):
    <|im_start|>user\\n  [<|vision_start|> <|image_pad|> x n_t <|vision_end|> <camera>]  x T   <prompt> ...
The prompt / generation-prompt text comes AFTER all frames, so under the causal mask it never
influences any frame output: chunk 0 = prefix + frame-0 block, chunk t = frame-t block.
Per chunk:
  * mrope ids = get_rope_index(chunk) + running offset (max id so far + 1): identical to the
    full-sequence ids (checked in --check); the text-position row handed to the attention
    kernels is the absolute token index (= what the full forward uses under flash attention).
  * <camera> embedding: camera_tokens[0] for frame 0, camera_tokens[1] for every later frame
    (scatter_camera_tokens counts cameras per sequence; a per-chunk call would get it wrong).
  * Full-attention layers: KV cache (HF DynamicCache / Qwen3_5DynamicCache).
  * Qwen3.5 Gated-DeltaNet layers: transformers 5.2 only continues a cached state for ONE new
    token (decode); a multi-token chunk on a non-empty cache restarts from zero state and
    overwrites the conv state. `enable_chunked_gdn` binds, on this model instance only, a
    forward that prepends the cached conv window (kernel 4) and passes the cached recurrent
    state as `initial_state` of fla's chunk_gated_delta_rule (exact continuation).
  * Qwen3-VL DeepStack: the frame's 3 ViT DeepStack features are added at its visual positions
    in LLM layers 0-2 (purely per-token, so chunk-local).
  * Heads: DPT on the frame's 4 feature maps (Qwen3-VL: 3 ViT DeepStack + LLM last; Qwen3.5: LLM
    taps (config.dpt_tap_layers, final-normed) + LLM last); camera projector + causal camera trunk
    re-run over the projected camera features of frames 0..t (S <= 90 tokens; the trunk is causal
    so rows < t are unchanged; output row t); per-frame scale MLP (mlp_frame).
  * Metric outputs (anchor ckpts, = eval_scene_recon.to_metric "causal"/"gtfree"): sig_hat =
    GT-free statistic of the frame-0 depth (frame-0 FoV rays, cap with s_0), fixed after frame 0;
    s_t = exp(clamp(log_s_t)); depth_t = pred_t / sig_hat * s_t; t_t = t_norm_t * s_t.

Library:
    from infer_incremental import load_uspace, IncrementalUspace, full_forward
    proc, model, info = load_uspace(ckpt)                   # same loader as the bench dumpers
    eng = IncrementalUspace(model, proc); eng.reset()
    for img in frames: out = eng.step(*eng.preprocess(img))   # dict, see step()
CLI (equivalence check vs the one-forward path, + ATE/RPE with the harness evo scorer):
    python3 scene_recon/infer_incremental.py --ckpt <camera_head.pt> --check \\
        --datasets tum,sintel --limit_seqs 3 --frames 32 --out <json>

Code root: the model / eval code is imported from --code_root (default: env USPACE_INCR_CODE_ROOT,
else this repository).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import os.path as osp
import sys
import time
import types

HERE = osp.dirname(osp.abspath(__file__))
USPACE_ROOT = osp.abspath(osp.join(HERE, ".."))
DEFAULT_CODE_ROOT = USPACE_ROOT
# G2VLM evaluation harness (eval/geometry/install_harness.sh); only the --check CLI reads benchmark data from it
DEFAULT_RECONS = os.environ.get("G2VLM_RECONS_ROOT", osp.join(USPACE_ROOT, "third_party", "G2VLM", "eval_code", "recons"))
QWEN35_BASE = "Qwen/Qwen3.5-4B"


# ------------------------------------------------------------------------------------------
# loading (= scene_recon/run_qwen35.py + eval_scene_recon.load_model, without editing them)
# ------------------------------------------------------------------------------------------
def setup_code_root(code_root=None):
    root = osp.abspath(code_root or os.environ.get("USPACE_INCR_CODE_ROOT") or DEFAULT_CODE_ROOT)
    for p in (osp.join(root, "scene_recon", "bench"), osp.join(root, "scene_recon"), root):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    return root


def _ckpt_config(ckpt):
    import torch
    sd = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    return dict((sd.get("config") or {}) if isinstance(sd, dict) else {})


def load_uspace(ckpt, code_root=None, attn_impl=None):
    """(processor, model, info) loaded exactly like the bench dumpers (eval_scene_recon.load_model:
    LoRA unmerged + fp32 heads for master_fp32 ckpts; Qwen3.5 ckpts through the run_qwen35 class
    swap with the checkpoint's DPT taps)."""
    root = setup_code_root(code_root)
    ck = _ckpt_config(ckpt)
    arch = ck.get("base_arch") or "qwen3_vl"
    if attn_impl:
        os.environ["USPACE_ATTN_IMPL"] = attn_impl
    os.environ.setdefault("SCENE_RECON_IMAGE_RESAMPLE", "bicubic")   # = the benchmark setting
    os.environ.setdefault("SCENE_RECON_DEPTH_INTERP", "bilinear")
    if arch == "qwen3_5":
        os.environ["USPACE_BASE_ARCH"] = "qwen3_5"
        os.environ.setdefault("USPACE_BASE_CKPT", ck.get("base_ckpt") or QWEN35_BASE)
        import model as model_pkg
        from model.qwen35 import UspaceQwen35ForConditionalGeneration, fast_kernel_status
        taps = list(ck.get("dpt_tap_layers") or []) or None
        tap_norm = ck.get("dpt_tap_norm")

        class UspaceQwen35Eval(UspaceQwen35ForConditionalGeneration):
            @classmethod
            def from_pretrained(cls, *a, **k):
                m = super().from_pretrained(*a, **k)
                if taps:
                    m.config.dpt_tap_layers = taps
                if tap_norm:
                    m.config.dpt_tap_norm = tap_norm
                print(f"[incr] Qwen3.5 backbone | DPT taps {m.config.dpt_tap_layers} "
                      f"({m.config.dpt_tap_norm}) | kernels {fast_kernel_status()}", flush=True)
                return m

        UspaceQwen35Eval.__name__ = "UspaceQwen35ForConditionalGeneration"
        model_pkg.Qwen3VLForConditionalGeneration = UspaceQwen35Eval
    from eval_scene_recon import load_model
    proc, model, _ = load_model(ckpt)
    if getattr(model.config, "geom_video_rep2", False):
        raise SystemExit(f"{ckpt}: rep2 geometry checkpoint (ckpt config geom_video_rep2); the incremental path feeds "
                         f"per-frame images and is not implemented for the GeoVR video format")
    if ck.get("vit_train") and not (getattr(model, "uspace_load", None) or {}).get("vit_train"):
        raise SystemExit(f"{ckpt}: trained-ViT checkpoint (vit_train), but the loader of code root {root} does not load "
                         f"the ViT file (use a loader with trained ViT support)")
    info = {"arch": arch, "code_root": root, "attn_impl": model.config._attn_implementation,
            "load": getattr(model, "uspace_load", None), "ckpt": osp.abspath(ckpt)}
    return proc, model, info


# ------------------------------------------------------------------------------------------
# Gated-DeltaNet: chunked continuation of the cached state (instance-level patch)
# ------------------------------------------------------------------------------------------
def _gdn_forward_chunked(self, hidden_states, cache_params=None, cache_position=None, attention_mask=None):
    """Qwen3_5GatedDeltaNet.forward that CONTINUES the cached conv + recurrent state for a
    multi-token chunk (HF 5.2 restarts from zero state unless the chunk is one token). Without a
    cache it is the original forward. Batch 1 / no padding only (attention_mask must be None)."""
    import torch
    import torch.nn.functional as F
    if cache_params is None:
        return type(self).forward(self, hidden_states, cache_params, cache_position, attention_mask)
    if attention_mask is not None and not bool(torch.all(attention_mask == 1)):
        raise ValueError("chunked Gated-DeltaNet continuation: padding is not supported")
    B, L, _ = hidden_states.shape
    idx = self.layer_idx
    conv_state = cache_params.conv_states[idx]
    rec_state = cache_params.recurrent_states[idx]

    mixed = self.in_proj_qkv(hidden_states).transpose(1, 2)            # (B, C, L)
    z = self.in_proj_z(hidden_states).reshape(B, L, -1, self.head_v_dim)
    b = self.in_proj_b(hidden_states)
    a = self.in_proj_a(hidden_states)

    K = self.conv_kernel_size
    if conv_state is None:   # = the zero left padding of the full-sequence causal conv
        conv_state = mixed.new_zeros(B, mixed.shape[1], K)
    x = torch.cat([conv_state.to(mixed.dtype), mixed], dim=-1)          # (B, C, K + L)
    cache_params.conv_states[idx] = x[:, :, -K:].contiguous()           # last K inputs (HF layout)
    w = self.conv1d.weight                                              # (C, 1, K) depthwise
    out = F.conv1d(x, w, self.conv1d.bias, padding=0, groups=w.shape[0])   # (B, C, L + 1)
    mixed = F.silu(out[:, :, -L:]).transpose(1, 2)                      # (B, L, C)

    query, key, value = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
    query = query.reshape(B, L, -1, self.head_k_dim)
    key = key.reshape(B, L, -1, self.head_k_dim)
    value = value.reshape(B, L, -1, self.head_v_dim)
    beta = b.sigmoid()
    g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
    if self.num_v_heads // self.num_k_heads > 1:
        query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
        key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
    core, last_state = self.chunk_gated_delta_rule(
        query, key, value, g=g, beta=beta, initial_state=rec_state,
        output_final_state=True, use_qk_l2norm_in_kernel=True)
    cache_params.recurrent_states[idx] = last_state

    core = self.norm(core.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
    return self.out_proj(core.reshape(B, L, -1))


def enable_chunked_gdn(model):
    """Bind _gdn_forward_chunked to every Gated-DeltaNet module of THIS model instance."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf35
    n = 0
    for mod in model.modules():
        if isinstance(mod, hf35.Qwen3_5GatedDeltaNet):
            mod.forward = types.MethodType(_gdn_forward_chunked, mod)
            n += 1
    return n


# ------------------------------------------------------------------------------------------
# the incremental engine
# ------------------------------------------------------------------------------------------
class _Events:
    """CUDA-event stage timer (no host sync inside a step; read after the frame's sync)."""

    def __init__(self, enabled):
        import torch
        self.enabled = enabled and torch.cuda.is_available()
        self.ev = []

    def mark(self, name):
        if self.enabled:
            import torch
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            self.ev.append((name, e))

    def read(self):
        """{stage: ms} between consecutive marks (call after torch.cuda.synchronize())."""
        out = {}
        for (_, e0), (n1, e1) in zip(self.ev[:-1], self.ev[1:]):
            out[n1] = out.get(n1, 0.0) + e0.elapsed_time(e1)
        return out


class IncrementalUspace:
    """Feed frames one at a time; outputs per frame equal the one-forward uspace outputs of the
    same prefix (up to bf16 kernel numerics)."""

    def __init__(self, model, proc, max_pixels=262144, metric=True):
        import torch
        from infer_relpose_distance import build_collator
        self.torch = torch
        self.m = model
        self.cfg = model.config
        self.proc = proc
        self.collator = build_collator(proc, model, max_pixels)   # sets the image-processor budget
        self.ip = proc.image_processor
        self.dev = next(model.parameters()).device
        self.arch = "qwen3_5" if getattr(self.cfg, "uspace_base_arch", None) == "qwen3_5" else "qwen3_vl"
        self.ids = {
            "img": int(self.cfg.image_token_id), "vs": int(self.cfg.vision_start_token_id),
            "ve": int(self.cfg.vision_end_token_id), "cam": int(self.cfg.camera_token_id)}
        self.merge = int(self.cfg.vision_config.spatial_merge_size)
        self.eff_patch = int(self.cfg.vision_config.patch_size) * self.merge
        self.metric = metric and getattr(self.cfg, "geom_norm", "traj") == "anchor"
        if getattr(self.cfg, "dpt_taps", "llm") not in (None, "llm") or hasattr(model.depth_head, "vit_taps"):
            # optional "vit" / gated DPT inputs: the frame's ViT block
            # 5/11/17 outputs would have to be captured here as well -- not implemented yet.
            raise NotImplementedError("incremental path: the optional DPT 'vit' taps are not supported yet")
        if getattr(self.cfg, "enable_stream_attn", False):
            from model.stream_mask import stream_mask_is_trivial
            if not stream_mask_is_trivial(self.cfg):
                # keyframe_stride > 1 / intra-frame bidirectional: language tokens see only keyframes
                # and frame tokens attend bidirectionally inside a frame -- not a plain causal prefix
                raise NotImplementedError("incremental path needs K=1 plain causal streaming "
                                          "(keyframe_stride 1, causal intra-frame)")
        self.prefix_ids = self._prefix_ids()
        lm = model.model.language_model
        self.lm = lm
        base = lm.get_base_model() if hasattr(lm, "get_base_model") else lm
        self.text_model = base
        self.embed = base.embed_tokens
        self.n_gdn = enable_chunked_gdn(model) if self.arch == "qwen3_5" else 0
        self._pos_cache = {}
        self.reset()

    # ---- token layout ----
    def _prefix_ids(self):
        """Token ids before the first <|vision_start|> of the collator's sequence."""
        from PIL import Image
        from infer_relpose_distance import build_item
        b = self.collator([build_item([Image.new("RGB", (64, 64))])])
        ids = b["input_ids"][0].tolist()
        return ids[: ids.index(self.ids["vs"])]

    def _chunk(self, t, grid):
        """(ids (1,L) long on device, pos3 relative (3,1,L), visual lo/hi) of frame t's chunk."""
        key = (t == 0, tuple(int(x) for x in grid[0].tolist()))
        if key not in self._pos_cache:
            torch = self.torch
            n_img = int(grid[0].prod().item()) // (self.merge ** 2)
            block = [self.ids["vs"]] + [self.ids["img"]] * n_img + [self.ids["ve"], self.ids["cam"]]
            ids = (self.prefix_ids if t == 0 else []) + block
            ids_t = torch.tensor([ids], dtype=torch.long)
            pos3, _ = self.m.model.get_rope_index(ids_t, image_grid_thw=grid.cpu())
            lo = ids.index(self.ids["vs"]) + 1
            self._pos_cache[key] = (ids_t.to(self.dev), pos3.to(self.dev), lo, lo + n_img,
                                    int(pos3.max().item()) + 1)
        return self._pos_cache[key]

    def reset(self):
        torch = self.torch
        tcfg = self.text_model.config
        if self.arch == "qwen3_5":
            from transformers.models.qwen3_5 import modeling_qwen3_5 as hf35
            self.cache = hf35.Qwen3_5DynamicCache(config=tcfg)
        else:
            from transformers import DynamicCache
            self.cache = DynamicCache(config=tcfg)
        self.t = 0
        self.n_tok = 0
        self.next_pos = 0
        self.cam_feats = []        # projected camera features (D,) per frame, fp32
        self.sig_hat = None
        self.sig_info = None
        self.pos_log = []          # absolute (4, L) position ids per chunk (for the check)
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    def preprocess(self, pil_img):
        """CPU: PIL frame -> (pixel_values, image_grid_thw), = the collator's per-image processing."""
        out = self.ip(images=[pil_img], return_tensors="pt")
        return out["pixel_values"], out["image_grid_thw"]

    # ---- one frame ----
    @property
    def state_bytes(self):
        """Bytes held by the LLM cache (KV of the full-attention layers + GDN conv/recurrent)."""
        c = self.cache
        tot = 0
        for name in ("key_cache", "value_cache", "conv_states", "recurrent_states"):
            for x in getattr(c, name, []) or []:
                if x is not None and hasattr(x, "numel"):
                    tot += x.numel() * x.element_size()
        if hasattr(c, "layers"):   # transformers 5 DynamicCache
            for lay in c.layers:
                for x in (getattr(lay, "keys", None), getattr(lay, "values", None)):
                    if x is not None and hasattr(x, "numel"):
                        tot += x.numel() * x.element_size()
        return tot

    def step(self, pixel_values, grid, events=False, keep_depth_raw=True):
        """Process one new frame. pixel_values / grid from preprocess() (CPU or device).
        Returns {"t", "depth" (h,w raw head output), "cam9" (9,), "log_s", "s", "sig_hat",
        "depth_metric" (h,w), "t_metric" (3,), "n_tok", "stages_ms" (if events)}."""
        torch = self.torch
        m, cfg = self.m, self.cfg
        ev = _Events(events)
        ev.mark("start")
        t = self.t
        grid_c = grid.cpu() if grid.device.type != "cpu" else grid
        ids, pos_rel, lo, hi, span = self._chunk(t, grid_c)
        L = ids.shape[1]
        with torch.no_grad():
            # --- ViT ---
            pv = pixel_values.to(self.dev, m.model.visual.dtype, non_blocking=True)
            vis = m.model.get_image_features(pv, grid_c.to(self.dev), return_dict=True)
            img_emb = torch.cat(list(vis.pooler_output), dim=0)
            ds_vit = getattr(vis, "deepstack_features", None)
            ev.mark("vit")
            # --- embeddings: text + visual + <camera> ---
            emb = self.embed(ids)
            img_mask = ids == self.ids["img"]
            emb = emb.masked_scatter(img_mask.unsqueeze(-1).expand_as(emb), img_emb.to(emb.dtype))
            emb[0, L - 1] = m.camera_tokens[0 if t == 0 else 1].to(emb.dtype)
            pos3 = pos_rel + self.next_pos
            cache_position = torch.arange(self.n_tok, self.n_tok + L, device=self.dev)
            pos4 = torch.cat([cache_position.view(1, 1, L), pos3], dim=0)
            kw = {}
            if self.arch == "qwen3_5":
                kw = {"tap_layers": list(cfg.dpt_tap_layers), "tap_norm": getattr(cfg, "dpt_tap_norm", "final")}
            else:
                kw = {"visual_pos_masks": img_mask, "deepstack_visual_embeds": ds_vit}
            out = self.lm(input_ids=None, inputs_embeds=emb, position_ids=pos4, attention_mask=None,
                          past_key_values=self.cache, use_cache=True, cache_position=cache_position, **kw)
            h = out.last_hidden_state                                     # (1, L, C) final-normed
            ev.mark("llm")
            # --- DPT depth ---
            if self.arch == "qwen3_5":
                feats = [x[0, lo:hi] for x in out.tap_hidden_states]
            else:
                feats = list(ds_vit)          # this frame's tokens only
            feats = feats + [h[0, lo:hi]]
            ph, pw = int(grid_c[0, 1]) // self.merge, int(grid_c[0, 2]) // self.merge
            depth = m.depth_head([f.unsqueeze(0) for f in feats], ph, pw,
                                 output_size=(ph * self.eff_patch, pw * self.eff_patch)).squeeze(0)
            ev.mark("dpt")
            # --- camera + scale heads ---
            from model.modeling_qwen3_vl import _module_dtype
            with torch.autocast(device_type=self.dev.type, enabled=False):
                cs = h[0, L - 1].float()
                p = m.camera_projector(cs.to(_module_dtype(m.camera_projector)))
                self.cam_feats.append(p)
                x = torch.stack(self.cam_feats, 0)[None, :, None, :]    # (1, S, 1, D)
                pe = m.camera_head([x.float().to(_module_dtype(m.camera_head))],
                                   num_iterations=getattr(cfg, "rec_camera_num_iterations", 4))
                cam9 = pe[-1][0, -1]
                log_s = None
                sh = getattr(m, "camera_scale_head", None)
                if sh is not None:
                    log_s = sh(p.float().to(_module_dtype(sh))[None, None]).reshape(()).float()
            ev.mark("cam")
            res = {"t": t, "cam9": cam9, "log_s": log_s, "n_tok": self.n_tok + L}
            if keep_depth_raw:
                res["depth"] = depth
            if self.metric and log_s is not None:
                s = log_s.clamp(-10.0, 10.0).exp()
                if t == 0:
                    from eval_scene_recon import gtfree_sig_hat
                    fov = cam9[7:9].float().tolist()
                    self.sig_hat, self.sig_info = gtfree_sig_hat(
                        depth.float(), getattr(cfg, "anchor_stat", "median"),
                        cap=getattr(cfg, "anchor_max_range_m", None), s0=float(s), fov=fov, raynorm=None)
                res["s"] = s
                res["sig_hat"] = self.sig_hat
                res["t_metric"] = cam9[:3].float() * s
                if self.sig_hat is not None:
                    res["depth_metric"] = depth.float() / self.sig_hat * s
                ev.mark("metric")
        self.pos_log.append(pos4.detach().cpu())
        self.n_tok += L
        self.next_pos += span
        self.t += 1
        res["_events"] = ev
        return res


# ------------------------------------------------------------------------------------------
# reference: the one-forward path of the bench dumpers
# ------------------------------------------------------------------------------------------
def full_forward(model, collator, pil_imgs, metric=True):
    """One forward over all frames (= infer_relpose_distance.forward_video) -> per-frame dicts
    with the same keys as IncrementalUspace.step (metric outputs = to_metric causal / gtfree)."""
    import torch
    from eval_scene_recon import to_cuda, gtfree_sig_hat
    from infer_relpose_distance import build_item
    collated = collator([build_item(pil_imgs)])
    mi = to_cuda(collated)
    with torch.no_grad():
        out = model(**mi)
    cfg = model.config
    S = len(pil_imgs)
    cam = out.camera_pred[0].float()
    log_s = out.camera_log_scale_frames[0].float() if out.camera_log_scale_frames is not None else None
    res = []
    sig = None
    if metric and getattr(cfg, "geom_norm", "traj") == "anchor" and log_s is not None:
        s0 = float(log_s[0].clamp(-10.0, 10.0).exp())
        rn = collated.get("anchor_raynorm")
        sig, _ = gtfree_sig_hat(out.depth_pred[0].float(), getattr(cfg, "anchor_stat", "median"),
                                cap=getattr(cfg, "anchor_max_range_m", None), s0=s0,
                                fov=cam[0, 7:9].tolist(), raynorm=rn[0] if rn is not None else None)
    for t in range(S):
        r = {"t": t, "cam9": cam[t], "depth": out.depth_pred[t],
             "log_s": log_s[t] if log_s is not None else None}
        if sig is not None:
            s = log_s[t].clamp(-10.0, 10.0).exp()
            r.update(s=s, sig_hat=sig, t_metric=cam[t, :3] * s, depth_metric=out.depth_pred[t].float() / sig * s)
        res.append(r)
    pos = None
    vid = "pixel_values_videos" in collated          # rep2 geometry collator: one video per window
    gk = "video_grid_thw" if vid else "image_grid_thw"
    try:  # full-sequence mrope ids, for the position check
        pos, _ = model.model.get_rope_index(collated["input_ids"], **{gk: collated[gk]},
                                            attention_mask=collated["attention_mask"])
    except Exception:  # noqa: BLE001
        pass
    return res, {"input_ids": collated["input_ids"][0],
                 "pixel_values": collated["pixel_values_videos" if vid else "pixel_values"],
                 "image_grid_thw": collated[gk], "pos3": pos}


# ------------------------------------------------------------------------------------------
# comparison helpers
# ------------------------------------------------------------------------------------------
def _rot_deg(Ra, Rb):
    """Geodesic angle between two rotations via ||Ra - Rb||_F = 2 sqrt(2) sin(theta / 2): accurate
    for small angles (arccos((tr - 1) / 2) has a ~0.02 deg floor on fp32-decoded matrices)."""
    import numpy as np
    x = np.linalg.norm(Ra - Rb) / (2.0 * math.sqrt(2.0))
    return float(np.degrees(2.0 * np.arcsin(min(1.0, x))))


def compare_frames(ref, inc):
    """Per-frame differences between the one-forward (ref) and incremental (inc) outputs."""
    import numpy as np
    import torch
    from model.vggt_imports.pose_enc import pose_encoding_to_extri_intri
    rows = []
    for a, b in zip(ref, inc):
        r = {"t": a["t"]}
        da, db = a["depth"].float(), b["depth"].float()
        r["depth_rel_med"] = float(((da - db).abs() / da.abs().clamp_min(1e-6)).median())
        r["depth_rel_max"] = float(((da - db).abs() / da.abs().clamp_min(1e-6)).max())
        r["depth_rel_mean"] = float(((da - db).abs() / da.abs().clamp_min(1e-6)).mean())
        if "depth_metric" in a and "depth_metric" in b:
            ma, mb = a["depth_metric"], b["depth_metric"]
            r["dmetric_rel_med"] = float(((ma - mb).abs() / ma.abs().clamp_min(1e-6)).median())
        ca = a["cam9"].float()[None, None]
        cb = b["cam9"].float()[None, None]
        ea, _ = pose_encoding_to_extri_intri(ca.cpu(), image_size_hw=(512, 512))
        eb, _ = pose_encoding_to_extri_intri(cb.cpu(), image_size_hw=(512, 512))
        Ea, Eb = ea[0, 0].double().numpy(), eb[0, 0].double().numpy()
        r["rot_deg"] = _rot_deg(Ea[:, :3], Eb[:, :3])
        r["trans_abs"] = float(np.linalg.norm(Ea[:, 3] - Eb[:, 3]))
        r["trans_rel"] = r["trans_abs"] / max(float(np.linalg.norm(Ea[:, 3])), 1e-6)
        r["fov_abs"] = float((a["cam9"].float()[7:9] - b["cam9"].float()[7:9]).abs().max())
        if a.get("log_s") is not None and b.get("log_s") is not None:
            r["log_s_abs"] = abs(float(a["log_s"]) - float(b["log_s"]))
        if a.get("sig_hat") is not None and b.get("sig_hat") is not None:
            r["sig_hat_rel"] = abs(a["sig_hat"] - b["sig_hat"]) / max(abs(a["sig_hat"]), 1e-9)
        rows.append(r)
    return rows


def summarize(rows):
    import numpy as np
    keys = sorted({k for r in rows for k in r if k not in ("t", "seq")})
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows if k in r], dtype=np.float64)
        out[k] = {"median": float(np.median(v)), "max": float(v.max()), "n": int(v.size)}
    return out


def cam9_list_to_w2c(cams):
    import numpy as np
    import torch
    from infer_relpose_distance import cam9_to_w2c
    c = torch.stack([x.float().cpu() for x in cams], 0)[None]
    return cam9_to_w2c(c)


def harness_pose_metrics(recons_root, dinfo, seq, w2c, stride=1):
    """ATE / RPE-trans / RPE-rot of a (N,4,4) w2c trajectory with the harness's own evo code
    (relpose/eval_dist.py: c2w -> TUM poses -> evo Sim3-aligned metrics)."""
    import importlib.util
    import numpy as np
    import torch
    pyd = osp.join(recons_root, "pydeps")
    if pyd not in sys.path:
        sys.path.insert(0, pyd)
    spec = importlib.util.spec_from_file_location("g2vlm_evo_utils", osp.join(recons_root, "relpose", "evo_utils.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    w2c = torch.from_numpy(np.asarray(w2c, dtype=np.float64))
    rot_t = w2c[:, :3, :3].transpose(1, 2)
    c2w = torch.cat([rot_t, -rot_t @ w2c[:, :3, 3:]], dim=2)
    pred = ev.get_tum_poses(c2w)
    gt = ev.load_traj(gt_traj_file=dinfo.anno.path.format(seq=seq), traj_format=dinfo.anno.format, stride=stride)
    import tempfile
    with tempfile.TemporaryDirectory() as td:   # eval_metrics always writes a metric txt
        ate, rpe_t, rpe_r = ev.eval_metrics(pred, gt, seq=seq, filename=osp.join(td, "eval_metric.txt"),
                                            verbose=False)
    return {"ATE": float(ate), "RPE_trans": float(rpe_t), "RPE_rot": float(rpe_r)}


# ------------------------------------------------------------------------------------------
# CLI: equivalence check
# ------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--code_root", default=None)
    ap.add_argument("--attn_impl", default=None, help="sdpa (bench default) | flash_attention_2")
    ap.add_argument("--recons_root", default=DEFAULT_RECONS)
    ap.add_argument("--datasets", default="tum")
    ap.add_argument("--limit_seqs", type=int, default=3)
    ap.add_argument("--frames", type=int, default=32, help="first N frames of each sequence (0 = all)")
    ap.add_argument("--max_pixels", type=int, default=262144)
    ap.add_argument("--seqs", default="", help="comma-separated sequence names (default: all)")
    ap.add_argument("--fp32", action="store_true", help="run model + both paths in fp32 (exactness test)")
    ap.add_argument("--check", action="store_true", help="compare with the one-forward path")
    ap.add_argument("--pose_metrics", action="store_true", help="harness ATE/RPE of both paths (all frames)")
    ap.add_argument("--noise_ref", action="store_true",
                    help="with --pose_metrics: also compare the first --frames outputs of a --frames-frame "
                         "forward with those of the all-frame forward (numerical floor of the one-forward path)")
    ap.add_argument("--dump_dir", default="", help="write incremental w2c (N,4,4) .npy per seq")
    ap.add_argument("--bench_pred", default="",
                    help="<recons>/outputs/relpose_pred/<MODEL>: also score the bench's own one-forward dump")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import numpy as np
    import torch
    from PIL import Image

    proc, model, info = load_uspace(args.ckpt, args.code_root, args.attn_impl)
    if args.fp32:   # exactness test: both paths in fp32 (sdpa; the fla kernels take fp32)
        model.float()
        import eval_scene_recon as _esr
        _esr.PIXEL_DTYPE = torch.float32
        info["dtype"] = "fp32 (all modules)"
    eng = IncrementalUspace(model, proc, max_pixels=args.max_pixels)
    print(f"[incr] arch={eng.arch} attn={info['attn_impl']} GDN layers patched={eng.n_gdn} "
          f"prefix={len(eng.prefix_ids)} tokens load={info['load']}", flush=True)
    from infer_relpose_distance import load_harness_module, load_protocol, list_sequences
    rr = osp.abspath(args.recons_root)
    cwd = os.getcwd()
    os.chdir(rr)
    files_mod = load_harness_module(rr, "utils/files.py", "g2vlm_utils_files")
    data_cfg, stride = load_protocol(rr)
    report = {"info": info, "args": vars(args), "seqs": {}}
    all_rows = []
    noise_rows = []
    for ds in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        dinfo = data_cfg[ds]
        seqs = list_sequences(files_mod, dinfo, stride)
        if args.seqs:
            seqs = [x for x in seqs if x[0] in args.seqs.split(",")]
        seqs = seqs[: args.limit_seqs or None]
        for seq, files in seqs:
            nf = len(files) if not args.frames or args.pose_metrics else min(args.frames, len(files))
            imgs = [Image.open(f).convert("RGB") for f in files[:nf]]
            rec = {"frames": nf}
            # incremental
            eng.reset()
            inc = []
            t0 = time.time()
            for im in imgs:
                pv, g = eng.preprocess(im)
                r = eng.step(pv, g)
                r.pop("_events")
                inc.append(r)
            torch.cuda.synchronize()
            rec["incremental_s"] = time.time() - t0
            if args.check:
                ref, aux = full_forward(model, eng.collator, imgs)
                # token / pixel / position identity of the two paths
                ids_inc = torch.cat([eng._chunk(t, aux["image_grid_thw"][t:t + 1])[0][0].cpu()
                                     for t in range(nf)])
                ids_full = aux["input_ids"][: ids_inc.numel()]
                rec["ids_equal"] = bool(torch.equal(ids_inc, ids_full))
                pv_inc = torch.cat([eng.preprocess(im)[0] for im in imgs])
                rec["pixels_equal"] = bool(torch.equal(pv_inc.to(aux["pixel_values"].dtype), aux["pixel_values"].cpu()))
                if aux["pos3"] is not None:
                    p_inc = torch.cat([p[1:] for p in eng.pos_log], dim=-1)
                    rec["pos_equal"] = bool(torch.equal(p_inc.cpu(), aux["pos3"][:, :, : p_inc.shape[-1]].cpu()))
                rows = compare_frames(ref, inc)
                for r in rows:
                    r["seq"] = f"{ds}/{seq}"
                all_rows.extend(rows)
                rec["summary"] = summarize(rows)
                rec["per_frame"] = rows
                if args.pose_metrics:
                    rec["pose_full"] = harness_pose_metrics(rr, dinfo, seq, cam9_list_to_w2c([r["cam9"] for r in ref]), stride)
                if args.noise_ref and args.frames and args.frames < nf:
                    # numerical floor of the one-forward path itself: the first F frames of an
                    # F-frame forward vs of the nf-frame forward (identical math under the causal
                    # mask; only the kernels' sequence length differs)
                    F_ = args.frames
                    ref_short, _ = full_forward(model, eng.collator, imgs[:F_])
                    nrows = compare_frames(ref_short, ref[:F_])
                    for r in nrows:
                        r["seq"] = f"{ds}/{seq}"
                    noise_rows.extend(nrows)
                    rec["noise_summary"] = summarize(nrows)
                    rec["incr_first_F_summary"] = summarize(rows[:F_])
                    del ref_short
                del ref
            if args.pose_metrics:
                w_inc = cam9_list_to_w2c([r["cam9"] for r in inc])
                rec["pose_incremental"] = harness_pose_metrics(rr, dinfo, seq, w_inc, stride)
                bp = osp.join(args.bench_pred, ds, f"{seq.replace('/', '-')}.npy") if args.bench_pred else ""
                if bp and osp.exists(bp):   # the bench's own dump of the same checkpoint (one forward)
                    w_b = np.load(bp)
                    rec["pose_bench_dump"] = harness_pose_metrics(rr, dinfo, seq, w_b, stride)
                    rec["bench_vs_incr_max_abs_w2c"] = float(np.abs(w_b - w_inc).max())
            if args.dump_dir:
                os.makedirs(osp.join(args.dump_dir, ds), exist_ok=True)
                np.save(osp.join(args.dump_dir, ds, f"{seq.replace('/', '-')}.npy"),
                        cam9_list_to_w2c([r["cam9"] for r in inc]))
            report["seqs"][f"{ds}/{seq}"] = rec
            s = rec.get("summary", {})
            print(f"[incr] {ds}/{seq}: {nf} frames ids={rec.get('ids_equal')} px={rec.get('pixels_equal')} "
                  f"pos={rec.get('pos_equal')} "
                  + " ".join(f"{k}={v['median']:.2e}/{v['max']:.2e}" for k, v in s.items())
                  + (f" ATE full/inc={rec['pose_full']['ATE']:.4f}/{rec['pose_incremental']['ATE']:.4f}"
                     if "pose_full" in rec else ""), flush=True)
            del inc
            torch.cuda.empty_cache()
    pm = {}
    for key, rec in report["seqs"].items():
        ds = key.split("/")[0]
        for src in ("pose_full", "pose_incremental", "pose_bench_dump"):
            if src in rec:
                for met, v in rec[src].items():
                    pm.setdefault(ds, {}).setdefault(src, {}).setdefault(met, []).append(v)
    report["pose_means"] = {ds: {src: {met: float(np.mean(v)) for met, v in d2.items()} for src, d2 in d1.items()}
                            for ds, d1 in pm.items()}
    if pm:
        print("[incr] pose means:", json.dumps(report["pose_means"]))
    if noise_rows:
        report["noise_summary_all"] = summarize(noise_rows)
        F_ = args.frames
        report["incr_first_F_summary_all"] = summarize([r for r in all_rows if r["t"] < F_])
    if all_rows:
        report["summary_all"] = summarize(all_rows)
        # by frame index: does the gap grow with t?
        byt = {}
        for r in all_rows:
            byt.setdefault(r["t"], []).append(r)
        report["by_t"] = {t: {k: float(np.median([x[k] for x in v if k in x])) for k in
                              ("depth_rel_med", "rot_deg", "trans_rel", "log_s_abs") if any(k in x for x in v)}
                          for t, v in sorted(byt.items())}
    os.chdir(cwd)
    if args.out:
        os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1, default=str)
        print(f"[incr] wrote {args.out}")
    if "summary_all" in report:
        print(json.dumps(report["summary_all"], indent=1))


if __name__ == "__main__":
    main()
