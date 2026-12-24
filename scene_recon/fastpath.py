"""Training-only fast path (--fast_kernels). Default off: nothing here runs
unless the trainer passes the flag. Eval / bench / infer never import this module, so the eval code fingerprint
(code_stamp.SCORING_GLOBS) and every eval number stay as they are.

The trainer is host-bound (~22k kernels per step, GPU busy 20% at 4 frames / 55% at 32 frames). `apply(model)` swaps, in
place on the TRAINING model only (Qwen3.5 base):
  * Qwen3_5RMSNorm (decoder input / post-attention norms, q / k norms, final norm) -> Liger RMSNorm kernel, offset 1.0,
    gemma casting (fp32 math, one rounding to the input dtype: the math of the torch forward, fused).
  * Qwen3_5MLP -> down(Liger SiLU*mul(gate(x), up(x))); the (PEFT-wrapped) gate / up / down projections are untouched.
  * Qwen3_5GatedDeltaNet causal conv1d: the torch depthwise-conv fallback -> FLA triton causal_conv1d (FLA is the
    vendored fla 0.4.2 the GDN kernels already come from). A real causal-conv1d CUDA kernel, if installed, is kept.
  * PEFT LoRA layers: bf16 activations stay bf16 under autocast (PEFT casts x to the fp32 LoRA weight dtype before
    dropout / lora_A; autocast casts it back to bf16 for the matmul).
  * Qwen3VLForConditionalGeneration._iter_visual_frames: scans one host list per sample instead of calling
    ids[j].item() per token (~L device syncs per forward); yields the same dicts (checked against the original in
    apply()).
  * P0 (per-frame loops): Qwen3VLForConditionalGeneration._dpt_depth_maps -> one DPT forward per run of consecutive
    frames of a sample with the same token grid (B = run length; LLM visual rows gathered with one index_select, so
    the backward builds one full-size zero tensor per run instead of one per frame); the DPT head runs in
    channels_last (no NCHW<->NHWC conversion per conv); _pred_grid_depth_losses (Step 4b, log_l1) -> masked per-frame
    log-L1 over stacked frames of a sample, one host sync per sample instead of one per frame. Bound on the training
    model instance only.
  * --fast_lora (apply_fast_lora): the LoRA delta through the GEMM epilogue (see the note above
    lora_linear_forward_fast).
Numerics: the same math; per decoder layer rel. differences ~3e-3..1e-2 vs the torch path (bf16 rounding level). With lora_dropout > 0 the dropout masks differ (the RNG layout depends on the dtype).
Liger: liger-kernel 0.8.4 (`pip install liger-kernel==0.8.4`), or a separate install directory given by
USPACE_LIGER_PYDEPS that is put FIRST on sys.path (for images that ship another liger-kernel version); only its ops are
imported, no transformers monkey patching.
"""
from __future__ import annotations

import importlib
import os
import sys
import types

import torch

DEFAULT_LIGER_PYDEPS = None      # None: the installed liger-kernel
LIGER_VERSION = "0.8.4"


def _import_liger():
    p = os.environ.get("USPACE_LIGER_PYDEPS", DEFAULT_LIGER_PYDEPS)
    if not p:                                   # the installed package (pip install liger-kernel==0.8.4)
        import importlib.metadata as md
        import liger_kernel
        from liger_kernel.ops.rms_norm import LigerRMSNormFunction
        from liger_kernel.ops.swiglu import LigerSiLUMulFunction
        version = md.version("liger-kernel")
        if version != LIGER_VERSION:
            raise RuntimeError(f"fast_kernels: liger-kernel {version} installed, validated: {LIGER_VERSION} "
                               f"(pip install liger-kernel=={LIGER_VERSION}, or set USPACE_LIGER_PYDEPS)")
        return LigerRMSNormFunction, LigerSiLUMulFunction, os.path.dirname(os.path.abspath(liger_kernel.__file__))
    loaded = sys.modules.get("liger_kernel")
    if loaded is not None and not os.path.abspath(getattr(loaded, "__file__", "")).startswith(os.path.abspath(p)):
        raise RuntimeError(f"fast_kernels: liger_kernel is already imported from {loaded.__file__}, not {p}")
    if not os.path.isdir(os.path.join(p, "liger_kernel")):
        raise RuntimeError(f"fast_kernels: no liger_kernel under {p} (USPACE_LIGER_PYDEPS)")
    if p not in sys.path:
        sys.path.insert(0, p)
    importlib.invalidate_caches()
    import liger_kernel
    from liger_kernel.ops.rms_norm import LigerRMSNormFunction
    from liger_kernel.ops.swiglu import LigerSiLUMulFunction
    src = os.path.dirname(os.path.abspath(liger_kernel.__file__))
    if not src.startswith(os.path.abspath(p)):
        raise RuntimeError(f"fast_kernels: liger_kernel resolved to {src}, not {p}")
    import importlib.metadata as md
    version = md.version("liger-kernel")
    if version != LIGER_VERSION:
        raise RuntimeError(f"fast_kernels: liger-kernel {version} under {p}, validated: {LIGER_VERSION}")
    return LigerRMSNormFunction, LigerSiLUMulFunction, src


def _rms_norm_forward(self, x):
    # Qwen3_5RMSNorm: (x.float() * rsqrt(mean(x^2) + eps)) * (1 + w.float()), cast back to x.dtype
    return self._uspace_liger_rms.apply(x, self.weight, self.eps, 1.0, "gemma", False, None)


def _mlp_forward(self, x):
    return self.down_proj(self._uspace_liger_silu_mul.apply(self.gate_proj(x), self.up_proj(x)))


_FLA_CONV = None


def _fla_causal_conv1d(x, weight, bias=None, activation=None, seq_idx=None):
    """causal_conv1d_fn signature of transformers' GDN: x [B, D, T], weight [D, K] -> [B, D, T]."""
    if seq_idx is not None:
        raise NotImplementedError("fast_kernels: FLA causal conv adapter got seq_idx")
    y, _ = _FLA_CONV(x.transpose(1, 2), weight, bias, activation=activation, backend="triton")
    return y.transpose(1, 2)


# --fast_lora: the LoRA delta without the elementwise passes over the (tokens, out) activation. PEFT (0.19.1)
# computes result + lora_B(lora_A(dropout(x))) * scaling: under bf16 autocast that is one pass for "* scaling" and one
# for "+", and one more for the backward of the scaling. Here the scaling goes onto the r x out weight (scaling * B,
# a few thousand elements) and the add into the GEMM epilogue: result.baddbmm_(h, (scaling * B)^T) in place on the 3-D
# base output (2-D: addmm_), which the base linear's backward does not keep. In place on the tensor itself, not on a
# view: an in-place op on a view makes autograd rebase it (CopySlices, a full-size gradient copy in the backward), which
# made a flattened addmm_ slower than PEFT (profiled, 8448 x 2560 -> 9216 fwd+bwd GPU time: PEFT
# 4.38 ms, view addmm_ 6.03 ms, baddbmm_ 3.16 ms, same kernel count). Dropout and its RNG stream are PEFT's own. With scaling a
# power of two (alpha / r = 2 here) scaling * B is exact in bf16; the one difference is the rounding: the GEMM adds in
# fp32 and rounds once, PEFT rounds h @ B^T to bf16 before the add (bf16-ulp differences, test F8).


def lora_linear_forward_fast(self, x, *args, **kwargs):
    """--fast_lora: PEFT lora.Linear.forward for one active vanilla adapter under autocast as
    base(x).addmm_(A(dropout(x)), (scaling * B)^T); anything else goes to the PEFT forward."""
    a = self._uspace_fast_lora_adapter
    if (args or kwargs or self.disable_adapters or self.merged or list(self.active_adapters) != [a]
            or a in self.lora_variant or not torch.is_autocast_enabled() or x.dim() not in (2, 3)):
        return self._uspace_peft_forward(x, *args, **kwargs)
    result = self.base_layer(x)
    h = self.lora_A[a](self.lora_dropout[a](x)).to(result.dtype)
    w = (self.lora_B[a].weight * self.scaling[a]).to(result.dtype)
    _add_delta_(result, h, w)
    return result


def _add_delta_(y, h, w):
    """y += h @ w^T in place on y itself (3-D: baddbmm_ with w broadcast over the batch; 2-D: addmm_)."""
    if y.dim() == 3:
        y.baddbmm_(h, w.t().unsqueeze(0).expand(y.shape[0], -1, -1))
    else:
        y.addmm_(h, w.t())


def apply_fast_lora(model, log=print):
    """Apply the fast PEFT LoRA forward after disabling input casts in apply()."""
    from peft.tuners.lora.layer import Linear as LoraLinear
    n = {"peft_lora": 0}
    for mod in model.modules():
        if isinstance(mod, LoraLinear):
            if len(mod.lora_A) != 1:
                raise RuntimeError(f"fast_lora: {len(mod.lora_A)} adapters on one layer (one expected)")
            a = next(iter(mod.lora_A))
            if mod.lora_A[a].bias is not None or mod.lora_B[a].bias is not None:
                raise RuntimeError("fast_lora: LoRA bias is not supported")
            mod._uspace_fast_lora_adapter = a
            mod._uspace_peft_forward = types.MethodType(LoraLinear.forward, mod)
            mod.forward = types.MethodType(lora_linear_forward_fast, mod)
            n["peft_lora"] += 1
    if not any(n.values()):
        raise RuntimeError("fast_lora: no PEFT LoRA layer found")
    log(f"  [fast_lora] {n}")
    return n


_ORIG = {}


def dpt_depth_maps_batched(self, frames, deepstack_features, hidden_states, effective_patch):
    """Qwen3VLForConditionalGeneration._dpt_depth_maps (same outputs: one (1, H, W) map per frame, frame order) with
    one DPT forward per run of consecutive frames of a sample sharing the token grid and contiguous deepstack rows."""
    maps = [None] * len(frames)
    i = 0
    while i < len(frames):
        f0 = frames[i]
        b, ph, pw = f0["sample_idx"], f0["patch_h"], f0["patch_w"]
        j = i + 1
        while (j < len(frames) and frames[j]["sample_idx"] == b and frames[j]["patch_h"] == ph
               and frames[j]["patch_w"] == pw and frames[j]["deepstack_lo"] == frames[j - 1]["deepstack_hi"]):
            j += 1
        run = frames[i:j]
        n, N = len(run), ph * pw
        if any(f["visual_token_hi"] - f["visual_token_lo"] != N or f["deepstack_hi"] - f["deepstack_lo"] != N
               for f in run):
            maps[i:j] = _ORIG["dpt_depth_maps"](self, run, deepstack_features, hidden_states, effective_patch)
            i = j
            continue
        lo, hi = run[0]["deepstack_lo"], run[-1]["deepstack_hi"]
        ds = [t[lo:hi].reshape(n, N, t.shape[-1]) for t in deepstack_features]
        rows = torch.cat([torch.arange(f["visual_token_lo"], f["visual_token_hi"]) for f in run])
        llm = hidden_states[b].index_select(0, rows.to(hidden_states.device, non_blocking=True))
        out = self.depth_head(ds + [llm.reshape(n, N, hidden_states.shape[-1])], ph, pw,
                              output_size=(ph * effective_patch, pw * effective_patch))
        for k in range(n):
            maps[i + k] = out[k:k + 1]
        i = j
    return maps


def dpt_forward_channels_last(self, features_list, patch_h, patch_w, output_size=None):
    """DPTDepthHead.forward with the token grids viewed as channels_last maps ((B, N, C) -> (B, H, W, C) memory ->
    (B, C, H, W) logical, no copy); the convs then run NHWC end to end (the module's 4-D params are channels_last)."""
    import torch.nn.functional as F
    assert len(features_list) == 4, f"Expected 4 feature maps, got {len(features_list)}"
    out = []
    for idx, x in enumerate(features_list):
        B = x.shape[0]
        x = self.norm(x)
        x = x.reshape(B, patch_h, patch_w, x.shape[-1]).permute(0, 3, 1, 2)
        x = self.projects[idx](x)
        x = self.resize_layers[idx](x)
        out.append(x)
    fused = self._scratch_forward(out)
    if output_size is None:
        output_size = (patch_h * 32, patch_w * 32)
    fused = F.interpolate(fused, size=output_size, mode="bilinear", align_corners=True)
    return self.scratch.output_conv2(fused).squeeze(1)


def pred_grid_depth_losses_vec(self, deferred_depth, sig_hat_per_sample, frame_depth_loss, pixel_depth_labels,
                               depth_loss_type):
    """Qwen3VLForConditionalGeneration._pred_grid_depth_losses for log_l1: per sample, the deferred frames are stacked
    (grouped by GT / prediction size) and the per-frame masked mean |log(pred / sig) - log(gt)| is computed at once
    (same validity mask as _frame_depth_loss; frames without a valid pixel are dropped). Other loss types: original."""
    if depth_loss_type != "log_l1" or pixel_depth_labels is None:
        return _ORIG["pred_grid_depth_losses"](self, deferred_depth, sig_hat_per_sample, frame_depth_loss,
                                               pixel_depth_labels, depth_loss_type)
    import torch.nn.functional as F
    from model.modeling_qwen3_vl import _DEPTH_MAX_M, _warn_once
    groups = {}
    for b, fis, dmap in deferred_depth:
        if sig_hat_per_sample[b] is None:
            _warn_once("selfnorm_gtfree_missing", "anchor_selfnorm_mask='pred_grid' but a sample's "
                       "GT-free statistic is undefined (too few finite stride-2 pixels): its "
                       "depth loss is skipped.")
            continue
        if b >= len(pixel_depth_labels):
            continue
        gt = self._pick_per_frame_depth_gt(pixel_depth_labels[b], fis)
        if gt is None:
            continue
        if gt.dim() == 3:
            gt = gt.squeeze(0)
        groups.setdefault((b, tuple(gt.shape), tuple(dmap.shape[-2:])), []).append((gt, dmap))
    losses = []
    for (b, gshape, pshape), items in groups.items():
        dev = items[0][1].device
        gt = torch.stack([g.to(dev, torch.float32) for g, _ in items])
        pred = torch.cat([d.reshape(1, *d.shape[-2:]) for _, d in items]).float()
        if pshape != gshape:
            pred = F.interpolate(pred.unsqueeze(1), size=gshape, mode="bilinear", align_corners=True).squeeze(1)
        valid = (torch.isfinite(gt) & torch.isfinite(pred) & (gt > 0) & (pred > 0) & (gt < _DEPTH_MAX_M))
        one = torch.ones((), device=dev, dtype=torch.float32)
        d = (torch.log(torch.where(valid, pred, one) / sig_hat_per_sample[b]) - torch.log(torch.where(valid, gt, one))).abs()
        d = torch.where(valid, d, torch.zeros((), device=dev, dtype=d.dtype))
        cnt = valid.sum(dim=(1, 2))
        per = d.sum(dim=(1, 2)) / cnt.clamp_min(1)
        keep = cnt.tolist()
        losses.extend(per[k] for k in range(len(items)) if keep[k] > 0)
    return losses


def iter_visual_frames_fast(self, input_ids, image_grid_thw, video_grid_thw):
    """Qwen3VLForConditionalGeneration._iter_visual_frames on host lists: same control flow, same yields."""
    spatial_merge_size = self.config.vision_config.spatial_merge_size
    image_token_id = self.config.image_token_id
    video_token_id = self.config.video_token_id
    vision_start_token_id = self.config.vision_start_token_id
    vision_end_token_id = self.config.vision_end_token_id
    img_grid = image_grid_thw.tolist() if image_grid_thw is not None else None
    vid_grid = video_grid_thw.tolist() if video_grid_thw is not None else None

    img_idx = 0
    vid_idx = 0
    vid_t_used = 0
    ds_offset = 0

    B, L = input_ids.shape
    for b in range(B):
        ids = input_ids[b].tolist()
        frame_in_sample = 0
        i = 0
        while i < L:
            if ids[i] != vision_start_token_id:
                i += 1
                continue
            if i + 1 >= L:
                break
            next_t = ids[i + 1]
            if next_t == image_token_id:
                if img_grid is None or img_idx >= len(img_grid):
                    i += 1
                    continue
                t_, h_, w_ = img_grid[img_idx]
                img_idx += 1
                kind = "image"
            elif next_t == video_token_id:
                if vid_grid is None or vid_idx >= len(vid_grid):
                    i += 1
                    continue
                t_, h_, w_ = vid_grid[vid_idx]
                vid_t_used += 1
                if vid_t_used >= t_:
                    vid_idx += 1
                    vid_t_used = 0
                kind = "video"
            else:
                i += 1
                continue
            j = i + 1
            while j < L and ids[j] != vision_end_token_id:
                j += 1
            if j >= L:
                break
            visual_lo = i + 1
            visual_hi = j
            n_frame_tokens = visual_hi - visual_lo
            ds_lo = ds_offset
            ds_hi = ds_offset + n_frame_tokens
            ds_offset = ds_hi
            yield {
                "sample_idx": b,
                "frame_in_sample": frame_in_sample,
                "visual_token_lo": visual_lo,
                "visual_token_hi": visual_hi,
                "deepstack_lo": ds_lo,
                "deepstack_hi": ds_hi,
                "patch_h": h_ // spatial_merge_size,
                "patch_w": w_ // spatial_merge_size,
                "kind": kind,
            }
            frame_in_sample += 1
            i = j + 1


def synthetic_frame_batches(cfg):
    """(input_ids [B, L] cpu, image_grid_thw, video_grid_thw) cases for the equivalence check: images, a 2-slot video,
    a stray vision_start, an unknown block type, a missing grid entry and a truncated (malformed) last block."""
    s, e = cfg.vision_start_token_id, cfg.vision_end_token_id
    im, vd, txt = cfg.image_token_id, cfg.video_token_id, 11
    def block(tok, n):
        return [s] + [tok] * n + [e]
    row0 = [txt, txt] + block(im, 4) + [txt] + block(im, 6) + block(vd, 4) + block(vd, 4) + [txt]
    row1 = [txt, s, txt] + block(im, 4) + [s, 99, e] + block(im, 9) + [s] + [im] * 3
    L = max(len(row0), len(row1))
    pad = lambda r: r + [txt] * (L - len(r))
    ids = torch.tensor([pad(row0), pad(row1)])
    img = torch.tensor([[1, 4, 4], [1, 4, 6], [1, 4, 4]])          # 4 image blocks, 3 grid entries: the last is skipped
    vid = torch.tensor([[2, 4, 4]])
    return [(ids, img, vid), (ids[:1], img[:2], vid), (ids[1:], img, None), (ids[:1], None, None)]


def check_iter_visual_frames(model, orig):
    cfg = model.config
    for ids, img, vid in synthetic_frame_batches(cfg):
        a = list(orig(model, ids, img, vid))
        b = list(iter_visual_frames_fast(model, ids, img, vid))
        if a != b:
            raise RuntimeError(f"fast_kernels: _iter_visual_frames fast path differs from the original:\n{a}\n{b}")
    return True


def apply(model, log=print):
    """In place on the training model (before DDP). Returns a summary dict for the log / run record."""
    global _FLA_CONV
    import transformers.models.qwen3_5.modeling_qwen3_5 as hf35
    from fla.modules.conv.causal_conv1d import causal_conv1d
    from model.modeling_qwen3_vl import Qwen3VLForConditionalGeneration

    _FLA_CONV = causal_conv1d
    rms_fn, silu_fn, liger_src = _import_liger()
    n = {"rms_norm": 0, "swiglu": 0, "gdn_conv_fla": 0, "gdn_conv_kept": 0, "peft_cast_off": 0}
    for mod in model.modules():
        if isinstance(mod, hf35.Qwen3_5RMSNorm):
            mod._uspace_liger_rms = rms_fn
            mod.forward = types.MethodType(_rms_norm_forward, mod)
            n["rms_norm"] += 1
        elif isinstance(mod, hf35.Qwen3_5MLP):
            if mod.config.hidden_act not in ("silu", "swish"):
                raise RuntimeError(f"fast_kernels: Qwen3_5MLP act {mod.config.hidden_act!r} is not SiLU")
            mod._uspace_liger_silu_mul = silu_fn
            mod.forward = types.MethodType(_mlp_forward, mod)
            n["swiglu"] += 1
        elif isinstance(mod, hf35.Qwen3_5GatedDeltaNet):
            if mod.causal_conv1d_fn is None:
                if mod.activation not in ("silu", "swish"):
                    raise RuntimeError(f"fast_kernels: GDN conv activation {mod.activation!r}")
                mod.causal_conv1d_fn = _fla_causal_conv1d
                n["gdn_conv_fla"] += 1
            else:
                n["gdn_conv_kept"] += 1
        if hasattr(mod, "cast_input_dtype_enabled"):
            mod.cast_input_dtype_enabled = False
            n["peft_cast_off"] += 1
    if n["rms_norm"] == 0 or n["swiglu"] == 0:
        raise RuntimeError(f"fast_kernels: no Qwen3.5 RMSNorm / MLP found ({n}); Qwen3.5 base only")

    core = next((m for m in model.modules() if isinstance(m, Qwen3VLForConditionalGeneration)), None)
    if core is None:
        raise RuntimeError("fast_kernels: no Qwen3VLForConditionalGeneration inside the training model")
    from model.dpt_depth_head import DPTDepthHead
    _ORIG["dpt_depth_maps"] = Qwen3VLForConditionalGeneration.__dict__["_dpt_depth_maps"]
    _ORIG["pred_grid_depth_losses"] = Qwen3VLForConditionalGeneration.__dict__["_pred_grid_depth_losses"]
    n["dpt_batched"] = isinstance(getattr(core, "depth_head", None), DPTDepthHead)
    if n["dpt_batched"]:
        core._dpt_depth_maps = types.MethodType(dpt_depth_maps_batched, core)
        core.depth_head.to(memory_format=torch.channels_last)
        core.depth_head.forward = types.MethodType(dpt_forward_channels_last, core.depth_head)
    core._pred_grid_depth_losses = types.MethodType(pred_grid_depth_losses_vec, core)
    orig = Qwen3VLForConditionalGeneration.__dict__["_iter_visual_frames"]
    if orig is not iter_visual_frames_fast:
        check_iter_visual_frames(core, orig)
        Qwen3VLForConditionalGeneration._iter_visual_frames = iter_visual_frames_fast
    n["iter_visual_frames"] = "host-list"
    out = {"liger_kernel": LIGER_VERSION, "liger_src": liger_src, **n}
    log(f"  [fast_kernels] {out}")
    return out
