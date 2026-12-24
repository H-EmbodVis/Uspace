"""
Camera-head plumbing for DepthVLM (scene-level reconstruction).

Four pieces of glue between Qwen3VLForConditionalGeneration and the vendored
VGGT CameraHead in `model/vggt_imports/`:

1. `init_camera_head_modules(config)` — factory called from
   `Qwen3VLForConditionalGeneration.__init__`. Returns the three new
   trainable pieces (camera_tokens / projector / head) so the modeling
   file stays small.

2. `scatter_camera_tokens(inputs_embeds, input_ids, ...)` — replaces the
   embedding rows at every `<camera>` token position with the learnable
   per-frame query embedding. Uses the Cambrian-P 2-token scheme
   (`camera_tokens[0]` for the first frame in each sample, `camera_tokens[1]`
   for the rest). Mirrors the existing image-feature scatter in shape.

3. `gather_camera_token_states(hidden_states, input_ids, camera_token_id)`
   — collects the LLM hidden states at `<camera>` positions into a
   `(B, S_max, 1, C)` tensor that CameraHead expects, plus a per-sample
   frame count for masking.

4. `insert_camera_after_vision_end(input_ids, attention_mask, ...)` —
   token-level post-processor for what `Qwen3VLProcessor` returns. Inserts
   `camera_token_id` immediately after every `vision_end_id`, re-padding
   rows to a common length. Exposed as a free function so the auto-generated
   `processing_qwen3_vl.py` (HF modular file) stays untouched.

5. v10 metric-scale readout:
   `init_camera_scale_head(config)` factory ("linear_pool" = the legacy
   `nn.Linear(rec_embed_dim, 1)` on the frame-mean, "mlp_frame" = the per-frame
   causal `FrameScaleHead`), `camera_scale_readout` (head -> log-scale) and
   `compute_camera_scale_loss` (masked L1/L2 on log-scale).

6. `anchor_statistic(dist, mask, stat)` — the frame-0 scale statistic
   (median / mean / cell_median) used for the v10 "anchor" normalisation. The
   model applies it to its own predicted frame-0 depth for self-normalisation
   (with gradient in the training loss, detached in the depth_sig_hat output);
   it has to match the dataset's sigma0 statistic exactly (see its docstring).
   `gtfree_anchor_statistic` is the GT-free variant (stride-2 grid of the
   prediction, predicted-FoV rays, cap on the predicted metric distance) shared
   by the "pred_grid" training normaliser and the eval / bench outputs.

The functions here do NOT touch loss combination or multi-frame depth-head
indexing — those live in the modeling file and use these helpers as
read-only utilities.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple, Union, List, Sequence

import numpy as np
import torch
import torch.nn as nn

from .vggt_imports import CameraHead


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def validate_camera_token_id(camera_token_id: int, vocab_size: int) -> None:
    """
    Sanity-check the chosen camera_token_id at model-construction time.

    The id MUST be:
      1) Within the embedding table: 0 <= id < vocab_size.
      2) NOT in Qwen3-VL's added_tokens range (151643..151668), all of which are
         real control tokens (151668 in particular is `</think>`, which is meaningful).
      3) Strongly recommended to be in the unused tail (151669..151935 for
         Qwen3-VL-4B's vocab_size=151936), where no string maps to the id so we
         can safely repurpose the row.

    Raises
    ------
    ValueError if (1) or (2) is violated. (3) is a soft warning printed to stderr.
    """
    import sys

    if not (0 <= camera_token_id < vocab_size):
        raise ValueError(
            f"camera_token_id={camera_token_id} is outside the embedding table "
            f"[0, {vocab_size}). Pick an id within vocab_size."
        )

    QWEN3_ADDED_TOKEN_RANGE = (151643, 151668)  # inclusive on both ends, all assigned in Qwen3-VL
    lo, hi = QWEN3_ADDED_TOKEN_RANGE
    if lo <= camera_token_id <= hi:
        raise ValueError(
            f"camera_token_id={camera_token_id} collides with a real Qwen3-VL added "
            f"special token (range {lo}..{hi}, e.g. 151668=</think>). Pick an id from "
            f"the unused tail ({hi + 1}..{vocab_size - 1})."
        )

    # Soft warning if the user picks something not in the typical unused tail.
    if camera_token_id < hi + 1:
        print(
            f"[camera_head_wrapper] WARNING: camera_token_id={camera_token_id} is below "
            f"the typical unused range ({hi + 1}..{vocab_size - 1}). Make sure no real "
            f"text input would tokenize to this id.",
            file=sys.stderr,
        )


def init_camera_head_modules(config) -> Tuple[nn.Parameter, nn.Linear, CameraHead]:
    """
    Build the three new trainable pieces for the camera head.

    Returns
    -------
    camera_tokens : nn.Parameter of shape (2, hidden_size)
        Two learnable query embeddings: row 0 = first-frame query (Cambrian-P
        convention), row 1 = subsequent-frames query. The same row 1 is
        broadcast across frames 1..N-1 of every sample.
    camera_projector : nn.Linear(hidden_size -> rec_embed_dim)
        Projects the LLM's last hidden state (at camera-token positions) into
        the dim that CameraHead's trunk expects.
    camera_head : CameraHead
        4-layer Transformer + AdaLN + iterative refinement, outputs 9-DoF
        (T:3 + quat:4 + FoV:2). Vendored from VGGT.
    """
    hidden_size = config.text_config.hidden_size
    rec_embed_dim = getattr(config, "rec_embed_dim", 2048)
    vocab_size = config.text_config.vocab_size
    camera_token_id = getattr(config, "camera_token_id", None)

    if camera_token_id is None:
        raise ValueError(
            "config.camera_token_id is required when enable_camera_head=True. "
            "Default 151935 (Qwen3-VL unused vocab tail) is set in Qwen3VLConfig."
        )
    validate_camera_token_id(camera_token_id, vocab_size)

    camera_tokens = nn.Parameter(torch.zeros(2, hidden_size))
    nn.init.normal_(camera_tokens, std=1e-6)

    camera_projector = nn.Linear(hidden_size, rec_embed_dim)

    camera_head = CameraHead(
        dim_in=rec_embed_dim,
        trunk_depth=getattr(config, "rec_camera_trunk_depth", 4),
        is_causal=getattr(config, "rec_camera_causal_attn", False),
    )

    return camera_tokens, camera_projector, camera_head


# ---------------------------------------------------------------------------
# v10 metric-scale head
# ---------------------------------------------------------------------------

SCALE_HEAD_TYPES = ("linear_pool", "mlp_frame")


class FrameScaleHead(nn.Module):
    """
    Per-frame metric log-scale readout: LayerNorm -> Linear -> GELU -> Linear(->1).

    Reads the SAME per-frame projected camera-token features the pose head uses
    (B, S, rec_embed_dim) and predicts log s_t for every frame t. Under the
    streaming LLM mask the frame-t camera token only sees frames <= t, so the
    readout is causal (unlike the legacy mean-pooled Linear).

    The last layer starts almost constant: bias = `bias_init` (the metric-mix
    mean log sigma0, config.scale_head_bias_init) and weight ~ N(0, 1e-3), so the
    initial prediction is ~exp(bias_init) for every frame.
    """

    def __init__(self, dim: int = 2048, hidden: int = 512, bias_init: float = 1.25):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, 1)
        nn.init.normal_(self.fc2.weight, std=1e-3)
        nn.init.constant_(self.fc2.bias, float(bias_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(..., dim) -> (..., 1) log-scale."""
        return self.fc2(self.act(self.fc1(self.norm(x))))


def init_camera_scale_head(config) -> Optional[nn.Module]:
    """
    Build the metric-scale head selected by `config.scale_head_type`.

      - "linear_pool": the legacy `nn.Linear(rec_embed_dim, 1)` applied to the
        frame-mean of the projected camera features. Constructed exactly like the
        v9 code (`torch.nn.Linear(model.config.rec_embed_dim, 1)` at the same
        place), so it consumes the same RNG draws and v9 `camera_scale_head` state
        dicts load into it unchanged.
      - "mlp_frame": `FrameScaleHead(rec_embed_dim, scale_head_hidden,
        scale_head_bias_init)` — per-frame causal readout.
      - None / "none": no scale head (returns None).

    The caller attaches the result as `model.camera_scale_head` BEFORE the DDP
    wrap; the modeling forward runs whatever head is attached (it never creates
    one lazily) and dispatches on the module type.
    """
    head_type = getattr(config, "scale_head_type", "linear_pool")
    if head_type is None or head_type == "none":
        return None
    rec_embed_dim = getattr(config, "rec_embed_dim", 2048)
    if head_type == "linear_pool":
        return nn.Linear(rec_embed_dim, 1)
    if head_type == "mlp_frame":
        return FrameScaleHead(
            dim=rec_embed_dim,
            hidden=int(getattr(config, "scale_head_hidden", 512)),
            bias_init=float(getattr(config, "scale_head_bias_init", 1.25)),
        )
    raise ValueError(f"Unknown scale_head_type={head_type!r}; expected one of {SCALE_HEAD_TYPES} or 'none'")


def camera_scale_readout(
    scale_head: nn.Module,
    feats: torch.Tensor,
    num_frames_per_sample: torch.Tensor,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Run the scale head on the per-frame projected camera features.

    Args
    ----
    scale_head : FrameScaleHead (per-frame) or any (D -> 1) module (linear_pool)
    feats : (B, S_max, D) — projected camera-token features (padded slots = 0).
        The caller picks the dtype (the head's parameter dtype) and autocast state.
    num_frames_per_sample : (B,) long

    Returns
    -------
    log_scale_pred : (B,) float32 — FrameScaleHead: log s at the LAST valid frame;
        linear_pool: legacy masked frame-mean -> Linear (bit-identical v9 math).
    log_s_frames : (B, S_max) float32 per-frame log s (FrameScaleHead), else None.
    """
    B, S, _ = feats.shape
    if isinstance(scale_head, FrameScaleHead):
        log_s = scale_head(feats).squeeze(-1).float()  # (B, S)
        last = (num_frames_per_sample.to(log_s.device) - 1).clamp(min=0, max=S - 1)
        log_scale_pred = log_s.gather(1, last[:, None]).squeeze(1)
        return log_scale_pred, log_s
    # linear_pool — legacy v9 readout (non-causal mean over the sample's frames).
    valid_counts = num_frames_per_sample.clamp(min=1).to(feats.device)
    frame_mask = torch.arange(S, device=feats.device)[None, :] < valid_counts[:, None]
    pooled = (feats * frame_mask.unsqueeze(-1)).sum(dim=1) / valid_counts.unsqueeze(-1)
    log_scale_pred = scale_head(pooled).squeeze(-1).float()
    return log_scale_pred, None


def compute_camera_scale_loss(
    log_pred: torch.Tensor,
    pose_scales,
    frame_valid: Optional[torch.Tensor] = None,
    sample_mask: Optional[torch.Tensor] = None,
    loss_type: str = "l1",
) -> Tuple[Optional[torch.Tensor], int]:
    """
    L1 (or L2) regression of predicted log-scale onto log(pose_scales).

    Args
    ----
    log_pred : (B,) per-sample or (B, S) per-frame predicted log-scale (fp32).
    pose_scales : (B,) target scales (list / tensor), linear units — the divisor
        the collator applied (traj scale in traj mode, sigma0 in anchor mode).
        Broadcast over frames for a per-frame prediction.
    frame_valid : (B, S) bool, required for a per-frame prediction.
    sample_mask : (B,) bool or None — extra per-sample mask (geom_ok, and
        is_metric when scale_metric_only).
    Targets must be finite and > 0 (same rule as v9).

    Returns (loss or None if nothing is supervised, number of supervised elements).
    """
    tgt = torch.as_tensor(pose_scales, device=log_pred.device, dtype=torch.float32).reshape(-1)
    tgt_log = tgt.clamp_min(1e-6).log()
    ok = torch.isfinite(tgt_log) & (tgt > 0)
    if sample_mask is not None:
        ok = ok & sample_mask.to(device=log_pred.device, dtype=torch.bool).reshape(-1)
    if log_pred.dim() == 2:
        if frame_valid is None:
            frame_valid = torch.ones_like(log_pred, dtype=torch.bool)
        mask = ok[:, None] & frame_valid.to(log_pred.device)
        tgt_log = tgt_log[:, None].expand_as(log_pred)
    else:
        mask = ok
    if not bool(mask.any()):
        return None, 0
    resid = log_pred[mask] - tgt_log[mask]
    if loss_type == "l2":
        loss = resid.square().mean()
    else:
        loss = resid.abs().mean()
    return loss, int(mask.sum().item())


# ---------------------------------------------------------------------------
# v10 frame-0 anchor statistic (shared definition with the dataset's sigma0)
# ---------------------------------------------------------------------------

ANCHOR_STATS = ("median", "mean", "cell_median")
ANCHOR_CELL_GRID = 8


def _np_style_median(x: torch.Tensor) -> torch.Tensor:
    """Median of a 1-D tensor with numpy's convention (mean of the two middle
    values for an even count). torch.median returns the LOWER middle value."""
    xs, _ = torch.sort(x)
    n = xs.numel()
    return 0.5 * (xs[(n - 1) // 2] + xs[n // 2])


def anchor_statistic(
    dist: torch.Tensor,
    mask: torch.Tensor,
    stat: str = "median",
    grid: int = ANCHOR_CELL_GRID,
) -> Optional[torch.Tensor]:
    """
    Frame-0 scale statistic over the masked pixels of a (H, W) distance map.

    `dist` = depth * ray-norm (||K^-1 [u+.5, v+.5, 1]||) at depth-label resolution;
    `mask` already encodes the pixel selection (valid & stride-2 grid & metric
    cap — the collator's `anchor_mask`). Non-finite values are ignored.

      - "median": numpy-style median of the selected values;
      - "mean": arithmetic mean;
      - "cell_median": the image is split into grid x grid cells on FULL-resolution
        pixel coordinates — row cell = (v * grid) // H, column cell = (u * grid) // W
        for pixel (v, u) — the numpy-style median is taken inside every non-empty
        cell, then the numpy-style median of those per-cell medians (empty cells
        ignored).

    This is the exact definition the dataset's sigma0 must use: in anchor mode the
    labels are depth / sigma0(GT) and the prediction is self-normalised by this
    statistic of the prediction, so any definition mismatch is an irreducible loss
    floor. `anchor_statistic_np` wraps it for numpy callers.

    Returns a 0-dim float32 tensor, or None when nothing finite is selected.
    """
    if stat not in ANCHOR_STATS:
        raise ValueError(f"Unknown anchor_stat={stat!r}; expected one of {ANCHOR_STATS}")
    dist = dist.float()
    sel = mask.to(device=dist.device, dtype=torch.bool) & torch.isfinite(dist)
    if not bool(sel.any()):
        return None
    vals = dist[sel]
    if stat == "mean":
        return vals.mean()
    if stat == "median":
        return _np_style_median(vals)
    # cell_median: one sort by value, then a STABLE sort by cell id keeps every
    # cell's values ascending; per-cell medians are read off the cell offsets.
    H, W = dist.shape
    v_idx, u_idx = sel.nonzero(as_tuple=True)
    cell = (v_idx * grid // H) * grid + (u_idx * grid // W)
    vals_sorted, order = torch.sort(vals)
    cell_sorted = cell[order]
    cell_sorted, order2 = torch.sort(cell_sorted, stable=True)
    vals_sorted = vals_sorted[order2]
    counts = torch.bincount(cell_sorted, minlength=grid * grid)
    starts = torch.cumsum(counts, dim=0) - counts
    nonempty = counts > 0
    lo = (starts + (counts - 1).clamp(min=0) // 2)[nonempty]
    hi = (starts + counts // 2)[nonempty]
    cell_medians = 0.5 * (vals_sorted[lo] + vals_sorted[hi])
    return _np_style_median(cell_medians)


def anchor_statistic_np(dist: np.ndarray, mask: np.ndarray, stat: str = "median",
                        grid: int = ANCHOR_CELL_GRID) -> float:
    """numpy wrapper of `anchor_statistic` (float32 math); NaN when nothing is selected."""
    out = anchor_statistic(
        torch.from_numpy(np.ascontiguousarray(dist, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(mask, dtype=bool)),
        stat=stat, grid=grid,
    )
    return float("nan") if out is None else float(out)


# Min stride-2 pixels of the GT-free statistic (and of its capped pass).
GTFREE_MIN_PX = 64


def fov_raynorm(fov_h: float, fov_w: float, H: int, W: int, device=None) -> torch.Tensor:
    """(H, W) map of ||K^-1 [u+.5, v+.5, 1]|| for the pinhole K of a field of view
    (principal point at the image centre: the K of pose_encoding_to_extri_intri)."""
    fy = (H / 2.0) / math.tan(fov_h / 2.0)
    fx = (W / 2.0) / math.tan(fov_w / 2.0)
    u = (torch.arange(W, device=device, dtype=torch.float32) + 0.5 - W / 2.0) / fx
    v = (torch.arange(H, device=device, dtype=torch.float32) + 0.5 - H / 2.0) / fy
    return torch.sqrt(u[None, :] ** 2 + v[:, None] ** 2 + 1.0)


def gtfree_anchor_statistic(pred0: torch.Tensor, stat: str = "median", cap=None, s0=None,
                            fov=None, raynorm=None, min_px: int = GTFREE_MIN_PX,
                            with_grad: bool = False):
    """GT-free frame-0 self-normalisation statistic of an anchor-mode depth prediction.

    The ONE definition shared by training (config.anchor_selfnorm_mask="pred_grid") and
    eval / the bench dumpers (eval_scene_recon.gtfree_sig_hat), so the deployable
    output normalises exactly like the training loss did. No GT is used: the statistic
    `stat` of pred0 * raynorm over the stride-2 grid of the PREDICTION (finite, > 0); with
    a cap and a frame-0 metric scale s0 (= exp(log_s_0)), the pixels whose predicted
    metric distance pred*raynorm / sig * s0 is >= cap are dropped once and the statistic
    recomputed (the dataset's sigma0 cap, applied to the prediction). Ray norms come from
    the predicted FoV `fov` = (fov_h, fov_w) in radians (camera_pred[..., 7:9]); else from
    `raynorm` (a K map, bilinearly resized to the prediction); else 1. Runs at the
    prediction's resolution. The pixel selection (grid, finiteness, cap) never carries a
    gradient; with with_grad=True the statistic itself does (like _pred_anchor_stat).

    Returns (0-dim fp32 tensor clamped >= 1e-6, or None when undefined,
             {"n_px", "capped", "ray"})."""
    with torch.set_grad_enabled(bool(with_grad) and torch.is_grad_enabled()):
        p = pred0.float() if with_grad else pred0.detach().float()
        if p.dim() == 3:
            p = p.squeeze(0)
        H, W = p.shape
        rn, ray = None, "none"
        if fov is not None:
            fh, fw = (float(x) for x in fov)
            if all(math.isfinite(x) and 1e-3 < x < math.pi - 1e-3 for x in (fh, fw)):
                rn, ray = fov_raynorm(fh, fw, H, W, p.device), "pred_fov"
        if rn is None and raynorm is not None:
            r = torch.as_tensor(raynorm).to(p.device).float()
            if r.dim() == 3:
                r = r.squeeze(0)
            if tuple(r.shape) != (H, W):
                r = torch.nn.functional.interpolate(r[None, None], size=(H, W), mode="bilinear",
                                                    align_corners=True)[0, 0]
            rn, ray = r, "K_map"
        dist = p * rn if rn is not None else p
        dd = dist.detach()
        base = torch.zeros_like(dd, dtype=torch.bool)
        base[::2, ::2] = True
        base &= torch.isfinite(dd) & (dd > 0)
        info = {"n_px": int(base.sum()), "capped": False, "ray": ray}
        if info["n_px"] < min_px:
            return None, info
        sig = anchor_statistic(dist, base, stat)
        if sig is None or not bool(torch.isfinite(sig)) or float(sig) <= 0:
            return None, info
        if cap is not None and float(cap) > 0 and s0 is not None and math.isfinite(float(s0)) \
                and float(s0) > 0:
            keep = base & (dd * (float(s0) / float(sig)) < float(cap))
            n2 = int(keep.sum())
            if n2 >= min_px:
                sig2 = anchor_statistic(dist, keep, stat)
                if sig2 is not None and bool(torch.isfinite(sig2)) and float(sig2) > 0:
                    sig = sig2
                    info.update(n_px=n2, capped=True)
        return sig.clamp_min(1e-6), info


# ---------------------------------------------------------------------------
# Forward-time helpers
# ---------------------------------------------------------------------------


def _per_sample_camera_index(cam_mask: torch.Tensor) -> torch.Tensor:
    """
    Given a (B, L) boolean mask marking camera-token positions, return a
    1-D long tensor of shape (sum_cams,) where each entry is the running
    index of that camera token within its OWN sample (0 for the first
    camera in sample 0, 1 for the second, ..., 0 for the first camera in
    sample 1, ...).

    Note: cumsum is over the full row, but we only read it at masked
    positions, so the values at non-masked entries are irrelevant.
    """
    # Per-row cumulative count of True entries; subtract 1 to get 0-based index.
    per_sample_idx = (cam_mask.long().cumsum(dim=1) - 1).clamp(min=0)
    return per_sample_idx[cam_mask]


def scatter_camera_tokens(
    inputs_embeds: torch.Tensor,
    input_ids: torch.Tensor,
    camera_token_id: int,
    camera_tokens: torch.Tensor,
) -> torch.Tensor:
    """
    Replace the embedding rows at every `<camera>` token in `input_ids` with
    the appropriate learnable camera embedding (`camera_tokens[0]` for the
    first camera in each sample; `camera_tokens[1]` for every subsequent
    camera in that sample).

    Returns a NEW tensor (clone) so the caller can keep using the input
    after the scatter.

    Args
    ----
    inputs_embeds : (B, L, C)
    input_ids     : (B, L) long
    camera_token_id : int
    camera_tokens : (2, C) — must match inputs_embeds last dim

    Returns
    -------
    inputs_embeds_with_cam : (B, L, C) — clone of `inputs_embeds` with the
        camera-token rows overwritten. If no camera tokens are present, the
        ORIGINAL tensor is returned unchanged (no clone).
    """
    cam_mask = input_ids == camera_token_id  # (B, L)
    if not cam_mask.any():
        return inputs_embeds

    # Determine, per masked position, whether to use row 0 or row 1.
    per_sample_idx = _per_sample_camera_index(cam_mask)  # (sum_cams,)
    which_row = (per_sample_idx > 0).long()              # (sum_cams,) — 0 or 1
    cam_emb = camera_tokens[which_row]                   # (sum_cams, C)

    out = inputs_embeds.clone()
    out[cam_mask] = cam_emb.to(out.dtype)
    return out


def gather_camera_token_states(
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    camera_token_id: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pull out the per-sample, per-frame camera-token hidden states from the
    LLM's last layer and reshape them into the (B, S_max, 1, C) layout
    expected by `CameraHead([cam_states])`.

    Samples with fewer than S_max camera tokens are right-padded with zeros;
    `num_frames_per_sample` (returned alongside) lets the caller mask out
    the padded slots when computing loss / metrics.

    Args
    ----
    hidden_states : (B, L, C) — output of the LLM trunk
    input_ids     : (B, L) — same shape; used to locate camera-token positions
    camera_token_id : int

    Returns
    -------
    cam_states : (B, S_max, 1, C) — float, same dtype/device as hidden_states.
        S_max is the maximum number of camera tokens across the batch; 0 if
        no sample has any camera tokens (caller should skip the camera head).
    num_frames_per_sample : (B,) long — number of camera tokens (= frames)
        per sample.
    """
    B, L, C = hidden_states.shape
    cam_mask = input_ids == camera_token_id  # (B, L)
    num_frames_per_sample = cam_mask.sum(dim=1).to(torch.long)
    S_max = int(num_frames_per_sample.max().item()) if num_frames_per_sample.numel() else 0

    if S_max == 0:
        empty = hidden_states.new_zeros((B, 0, 1, C))
        return empty, num_frames_per_sample

    cam_states = hidden_states.new_zeros((B, S_max, 1, C))
    for b in range(B):
        n = int(num_frames_per_sample[b].item())
        if n == 0:
            continue
        # Boolean indexing preserves the order of camera tokens within the row.
        cam_states[b, :n, 0, :] = hidden_states[b][cam_mask[b]]
    return cam_states, num_frames_per_sample


# ---------------------------------------------------------------------------
# Processor-side helper (token-level, runs AFTER tokenizer)
# ---------------------------------------------------------------------------


def insert_camera_after_vision_end(
    input_ids: Union[torch.Tensor, Sequence[Sequence[int]]],
    attention_mask: Union[torch.Tensor, Sequence[Sequence[int]], None],
    vision_end_id: int,
    camera_token_id: int,
    pad_token_id: int = 0,
) -> Tuple[Union[torch.Tensor, List[List[int]]], Union[torch.Tensor, List[List[int]]]]:
    """
    Token-level post-processor: insert a `<camera>` placeholder immediately after
    every `<|vision_end|>` token in each row, re-padding rows to a common length.

    Designed to be called RIGHT AFTER `Qwen3VLProcessor(...)` returns its
    BatchFeature (so we operate on a fully-tokenized + image-pad-replicated
    sequence). Mutates nothing — returns new tensors / lists.

    For Qwen3-VL's video pathway, the processor's per-frame expansion produces
    one `<|vision_end|>` per FRAME (see processing_qwen3_vl.py:156-167), so
    inserting after each gives one camera token per frame — exactly what
    Cambrian-P's per-frame camera-query design expects.

    Notes
    -----
    - This function does NOT update labels, position_ids, or any other
      side-channel tensor. Training pipelines that compute prompt-only labels
      via `tokenizer.encode(prompt_only_text)` MUST also apply this same
      insertion to keep prompt_len consistent with the actual input.
    - `image_grid_thw` / `video_grid_thw` are unchanged (camera tokens are
      not visual content; they sit between visual blocks).

    Args
    ----
    input_ids : (B, L) tensor or list-of-lists
    attention_mask : (B, L) tensor or list-of-lists, or None to assume all-1
    vision_end_id : id of `<|vision_end|>` (151653 for Qwen3-VL)
    camera_token_id : id to insert (default 151935 for DepthVLM)
    pad_token_id : id to use when re-padding (default 0; for Qwen3-VL use
        tokenizer.pad_token_id, typically 151643)

    Returns
    -------
    new_input_ids, new_attention_mask : same type as inputs (tensor or list).
        New length L' = L + max(camera-tokens-inserted-per-row), with
        attention_mask's inserted slots set to 1 and re-pad slots set to 0.
    """
    is_tensor = isinstance(input_ids, torch.Tensor)
    if is_tensor:
        ids_lists = input_ids.tolist()
        am_lists = attention_mask.tolist() if attention_mask is not None else None
    else:
        ids_lists = [list(row) for row in input_ids]
        am_lists = [list(row) for row in attention_mask] if attention_mask is not None else None

    new_ids: List[List[int]] = []
    new_am: List[List[int]] = []
    for b, row in enumerate(ids_lists):
        am_row = am_lists[b] if am_lists is not None else [1] * len(row)
        out_ids: List[int] = []
        out_am: List[int] = []
        for i, t in enumerate(row):
            am_i = am_row[i] if i < len(am_row) else 0
            out_ids.append(int(t))
            out_am.append(int(am_i))
            # Insert only after non-pad vision_end tokens (don't insert a camera
            # token after a pad-token that happens to equal vision_end_id, which
            # shouldn't happen for Qwen3-VL but we're defensive).
            if t == vision_end_id and am_i != 0:
                out_ids.append(int(camera_token_id))
                out_am.append(1)
        new_ids.append(out_ids)
        new_am.append(out_am)

    # Re-pad rows to a common length.
    max_len = max(len(row) for row in new_ids) if new_ids else 0
    for b in range(len(new_ids)):
        diff = max_len - len(new_ids[b])
        if diff > 0:
            new_ids[b].extend([pad_token_id] * diff)
            new_am[b].extend([0] * diff)

    if is_tensor:
        new_ids_t = torch.tensor(new_ids, dtype=input_ids.dtype, device=input_ids.device)
        if attention_mask is not None:
            new_am_t = torch.tensor(new_am, dtype=attention_mask.dtype, device=attention_mask.device)
        else:
            new_am_t = torch.tensor(new_am, dtype=torch.long, device=input_ids.device)
        return new_ids_t, new_am_t
    return new_ids, new_am
