"""GeoContext (GC): streaming cross-frame context between the Qwen3.5 ViT and its 2x2 patch merger, plus a per-frame
camera token for the LLM input. Called StreamLink in the paper; the code name is GeoContext / GC. Default OFF.

Active only when `config.geo_context` is set (train flag --geo_context, stored in the checkpoint config as
"geo_context", restored by scene_recon/run_qwen35.py). Assigning `camera_head` then attaches `camera_head.geo_context`
(it trains / saves / strictly loads with the camera head state dict, like the optional vit_refine module) and a forward
pre-hook on `model.model.visual.merger`.

Attention structure (LingBot-Map style: anchor context + pose-reference window + trajectory memory). Per layer, the
tokens of frame t of a sample (its 16 px ViT patches + one GC camera query) attend to
  * `sinks` learnable sink registers (processed by the same layers; they attend only to themselves),
  * the patches of the sample's anchor frame 0 (when it is outside the window),
  * the patches of frames max(0, t-W+1) .. t (bidirectional inside frame t),
  * the GC camera tokens of frames 0 .. t (trajectory memory),
so frame t never sees a later frame (streaming; the Gated-DeltaNet LLM cannot take such a mask, the ViT side can).
Patches keep the ViT 2-D RoPE (the same coordinates in every frame); camera tokens and sinks are unrotated. A learned
per-layer key offset by key role (sink / anchor / window age 0..W-1 / camera memory; zero init) is added to the keys
(score q.(k + r_role)): it tells the frames apart and, unlike an additive mask, keeps SDPA on its fused kernels
(4-layer fwd+bwd benchmark: 0.70 s with a float mask -> 0.29 s without).

Initialisation (the step-0 model equals the model without GC bit for bit):
  * blocks = copies of ViT blocks copy_from .. copy_from+layers-1 (copied at attach time; eval overwrites them from
    the checkpoint), so the branch starts as a meaningful network on this feature space;
  * patches out = x + Z(GC(x) - x) with Z (out_proj) zero-init (ControlNet zero conv). Only Z is zero: a zero gate on
    top of it would leave both at zero gradient forever;
  * cam_inject: the <camera> input row of frame t gets + cam_out(LN(c_t)), cam_out zero-init (1024 -> LLM hidden);
  * aux_pose: MLP on LN(c_t) -> 9-D pose encoding (camera-head activations), camera loss x aux_weight. Direct
    supervision of GC; diagnostic only (the reported pose stays the LLM <camera> read-out). Side outputs of the last forward:
    camera_head.geo_context.last = {"aux_loss", "aux_pose" (F, 9), "stats"} (detached).

Not supported (refused loudly): images and videos in one forward; a merger call outside geo_context_scope (e.g.
incremental inference). USPACE_GC_ABLATE=off (GC skipped) / noinject (GC runs, no <camera> injection) are eval-time
ablation switches.

torch-only at import time (CPU tests import this file without transformers 5).
"""
from __future__ import annotations

import copy
import os
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

GEO_CONTEXT_DEFAULTS = {"layers": 4, "window": 8, "sinks": 4, "copy_from": 20, "cam_inject": 1, "aux_pose": 1,
                        "aux_weight": 0.3}
ABLATE_MODES = ("", "off", "noinject")
ROLE_SINK, ROLE_ANCHOR, ROLE_AGE0 = 0, 1, 2      # window age a -> ROLE_AGE0 + a; camera memory -> ROLE_AGE0 + W


def normalize_geo_context_cfg(cfg, vit_depth=None) -> dict | None:
    """None / False -> None (off); True -> defaults; dict -> defaults updated + validated."""
    if cfg is None or cfg is False:
        return None
    out = dict(GEO_CONTEXT_DEFAULTS)
    if isinstance(cfg, dict):
        unknown = set(cfg) - set(out)
        if unknown:
            raise ValueError(f"geo_context: unknown keys {sorted(unknown)}")
        out.update({k: float(v) if k == "aux_weight" else int(v) for k, v in cfg.items()})
    elif cfg is not True:
        raise ValueError(f"geo_context must be None / True / dict, got {cfg!r}")
    if out["layers"] < 1 or out["window"] < 1 or out["sinks"] < 0 or out["copy_from"] < 0:
        raise ValueError(f"geo_context: layers >= 1, window >= 1, sinks >= 0, copy_from >= 0: {out}")
    if out["cam_inject"] not in (0, 1) or out["aux_pose"] not in (0, 1) or out["aux_weight"] < 0:
        raise ValueError(f"geo_context: cam_inject / aux_pose in {{0, 1}}, aux_weight >= 0: {out}")
    if vit_depth is not None and out["copy_from"] + out["layers"] > int(vit_depth):
        raise ValueError(f"geo_context: copy_from {out['copy_from']} + layers {out['layers']} > ViT depth {vit_depth}")
    return out


def _rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _rope(q, k, cos, sin):
    """= HF apply_rotary_pos_emb_vision: fp32 rotation, cast back. q, k (L, H, d); cos, sin (L, d)."""
    dq, dk = q.dtype, k.dtype
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q, k = q.float(), k.float()
    return (q * cos + _rotate_half(q) * sin).to(dq), (k * cos + _rotate_half(k) * sin).to(dk)


class _GCBlock(nn.Module):
    """A ViT block's weights (norm1 / attn.qkv / attn.proj / norm2 / mlp, same names) with GC attention."""

    def __init__(self, vit_block):
        super().__init__()
        self.norm1 = copy.deepcopy(vit_block.norm1)
        self.norm2 = copy.deepcopy(vit_block.norm2)
        self.attn = nn.Module()
        self.attn.qkv = copy.deepcopy(vit_block.attn.qkv)
        self.attn.proj = copy.deepcopy(vit_block.attn.proj)
        self.mlp = copy.deepcopy(vit_block.mlp)


def build_plan(frame_sizes, frames_per_sample, n_sinks, window, device):
    """Attention plan over the token pool [patches (N) | camera tokens (F) | sinks (n_sinks)]: a list of
    (query index, key index, key role) LongTensors, one per frame (its patches + its camera token) plus one for the
    sinks. Every pool row is a query exactly once."""
    sizes = [int(s) for s in frame_sizes]
    n_frames = len(sizes)
    if sum(frames_per_sample) != n_frames:
        raise RuntimeError(f"geo_context: frames per sample {frames_per_sample} (sum {sum(frames_per_sample)}) != "
                           f"{n_frames} visual frames")
    lo = [0]
    for s in sizes:
        lo.append(lo[-1] + s)
    n_patch = lo[-1]
    cam0 = n_patch
    sink0 = n_patch + n_frames
    sink_idx = list(range(sink0, sink0 + n_sinks))
    plan = []
    g0 = 0
    for n in frames_per_sample:
        for t in range(n):
            g = g0 + t
            q = list(range(lo[g], lo[g + 1])) + [cam0 + g]
            k, r = list(sink_idx), [ROLE_SINK] * n_sinks
            w0 = max(0, t - window + 1)
            if w0 > 0:
                k += list(range(lo[g0], lo[g0 + 1]))
                r += [ROLE_ANCHOR] * sizes[g0]
            for j in range(w0, t + 1):
                k += list(range(lo[g0 + j], lo[g0 + j + 1]))
                r += [ROLE_AGE0 + (t - j)] * sizes[g0 + j]
            k += list(range(cam0 + g0, cam0 + g + 1))
            r += [ROLE_AGE0 + window] * (t + 1)
            plan.append(tuple(torch.tensor(x, dtype=torch.long, device=device) for x in (q, k, r)))
        g0 += n
    if n_sinks:
        s = torch.tensor(sink_idx, dtype=torch.long, device=device)
        plan.append((s, s, torch.full((n_sinks,), ROLE_SINK, dtype=torch.long, device=device)))
    return plan


class GeoContext(nn.Module):
    def __init__(self, vit_blocks, num_heads: int, llm_hidden: int, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        c = self.cfg
        blocks = [vit_blocks[c["copy_from"] + i] for i in range(c["layers"])]
        dim = blocks[0].attn.qkv.in_features
        if dim % num_heads:
            raise ValueError(f"geo_context: width {dim} not divisible by {num_heads} heads")
        self.dim, self.heads, self.window, self.n_sinks = dim, int(num_heads), c["window"], c["sinks"]
        self.blocks = nn.ModuleList([_GCBlock(b) for b in blocks])
        self.role_key = nn.Parameter(torch.zeros(c["layers"], c["window"] + 3, dim))
        self.sinks = nn.Parameter(torch.randn(c["sinks"], dim) * 0.02) if c["sinks"] else None
        self.cam_query = nn.Parameter(torch.randn(2, dim) * 0.02)     # row 0: first frame of a sample, row 1: others
        self.out_proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.cam_norm = nn.LayerNorm(dim, eps=1e-6)
        self.cam_out = None
        if c["cam_inject"]:
            self.cam_out = nn.Linear(dim, int(llm_hidden))
            nn.init.zeros_(self.cam_out.weight)
            nn.init.zeros_(self.cam_out.bias)
        self.aux_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 9)) if c["aux_pose"] else None

    def _layer(self, i, pool, cos, sin, plan):
        blk = self.blocks[i]
        n, dim = pool.shape
        h, d = self.heads, dim // self.heads
        q, k, v = blk.attn.qkv(blk.norm1(pool)).view(n, 3, h, d).unbind(1)
        q, k = _rope(q, k, cos, sin)
        role = self.role_key[i].to(k.dtype).view(-1, h, d)
        outs, rows = [], []
        for qi, ki, ri in plan:
            qq = q.index_select(0, qi).transpose(0, 1)[None]
            kk = (k.index_select(0, ki) + role.index_select(0, ri)).transpose(0, 1)[None]
            vv = v.index_select(0, ki).transpose(0, 1)[None]
            o = F.scaled_dot_product_attention(qq, kk, vv)
            outs.append(o[0].transpose(0, 1).reshape(-1, dim))
            rows.append(qi)
        o = torch.cat(outs)
        attn = o.new_zeros(n, dim).index_copy(0, torch.cat(rows), o)
        pool = pool + blk.attn.proj(attn)
        return pool + blk.mlp(blk.norm2(pool))

    def forward(self, x, frame_sizes, frames_per_sample, cos, sin):
        """x (N, C) ViT patch features (block output, merger input order); cos / sin (N, d) the ViT rotary tables.
        Returns (x_out (N, C) in x's dtype, c (F, C) normed camera features, stats {name: detached tensor})."""
        wdt = self.out_proj.weight.dtype
        n_patch, n_frames = x.shape[0], len(frame_sizes)
        rows = []
        for n in frames_per_sample:
            rows += [0] + [1] * (n - 1)
        cq = self.cam_query[torch.tensor(rows, dtype=torch.long, device=x.device)]
        if self.training:      # keeps both query rows in the DDP graph whatever the frame counts
            cq = cq + 0.0 * self.cam_query.sum()
        parts = [x.to(wdt), cq.to(wdt)]
        if self.sinks is not None:
            parts.append(self.sinks.to(wdt))
        pool = torch.cat(parts)
        extra = pool.shape[0] - n_patch
        d = cos.shape[-1]
        cos_p = torch.cat([cos.float(), cos.new_ones(extra, d, dtype=torch.float32)])
        sin_p = torch.cat([sin.float(), sin.new_zeros(extra, d, dtype=torch.float32)])
        plan = build_plan(frame_sizes, frames_per_sample, self.n_sinks, self.window, x.device)
        for i in range(len(self.blocks)):
            if self.training and torch.is_grad_enabled():
                pool = checkpoint(self._layer, i, pool, cos_p, sin_p, plan, use_reentrant=False)
            else:
                pool = self._layer(i, pool, cos_p, sin_p, plan)
        xg, cg = pool[:n_patch], pool[n_patch:n_patch + n_frames]
        delta = self.out_proj(xg - x.to(xg.dtype))
        x_out = x + delta.to(x.dtype)        # out_proj = 0: x_out == x bit for bit
        c = self.cam_norm(cg)
        with torch.no_grad():
            stats = {"delta_ratio": delta.float().norm() / x.float().norm().clamp_min(1e-12)}
        return x_out, c, stats

    def aux_pose(self, c):
        """(F, 9) pose encodings from the normed camera features, fp32, camera-head activations."""
        from model.vggt_imports.head_act import activate_pose
        with torch.autocast(device_type=c.device.type, enabled=False):
            h = self.aux_head(c.float().to(self.aux_head[0].weight.dtype)).float()
            return activate_pose(h, trans_act="linear", quat_act="linear", fl_act="relu")


def frames_per_sample(input_ids, vision_start_token_id) -> list:
    """Visual blocks per sample (<|vision_start|> count per row) = frames per sample, sample-major."""
    return (input_ids == int(vision_start_token_id)).sum(1).tolist()


class GeoContextScope:
    """One outer forward: the frames-per-sample layout in, the camera features / stats out."""

    def __init__(self, gc, fps, grid, mode):
        self.gc, self.fps, self.grid, self.mode = gc, fps, grid, mode
        self.cams = self.stats = None
        self.ran = False

    def run(self, visual, x):
        if self.ran:
            raise RuntimeError("geo_context: the ViT merger ran twice in one forward")
        self.ran = True
        if self.mode == "off":
            return x
        if self.grid is None:
            raise RuntimeError("geo_context: merger called without an image / video grid in the scope")
        g = self.grid
        sizes = (g[:, 1] * g[:, 2]).repeat_interleave(g[:, 0]).tolist()
        rot = visual.rot_pos_emb(g)
        emb = torch.cat((rot, rot), dim=-1).reshape(x.shape[0], -1)
        x_out, self.cams, self.stats = self.gc(x, sizes, self.fps, emb.cos(), emb.sin())
        return x_out

    def inject(self, inputs_embeds, input_ids, camera_token_id):
        """+ cam_out(c_t) on the <camera> row of frame t (sample-major sequence order = frame order)."""
        gc = self.gc
        if self.cams is None or gc.cam_out is None or self.mode == "noinject":
            return inputs_embeds
        d = gc.cam_out(self.cams)
        m = input_ids == int(camera_token_id)
        per = m.sum(1).tolist()
        if sum(per) == 0:
            if gc.training and torch.is_grad_enabled():
                return inputs_embeds + (0.0 * d.sum()).to(inputs_embeds.dtype)
            return inputs_embeds
        if per != list(self.fps):
            raise RuntimeError(f"geo_context: <camera> tokens per sample {per} != frames per sample {self.fps}")
        pos = m.nonzero(as_tuple=True)
        with torch.no_grad():
            self.stats["cam_inject_ratio"] = (d.float().norm() / inputs_embeds[pos].float().norm().clamp_min(1e-12))
        return inputs_embeds.index_put(pos, d.to(inputs_embeds.dtype), accumulate=True)


def _merger_pre_hook(visual):
    def hook(_mod, args):
        sc = visual.__dict__.get("_uspace_gc_scope")
        if sc is None:
            raise RuntimeError("geo_context: the ViT merger ran outside geo_context_scope (a GeoContext checkpoint "
                               "needs the full outer forward; incremental inference / direct visual calls are not "
                               "supported)")
        return (sc.run(visual, args[0]),) + tuple(args[1:])
    return hook


def attach_geo_context(model, cam_head):
    """Build camera_head.geo_context from model.config.geo_context (ViT block copies; new parameters under a forked
    CPU RNG, so the caller's RNG stream is untouched), fp32, and hook the ViT merger. Re-attaching replaces both."""
    vis = model.model.visual
    cfg = normalize_geo_context_cfg(model.config.geo_context, vit_depth=len(vis.blocks))
    old = model.__dict__.pop("_uspace_gc_hook", None)
    if old is not None:
        old.remove()
    with torch.random.fork_rng(devices=[]):
        gc = GeoContext(vis.blocks, model.config.vision_config.num_heads, model.config.text_config.hidden_size, cfg)
    ref = next(cam_head.parameters())
    cam_head.geo_context = gc.to(ref.device, torch.float32)
    model.config.geo_context = dict(cfg)
    model.__dict__["_uspace_gc_hook"] = vis.merger.register_forward_pre_hook(_merger_pre_hook(vis))
    return gc


@contextmanager
def geo_context_scope(model, gc, input_ids, image_grid_thw, video_grid_thw, has_images, has_videos):
    """Entered by UspaceQwen35ForConditionalGeneration.forward around one forward."""
    if has_images and has_videos:
        raise RuntimeError("geo_context: images and videos in one forward are not supported")
    mode = os.environ.get("USPACE_GC_ABLATE", "").strip().lower()
    if mode not in ABLATE_MODES:
        raise ValueError(f"USPACE_GC_ABLATE={mode!r}; expected one of {ABLATE_MODES}")
    fps = None
    if input_ids is not None and (has_images or has_videos):
        fps = frames_per_sample(input_ids, model.config.vision_start_token_id)
    grid = image_grid_thw if has_images else (video_grid_thw if has_videos else None)
    sc = GeoContextScope(gc, fps, grid, mode)
    vis, backbone = model.model.visual, model.model
    vis.__dict__["_uspace_gc_scope"] = sc
    backbone.__dict__["_uspace_gc_scope"] = sc
    try:
        yield sc
    finally:
        vis.__dict__.pop("_uspace_gc_scope", None)
        backbone.__dict__.pop("_uspace_gc_scope", None)


def aux_camera_loss(pred, fps, camera_pose_labels, geom_ok, config):
    """Camera loss of the GC aux poses (same terms / weights as the main camera loss, no pairwise terms).
    Returns (objective or None, number of valid frames)."""
    if camera_pose_labels is None or not fps or max(fps) == 0:
        return None, 0
    from model.modeling_qwen3_vl import _as_bool_vector
    from model.vggt_imports import compute_camera_loss
    b_n, s_max, dev = len(fps), max(fps), pred.device
    with torch.autocast(device_type=dev.type, enabled=False):
        pred_pad = pred.new_zeros(b_n, s_max, 9)
        gt = torch.zeros(b_n, s_max, 9, dtype=torch.float32, device=dev)
        valid = torch.zeros(b_n, s_max, dtype=torch.bool, device=dev)
        off = 0
        for b, n in enumerate(fps):
            if n:
                pred_pad[b, :n] = pred[off:off + n]
            gt_b = camera_pose_labels[b]
            off += n
            if gt_b is None:
                continue
            u = min(int(gt_b.shape[0]), n)
            if u:
                gt[b, :u] = gt_b[:u].to(gt)
                valid[b, :u] = True
        if not valid.any():
            return None, 0
        d = compute_camera_loss(
            [pred_pad.float()], gt_pose_encoding=gt, valid_frame_mask=valid,
            loss_type=getattr(config, "rec_camera_loss_type", "l1"),
            weight_trans=getattr(config, "rec_camera_loss_weight_trans", 1.0),
            weight_rot=getattr(config, "rec_camera_loss_weight_rot", 1.0),
            weight_focal=getattr(config, "rec_camera_loss_weight_focal", 0.5),
            quat_sign_invariant=bool(getattr(config, "quat_sign_invariant", False)),
            t_valid_mask=_as_bool_vector(geom_ok, b_n, dev, "geom_ok"))
    return d["objective"], int(d["counts"]["R"])


def finish_forward(model, gc, sc, out, camera_pose_labels, geom_ok):
    """After the uspace forward: + aux_weight x aux camera loss (training: a zero anchor keeps the aux head in the DDP
    graph when nothing is valid). The GC side outputs go to gc.last = {"aux_loss", "aux_pose", "stats"} (detached),
    NOT onto the ModelOutput: DDP rebuilds the output dataclass from its fields and refuses unknown keys."""
    gc.__dict__["last"] = None
    if sc.cams is None:
        return out
    last = {"aux_loss": None, "aux_pose": None, "stats": dict(sc.stats or {})}
    if gc.aux_head is not None:
        pred = gc.aux_pose(sc.cams)
        obj, n = aux_camera_loss(pred, sc.fps, camera_pose_labels, geom_ok, model.config)
        if obj is None and gc.training and torch.is_grad_enabled():
            obj = 0.0 * pred.sum()
        if obj is not None and getattr(out, "loss", None) is not None:
            out.loss = out.loss + float(gc.cfg["aux_weight"]) * obj
        last["aux_loss"] = obj.detach() if n else None
        last["aux_pose"] = pred.detach()
    gc.__dict__["last"] = last
    return out
