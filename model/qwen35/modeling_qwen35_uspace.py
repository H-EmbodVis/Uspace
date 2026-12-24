"""
Uspace on a Qwen3.5 base (Uspace-4B / Uspace-9B).

Qwen3.5-4B (HF `qwen3_5`) is a hybrid LLM: 8 full-attention layers (3, 7, ..., 31, gated
softmax attention, 16 q / 4 kv heads, head_dim 256) and 24 Gated-DeltaNet linear-attention
layers, with the Qwen3-VL processor / image-token layout and a 24-block ViT WITHOUT DeepStack.
This module re-applies the uspace modifications of `model/modeling_qwen3_vl.py` onto HF's
`qwen3_5` modeling, ADDITIVELY: nothing in the Qwen3-VL path is touched.

  * `UspaceQwen35ForConditionalGeneration` subclasses `Qwen3VLForConditionalGeneration` and
    reuses its ENTIRE uspace forward (depth head per frame, camera / scale heads, anchor
    self-normalisation, pair losses, distillation, DDP graph anchor) unchanged; only the
    backbone (`self.model`) is the Qwen3.5 one.
  * `UspaceQwen35Model` = HF `Qwen3_5Model` + the `<camera>` embedding scatter + the DPT
    feature taps. The uspace forward reads `outputs.deepstack_features` as the batch-flat
    visual-token features of the DPT's first three inputs; Qwen3.5 has no DeepStack, so they
    are the LLM hidden states at the visual tokens of the layers `config.dpt_tap_layers`
    (default full-attention layers 7 / 15 / 23; the 4th DPT input stays the final-normed
    last layer, as before). All 2560-d, so the DepthVLM DPT weights load shape-compatibly.
    `config.dpt_tap_norm`: "final" (default) passes the taps through the LLM's final RMSNorm
    (the residual stream of middle layers has large outlier channels; the DPT's own
    LayerNorm is shared by its 4 inputs), "none" uses them raw.
  * `UspaceQwen35TextModel`: K=1 only. Linear attention cannot take an arbitrary 4D mask, so
    stream-mask overlays are refused loudly (here and in the outer forward). Under flash
    attention the full-attention layers get consecutive text positions for a full-sequence
    forward (same fix as the Qwen3-VL fork: transformers infers packed sequences from the
    repeating mrope temporal row), and the decoder layers get those 2-D positions instead of
    HF's 3-D ones (HF passes the 3-D mrope ids into FA2's packed-sequence check).
  * Fast linear-attention kernels: transformers uses `fla` (flash-linear-attention) when it is
    importable at the time `transformers.models.qwen3_5.modeling_qwen3_5` is first imported.
    If it is not installed, this module appends USPACE_QWEN35_PYDEPS (optional: a directory with a
    pure-python fla 0.4.2 install; fla 0.4.2 works with torch 2.6 / triton 3.2) to sys.path first. `fast_kernel_status()` reports
    what is active. causal_conv1d is optional (its torch fallback is a depthwise conv1d).
  * DPT input switch (option), OFF by default (`dpt_taps` absent =
    "llm" = the behaviour above, unchanged): `setup_dpt_taps("vit", fuse)` attaches
    `depth_head.vit_taps` (DPTVitTaps): DepthVLM's three postshuffle `deepstack_merger_list`
    mergers applied to the (frozen, detached) ViT block 5 / 11 / 17 outputs, exactly
    Qwen3-VL's DeepStack taps -> the DPT's first three inputs as in DepthVLM. fuse="gated" adds
    g_i * P_i(final-norm(LLM layer 7/15/23)) to them (g_i zero-initialised). The modules live
    inside depth_head, so they train / clip / save / load with it.
  * GeoContext (= StreamLink in the paper, geo_context.py), OFF by default (`config.geo_context` absent =
    nothing changes): assigning `camera_head` attaches `camera_head.geo_context` (streaming sink + window + camera-
    memory blocks between the ViT and its merger, zero-init output) and a ViT-merger pre-hook; forward() runs inside
    geo_context.geo_context_scope, the backbone adds the GC camera token to the `<camera>` input rows, and the
    GC aux camera loss is added to the output loss.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from copy import deepcopy
from dataclasses import dataclass

# Optional directory holding a pure-python fla install (flash-linear-attention 0.4.2), used only when `fla` is not
# importable from site-packages. Normal installs: pip install flash-linear-attention==0.4.2 (GPU).
_DEFAULT_PYDEPS = ""


def _ensure_fla_on_path():
    """Make `fla` importable before transformers' qwen3_5 modeling is imported (it decides
    fast-path vs torch fallback at import time). USPACE_QWEN35_PYDEPS=none disables."""
    p = os.environ.get("USPACE_QWEN35_PYDEPS", _DEFAULT_PYDEPS)
    if importlib.util.find_spec("fla") is not None:
        return "site-packages"
    if p and p != "none" and os.path.isdir(os.path.join(p, "fla")):
        if p not in sys.path:
            sys.path.append(p)   # appended: an installed package always wins
        importlib.invalidate_caches()
        return p
    return None


FLA_SOURCE = _ensure_fla_on_path()

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from transformers import initialization as init  # noqa: E402
from transformers.masking_utils import create_causal_mask  # noqa: E402
from transformers.modeling_outputs import BaseModelOutputWithPast  # noqa: E402
from transformers.modeling_utils import PreTrainedModel  # noqa: E402
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf35  # noqa: E402
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config  # noqa: E402
from transformers.utils.generic import merge_with_config_defaults  # noqa: E402
from transformers.utils.output_capturing import capture_outputs  # noqa: E402

from ..modeling_qwen3_vl import Qwen3VLForConditionalGeneration, Qwen3VLModelOutputWithPast  # noqa: E402
from ..stream_mask import stream_mask_is_trivial  # noqa: E402

BASE_ARCH = "qwen3_5"
# Qwen3.5's added tokens end at 248076 (<|audio_pad|>); 248077..248319 are unused rows of the
# 248320-row embedding (tied with lm_head). The last row mirrors Qwen3-VL's 151935 choice.
QWEN35_CAMERA_TOKEN_ID = 248319
QWEN35_ADDED_TOKEN_RANGE = (248044, 248076)
DEFAULT_DPT_TAP_LAYERS = (7, 15, 23)
# ViT blocks whose outputs feed the DPT in "vit" mode = Qwen3-VL-4B's
# deepstack_visual_indexes (0-based block index, output of that block), = DepthVLM's DPT inputs.
DPT_VIT_LAYERS = (5, 11, 17)
DPT_TAP_MODES = ("llm", "vit")
DPT_LLM_FUSE_MODES = ("none", "gated")
# LoRA targets: full-attention + MLP names of the Qwen3-VL recipe, plus the Gated-DeltaNet
# projections (in_proj_b / in_proj_a (2560 -> 32) and conv1d are left out on purpose).
QWEN35_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                       "in_proj_qkv", "in_proj_z", "out_proj")
LINEAR_ATTN_LORA_NAMES = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")

# uspace config keys of Qwen3VLConfig (model/configuration_qwen3_vl.py) with the same legacy
# defaults, except camera_token_id, plus the Qwen3.5-port keys.
USPACE_QWEN35_DEFAULTS = {
    "enable_camera_head": False,
    "camera_token_id": QWEN35_CAMERA_TOKEN_ID,
    "rec_embed_dim": 2048,
    "rec_camera_trunk_depth": 4,
    "rec_camera_num_iterations": 4,
    "camera_loss_weight": 1.0,
    "rec_camera_loss_weight_trans": 1.0,
    "rec_camera_loss_weight_rot": 1.0,
    "rec_camera_loss_weight_focal": 0.5,
    "rec_camera_loss_type": "l1",
    "rec_camera_scale_loss_weight": 0.0,
    "rec_camera_scale_loss_type": "l1",
    "rec_camera_causal_attn": False,
    "enable_stream_attn": False,
    "keyframe_stride": 1,
    "stream_intra_frame_bidirectional": False,
    "distill_loss_weight": 0.0,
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
    "depth_head_type": "dpt",
    # --- Qwen3.5 port ---
    "uspace_base_arch": BASE_ARCH,
    "dpt_tap_layers": list(DEFAULT_DPT_TAP_LAYERS),
    "dpt_tap_norm": "final",
}


def fast_kernel_status() -> dict:
    """Which Gated-DeltaNet kernels transformers' qwen3_5 modeling uses."""
    return {
        "fla_chunk_gated_delta_rule": hf35.chunk_gated_delta_rule is not None,
        "fla_fused_rmsnorm_gated": hf35.FusedRMSNormGated is not None,
        "causal_conv1d": hf35.causal_conv1d_fn is not None,
        "fla_source": FLA_SOURCE,
    }


class UspaceQwen35Config(Qwen3_5Config):
    """Qwen3_5Config + the uspace keys (see USPACE_QWEN35_DEFAULTS). model_type stays
    "qwen3_5" so the plain Qwen3.5 checkpoint config loads into it."""

    model_type = "qwen3_5"

    def __init__(self, text_config=None, vision_config=None, **kwargs):
        uspace = {k: kwargs.pop(k, deepcopy(d)) for k, d in USPACE_QWEN35_DEFAULTS.items()}
        super().__init__(text_config=text_config, vision_config=vision_config, **kwargs)
        for k, v in uspace.items():
            setattr(self, k, v)


def _refuse_stream_overlays(stream_or_mask, stream_and_mask):
    if stream_or_mask is not None or stream_and_mask is not None:
        raise ValueError(
            "Qwen3.5 base: stream-mask overlays (keyframe_stride > 1 or intra-frame "
            "bidirectional) are not supported -- 24 of its 32 layers are Gated-DeltaNet linear "
            "attention, which is causal by construction and cannot take a 4D mask. Use "
            "--keyframe_stride 1 without --stream_intra_frame_bidirectional (K=1, plain causal).")


def validate_tap_layers(tap_layers, num_hidden_layers: int) -> list:
    taps = [int(x) for x in tap_layers]
    if len(taps) != 3:
        raise ValueError(f"dpt_tap_layers must name 3 LLM layers (the DPT's first 3 inputs), got {taps}")
    for t in taps:
        if not 0 <= t < num_hidden_layers:
            raise ValueError(f"dpt_tap_layers {taps}: layer {t} outside [0, {num_hidden_layers})")
    return taps


@dataclass
class UspaceQwen35TextOutput(BaseModelOutputWithPast):
    """BaseModelOutputWithPast + the DPT tap hidden states (one (B, L, C) tensor per tap)."""

    tap_hidden_states: tuple | None = None


class UspaceQwen35TextModel(hf35.Qwen3_5TextModel):
    """HF Qwen3_5TextModel + DPT layer taps + flash-attention position fix; refuses overlays."""

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values=None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        stream_or_mask=None,
        stream_and_mask=None,
        tap_layers=None,
        tap_norm: str = "final",
        **kwargs,
    ) -> UspaceQwen35TextOutput:
        _refuse_stream_overlays(stream_or_mask, stream_and_mask)
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if tap_norm not in ("final", "none"):
            raise ValueError(f"dpt_tap_norm must be 'final' or 'none', got {tap_norm!r}")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = hf35.Qwen3_5DynamicCache(config=self.config)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = position_ids[0]
            # see the module docstring: consecutive positions for a full-sequence flash forward
            if (str(getattr(self.config, "_attn_implementation", "")).startswith("flash")
                    and (past_key_values is None or past_key_values.get_seq_length() == 0)):
                text_position_ids = cache_position.view(1, -1).expand(inputs_embeds.shape[0], -1)

        causal_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=text_position_ids,
        )
        linear_attn_mask = self._update_linear_attn_mask(attention_mask, cache_position)

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        n_layers = self.config.num_hidden_layers
        tap_list = validate_tap_layers(tap_layers, n_layers) if tap_layers else []
        tap_set = set(tap_list)
        taps = {}
        for layer_idx, decoder_layer in enumerate(self.layers[:n_layers]):
            layer_mask = linear_attn_mask if decoder_layer.layer_type == "linear_attention" else causal_mask
            hidden_states = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=layer_mask,
                position_ids=text_position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                **kwargs,
            )
            if layer_idx in tap_set:
                taps[layer_idx] = hidden_states

        hidden_states = self.norm(hidden_states)
        tap_out = None
        if tap_list:
            tap_out = tuple(self.norm(taps[i]) if tap_norm == "final" else taps[i] for i in tap_list)

        return UspaceQwen35TextOutput(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
            tap_hidden_states=tap_out,
        )


class DPTVitTaps(nn.Module):
    """Optional "vit" DPT inputs (attached as `depth_head.vit_taps`, so its parameters are part of
    the depth head: depth param / clip group, saved in the checkpoint's `depth_head` dict).

    deepstack_merger_list[i] = Qwen3-VL's postshuffle Qwen3VLVisionPatchMerger (the class
    DepthVLM-4B was trained with; weights from its `model.visual.deepstack_merger_list.*`),
    applied to the output of ViT block layers[i] -> 2560-d per merged (2x2) visual token, in
    the order of the ViT merger output = the order of the visual tokens in the LLM sequence.
    fuse="gated": f_i = M_i(vit_i) + g_i * P_i(llm_i), llm_i = final-RMSNorm'd LLM hidden of
    layer dpt_tap_layers[i] at the same visual tokens, P_i Linear(H, H) (default init), g_i a
    per-channel vector initialised to 0 (step 0 == fuse "none", bit for bit).
    geo2: `gate_init` (train flag --dpt_llm_gate_init) sets every g_i entry to that value instead
    (0.0 = the original zero init, unchanged); the gate is a parameter, so eval loads it from the
    checkpoint whatever the init was."""

    def __init__(self, vision_config, llm_hidden: int, layers=DPT_VIT_LAYERS, fuse: str = "none",
                 gate_init: float = 0.0):
        super().__init__()
        from ..modeling_qwen3_vl import Qwen3VLVisionPatchMerger
        if fuse not in DPT_LLM_FUSE_MODES:
            raise ValueError(f"dpt_llm_fuse must be one of {DPT_LLM_FUSE_MODES}, got {fuse!r}")
        self.layers = [int(x) for x in layers]
        if len(self.layers) != 3:
            raise ValueError(f"DPT vit taps must name 3 ViT blocks, got {self.layers}")
        self.fuse = fuse
        self.deepstack_merger_list = nn.ModuleList(
            [Qwen3VLVisionPatchMerger(vision_config, use_postshuffle_norm=True) for _ in self.layers])
        if fuse == "gated":
            self.llm_proj = nn.ModuleList([nn.Linear(llm_hidden, llm_hidden, bias=True) for _ in self.layers])
            if float(gate_init) == 0.0:
                self.llm_gate = nn.ParameterList([nn.Parameter(torch.zeros(llm_hidden)) for _ in self.layers])
            else:   # geo2 GI: non-zero gate from step 0 (no RNG draw either way)
                self.llm_gate = nn.ParameterList([nn.Parameter(torch.full((llm_hidden,), float(gate_init)))
                                                  for _ in self.layers])

    def merge(self, i: int, vit_hidden: torch.Tensor, detach: bool = True) -> torch.Tensor:
        m = self.deepstack_merger_list[i]
        # frozen ViT: its block output enters detached (no backward into the ViT); --train_vit (S1 simple) passes
        # detach=False so the depth gradient reaches the tapped ViT blocks
        if detach:
            vit_hidden = vit_hidden.detach()
        return m(vit_hidden.to(m.linear_fc1.weight.dtype))

    def combine(self, i: int, vit_feat: torch.Tensor, llm_feat: torch.Tensor | None) -> torch.Tensor:
        if self.fuse != "gated":
            return vit_feat
        p = self.llm_proj[i]
        y = p(llm_feat.to(p.weight.dtype))
        # cast back to the merger output dtype: with g = 0 the result is vit_feat bit for bit
        return (vit_feat + self.llm_gate[i] * y).to(vit_feat.dtype)

    @torch.no_grad()
    def gate_rms(self) -> list:
        if self.fuse != "gated":
            return []
        return [float(g.detach().float().pow(2).mean().sqrt()) for g in self.llm_gate]


class _VitBlockCapture:
    """Context manager: forward hooks on visual.blocks[l] for l in layers, collecting the block
    outputs (detached) of exactly one visual-tower call. Hooks are removed on exit."""

    def __init__(self, visual, layers, detach=True):
        self.visual, self.layers, self.out, self.handles = visual, list(layers or []), {}, []
        self.detach = bool(detach)   # False: --train_vit (S1 simple), the taps stay in the ViT's graph

    def _hook(self, layer):
        def fn(_mod, _inp, out):
            if layer in self.out:
                raise RuntimeError(f"DPT vit taps: ViT block {layer} ran twice in one capture")
            t = out[0] if isinstance(out, (tuple, list)) else out
            self.out[layer] = t.detach() if self.detach else t
        return fn

    def __enter__(self):
        self.handles = [self.visual.blocks[l].register_forward_hook(self._hook(l)) for l in self.layers]
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []
        return False

    def result(self):
        missing = [l for l in self.layers if l not in self.out]
        if missing:
            raise RuntimeError(f"DPT vit taps: ViT blocks {missing} produced no output")
        return [self.out[l] for l in self.layers]


class UspaceQwen35Model(hf35.Qwen3_5Model):
    """HF Qwen3_5Model + `<camera>` scatter + DPT taps exposed as `deepstack_features`."""

    def __init__(self, config):
        hf35.Qwen3_5PreTrainedModel.__init__(self, config)
        self.visual = hf35.Qwen3_5VisionModel._from_config(config.vision_config)
        self.language_model = UspaceQwen35TextModel._from_config(config.text_config)
        self.rope_deltas = None
        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values=None,
        inputs_embeds: torch.FloatTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        cache_position: torch.LongTensor | None = None,
        camera_tokens: torch.Tensor | None = None,
        camera_token_id: int | None = None,
        stream_or_mask=None,
        stream_and_mask=None,
        **kwargs,
    ) -> Qwen3VLModelOutputWithPast:
        _refuse_stream_overlays(stream_or_mask, stream_and_mask)
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        image_mask = video_mask = None
        # optional "vit" DPT inputs (None = the default LLM-tap path, unchanged)
        vit_taps = self.__dict__.get("_dpt_vit_taps")
        vit_layers = vit_taps.layers if vit_taps is not None else None
        # S1 simple (--train_vit): the trainer sets _uspace_vit_tap_grad; absent = detached taps, as before
        tap_detach = not self.__dict__.get("_uspace_vit_tap_grad", False)
        ds_img = ds_vid = None
        if pixel_values is not None:
            with _VitBlockCapture(self.visual, vit_layers, detach=tap_detach) as cap:
                image_outputs = self.get_image_features(pixel_values, image_grid_thw, return_dict=True)
            if vit_taps is not None:
                ds_img = [vit_taps.merge(i, h, detach=tap_detach) for i, h in enumerate(cap.result())]
            image_embeds = torch.cat(image_outputs.pooler_output, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = self.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds,
                                                      image_features=image_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            with _VitBlockCapture(self.visual, vit_layers, detach=tap_detach) as cap:
                video_outputs = self.get_video_features(pixel_values_videos, video_grid_thw, return_dict=True)
            if vit_taps is not None:
                ds_vid = [vit_taps.merge(i, h, detach=tap_detach) for i, h in enumerate(cap.result())]
            video_embeds = torch.cat(video_outputs.pooler_output, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask = self.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds,
                                                      video_features=video_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        # <camera> rows -> learnable per-frame queries (row 0: first camera of a sample).
        if camera_tokens is not None and input_ids is not None and camera_token_id is not None:
            from ..camera_head_wrapper import scatter_camera_tokens
            inputs_embeds = scatter_camera_tokens(inputs_embeds, input_ids, camera_token_id, camera_tokens)
        # GeoContext (default off): + the GC camera token of frame t on its <camera> row
        gc_scope = self.__dict__.get("_uspace_gc_scope")
        if gc_scope is not None and input_ids is not None and camera_token_id is not None:
            inputs_embeds = gc_scope.inject(inputs_embeds, input_ids, camera_token_id)

        # Batch-flat visual-token mask (sample-major, sequence order) = the order of
        # Qwen3VLForConditionalGeneration._iter_visual_frames' deepstack offsets.
        visual_pos_masks = None
        if image_mask is not None:
            visual_pos_masks = image_mask[..., 0]
        if video_mask is not None:
            vm = video_mask[..., 0]
            visual_pos_masks = vm if visual_pos_masks is None else (visual_pos_masks | vm)

        if position_ids is None:
            position_ids = self.compute_3d_position_ids(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
            )

        tap_layers = None
        if visual_pos_masks is not None and past_key_values is None and (
                vit_taps is None or vit_taps.fuse == "gated"):
            tap_layers = list(getattr(self.config, "dpt_tap_layers", DEFAULT_DPT_TAP_LAYERS))
        if self.training and past_key_values is None:
            kwargs.setdefault("use_cache", False)

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            tap_layers=tap_layers,
            tap_norm=getattr(self.config, "dpt_tap_norm", "final"),
            **kwargs,
        )

        deepstack_features = None
        if vit_taps is not None:
            if visual_pos_masks is not None and past_key_values is None:
                # batch-flat visual-token order, joined like Qwen3VLModel joins DeepStack embeds
                if ds_img is not None and ds_vid is not None:
                    im = image_mask[..., 0][visual_pos_masks]
                    vm_ = video_mask[..., 0][visual_pos_masks]
                    vit_feats = []
                    for a, b in zip(ds_img, ds_vid):
                        j = a.new_zeros(int(visual_pos_masks.sum()), a.shape[-1])
                        j[im] = a
                        j[vm_] = b
                        vit_feats.append(j)
                else:
                    vit_feats = ds_img if ds_img is not None else ds_vid
                llm_feats = [None] * len(vit_feats)
                if tap_layers:
                    vm = visual_pos_masks.to(outputs.last_hidden_state.device)
                    llm_feats = [t[vm] for t in outputs.tap_hidden_states]
                deepstack_features = [vit_taps.combine(i, f, l)
                                      for i, (f, l) in enumerate(zip(vit_feats, llm_feats))]
        elif tap_layers:
            vm = visual_pos_masks.to(outputs.last_hidden_state.device)
            deepstack_features = [t[vm] for t in outputs.tap_hidden_states]

        return Qwen3VLModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=self.rope_deltas,
            deepstack_features=deepstack_features,
        )


class UspaceQwen35ForConditionalGeneration(Qwen3VLForConditionalGeneration):
    """uspace geometry model on a Qwen3.5 backbone; the forward is the Qwen3-VL uspace forward
    (inherited) after a K=1 check. Load with `.from_pretrained(<Qwen3.5 dir>)`, then
    `load_depthvlm_depth_head(model, <DepthVLM dir>)` to initialise the DPT head."""

    config_class = UspaceQwen35Config
    config: UspaceQwen35Config
    base_model_prefix = "model"
    _checkpoint_conversion_mapping = {}
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
    _no_split_modules = ["Qwen3_5DecoderLayer", "Qwen3_5VisionBlock"]
    _keys_to_ignore_on_load_unexpected = [r"^mtp.*"]
    _skip_keys_device_placement = "past_key_values"
    _supports_flash_attn = True
    _supports_sdpa = True
    _can_record_outputs = {
        "hidden_states": hf35.Qwen3_5DecoderLayer,
        "attentions": hf35.Qwen3_5Attention,
    }
    _is_stateful = True
    accepts_loss_kwargs = False

    def __init__(self, config):
        PreTrainedModel.__init__(self, config)
        validate_tap_layers(getattr(config, "dpt_tap_layers", DEFAULT_DPT_TAP_LAYERS),
                            config.text_config.num_hidden_layers)
        self.model = UspaceQwen35Model(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)

        depth_head_type = os.environ.get("DEPTHLM_DEPTH_HEAD_TYPE", getattr(config, "depth_head_type", "dpt"))
        if depth_head_type != "dpt":
            raise ValueError(f"Qwen3.5 base supports the DPT depth head only (got {depth_head_type!r})")
        config.depth_head_type = "dpt"
        from ..dpt_depth_head import DPTDepthHead
        self.depth_head = DPTDepthHead(
            dim_in=config.text_config.hidden_size,  # 2560 for Qwen3.5-4B
            features=256,
            out_channels=[256, 512, 1024, 1024],
        )
        if getattr(config, "enable_camera_head", False):
            from ..camera_head_wrapper import init_camera_head_modules
            cam_tok, cam_proj, cam_head = init_camera_head_modules(config)
            self.camera_tokens = cam_tok
            self.camera_projector = cam_proj
            self.camera_head = cam_head
        self.post_init()

    @torch.no_grad()
    def _init_weights(self, module):
        # = Qwen3_5PreTrainedModel._init_weights (its zero-arg super() cannot run on this class)
        PreTrainedModel._init_weights(self, module)
        if isinstance(module, hf35.Qwen3_5GatedDeltaNet):
            init.ones_(module.dt_bias)
            init.copy_(module.A_log, torch.empty_like(module.A_log).uniform_(0, 16).log_())
        elif isinstance(module, hf35.Qwen3_5RMSNorm):
            init.zeros_(module.weight)
        elif isinstance(module, hf35.Qwen3_5VisionRotaryEmbedding):
            inv_freq = 1.0 / (module.theta ** (torch.arange(0, module.dim, 2, dtype=torch.float) / module.dim))
            init.copy_(module.inv_freq, inv_freq)

    def setup_dpt_taps(self, mode: str = "llm", fuse: str = "none", merger_init: str | None = None,
                       log=print, vit_layers=DPT_VIT_LAYERS, gate_init: float = 0.0):
        """DPT input switch. mode "llm" (default): nothing changes (fuse must be "none").
        mode "vit": attach DPTVitTaps as depth_head.vit_taps (see its docstring), initialise
        the mergers from `merger_init` (DepthVLM-4B dir: model.visual.deepstack_merger_list.*,
        strict) or leave them for a checkpoint's depth_head state dict (eval), and record
        dpt_taps / dpt_vit_layers / dpt_llm_fuse on the config. The new modules are built
        under a forked CPU RNG, so the caller's RNG stream (head init order) is untouched."""
        if mode not in DPT_TAP_MODES:
            raise ValueError(f"dpt_taps must be one of {DPT_TAP_MODES}, got {mode!r}")
        if fuse not in DPT_LLM_FUSE_MODES:
            raise ValueError(f"dpt_llm_fuse must be one of {DPT_LLM_FUSE_MODES}, got {fuse!r}")
        if mode == "llm":
            if fuse != "none":
                raise ValueError("dpt_llm_fuse needs dpt_taps='vit'")
            return None
        if getattr(self.depth_head, "vit_taps", None) is not None:
            raise RuntimeError("setup_dpt_taps: depth_head.vit_taps already exists")
        vit_layers = [int(x) for x in vit_layers]
        if len(vit_layers) != 3 or not all(0 <= x < len(self.model.visual.blocks) for x in vit_layers):
            raise ValueError(f"ViT has {len(self.model.visual.blocks)} blocks; taps {vit_layers}")
        ref = next(self.depth_head.parameters())
        if float(gate_init) != 0.0 and fuse != "gated":
            raise ValueError("gate_init needs dpt_llm_fuse='gated' (geo2)")
        with torch.random.fork_rng(devices=[]):
            taps = DPTVitTaps(self.config.vision_config, self.config.text_config.hidden_size,
                              vit_layers, fuse, gate_init=gate_init)
        rep = {"mode": mode, "fuse": fuse, "vit_layers": vit_layers, "merger_init": None,
               "params_M": round(sum(p.numel() for p in taps.parameters()) / 1e6, 2)}
        if merger_init:
            sd = _read_safetensors_prefix(merger_init, "model.visual.deepstack_merger_list.")
            if not sd:
                raise ValueError(f"{merger_init} has no model.visual.deepstack_merger_list.* tensors")
            own = taps.deepstack_merger_list.state_dict()
            bad = {k: (tuple(v.shape), tuple(own[k].shape)) for k, v in sd.items()
                   if k in own and tuple(v.shape) != tuple(own[k].shape)}
            if bad or set(sd) != set(own):
                raise ValueError(f"deepstack_merger_list mismatch vs {merger_init}: shapes {bad} "
                                 f"missing {sorted(set(own) - set(sd))[:5]} unexpected {sorted(set(sd) - set(own))[:5]}")
            taps.deepstack_merger_list.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
            rep["merger_init"] = merger_init
            rep["merger_tensors"] = len(sd)
        taps.to(ref.device, ref.dtype)
        self.depth_head.vit_taps = taps                  # registered: trains / saves with depth_head
        self.model.__dict__["_dpt_vit_taps"] = taps      # unregistered reference for the backbone
        self.config.dpt_taps = mode
        self.config.dpt_vit_layers = list(vit_layers)
        self.config.dpt_llm_fuse = fuse
        if float(gate_init) != 0.0:     # recorded only when used (configs without it unchanged)
            self.config.dpt_llm_gate_init = float(gate_init)
        log(f"  [qwen3_5] DPT inputs 0-2 = ViT blocks {vit_layers} -> DepthVLM deepstack mergers"
            + (f" + gated LLM layers {list(self.config.dpt_tap_layers)} (g={float(gate_init):g} init)" if fuse == "gated" else "")
            + f" | {rep['params_M']}M params in depth_head.vit_taps | merger init "
            + (f"{merger_init} ({rep.get('merger_tensors')} tensors)" if merger_init else "<checkpoint / random>"))
        return rep

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        # GeoContext (default off): built from the config alone (camera_head.geo_context + merger hook)
        if name == "camera_head" and value is not None and getattr(
                getattr(self, "config", None), "geo_context", None):
            from .geo_context import attach_geo_context
            attach_geo_context(self, value)

    def forward(self, *args, **kwargs):
        gc = getattr(getattr(self, "camera_head", None), "geo_context", None)   # GeoContext
        if gc is not None:
            import inspect
            from .geo_context import finish_forward, geo_context_scope
            names = list(inspect.signature(Qwen3VLForConditionalGeneration.forward).parameters)[1:]
            a = {**dict(zip(names, args)), **kwargs}
            with geo_context_scope(self, gc, a.get("input_ids"), a.get("image_grid_thw"), a.get("video_grid_thw"),
                                   has_images=a.get("pixel_values") is not None,
                                   has_videos=a.get("pixel_values_videos") is not None) as sc:
                out = self._forward_checked(*args, **kwargs)
                return finish_forward(self, gc, sc, out, a.get("camera_pose_labels"), a.get("geom_ok"))
        return self._forward_checked(*args, **kwargs)

    def _forward_checked(self, *args, **kwargs):
        if getattr(self.config, "enable_stream_attn", False) and not stream_mask_is_trivial(self.config):
            raise ValueError(
                "Qwen3.5 base supports K=1 only (keyframe_stride 1, causal intra-frame): got "
                f"keyframe_stride={getattr(self.config, 'keyframe_stride', None)} "
                f"stream_intra_frame_bidirectional="
                f"{getattr(self.config, 'stream_intra_frame_bidirectional', None)}; Gated-DeltaNet "
                "linear attention cannot take the stream-mask overlays.")
        return super().forward(*args, **kwargs)


def _read_safetensors_prefix(ckpt_dir: str, prefix: str) -> dict:
    """{key-without-prefix: tensor} of every tensor whose name starts with `prefix` in a HF
    checkpoint dir (single model.safetensors or a sharded index)."""
    import json
    from safetensors import safe_open

    idx = os.path.join(ckpt_dir, "model.safetensors.index.json")
    if os.path.isfile(idx):
        wm = json.load(open(idx))["weight_map"]
        files = sorted({f for k, f in wm.items() if k.startswith(prefix)})
    else:
        files = ["model.safetensors"]
    out = {}
    for fn in files:
        with safe_open(os.path.join(ckpt_dir, fn), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith(prefix):
                    out[k[len(prefix):]] = f.get_tensor(k)
    return out


def load_depthvlm_depth_head(model, depthvlm_dir: str, log=print) -> dict:
    """Initialise model.depth_head from DepthVLM-4B's `depth_head.*` (strict, shape-checked).
    DepthVLM's only non-backbone weights are the DPT head (+ the tied lm_head); its ViT /
    LLM belong to Qwen3-VL and are not transferable. Returns a report dict."""
    sd = _read_safetensors_prefix(depthvlm_dir, "depth_head.")
    if not sd:
        raise ValueError(f"{depthvlm_dir} has no depth_head.* tensors")
    own = model.depth_head.state_dict()
    bad = {k: (tuple(v.shape), tuple(own[k].shape)) for k, v in sd.items()
           if k in own and tuple(v.shape) != tuple(own[k].shape)}
    if bad:
        raise ValueError(f"depth_head shape mismatch vs {depthvlm_dir}: {bad}")
    missing = sorted(set(own) - set(sd))
    unexpected = sorted(set(sd) - set(own))
    if missing or unexpected:
        raise ValueError(f"depth_head keys differ: missing {missing[:5]} unexpected {unexpected[:5]}")
    ref = next(iter(own.values()))
    model.depth_head.load_state_dict({k: v.to(ref.dtype) for k, v in sd.items()}, strict=True)
    n = sum(v.numel() for v in sd.values())
    rep = {"source": depthvlm_dir, "tensors": len(sd), "params_M": round(n / 1e6, 2)}
    log(f"  [qwen3_5] depth_head initialised from DepthVLM ({len(sd)} tensors, {n / 1e6:.1f}M params): "
        f"{depthvlm_dir}")
    return rep


def validate_qwen35_camera_token_id(camera_token_id: int, vocab_size: int) -> None:
    """The <camera> id must be an embedding row (< vocab_size) outside Qwen3.5's added-token
    range and above it (no string tokenizes to 248077..vocab-1)."""
    lo, hi = QWEN35_ADDED_TOKEN_RANGE
    if not (hi < int(camera_token_id) < int(vocab_size)):
        raise ValueError(f"Qwen3.5 camera_token_id={camera_token_id} must lie in the unused tail "
                         f"({hi + 1}..{vocab_size - 1}); added tokens are {lo}..{hi}")


def check_lora_targets(targets) -> list:
    """Warn-level check: LoRA target names that reach Qwen3.5's linear-attention layers."""
    return [t for t in targets if t in LINEAR_ATTN_LORA_NAMES]


__all__ = [
    "BASE_ARCH",
    "QWEN35_CAMERA_TOKEN_ID",
    "QWEN35_LORA_TARGETS",
    "DEFAULT_DPT_TAP_LAYERS",
    "DPT_VIT_LAYERS",
    "DPTVitTaps",
    "UspaceQwen35Config",
    "UspaceQwen35TextModel",
    "UspaceQwen35Model",
    "UspaceQwen35ForConditionalGeneration",
    "load_depthvlm_depth_head",
    "fast_kernel_status",
    "check_lora_targets",
    "validate_qwen35_camera_token_id",
]
