"""
Dual-stream streaming (StreamVGGT-style) attention-mask utilities.

The scene-recon model runs ONE LLM forward over a single sequence that mixes
[dense-frame visual tokens] + [per-frame <camera> query tokens] + [language
tokens]. This module builds the per-token segment metadata and the two
mask-overlay functions that turn the standard causal mask into the dual-stream
mask:

  * Visual part  -> INTER-frame causal (frame t sees frames <= t, never future
                    frames). INTRA-frame is causal by default; set
                    config.stream_intra_frame_bidirectional=True to relax it to
                    block-causal (StreamVGGT-style, all patches of one frame
                    mutually visible). Default OFF -- see the note below.
  * Language part -> autoregressive AND, for language->visual attention, only
                    keyframe visual tokens are visible (non-keyframe dense
                    frames are invisible to language).
  * Geometry queries (`<camera>` tokens, one per frame, inserted right after
                    each `<|vision_end|>`) -> EXEMPT from the keyframe-only
                    rule. They are not visual tokens by id, so without the
                    exemption they get classified as "language" and lose sight
                    of their own frame's pixels whenever that frame is not a
                    keyframe (with K=4 that blinded 3 of every 4 pose queries).
                    Plain causal already restricts them to frames <= their own,
                    so the exemption alone restores correct streaming pose.

Why intra-frame bidirectional defaults to OFF
---------------------------------------------
Qwen3-VL is pretrained with causal attention between visual patches. Making
intra-frame attention bidirectional strictly ADDS information, yet measured
depth accuracy got worse (scannetpp d1 85.0 -> 73.8 vs the dense-causal
joint20 baseline) -- the signature of a train/pretrain distribution shift that
outweighs the information gain, which LoRA-sized capacity cannot absorb. The
switch is kept so the choice stays an A/B rather than a deletion.

The overlays plug into transformers 5.2's `create_causal_mask` via its
`or_mask_function` / `and_mask_function` hooks. The final mask computed by
transformers is:

    final = (causal OR or_fn) AND and_fn AND padding

so `build_stream_mask_fns` returns (or_fn, and_fn) matching that combination:
  - or_fn RELAXES the causal base to allow intra-frame kv>q (future patches of
    the SAME frame). Returned as None when intra-frame bidirectional is off,
    which leaves the causal base untouched.
  - and_fn TIGHTENS the result: inter-frame causal for visual, and the
    language-sees-only-keyframes rule (with the geometry-query exemption).

Mask functions are vmap-traced by transformers (custom hooks force use_vmap),
so (b, h, q, kv) arrive as scalar index tensors and tensor indexing like
`frame_id[b, q]` is valid inside the trace context.
"""

from __future__ import annotations

import torch


def stream_mask_is_trivial(config) -> bool:
    """True when the overlays change nothing: keyframe_stride <= 1 (every frame is a keyframe, so
    rule B always holds) and intra-frame attention stays causal (or_fn is None). Rule A
    (visual->visual inter-frame causal) holds on every causal pair because frames sit in
    sequence order. The forward then skips the overlays (exact), which keeps sdpa on its
    is_causal path and allows flash attention (whose mask interface ignores or/and functions)."""
    k = int(getattr(config, "keyframe_stride", 1) or 1)
    return k <= 1 and not bool(getattr(config, "stream_intra_frame_bidirectional", False))


def build_stream_segments(
    model,
    input_ids: torch.LongTensor,
    image_grid_thw: torch.LongTensor | None,
    video_grid_thw: torch.LongTensor | None,
    keyframe_stride: int,
) -> dict:
    """Build per-token segment metadata for the dual-stream mask.

    Args:
        model: a module exposing `_iter_visual_frames` and `config` (needs
            `image_token_id` / `video_token_id`, optionally `camera_token_id`).
        input_ids: (B, L) token ids.
        image_grid_thw / video_grid_thw: grid tensors, forwarded verbatim to
            `_iter_visual_frames`.
        keyframe_stride: K. A visual frame is a keyframe iff
            (frame_in_sample % K == 0). K<=1 => every frame is a keyframe.

    Returns:
        dict with four (B, L) tensors on input_ids.device:
          - frame_id (long): frame index within its sample, for visual patch
            tokens AND for the `<camera>` query token that follows the frame;
            -1 for everything else.
          - is_vision (bool): True where the token is an image/video patch token.
          - is_keyframe_tok (bool): is_vision AND the token's frame is a keyframe.
          - is_geom_query (bool): True at `<camera>` token positions. These are
            per-frame geometry queries, not language, so `and_fn` exempts them
            from the language-sees-only-keyframes rule.
    """
    device = input_ids.device
    B, L = input_ids.shape
    cfg = model.config
    image_token_id = cfg.image_token_id
    video_token_id = cfg.video_token_id

    # is_vision: purely from token ids (no iteration needed).
    is_vision = (input_ids == image_token_id) | (input_ids == video_token_id)

    # frame_id: fill per-frame spans via the existing single-pass walker.
    frame_id = torch.full((B, L), -1, dtype=torch.long, device=device)
    for frame in model._iter_visual_frames(input_ids, image_grid_thw, video_grid_thw):
        b = frame["sample_idx"]
        lo = frame["visual_token_lo"]
        hi = frame["visual_token_hi"]
        frame_id[b, lo:hi] = frame["frame_in_sample"]

    K = max(int(keyframe_stride), 1)
    if K <= 1:
        is_keyframe_tok = is_vision
    else:
        is_keyframe_tok = is_vision & (frame_id % K == 0) & (frame_id >= 0)

    # Geometry queries: the `<camera>` token sits right after each
    # `<|vision_end|>` (insert_camera_after_vision_end, camera_head_wrapper.py).
    # Its id is NOT image/video, so is_vision is False and it would fall under
    # the language rule. Give it the frame_id of the most recent visual block
    # via cummax (robust to any gap between vision_end and the camera token),
    # and flag it so and_fn can exempt it.
    camera_token_id = getattr(cfg, "camera_token_id", None)
    if camera_token_id is not None:
        is_geom_query = input_ids == camera_token_id
        if is_geom_query.any():
            # cummax over the -1-filled frame_id yields "latest frame so far".
            latest_frame = torch.cummax(frame_id, dim=1).values
            frame_id = torch.where(is_geom_query, latest_frame, frame_id)
    else:
        is_geom_query = torch.zeros_like(is_vision)

    return {
        "frame_id": frame_id,
        "is_vision": is_vision,
        "is_keyframe_tok": is_keyframe_tok,
        "is_geom_query": is_geom_query,
    }


def build_stream_mask_fns(segments: dict, intra_frame_bidirectional: bool = False):
    """Return (or_fn, and_fn) overlay mask functions capturing `segments`.

    Both functions take (batch_idx, head_idx, q_idx, kv_idx) as scalar index
    tensors (vmap-traced by transformers) and return a bool. See module docstring
    for how transformers combines them with the causal base and padding.

    Args:
        segments: output of `build_stream_segments`.
        intra_frame_bidirectional: when True, `or_fn` relaxes the causal base so
            patches of the SAME frame see each other in both directions
            (StreamVGGT block-causal). When False (default) `or_fn` is None and
            intra-frame attention stays causal, matching Qwen3-VL pretraining.

    Returns:
        (or_fn | None, and_fn).
    """
    frame_id = segments["frame_id"]
    is_vision = segments["is_vision"]
    is_keyframe_tok = segments["is_keyframe_tok"]
    is_geom_query = segments["is_geom_query"]

    or_fn = None
    if intra_frame_bidirectional:
        def or_fn(batch_idx, head_idx, q_idx, kv_idx):  # noqa: F811
            # Relax the causal base: allow intra-frame bidirectional attention,
            # i.e. same visual frame block may attend kv>q (future same-frame
            # patch). Restricted to visual<->visual so the geometry query, which
            # now shares its frame's frame_id, does not gain acausal sight.
            q_vis = is_vision[batch_idx, q_idx]
            kv_vis = is_vision[batch_idx, kv_idx]
            same_frame = (frame_id[batch_idx, q_idx] == frame_id[batch_idx, kv_idx]) & (
                frame_id[batch_idx, q_idx] >= 0
            )
            return q_vis & kv_vis & same_frame

    def and_fn(batch_idx, head_idx, q_idx, kv_idx):
        # Tighten the result with two rules.
        q_vis = is_vision[batch_idx, q_idx]
        kv_vis = is_vision[batch_idx, kv_idx]
        q_frame = frame_id[batch_idx, q_idx]
        kv_frame = frame_id[batch_idx, kv_idx]
        # Rule A: visual->visual must be inter-frame causal (no future frames).
        #   Same-frame (q_frame==kv_frame) trivially satisfies >=, so any
        #   OR-relaxed intra-frame bidirectional edges survive.
        vis_to_vis_ok = (~(q_vis & kv_vis)) | (q_frame >= kv_frame)
        # Rule B: language->visual only lands on keyframe visual tokens. The
        #   per-frame `<camera>` geometry queries are NOT language: exempt them,
        #   otherwise a pose query on a non-keyframe frame cannot see the very
        #   pixels it must regress from. Plain causal still bounds them to
        #   frames <= their own.
        q_lang = ~q_vis & ~is_geom_query[batch_idx, q_idx]
        lang_to_vis_ok = (~(q_lang & kv_vis)) | is_keyframe_tok[batch_idx, kv_idx]
        return vis_to_vis_ok & lang_to_vis_ok

    return or_fn, and_fn
