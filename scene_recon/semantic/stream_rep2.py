"""rep2 STREAM frames (Qwen's own video handling, used by the streaming engine for rep2-trained models).

A streamed frame in the GeoVR / Qwen3-VL video format = a one-temporal-patch video: the frame twice (temporal patch 2),
sized by the qwen_vl_utils video path at max_pixels per frame (the same path as SceneReconCollator._rep2_batch and the
semantic offline "video_rep2" items, so a frame gives the same pixels in a geometry window, an offline video and a
stream turn), preceded in the token stream by its Qwen timestamp "<t seconds>" (semantic.layout.StreamLayout rep2).

    pv, grid = rep2_frames(processor, [pil, ...], max_pixels)   # pixel_values_videos, video_grid_thw rows (1, h, w)

Used by the training collator (semantic.data.MixedStreamCollator, semantic_cfg "stream_rep2") and the streaming engine
(semantic.engine.StreamingUspace) for the turn layout, and by the engine's plain layout of rep2 geometry checkpoints.
"""
from __future__ import annotations


def rep2_frames(proc, frames, max_pixels=262144):
    """One rep2 video per frame -> (pixel_values_videos, video_grid_thw) with one (1, h, w) row per frame. The
    timestamps given to the processor do not change the pixels (the token stream carries its own timestamps)."""
    from .offline_format import prep_messages
    vids, metas = [], []
    for i, f in enumerate(frames):
        msgs = [{"role": "user", "content": [{"type": "video", "video": [f, f], "timestamps": [float(i), float(i)],
                                              "max_pixels": int(max_pixels)}]}]
        _m, _imgs, v, mt = prep_messages(msgs)
        vids += list(v)
        metas += list(mt)
    out = proc.video_processor(videos=vids, video_metadata=metas, do_resize=False, do_sample_frames=False,
                               return_tensors="pt")
    grid = out["video_grid_thw"]
    if grid.shape[0] != len(frames) or bool((grid[:, 0] != 1).any()):
        raise RuntimeError(f"rep2_frames: expected one (1, h, w) grid row per frame, got {grid.tolist()}")
    return out["pixel_values_videos"], grid
