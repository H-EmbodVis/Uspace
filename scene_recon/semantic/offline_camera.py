"""<camera> tokens in OFFLINE samples, identical in training and in the official offline evaluation (semantic_cfg
"offline_camera": true; on in the released recipe, for every offline source incl. SPAR and VSI).

Rule (one function for both sides): one <camera> right after every <|vision_end|> of the tokenised offline input
(model.camera_head_wrapper.insert_camera_after_vision_end, the geometry collator's own helper). For an image that is
one camera per image; for a Qwen3.5 video one per temporal block of 2 frames (the processor emits one
<|vision_start|>..<|vision_end|> per block: 32 VSI frames -> 16 cameras). The embedding of every <camera> is the learned
camera query (camera_tokens[0] for the first camera of a sample, [1] for the rest: scatter_camera_tokens, as the uspace
model does).

  * training: MixedStreamDataset._build_offline -> insert_camera(inputs) (the prompt length grows by the inserted count);
    the uspace model embeds the cameras itself.
  * evaluation: offline_chat.build_uspace_offline_chat reads the checkpoint's semantic cfg; with "offline_camera" it wraps
    the chat's processor (every processor output gets the same insertion) and hooks the HF model's input embedding to
    scatter the checkpoint's camera_tokens. Checkpoints without the key evaluate exactly as before.
The official benchmark protocol (questions, frames, prompts, decoding, scoring) is unchanged; Cambrian-P evaluates
VSI-Bench with its camera tokens the same way (eval_config.json use_camera_tokens).

semantic_cfg "video_as_images": true (option, aligned with geometry training; the released recipe uses "video_rep2"
below): EVERY video input, in training (offline items: VSI-590K, LLaVA-Video, CinePile) and in every evaluation
(VSI-Bench, OVO-S, any benchmark message with a video), is fed as its frames as separate images (same order, no
timestamps), the SAME frame count as the video sampling: one <camera> and one depth map per frame. Per-frame pixel
budget "video_frame_max_pixels" (262144 = the geometry collator's max_pixels) for every frame (no resolution
drop for long videos; an optional "video_total_max_pixels" per-video cap exists, default off). Tokens: VSI-Bench 32
frames 5,323 -> 7,605; OVO-S 128 frames 15,035 -> 27,013; LLaVA-Video / CinePile 32 frames ~6.0k -> ~7.5k.
video_to_images is the one rule both sides call. ("vsi_video_as_images" = the earlier VSI-only key, read as the same.)

semantic_cfg "video_rep2": true (released recipe; GeoVR video format; exclusive with video_as_images): every video stays a VIDEO
(Qwen video template, one "<t seconds>" + vision block per temporal patch) with every frame and its timestamp repeated
x2, so each temporal patch of 2 holds ONE frame: the ViT input is that frame encoded as an image, and there is one
vision block, one <camera>, one depth map and one GC frame per frame, as in geometry training, plus the true timestamps.
Per-frame budget "video_frame_max_pixels" (262144; qwen_vl_utils' video path rounds frames to multiples of 64 px:
640x480 -> 576x384 = 216 tokens, images 576x416 = 234). video_rep2 is the one rule both sides call. Base Qwen3.5-4B on
VSI-Bench (official 32 frames): video 54.37, images 33.38 (MC answered with CoT), rep2 55.81.
"""
from __future__ import annotations

import os
import sys

import torch

# the uspace root (model/ = the camera helpers shared with the model) on sys.path: the offline evaluation runs with only
# scene_recon/ on it; resolved from this file, so a code snapshot uses its own model/
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.append(_ROOT)

VIDEO_FRAME_MAX_PIXELS = 262144        # = the geometry collator's per-frame budget (train_scene_recon --max_pixels)
VIDEO_TOTAL_MAX_PIXELS = None    # no per-video cap (no resolution drop for long videos)


def video_budget(cfg):
    """(per-frame cap, per-sample cap) of a semantic cfg with video_as_images, or None when off."""
    if not (cfg.get("video_as_images") or cfg.get("vsi_video_as_images")):
        return None
    return (int(cfg.get("video_frame_max_pixels", cfg.get("vsi_frame_max_pixels", VIDEO_FRAME_MAX_PIXELS))),
            cfg.get("video_total_max_pixels", VIDEO_TOTAL_MAX_PIXELS))
SEQ_KEYS_ZERO = ("mm_token_type_ids", "token_type_ids")      # (B, L) side channels: 0 at an inserted <camera>


def video_to_images(messages, max_pixels=VIDEO_FRAME_MAX_PIXELS, total_pixels=VIDEO_TOTAL_MAX_PIXELS):
    """Every {"type": "video"} content item -> one {"type": "image", "max_pixels"} per frame (same order, timestamps
    dropped), max_pixels = min(max_pixels, total_pixels // n_frames of that video); everything else unchanged.
    Returns (new messages, number of videos converted)."""
    out, n = [], 0
    for m in messages:
        c = m.get("content")
        if not isinstance(c, list):
            out.append(m)
            continue
        new = []
        for x in c:
            if isinstance(x, dict) and x.get("type") == "video":
                n += 1
                frames = list(x["video"])
                px = int(max_pixels if not total_pixels else min(max_pixels, int(total_pixels) // max(1, len(frames))))
                new.extend({"type": "image", "image": f, "max_pixels": px} for f in frames)
            else:
                new.append(x)
        out.append(dict(m, content=new))
    return out, n


def video_rep2_px(cfg):
    """Per-frame pixel budget of semantic_cfg "video_rep2" (GeoVR video format), None when off; refuses video_rep2
    together with video_as_images."""
    if not cfg.get("video_rep2"):
        return None
    if cfg.get("video_as_images") or cfg.get("vsi_video_as_images"):
        raise ValueError("semantic_cfg: video_rep2 and video_as_images are exclusive")
    return int(cfg.get("video_frame_max_pixels", cfg.get("vsi_frame_max_pixels", VIDEO_FRAME_MAX_PIXELS)))


def video_rep2(messages, max_pixels=VIDEO_FRAME_MAX_PIXELS):
    """Every {"type": "video"} content item -> the same video item with every frame and its timestamp repeated x2 (one
    frame per temporal patch, its own timestamp) and max_pixels per frame; everything else unchanged (GeoVR-MLLM
    utils/preprocess.py get_repeat_video_inputs). Returns (new messages, number of videos converted)."""
    out, n = [], 0
    for m in messages:
        c = m.get("content")
        if not isinstance(c, list):
            out.append(m)
            continue
        new = []
        for x in c:
            if isinstance(x, dict) and x.get("type") == "video":
                n += 1
                new.append(dict(x, video=[f for f in x["video"] for _ in (0, 1)],
                                timestamps=[t for t in x["timestamps"] for _ in (0, 1)], max_pixels=int(max_pixels)))
            else:
                new.append(x)
        out.append(dict(m, content=new))
    return out, n


def token_ids(tokenizer, camera_token_id):
    return {"vision_end": int(tokenizer.convert_tokens_to_ids("<|vision_end|>")), "camera": int(camera_token_id),
            "pad": int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)}


def insert_camera(inputs, ids):
    """inputs: dict-like with input_ids (B, L) [+ attention_mask, (B, L) side channels]. Returns (new dict of the same
    keys, per-row inserted counts). Everything else (pixel values, grids) is passed through unchanged."""
    from model.camera_head_wrapper import insert_camera_after_vision_end
    x = inputs["input_ids"]
    am = inputs.get("attention_mask")
    new_ids, new_am = insert_camera_after_vision_end(x, am if am is not None else torch.ones_like(x),
                                                     vision_end_id=ids["vision_end"], camera_token_id=ids["camera"],
                                                     pad_token_id=ids["pad"])
    out = dict(inputs)
    out["input_ids"] = new_ids
    if am is not None:
        out["attention_mask"] = new_am
    counts = (x == ids["vision_end"]).sum(1).tolist()
    for k in SEQ_KEYS_ZERO:
        v = inputs.get(k)
        if torch.is_tensor(v) and v.shape == x.shape:
            rows = []
            for b in range(x.shape[0]):
                r = []
                for tok, t in zip(x[b].tolist(), v[b].tolist()):
                    r.append(t)
                    if tok == ids["vision_end"]:
                        r.append(0)
                rows.append(r + [0] * (new_ids.shape[1] - len(r)))
            out[k] = torch.tensor(rows, dtype=v.dtype)
    return out, counts


class _ProcessorProxy:
    """Wraps a HF processor: __call__ output gets insert_camera; every other attribute is the processor's."""

    def __init__(self, processor, ids):
        object.__setattr__(self, "_p", processor)
        object.__setattr__(self, "_ids", ids)

    def __call__(self, *a, **k):
        out = self._p(*a, **k)
        if "input_ids" not in out:
            return out
        new, _ = insert_camera(dict(out), self._ids)
        for key, v in new.items():
            out[key] = v
        return out

    def __getattr__(self, name):
        return getattr(self._p, name)

    def __setattr__(self, name, value):
        setattr(self._p, name, value)


def camera_embed_hook(camera_tokens, camera_token_id):
    """Forward hook for the input embedding module: rows of <camera> -> the learned camera queries (first / rest per
    sample), = model.camera_head_wrapper.scatter_camera_tokens on the embedding output."""
    from model.camera_head_wrapper import scatter_camera_tokens
    cam = camera_tokens.detach()

    def hook(module, inputs, output):
        ids = inputs[0] if inputs else None
        if ids is None or not torch.is_tensor(ids) or not bool((ids == camera_token_id).any()):
            return output
        return scatter_camera_tokens(output, ids, camera_token_id, cam.to(device=output.device, dtype=output.dtype))
    return hook


def attach_for_eval(chat, ckpt_dict, log=print, bench=None):
    """offline_chat: make the chat feed a checkpoint exactly as it was trained. semantic cfg "offline_camera": insert +
    embed the cameras; "video_as_images": every video as per-frame images. Returns the info record (None = neither
    key: chat unchanged)."""
    cfg = (ckpt_dict.get("config") or {}).get("semantic") or {}
    rec = {}
    rp = video_rep2_px(cfg)
    if rp is not None:          # GeoVR video format, every benchmark, the same rule as training
        orig2 = chat.generate

        def generate2(messages, *a, **k):
            return orig2(video_rep2(messages, rp)[0], *a, **k)
        chat.generate = generate2
        rec["video_rep2"] = {"frame_max_pixels": rp, "bench": bench}
        log(f"[uspace-offline] video_rep2: video inputs fed in the GeoVR video format (every frame x2 = one frame per "
            f"temporal patch, own timestamp; <= {rp} px per frame), as in training")
    vb = video_budget(cfg)
    if vb is not None:          # every benchmark: the same rule as training (bench only recorded)
        orig = chat.generate

        def generate(messages, *a, **k):
            return orig(video_to_images(messages, *vb)[0], *a, **k)
        chat.generate = generate
        rec["video_as_images"] = {"frame_max_pixels": vb[0], "total_max_pixels": vb[1], "bench": bench}
        log(f"[uspace-offline] video_as_images: video inputs fed as per-frame images (<= {vb[0]} px each, <= {vb[1]} px "
            f"per video), as in training")
    if cfg.get("offline_camera"):
        cam_id = (ckpt_dict.get("config") or {}).get("camera_token_id") or cfg.get("_camera_token_id")
        if cam_id is None:
            raise ValueError("offline_camera checkpoint without camera_token_id in its config")
        cam = ckpt_dict.get("camera_tokens")
        if cam is None or cam.dim() != 2 or cam.shape[0] != 2:
            raise ValueError(f"offline_camera checkpoint: camera_tokens missing or not (2, H): "
                             f"{None if cam is None else tuple(cam.shape)}")
        ids = token_ids(chat.processor.tokenizer, cam_id)
        emb = chat.model.get_input_embeddings()
        if cam.shape[1] != emb.weight.shape[1] or int(cam_id) >= emb.weight.shape[0]:
            raise ValueError(f"camera_tokens {tuple(cam.shape)} / id {cam_id} do not fit the embedding "
                             f"{tuple(emb.weight.shape)}")
        chat.processor = _ProcessorProxy(chat.processor, ids)
        h = emb.register_forward_hook(camera_embed_hook(cam.float(), int(cam_id)))
        chat._uspace_camera_hook = h
        rec["offline_camera"] = {"camera_token_id": int(cam_id), "rule": "<camera> after every <|vision_end|>",
                                 "camera_tokens": list(cam.shape)}
        log(f"[uspace-offline] offline_camera: <camera> ({cam_id}) after every <|vision_end|>, learned camera queries "
            f"{tuple(cam.shape)} scattered into the input embedding")
    if not rec:
        return None
    chat.info.update(rec)
    return rec
