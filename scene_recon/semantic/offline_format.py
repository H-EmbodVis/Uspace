"""Offline (non-streaming) sample format = the official offline evaluation input (semantic/offline_chat.py, the
Qwen3-VL-style chat adapter used for Qwen3.5): a single user turn [images / one video] + text, Qwen3.5 chat template
with the generation prompt in non-thinking mode, then the answer + <|im_end|>; loss on the answer only. No
<camera>, no state tokens, no turn format.

`prep_messages` is a verbatim copy of eval/spatial_eval/adapters/qwen3vl.py::Qwen3VL._prep (training must not depend
on the evaluation package). Both paths must produce the same token IDs and pixel tensors.
"""
from __future__ import annotations

import os
import sys

from PIL import Image

# Frame sizing / resizing follows qwen-vl-utils 0.0.14 (the first release whose fetch_image / fetch_video take
# `image_patch_size`); older releases resize differently. Optional: USPACE_QVU_PATH = a directory that must provide
# the qwen_vl_utils module (it is put first on sys.path).
QVU = os.environ.get("USPACE_QVU_PATH", "")
QVU_VERSION = "0.0.14"
_TS_SCALE = 1000.0


def _ensure_qvu():
    """Import qwen_vl_utils and check that it is the 0.0.14 API (fetch_image / fetch_video with image_patch_size).
    An installed distribution must be version 0.0.14; a copy pinned with USPACE_QVU_PATH is checked by API only."""
    import inspect
    if QVU:
        if sys.path[:1] != [QVU]:
            if QVU in sys.path:
                sys.path.remove(QVU)
            sys.path.insert(0, QVU)
        m = sys.modules.get("qwen_vl_utils")
        if m is not None and not str(getattr(m, "__file__", "")).startswith(QVU):
            for k in [k for k in list(sys.modules) if k == "qwen_vl_utils" or k.startswith("qwen_vl_utils.")]:
                del sys.modules[k]
    import qwen_vl_utils
    if QVU:
        if not str(qwen_vl_utils.__file__).startswith(QVU):
            raise ImportError(f"qwen_vl_utils resolved to {qwen_vl_utils.__file__}, expected the copy in {QVU}")
    else:
        from importlib import metadata
        try:
            ver = metadata.version("qwen-vl-utils")
        except metadata.PackageNotFoundError:
            ver = None
        if ver is not None and ver != QVU_VERSION:
            raise ImportError(f"qwen-vl-utils=={ver} is installed; Uspace needs qwen-vl-utils=={QVU_VERSION} "
                              f"(pip install qwen-vl-utils=={QVU_VERSION})")
    for fn in ("fetch_image", "fetch_video"):
        if "image_patch_size" not in inspect.signature(getattr(qwen_vl_utils, fn)).parameters:
            raise ImportError(f"qwen_vl_utils.{fn} has no image_patch_size ({qwen_vl_utils.__file__}); "
                              f"install qwen-vl-utils=={QVU_VERSION}")
    return qwen_vl_utils


def _open(x):
    if isinstance(x, Image.Image):
        return x.convert("RGB")
    with Image.open(x) as im:
        return im.convert("RGB")


def prep_messages(messages, image_max_pixels=None, video_max_pixels=None, video_total_pixels=None):
    """(qwen messages for the chat template, images, videos, video_metadata) -- = Qwen3VL._prep."""
    _ensure_qvu()
    from qwen_vl_utils import fetch_image, fetch_video
    from transformers.video_utils import VideoMetadata
    msgs, images, videos, metas = [], [], [], []
    for m in messages:
        content = m["content"]
        if isinstance(content, str):
            msgs.append({"role": m["role"], "content": [{"type": "text", "text": content}]})
            continue
        new = []
        for c in content:
            if c["type"] == "text":
                new.append({"type": "text", "text": c["text"]})
            elif c["type"] == "image":
                ele = {"image": _open(c["image"])}
                mx = c.get("max_pixels", image_max_pixels)
                if mx:
                    ele["max_pixels"] = mx
                if c.get("min_pixels"):
                    ele["min_pixels"] = c["min_pixels"]
                images.append(fetch_image(ele, image_patch_size=16))
                new.append({"type": "image"})
            elif c["type"] == "video":
                frames = [_open(f) for f in c["video"]]
                ts = list(c["timestamps"])
                if len(frames) % 2:  # Qwen3-VL temporal patch = 2 frames; same padding as qwen_vl_utils
                    frames.append(frames[-1])
                    ts.append(ts[-1])
                ele = {"video": frames, "sample_fps": 1.0}
                for key, dflt in (("max_pixels", video_max_pixels), ("total_pixels", video_total_pixels),
                                  ("min_pixels", None)):
                    v = c.get(key, dflt)
                    if v:
                        ele[key] = v
                vid, _meta = fetch_video(ele, image_patch_size=16, return_video_metadata=True)
                videos.append(vid)
                metas.append(VideoMetadata(total_num_frames=len(frames), fps=_TS_SCALE,
                                           frames_indices=[int(round(t * _TS_SCALE)) for t in ts]))
                new.append({"type": "video"})
            else:
                raise ValueError(c["type"])
        msgs.append({"role": m["role"], "content": new})
    return msgs, images or None, videos or None, metas or None


MODEL_KEYS = ("input_ids", "attention_mask", "pixel_values", "image_grid_thw", "pixel_values_videos",
              "video_grid_thw")


def build_offline_inputs(processor, messages, answer=None, image_max_pixels=None, video_max_pixels=None,
                         video_total_pixels=None, enable_thinking=False):
    """-> (inputs dict of tensors (batch 1), prompt_len, answer ids). With `answer`, its tokens + <|im_end|> are
    appended after the generation prompt (= what the evaluated model is asked to produce)."""
    import torch
    msgs, images, videos, metas = prep_messages(messages, image_max_pixels, video_max_pixels, video_total_pixels)
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=enable_thinking)
    inputs = processor(text=[text], images=images, videos=videos, video_metadata=metas, do_resize=False,
                       do_sample_frames=False, return_tensors="pt", padding=True)
    out = {k: inputs[k] for k in MODEL_KEYS if k in inputs}
    L0 = int(out["input_ids"].shape[1])
    ans = []
    if answer is not None:
        tok = processor.tokenizer
        ans = list(tok.encode(str(answer), add_special_tokens=False)) + [int(tok.convert_tokens_to_ids("<|im_end|>"))]
        out["input_ids"] = torch.cat([out["input_ids"], torch.tensor([ans], dtype=out["input_ids"].dtype)], 1)
        out["attention_mask"] = torch.ones_like(out["input_ids"])
    out["_text"] = text
    return out, L0, ans


def build_offline_multiturn_inputs(processor, messages, image_max_pixels=None, video_max_pixels=None,
                                   video_total_pixels=None, enable_thinking=False, add_vision_id=True):
    """Multi-round training sample (ost_chat): messages = user / assistant turns with the ground-truth
    answers as assistant contents, rendered by the chat template in ONE sequence (add_generation_prompt=False) exactly
    as the official multi-round evaluation renders its history (ostbench.run_item: add_vision_id=True). Qwen3.5's
    template puts the empty think block only before the LAST assistant turn, so the last turn equals the evaluation
    prompt + answer token for token and every earlier turn equals the evaluation history. -> (inputs, text). The
    answer positions come from answer_spans() on the final input_ids (after any <camera> insertion)."""
    msgs, images, videos, metas = prep_messages(messages, image_max_pixels, video_max_pixels, video_total_pixels)
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False,
                                         enable_thinking=enable_thinking, add_vision_id=add_vision_id)
    inputs = processor(text=[text], images=images, videos=videos, video_metadata=metas, do_resize=False,
                       do_sample_frames=False, return_tensors="pt", padding=True)
    out = {k: inputs[k] for k in MODEL_KEYS if k in inputs}
    out["_text"] = text
    return out, text


def answer_spans(ids, tokenizer):
    """[(start, end)) token ranges of every assistant answer in ids (1-D list): after '<|im_start|>assistant\\n' and
    an optional empty '<think>\\n\\n</think>\\n\\n', up to and including '<|im_end|>' (the token the model must emit
    to stop, as build_offline_inputs appends it to single answers)."""
    im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    head = tokenizer.encode("assistant\n", add_special_tokens=False)
    think = tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
    spans, i, n = [], 0, len(ids)
    while i < n:
        if ids[i] == im_start and ids[i + 1:i + 1 + len(head)] == head:
            s = i + 1 + len(head)
            if ids[s:s + len(think)] == think:
                s += len(think)
            e = s
            while e < n and ids[e] != im_end:
                e += 1
            if e >= n:
                raise ValueError("answer_spans: assistant turn without <|im_end|>")
            spans.append((s, e + 1))
            i = e + 1
        else:
            i += 1
    return spans
