"""Qwen3-VL (HF transformers >= 4.57 / 5.x) adapter, following the model card usage:
processor.apply_chat_template -> qwen_vl_utils.process_vision_info(image_patch_size=16) -> processor(..., do_resize=False)
-> model.generate. Greedy decoding (the benchmarks' official settings use greedy / temperature 0).

Video items arrive as pre-sampled frame lists + real timestamps (see adapters/base.py). Frames are resized with
qwen_vl_utils' own pixel budget for videos (VIDEO_MAX_TOKEN_NUM=768 tokens per 2-frame temporal patch, total budget
MODEL_SEQ_LEN), and the real timestamps are handed to the processor through VideoMetadata(fps=1000,
frames_indices=round(t*1000)) so the "<t seconds>" prompt tokens Qwen3-VL inserts are the true video times.
"""
from __future__ import annotations

import copy
import os

import torch
from PIL import Image

from .base import ChatVLM

_TS_SCALE = 1000.0


def _open(x):
    if isinstance(x, Image.Image):
        return x.convert("RGB")
    return Image.open(x).convert("RGB")


class Qwen3VL(ChatVLM):
    def __init__(self, model_path: str, name: str = "qwen3vl_4b", attn: str = "flash_attention_2",
                 dtype=torch.bfloat16, device: str = "cuda", image_max_pixels: int | None = None,
                 video_max_pixels: int | None = None, video_total_pixels: int | None = None):
        from transformers import AutoProcessor
        try:
            from transformers import Qwen3VLForConditionalGeneration as M
        except ImportError:  # pragma: no cover
            from transformers import AutoModelForImageTextToText as M
        import transformers
        import qwen_vl_utils  # noqa: F401
        self.name = name
        try:
            self.model = M.from_pretrained(model_path, dtype=dtype, attn_implementation=attn, device_map=device)
        except TypeError:  # transformers 4.x uses torch_dtype
            self.model = M.from_pretrained(model_path, torch_dtype=dtype, attn_implementation=attn, device_map=device)
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.image_max_pixels = image_max_pixels
        self.video_max_pixels = video_max_pixels
        self.video_total_pixels = video_total_pixels
        self.info = {"model": name, "path": model_path, "dtype": str(dtype), "attn": attn,
                     "transformers": transformers.__version__,
                     "qwen_vl_utils": getattr(qwen_vl_utils, "__version__", "0.0.14?"),
                     "image_max_pixels": image_max_pixels, "video_max_pixels": video_max_pixels,
                     "video_total_pixels": video_total_pixels, "decoding": "greedy"}

    # ---- message conversion -------------------------------------------------------------------------------
    def _prep(self, messages):
        """Return (qwen messages for the chat template, images, videos, video_metadata)."""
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
                    mx = c.get("max_pixels", self.image_max_pixels)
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
                    for key, dflt in (("max_pixels", self.video_max_pixels), ("total_pixels", self.video_total_pixels),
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

    @torch.inference_mode()
    def generate(self, messages, max_new_tokens: int = 64, chat_template_kwargs: dict | None = None, **kw) -> str:
        msgs, images, videos, metas = self._prep(messages)
        add_gen = msgs[-1]["role"] != "assistant"
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen,
                                                  **(chat_template_kwargs or {}))
        self.last_prompt_text = text
        inputs = self.processor(text=[text], images=images, videos=videos, video_metadata=metas,
                                do_resize=False, do_sample_frames=False, return_tensors="pt", padding=True)
        inputs = inputs.to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                                  top_p=None, top_k=None, repetition_penalty=None)
        gen = out[0, inputs["input_ids"].shape[1]:]
        self.last_num_input_tokens = int(inputs["input_ids"].shape[1])
        return self.processor.decode(gen, skip_special_tokens=True).strip()
