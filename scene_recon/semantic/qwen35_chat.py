"""Plain Qwen3.5 (no Uspace heads / LoRA) as a ChatVLM for the official benchmark runners (eval/spatial_eval/bench:
VSI-Bench, MindCube-Tiny, OST-Bench multi-round). Same message conversion / greedy decoding as the Qwen3-VL chat
adapter (eval/spatial_eval/adapters/qwen3vl.py); non-thinking mode (enable_thinking=False ->
"<think>\\n\\n</think>\\n\\n" after the generation prompt). The Qwen3.5 linear-attention layers use the
flash-linear-attention kernels (fla 0.4.2) when installed (pip install flash-linear-attention==0.4.2, or put a copy on
USPACE_FLA_PATH).
Base weights: USPACE_BASE_CKPT (HF id or local dir), default Qwen/Qwen3.5-4B.
"""
from __future__ import annotations

import os
import sys

import torch

FLA = os.environ.get("USPACE_FLA_PATH", "")
QWEN35 = os.environ.get("USPACE_BASE_CKPT", "Qwen/Qwen3.5-4B")


def build_qwen35_chat(model_path=QWEN35, attn="sdpa", **kw):
    """attn sdpa: HF's flash-attention path mistakes Qwen3.5's repeating mrope rows for packed sequences and
    crashes (illegal memory access) -- the uspace fork fixes that, plain HF does not."""
    if FLA and FLA not in sys.path:
        sys.path.append(FLA)
    # qwen_vl_utils must be the 0.0.14 API (older releases lack image_patch_size)
    from semantic.offline_format import _ensure_qvu
    _ensure_qvu()
    from spatial_eval.adapters.qwen3vl import Qwen3VL

    class Qwen35Chat(Qwen3VL):
        def __init__(self, model_path, name="qwen35_4b", attn="sdpa", dtype=torch.bfloat16,
                     device="cuda", image_max_pixels=None, video_max_pixels=None, video_total_pixels=None):
            from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration as M
            import transformers
            import qwen_vl_utils  # noqa: F401
            self.name = name
            self.model = M.from_pretrained(model_path, dtype=dtype, attn_implementation=attn, device_map=device)
            self.model.eval()
            # eos: without a generation_config.json, HF generate stops only at <|endoftext|> (config eos 248044). The plain model emits <|endoftext|> right after <|im_end|>, but
            # uspace checkpoints (trained on multi-turn streams) continue with "\n<|im_start|>user ..." up to
            # max_new_tokens. Stop at <|im_end|> or <|endoftext|>, as the official Qwen chat generation configs do
            # (Qwen3-VL: eos_token_id [<|im_end|>, <|endoftext|>]). USPACE_QWEN35_EOS_IM_END=0 restores the old stop.
            tok = AutoProcessor.from_pretrained(model_path).tokenizer
            self.eos_ids = [int(tok.convert_tokens_to_ids("<|endoftext|>"))]
            if os.environ.get("USPACE_QWEN35_EOS_IM_END", "1") == "1":
                self.eos_ids = [int(tok.convert_tokens_to_ids("<|im_end|>"))] + self.eos_ids
            self.model.generation_config.eos_token_id = self.eos_ids
            self.model.generation_config.pad_token_id = int(tok.convert_tokens_to_ids("<|endoftext|>"))
            self.processor = AutoProcessor.from_pretrained(model_path)
            self.image_max_pixels = image_max_pixels
            self.video_max_pixels = video_max_pixels
            self.video_total_pixels = video_total_pixels
            try:
                import fla  # noqa: F401
                fla_ok = True
            except Exception:  # noqa: BLE001
                fla_ok = False
            self.info = {"model": name, "path": model_path, "dtype": str(dtype), "attn": attn,
                         "transformers": transformers.__version__, "fla": fla_ok, "thinking": False,
                         "image_max_pixels": image_max_pixels, "video_max_pixels": video_max_pixels,
                         "video_total_pixels": video_total_pixels, "decoding": "greedy",
                         "eos_token_id": self.eos_ids}

        def generate(self, messages, max_new_tokens=64, chat_template_kwargs=None, **k):
            ck = dict(chat_template_kwargs or {})
            ck.setdefault("enable_thinking", False)
            return super().generate(messages, max_new_tokens=max_new_tokens, chat_template_kwargs=ck, **k)

    return Qwen35Chat(model_path, attn=attn, **kw)
