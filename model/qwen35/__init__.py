"""Qwen3.5 backbone of Uspace (Uspace-4B / Uspace-9B are built on Qwen3.5-4B / Qwen3.5-9B).

Kept in a sub-package so that the Qwen3-VL code path in `model/*.py` stays unchanged. Importing it needs
transformers >= 5.2 (qwen3_5).

Base selection: USPACE_BASE_ARCH = qwen3_vl (default) | qwen3_5 (Uspace; set by the training config and the
inference / evaluation loaders).
"""
import os

BASE_ARCHS = ("qwen3_vl", "qwen3_5")
QWEN35_DEFAULT_CKPT = "Qwen/Qwen3.5-4B"
# Optional checkpoint to initialise the DPT depth head from (USPACE_QWEN35_DEPTH_INIT). None = random init, which is
# what the released models use (the training config sets USPACE_QWEN35_DEPTH_INIT=none explicitly).
DEPTHVLM_DEFAULT_CKPT = os.environ.get("USPACE_DEPTH_INIT_CKPT") or None


def base_arch() -> str:
    """USPACE_BASE_ARCH (default qwen3_vl); refuses unknown values."""
    arch = os.environ.get("USPACE_BASE_ARCH", "qwen3_vl").strip() or "qwen3_vl"
    if arch not in BASE_ARCHS:
        raise ValueError(f"USPACE_BASE_ARCH={arch!r}; expected one of {BASE_ARCHS}")
    return arch


def __getattr__(name):
    # Lazy: `from model.qwen35 import base_arch` must not import transformers' qwen3_5.
    if name in ("UspaceQwen35ForConditionalGeneration", "UspaceQwen35Config", "UspaceQwen35Model",
                "UspaceQwen35TextModel", "load_depthvlm_depth_head", "fast_kernel_status",
                "check_lora_targets", "QWEN35_CAMERA_TOKEN_ID", "QWEN35_LORA_TARGETS",
                "DEFAULT_DPT_TAP_LAYERS", "QWEN35_ADDED_TOKEN_RANGE", "validate_tap_layers",
                "validate_qwen35_camera_token_id", "BASE_ARCH"):
        from . import modeling_qwen35_uspace as m
        return getattr(m, name)
    raise AttributeError(name)
