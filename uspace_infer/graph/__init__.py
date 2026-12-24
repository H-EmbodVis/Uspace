"""Graph engine: the per-frame path of the Uspace streaming engine replayed as CUDA graphs.

    pipe = UspacePipeline.from_pretrained(ckpt, graph=True)        # implies fast=True

Three wrappers are installed on the loaded engine (the engine and model code are not modified):
  * llm.GraphLM       the language-model pass of a frame turn (static KV / Gated-DeltaNet state);
  * vision.GraphVis   ViT + StreamLink + merger of a frame;
  * camera.GraphCam   the camera head, incremental (one token per block) instead of a full recompute.
The depth head, the scale head and answer decoding stay on the standard path. Outputs agree with the standard path up
to bf16 / fp32 rounding; `tools/time_stream.py --check` measures the differences and the per-frame latency.

Requirements: a CUDA GPU, the LoRA merged into the base weights (fast=True), the "turn" layout. FlashAttention-2
(`flash-attn`) is used for the KV-cache attention when installed (attn="matmul" otherwise) and liger-kernel for
fused RMSNorm / SwiGLU kernels when installed; both are optional.
"""
import importlib.util


class GraphRuntime:
    def __init__(self, wrappers, info):
        self.wrappers, self.info = wrappers, info

    def set_enabled(self, on):
        """Wrappers pass every call through to the standard path while disabled (switch only between streams)."""
        for w in self.wrappers.values():
            w.enabled = bool(on)

    def stats(self):
        return {k: dict(w.stats) for k, w in self.wrappers.items()}

    @property
    def pool_versions(self):
        return tuple(w.pool_version for w in self.wrappers.values())


def enable_graph(engine, llm=True, vision=True, camera=True, attn="auto", fused="auto", bucket=8192, vis_bucket=384,
                 cam_bucket=384, max_graphs=24, log=None):
    """Install the CUDA-graph wrappers on a loaded streaming engine (LoRA merged). Returns a GraphRuntime.

    attn: "flash" (FlashAttention-2 KV-cache kernel), "matmul", or "auto" (flash when flash-attn is installed).
    fused: True / False / "auto" (liger-kernel RMSNorm / SwiGLU kernels on the language model when installed).
    bucket: KV capacity step of the language model in tokens (a frame turn is about 250 tokens);
    vis_bucket / cam_bucket: capacity steps of StreamLink's camera rows and of the camera-head cache in frames.
    """
    import torch
    if not torch.cuda.is_available() or engine.dev.type != "cuda":
        raise RuntimeError("the graph engine needs a CUDA device")
    log = log or (lambda *a, **k: None)
    if attn == "auto":
        attn = "flash" if importlib.util.find_spec("flash_attn") is not None else "matmul"
    info = {"attn": attn, "fused": False}
    auto_fused = fused == "auto"
    if auto_fused:
        fused = importlib.util.find_spec("liger_kernel") is not None
    wrappers = {}
    if llm:
        from . import llm as L
        if fused:
            try:
                info["fused"] = bool(L.apply_fused(engine, log=log))
            except Exception as exc:  # noqa: BLE001  (e.g. another liger-kernel version than the validated one)
                if not auto_fused:
                    raise
                log(f"[graph] fused kernels skipped: {exc}")
        wrappers["llm"] = L.enable(engine, bucket=bucket, attn=attn, max_graphs=max_graphs, log=log)
    if vision:
        from . import vision as V
        wrappers["vis"] = V.enable(engine, cam_bucket=vis_bucket, log=log)
    if camera:
        from . import camera as K
        wrappers["cam"] = K.enable(engine, bucket=cam_bucket, log=log)
    info["wrappers"] = sorted(wrappers)
    return GraphRuntime(wrappers, info)
