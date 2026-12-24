"""Run a Uspace evaluation script on a Qwen3.5-base checkpoint.

    python3 scene_recon/run_qwen35.py scene_recon/bench/infer_relpose_distance.py --ckpt <camera_head.pt> <usual args>
    python3 scene_recon/run_qwen35.py scene_recon/eval_scene_recon.py <usual args>

Before the target script runs, `model.Qwen3VLForConditionalGeneration` is swapped for the
Qwen3.5 class (with the checkpoint's DPT tap layers) and USPACE_BASE_CKPT defaults to the
Qwen3.5 weights, so eval_scene_recon.load_model -- and everything built on it -- loads the
Qwen3.5 backbone. No scoring file is edited for this (scene_recon/code_stamp.py hashes the scoring files); the
wrapper's own code identity is added under "qwen35_port" (when --out is given).

Refuses a checkpoint whose config is not a Qwen3.5-base run. (The opposite misuse -- a
Qwen3.5 checkpoint through the plain scripts -- fails when the LoRA adapter is loaded: its
q_proj is 2560 -> 8192 and there are 32 layers, vs 4096 / 36 in Qwen3-VL.)
"""
import glob
import hashlib
import json
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, PROJECT)
sys.path.insert(0, HERE)


def _ckpt_config(argv):
    import torch
    for a in argv:
        if a.endswith(".pt") and os.path.isfile(a):
            sd = torch.load(a, map_location="cpu", weights_only=False, mmap=True)
            return a, dict((sd.get("config") or {}) if isinstance(sd, dict) else {})
    return None, None


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    if len(sys.argv) < 2 or not sys.argv[1].endswith(".py"):
        raise SystemExit(__doc__)
    target = os.path.abspath(sys.argv[1])
    argv = sys.argv[1:]
    ckpt, ck = _ckpt_config(argv[1:])
    if ck is not None and ck.get("base_arch") != "qwen3_5":
        raise SystemExit(f"[run_qwen35] {ckpt} is not a Qwen3.5-base checkpoint "
                         f"(config base_arch={ck.get('base_arch')!r}); run the script directly")
    os.environ["USPACE_BASE_ARCH"] = "qwen3_5"
    from model.qwen35 import QWEN35_DEFAULT_CKPT
    os.environ.setdefault("USPACE_BASE_CKPT", (ck or {}).get("base_ckpt") or QWEN35_DEFAULT_CKPT)

    import model as model_pkg
    from model.qwen35 import UspaceQwen35ForConditionalGeneration, fast_kernel_status

    taps = list((ck or {}).get("dpt_tap_layers") or []) or None
    tap_norm = (ck or {}).get("dpt_tap_norm")
    # DPT input structure from the checkpoint config (absent = "llm", the released models)
    dpt_taps = (ck or {}).get("dpt_taps") or "llm"
    dpt_fuse = (ck or {}).get("dpt_llm_fuse") or "none"
    dpt_vit_layers = list((ck or {}).get("dpt_vit_layers") or []) or None
    # GeoContext (absent = off): likewise set before the camera head is built; camera_head.geo_context loads with it
    geo_ctx = (ck or {}).get("geo_context") or None

    class UspaceQwen35Eval(UspaceQwen35ForConditionalGeneration):
        @classmethod
        def from_pretrained(cls, *a, **k):
            m = super().from_pretrained(*a, **k)
            if taps:
                m.config.dpt_tap_layers = taps
            if tap_norm:
                m.config.dpt_tap_norm = tap_norm
            if dpt_taps != "llm":
                # mergers (+ gated fuse) are built empty here; eval_scene_recon.load_model then
                # loads them strictly with the checkpoint's depth_head state dict
                m.setup_dpt_taps(dpt_taps, dpt_fuse, merger_init=None,
                                 log=lambda msg: print(f"[run_qwen35] {msg.strip()}", flush=True),
                                 **({"vit_layers": dpt_vit_layers} if dpt_vit_layers else {}))
            if geo_ctx:
                m.config.geo_context = dict(geo_ctx)
                print(f"[run_qwen35] geo_context {geo_ctx} (camera_head.geo_context; USPACE_GC_ABLATE="
                      f"{os.environ.get('USPACE_GC_ABLATE', '') or '<on>'})", flush=True)
            print(f"[run_qwen35] Qwen3.5 backbone {a[0] if a else ''} | DPT taps "
                  f"{m.config.dpt_tap_layers} ({m.config.dpt_tap_norm}) | kernels {fast_kernel_status()}",
                  flush=True)
            return m

    UspaceQwen35Eval.__name__ = "UspaceQwen35ForConditionalGeneration"
    model_pkg.Qwen3VLForConditionalGeneration = UspaceQwen35Eval

    sys.argv = argv
    sys.path.insert(0, os.path.dirname(target))   # as `python3 <target>` would
    try:
        runpy.run_path(target, run_name="__main__")
    finally:
        out = None
        if "--out" in argv and argv.index("--out") + 1 < len(argv):
            out = argv[argv.index("--out") + 1]
        if out and os.path.isfile(out) and out.endswith(".json"):
            try:
                d = json.load(open(out))
                files = sorted(glob.glob(os.path.join(PROJECT, "model", "qwen35", "*.py")))
                d["qwen35_port"] = {
                    "base_arch": "qwen3_5",
                    "base_ckpt": os.environ.get("USPACE_BASE_CKPT"),
                    "dpt_tap_layers": taps, "dpt_tap_norm": tap_norm,
                    **({"dpt_taps": dpt_taps, "dpt_llm_fuse": dpt_fuse} if dpt_taps != "llm" else {}),
                    **({"geo_context": geo_ctx, "gc_ablate": os.environ.get("USPACE_GC_ABLATE", "")}
                       if geo_ctx else {}),
                    "files": {os.path.relpath(p, PROJECT): _sha(p) for p in files
                              + [os.path.abspath(__file__)]},
                }
                json.dump(d, open(out, "w"), indent=1)
            except Exception as exc:  # noqa: BLE001 (annotation only)
                print(f"[run_qwen35] could not annotate {out}: {exc}", flush=True)


if __name__ == "__main__":
    main()
