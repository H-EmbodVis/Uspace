"""Print the camera_head.pt path that the evaluation loaders read, for any form of a Uspace checkpoint:

  * a release directory (config.json format uspace_release_v1, tools/export_checkpoint.py) or a Hugging Face id of one
    (e.g. Catalan258/Uspace-4B): rebuilt once into the training layout by uspace_infer.checkpoint.materialize
    (cache: $USPACE_CACHE, default ~/.cache/uspace);
  * a training step directory (checkpoints/step_N, holding camera_head.pt, lora_stepN/, vit_stepN.safetensors,
    sem_state.pt) or its camera_head.pt.

    python eval/resolve_ckpt.py <checkpoint>          -> prints /abs/path/camera_head.pt
    python eval/resolve_ckpt.py --base <checkpoint>   -> "forced /abs/path/llm" for a merged full-weights release
                                                         (its own LLM must be used; USPACE_BASE_MODEL / _CKPT are
                                                         to be ignored), else "default <recorded base id>"
"""
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, REPO)


def resolve(path_or_id):
    from uspace_infer import checkpoint as C
    pt = C.find_training_ckpt(path_or_id)
    if pt:
        return pt
    local = C.resolve_local(path_or_id)
    pt = C.find_training_ckpt(local)
    if pt:
        return pt
    if C.is_release_dir(local):
        return C.materialize(local)
    raise SystemExit(f"{path_or_id}: neither a release directory nor a training checkpoint (camera_head.pt)")


def base_of(path_or_id):
    """The base MLLM an evaluation must load for this checkpoint: ("forced", <release>/llm) for a merged
    full-weights release, else ("default", recorded base id / dir, possibly empty)."""
    from uspace_infer import checkpoint as C
    local = path_or_id if C.find_training_ckpt(path_or_id) else C.resolve_local(path_or_id)
    cfg = C.read_release_config(local)
    if (cfg.get("lora") or {}).get("merged"):
        return "forced", os.path.join(local, "llm")
    return "default", cfg.get("base_model") or ""


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a not in ("-h", "--help")]
    if len(args) != len(sys.argv) - 1 or not args or len(args) > 2 or (len(args) == 2 and args[0] != "--base"):
        print(__doc__)
        sys.exit(0 if len(sys.argv) == 2 else 2)
    if args[0] == "--base":
        print(" ".join(base_of(args[1])).strip())
    else:
        print(resolve(args[0]))
