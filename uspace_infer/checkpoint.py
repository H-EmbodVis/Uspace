"""Uspace release checkpoint format (``uspace_release_v1``) and its conversion to the layout the loader reads.

A release directory holds only what inference needs::

    config.json               format, base model id, training step, model config, streaming (state-token) settings
    heads.safetensors         <camera> embeddings, camera projector, camera head (incl. StreamLink), scale head,
                              DPT depth head -- fp32, exactly as trained
    vit.safetensors           the trained vision encoder + merger (bf16, the weights the evaluation loads)
    state_head.safetensors    the 3 x hidden state-token matrix (Silence / Standby / Response)
    lora/adapter_config.json  LoRA (rank 16) on every linear layer of the LLM, UNMERGED, fp32
    lora/adapter_model.safetensors

In this adapter-style layout the base LLM is not redistributed: ``config.json["base_model"]`` names the Hugging Face
id (``Qwen/Qwen3.5-4B``). The PUBLISHED layout is the full-weights one produced from it by ``tools/merge_release.py``:
``llm/`` (the base LLM with the LoRA merged and the trained ViT baked in, plus tokenizer / processor files) replaces
``vit.safetensors`` and ``lora/``, with ``config.json["lora"]["merged"] = true`` and ``base_model = "llm"`` -- a
self-contained directory, nothing downloaded at load time.

The evaluation loader (``scene_recon/eval_scene_recon.load_model``, used by ``scene_recon/semantic/engine.py``) reads
a training checkpoint (``camera_head.pt`` + ``lora_step<N>/`` + ``vit_step<N>.safetensors`` + ``sem_state.pt`` in one
directory). :func:`materialize` rebuilds exactly that layout from a release directory in a local cache (symlinks for
the LoRA and ViT files, one ``torch.save`` for the heads), so the published weights run through the same code path
as every number in the paper.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections import OrderedDict

FORMAT = "uspace_release_v1"
HEAD_MODULES = ("camera_projector", "camera_head", "camera_scale_head", "depth_head")
HEAD_TENSORS = ("camera_tokens",)
# checkpoint-config keys that only describe training (data sampling, optimiser, launcher arguments, data-mix notes)
TRAIN_ONLY_KEYS = ("source_sampling", "optim", "train_args", "semantic", "frames_sampling")
DEFAULT_BASE_MODEL = {"qwen3_5": "Qwen/Qwen3.5-4B"}
PUBLIC_BASE_MODELS = ("Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B")


# ------------------------------------------------------------------------------------------------ helpers
def _torch():
    import torch
    return torch


def is_release_dir(path):
    p = os.path.join(path, "config.json")
    if not os.path.isfile(p):
        return False
    try:
        with open(p) as f:
            return json.load(f).get("format") == FORMAT
    except (OSError, ValueError):
        return False


def find_training_ckpt(path):
    """A training step directory or its ``camera_head*.pt`` -> the ``.pt`` path (None if neither)."""
    if os.path.isfile(path) and path.endswith(".pt"):
        return os.path.abspath(path)
    if os.path.isdir(path):
        for name in ("camera_head.pt", "camera_head_final.pt"):
            p = os.path.join(path, name)
            if os.path.isfile(p):
                return os.path.abspath(p)
    return None


def resolve_local(path_or_id, kind="checkpoint"):
    """A local directory / file, else a Hugging Face repo id downloaded with huggingface_hub (honours HF_HUB_OFFLINE,
    HF_HOME, ...)."""
    if os.path.exists(path_or_id):
        return os.path.abspath(path_or_id)
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover
        raise FileNotFoundError(f"{kind} {path_or_id!r} is not a local path and huggingface_hub is missing") from exc
    return snapshot_download(repo_id=path_or_id)


def prune_config(cfg, base_model):
    """Model config of a training checkpoint without the training-only keys; base_ckpt -> the public base id."""
    out = {k: v for k, v in cfg.items() if k not in TRAIN_ONLY_KEYS}
    out["base_ckpt"] = base_model
    vt = out.get("vit_train")
    if isinstance(vt, dict):
        out["vit_train"] = {k: vt[k] for k in ("format", "n_tensors", "numel") if k in vt}
        # Older training runs used a different project prefix for the same ViT layout.
        if str(vt.get("format")).endswith("_vit_v1"):
            out["vit_train"]["format"] = "uspace_vit_v1"
    return out


def infer_base_model(cfg):
    """Hugging Face id of the base MLLM a training config was built on: the recorded ``base_ckpt`` if it is a public
    id, else matched by its directory name (a local copy of ``Qwen3.5-4B`` / ``Qwen3.5-9B``), else the arch default."""
    rec = str(cfg.get("base_ckpt") or "")
    if rec in PUBLIC_BASE_MODELS:
        return rec
    name = os.path.basename(rec.rstrip("/"))
    for hf_id in PUBLIC_BASE_MODELS:
        if name == hf_id.split("/")[1]:
            return hf_id
    return DEFAULT_BASE_MODEL.get(cfg.get("base_arch") or "")


def _tensor_bytes(t):
    return t.numel() * t.element_size()


# ------------------------------------------------------------------------------------------------ export
def collect_release(ckpt_pt, base_model=None, model_name=None):
    """Everything a release needs from a training checkpoint, without writing anything.

    Returns a dict: ``tensors`` {file: OrderedDict(name -> tensor)}, ``copies`` {release relpath: source path},
    ``config`` (config.json content), ``skipped`` (files in the step directory that are not published)."""
    torch = _torch()
    from safetensors import safe_open

    sd = torch.load(ckpt_pt, map_location="cpu", weights_only=False, mmap=True)
    cfg = dict(sd.get("config") or {})
    step = sd.get("step")
    d = os.path.dirname(os.path.abspath(ckpt_pt))
    tag = "final" if "final" in os.path.basename(ckpt_pt) else f"step{step}"
    arch = cfg.get("base_arch") or "qwen3_vl"
    if arch != "qwen3_5":
        raise SystemExit(f"{ckpt_pt}: base_arch={arch!r}; the release format covers the Qwen3.5 Uspace models only")
    for k in ("llm_full", "lora_iso", "moe_ffn", "geo_slots", "vision_lora", "dpt_taps"):
        if cfg.get(k) and not (k == "dpt_taps" and cfg[k] == "llm"):
            raise SystemExit(f"{ckpt_pt}: config {k}={cfg[k]!r} is not part of the Uspace release recipe")
    base_model = base_model or infer_base_model(cfg)
    model_name = model_name or "Uspace-" + base_model.rsplit("-", 1)[-1]

    heads = OrderedDict()
    for k in HEAD_TENSORS:
        heads[k] = sd[k].contiguous()
    for mod in HEAD_MODULES:
        if mod not in sd:
            if mod == "camera_scale_head" and not cfg.get("scale_head_type"):
                continue
            raise SystemExit(f"{ckpt_pt}: missing {mod}")
        for n, t in sd[mod].items():
            heads[f"{mod}.{n}"] = t.contiguous()

    files = {"heads.safetensors": heads}
    copies = {}

    # trained ViT: the bf16 file the evaluation loads (scene_recon/vit_train.py attach_for_eval); the fp32 master is a
    # resume state and is not published
    if cfg.get("vit_train"):
        vit = os.path.join(d, f"vit_{tag}.safetensors")
        if not os.path.isfile(vit):
            raise SystemExit(f"{ckpt_pt}: trained-ViT checkpoint without {os.path.basename(vit)}")
        vt = OrderedDict()
        with safe_open(vit, framework="pt") as f:
            for n in f.keys():
                if ".visual." not in f".{n}":
                    raise SystemExit(f"{vit}: non-ViT tensor {n}")
                vt[n] = f.get_tensor(n)
        want = (cfg.get("vit_train") or {}).get("n_tensors")
        if want is not None and int(want) != len(vt):
            raise SystemExit(f"{vit}: {len(vt)} tensors, config records {want}")
        files["vit.safetensors"] = vt

    # LoRA adapter (unmerged, fp32)
    lora_cfg = None
    if sd.get("lora"):
        ldir = os.path.join(d, f"lora_{tag}")
        if not os.path.isdir(ldir):
            raise SystemExit(f"{ckpt_pt}: LoRA checkpoint without {os.path.basename(ldir)}/")
        lt = OrderedDict()
        with safe_open(os.path.join(ldir, "adapter_model.safetensors"), framework="pt") as f:
            for n in f.keys():
                lt[n] = f.get_tensor(n)
        files["lora/adapter_model.safetensors"] = lt
        with open(os.path.join(ldir, "adapter_config.json")) as f:
            lora_cfg = json.load(f)
        lora_cfg["base_model_name_or_path"] = base_model
        lora_cfg["inference_mode"] = True

    # streaming state head (semantic training)
    streaming = None
    sem = os.path.join(d, "sem_state.pt")
    if os.path.isfile(sem):
        sp = torch.load(sem, map_location="cpu", weights_only=False)
        files["state_head.safetensors"] = OrderedDict(weight=sp["state_head"]["weight"].contiguous())
        streaming = {"state_ids": [int(x) for x in sp.get("state_ids") or []],
                     "system_prompt": sp.get("system_prompt"),
                     "timestamp_fmt": sp.get("timestamp_fmt"),
                     "stream_rep2": bool((sp.get("cfg") or {}).get("stream_rep2", False))}

    published = {"camera_head.pt", f"lora_{tag}", f"vit_{tag}.safetensors", "sem_state.pt"}
    skipped = sorted(x for x in os.listdir(d) if x not in published)
    config = {
        "format": FORMAT,
        "model_name": model_name,
        "base_model": base_model,
        "base_arch": arch,
        "step": step,
        "model_config": prune_config(cfg, base_model),
        "streaming": streaming,
        "lora": None if lora_cfg is None else {
            "merged": False, "r": lora_cfg.get("r"), "alpha": lora_cfg.get("lora_alpha"),
            "target_modules": sorted(lora_cfg.get("target_modules") or [])},
        "files": {name: {"tensors": len(ts), "bytes": int(sum(_tensor_bytes(t) for t in ts.values())),
                         "dtypes": sorted({str(t.dtype).replace("torch.", "") for t in ts.values()})}
                  for name, ts in files.items()},
    }
    return {"tensors": files, "copies": copies, "config": config, "lora_config": lora_cfg, "skipped": skipped,
            "step": step}


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings(v)


def check_public(obj, forbid=None):
    """Raise if a config about to be published still carries local file-system paths, or any of the words in
    `forbid` / env USPACE_EXPORT_FORBID (comma-separated, case-insensitive; e.g. user or cluster names)."""
    words = [w.strip().lower() for w in (forbid or os.environ.get("USPACE_EXPORT_FORBID", "").split(",")) if w.strip()]
    hits = set()
    for x in _strings(obj):
        if x.startswith(("/", "~")) or (len(x) > 2 and x[1] == ":" and x[2] in "\\/"):
            hits.add(x[:80])
        hits.update(w for w in words if w in x.lower())
    if hits:
        raise SystemExit(f"refusing to publish: config contains local paths / forbidden words {sorted(hits)}")


def write_release(rel, out_dir):
    """Write a collect_release() result to out_dir."""
    from safetensors.torch import save_file
    check_public(rel["config"])
    if rel["lora_config"] is not None:
        check_public(rel["lora_config"])
    os.makedirs(out_dir, exist_ok=True)
    for name, ts in rel["tensors"].items():
        p = os.path.join(out_dir, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        save_file(ts, p, metadata={"format": "pt"})
    if rel["lora_config"] is not None:
        with open(os.path.join(out_dir, "lora", "adapter_config.json"), "w") as f:
            json.dump(rel["lora_config"], f, indent=2)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(rel["config"], f, indent=1)


# ------------------------------------------------------------------------------------------------ load side
def _cache_root():
    return os.environ.get("USPACE_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "uspace")


def materialize(release_dir, cache_dir=None):
    """Release directory -> a training-style step directory (cached). Returns the ``camera_head.pt`` path."""
    torch = _torch()
    from safetensors.torch import load_file

    release_dir = os.path.abspath(release_dir)
    with open(os.path.join(release_dir, "config.json")) as f:
        cfg = json.load(f)
    if cfg.get("format") != FORMAT:
        raise ValueError(f"{release_dir}: not a {FORMAT} directory")
    step = cfg["step"]
    sig = hashlib.sha256()
    sig.update(json.dumps(cfg, sort_keys=True).encode())
    sig.update(release_dir.encode())
    for name in sorted(cfg["files"]):
        p = os.path.join(release_dir, name)
        st = os.stat(p)
        sig.update(f"{name}:{st.st_size}:{int(st.st_mtime)}".encode())
    out = cache_dir or os.path.join(_cache_root(), f"{cfg.get('model_name', 'uspace')}-{sig.hexdigest()[:12]}")
    pt = os.path.join(out, "camera_head.pt")
    tag = f"{release_dir}\n{sig.hexdigest()}\n"
    cpath = os.path.join(out, "COMPLETE")
    if os.path.isfile(cpath):
        with open(cpath) as f:
            if f.read() == tag:   # an explicit cache_dir may hold another / an older release: rebuild then
                return pt
    os.makedirs(out, exist_ok=True)

    def link(src, dst):
        if os.path.lexists(dst):
            os.remove(dst) if not os.path.isdir(dst) or os.path.islink(dst) else shutil.rmtree(dst)
        try:
            os.symlink(src, dst)
        except OSError:
            (shutil.copytree if os.path.isdir(src) else shutil.copy2)(src, dst)

    heads = load_file(os.path.join(release_dir, "heads.safetensors"))
    sd = {k: heads.pop(k) for k in HEAD_TENSORS}
    for mod in HEAD_MODULES:
        pre = mod + "."
        part = OrderedDict((k[len(pre):], v) for k, v in heads.items() if k.startswith(pre))
        if part:
            sd[mod] = part
    mc = dict(cfg["model_config"])
    merged = bool((cfg.get("lora") or {}).get("merged"))
    if merged:
        # full-weights release (tools/merge_release.py): llm/ holds the LLM with the LoRA merged and the trained
        # ViT baked in -- nothing to re-apply at load time. lora_merged marks this explicitly for loaders that
        # would otherwise treat a missing "lora" key as a head-only (stage-1) checkpoint.
        mc.pop("vit_train", None)
        mc["base_ckpt"] = os.path.join(release_dir, "llm")
        mc["lora_merged"] = True
    sd.update(step=step, config=mc)
    if cfg.get("lora") and not merged:
        ldir = os.path.join(out, f"lora_step{step}")
        link(os.path.join(release_dir, "lora"), ldir)
        sd.update(lora=True, lora_dir=ldir)
    if "vit.safetensors" in cfg["files"]:
        vfile = os.path.join(out, f"vit_step{step}.safetensors")
        link(os.path.join(release_dir, "vit.safetensors"), vfile)
        sd.update(vit_train=True, vit_file=vfile)
    tmp_pt = pt + ".tmp"
    torch.save(sd, tmp_pt)
    os.replace(tmp_pt, pt)
    if cfg.get("streaming"):
        s = cfg["streaming"]
        w = load_file(os.path.join(release_dir, "state_head.safetensors"))["weight"]
        sem = {"state_head": OrderedDict(weight=w), "state_ids": s.get("state_ids"),
               "system_prompt": s.get("system_prompt"), "timestamp_fmt": s.get("timestamp_fmt"),
               "cfg": {"stream_rep2": bool(s.get("stream_rep2", False))}}
        torch.save(sem, os.path.join(out, "sem_state.pt"))
    with open(cpath, "w") as f:
        f.write(tag)
    return pt


def read_release_config(path):
    """config.json of a release dir, or a synthetic one for a training checkpoint (.pt / step dir)."""
    if os.path.isdir(path) and is_release_dir(path):
        with open(os.path.join(path, "config.json")) as f:
            return json.load(f)
    pt = find_training_ckpt(path)
    if pt is None:
        raise FileNotFoundError(f"{path}: neither a Uspace release directory nor a training checkpoint")
    torch = _torch()
    sd = torch.load(pt, map_location="cpu", weights_only=False, mmap=True)
    cfg = dict(sd.get("config") or {})
    rec = cfg.get("base_ckpt")
    return {"format": "training", "step": sd.get("step"), "base_arch": cfg.get("base_arch"),
            "base_model": rec if rec and os.path.isdir(rec) else infer_base_model(cfg), "model_config": cfg}
