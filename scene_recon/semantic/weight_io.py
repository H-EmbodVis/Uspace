"""Shared safetensors I/O for trained ViT weights and legacy sharded checkpoints."""
import json
import os

import torch

# Existing v1 metadata must remain readable for the shard consolidation tool.
LORA_A, LORA_B = "uspace_lora_A", "uspace_lora_B"
FORMAT = "uspace_moe_ffn_v1"
SHARD_FORMAT = "uspace_sharded_safetensors_v1"


def model_arch(config):
    """qwen3_5 | qwen3_vl (uspace configs carry uspace_base_arch; HF Qwen3.5 configs: model_type qwen3_5)."""
    a = getattr(config, "uspace_base_arch", None)
    if a:
        return a
    return "qwen3_5" if "qwen3_5" in str(getattr(config, "model_type", "")) else "qwen3_vl"


def index_path(path):
    return path[: -len(".safetensors")] + ".index.json" if path.endswith(".safetensors") else path


def shard_path(path, rank, world_size):
    return f"{path[: -len('.safetensors')]}.shard{rank}of{world_size}.safetensors"


def assign_shards(sizes, world_size):
    """[(key, numel)] -> {key: rank}: greedy, largest tensor first, to the least-loaded rank (deterministic)."""
    load, out = [0] * world_size, {}
    for i in sorted(range(len(sizes)), key=lambda i: (-sizes[i][1], i)):
        r = min(range(world_size), key=lambda j: (load[j], j))
        out[sizes[i][0]] = r
        load[r] += sizes[i][1]
    return out


def _atomic_save(sd, path, meta):
    from safetensors.torch import save_file
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    save_file(sd, tmp, metadata=meta)
    os.replace(tmp, path)


def write_tensors(named, path, dtype, meta, rank=0, world_size=1, sharded=False):
    """named: [(key, tensor)]. Single file (sharded=False; one caller) or this rank's shard + (rank 0) the index.
    Returns the number of tensors of the LOGICAL file."""
    conv = lambda t: (t.detach() if dtype is None else t.detach().to(dtype)).cpu().contiguous()  # noqa: E731
    meta = dict(meta, dtype=str(dtype if dtype is not None else named[0][1].dtype).replace("torch.", ""))
    if not sharded:
        _atomic_save({k: conv(t) for k, t in named}, path, meta)
        return len(named)
    owner = assign_shards([(k, t.numel()) for k, t in named], world_size)
    _atomic_save({k: conv(t) for k, t in named if owner[k] == rank}, shard_path(path, rank, world_size),
                 dict(meta, shard=f"{rank}/{world_size}"))
    if rank == 0:
        idx = {"format": SHARD_FORMAT, "world_size": int(world_size), "file": os.path.basename(path),
               "shards": [os.path.basename(shard_path(path, r, world_size)) for r in range(world_size)],
               "keys": owner, "meta": meta}
        ip = index_path(path)
        tmp = f"{ip}.tmp{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(idx, f)
        os.replace(tmp, ip)
    return len(named)


def shards_complete(index_file):
    """(complete, missing shard names) of a sharded save."""
    real = os.path.realpath(index_file)
    idx = json.load(open(real))
    d = os.path.dirname(real)
    missing = [x for x in idx["shards"] if not os.path.isfile(os.path.join(d, x))]
    return not missing, missing


def _v1_writer(meta):
    """V1 files identify their writer with a matching metadata key and format tag."""
    names = [name for name, value in meta.items()
             if name.isidentifier() and value in (f"{name}_moe_ffn_v1", f"{name}_moe_ffn_v1_llm")]
    if len(names) > 1:
        raise RuntimeError(f"ambiguous v1 weight metadata: {sorted(names)}")
    return names[0] if names else None


def _read_shards(path):
    from safetensors.torch import load_file
    real = os.path.realpath(path)
    with open(real) as f:
        idx = json.load(f)
    meta = idx.get("meta") or {}
    writer = _v1_writer(meta)
    expected = f"{writer}_sharded_safetensors_v1" if writer else SHARD_FORMAT
    if idx.get("format") != expected:
        raise RuntimeError(f"{path}: not a {SHARD_FORMAT} index")
    ok, missing = shards_complete(path)
    if not ok:
        raise RuntimeError(f"checkpoint: incomplete sharded save {path}: {len(missing)} of {idx['world_size']} shards "
                           f"missing (e.g. {missing[:2]})")
    sd = {}
    for x in idx["shards"]:
        part = load_file(os.path.join(os.path.dirname(real), x), device="cpu")
        dup = set(part) & set(sd)
        if dup:
            raise RuntimeError(f"checkpoint: {path}: tensor in two shards ({sorted(dup)[:2]})")
        sd.update(part)
    if set(sd) != set(idx["keys"]):
        raise RuntimeError(f"checkpoint: incomplete sharded save {path}: {len(set(idx['keys']) - set(sd))} tensors "
                           f"missing")
    return sd, meta


def read_weights(path, *, with_metadata=False):
    """Read a single file or a complete shard set. Keep v1 adapters from earlier releases loadable."""
    if path.endswith(".index.json"):
        sd, meta = _read_shards(path)
    else:
        from safetensors import safe_open
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            sd = {k: f.get_tensor(k) for k in f.keys()}

    # Only rename the two projection parameters declared by the v1 writer.
    # Validate shard keys first, then let the model loaders check names and shapes as usual.
    writer = _v1_writer(meta)
    if writer and writer != "uspace":
        aliases = {f"{writer}_lora_A": LORA_A, f"{writer}_lora_B": LORA_B}
        for key in list(sd):
            module, dot, param = key.rpartition(".")
            if param in aliases:
                target = module + dot + aliases[param]
                if target in sd:
                    raise RuntimeError(f"{path}: duplicate adapter parameter {target}")
                sd[target] = sd.pop(key)
        for name in (writer, writer + "_kind"):
            if name in meta:
                target = "uspace" + name[len(writer):]
                if target in meta:
                    raise RuntimeError(f"{path}: duplicate weight metadata {target}")
                meta[target] = meta.pop(name).replace(writer + "_", "uspace_", 1)
    return (sd, meta) if with_metadata else sd


def save_named(model, params, path, dtype=None, extra_meta=None, rank=0, world_size=1, sharded=False):
    """Tensors `params` (a list of Parameters of `model`) under their full model names -> safetensors (atomic);
    sharded: this rank's slice + index (every rank calls it). Returns the tensor count."""
    name_of = {id(p): n for n, p in model.named_parameters()}
    named = []
    for p in params:
        if id(p) not in name_of:
            raise RuntimeError("checkpoint: parameter not in the model")
        named.append((name_of[id(p)], p))
    meta = {"format": "pt", "uspace": FORMAT + "_llm"}
    meta.update({k: str(v) for k, v in (extra_meta or {}).items()})
    return write_tensors(named, path, dtype, meta, rank, world_size, sharded)


@torch.no_grad()
def load_named(model, path):
    """Strict by name: every tensor of the file must be a parameter of `model` (same shape); copied in place (keeps
    the parameter's dtype / device). Returns (n tensors, file dtype)."""
    sd = read_weights(path)
    named = dict(model.named_parameters())
    bad = sorted(k for k in sd if k not in named)
    if bad:
        raise RuntimeError(f"checkpoint: {path} does not fit this model (base arch {model_arch(model.config)}): "
                           f"{len(bad)} unknown tensors, e.g. {bad[:2]}")
    for k, t in sd.items():
        p = named[k]
        if tuple(t.shape) != tuple(p.shape):
            raise RuntimeError(f"checkpoint: {k} shape {tuple(t.shape)} != {tuple(p.shape)}")
        p.data.copy_(t.to(p.device, p.dtype))
    return len(sd), str(next(iter(sd.values())).dtype).replace("torch.", "")
