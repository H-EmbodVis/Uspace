#!/usr/bin/env python3
"""Convert an adapter-style Uspace release directory (tools/export_checkpoint.py) into the full-weights release:
the base LLM with the LoRA merged (fp32 accumulation, cast back to the base dtype) and the trained ViT baked in.

    python tools/merge_release.py <release dir> --base <local base-model dir> --out <merged dir> [--verify]

The merged directory is self-contained (no base-model download at load time)::

    config.json               as before, with lora.merged = true and base_model = "llm"
    heads.safetensors         unchanged
    state_head.safetensors    unchanged when present
    llm/                      the base model directory with merged weight shards (config, tokenizer, processor
                              and LICENSE files copied from the base)

--verify reloads every written shard: untouched tensors must be bit-identical to the base, LoRA-targeted tensors
must equal (W + alpha/r * B @ A) computed in fp32, ViT tensors must be bit-identical to the trained vit file.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from uspace_infer import checkpoint as C  # noqa: E402

LORA_PREFIX = "base_model.model."
BASE_PREFIX = "model.language_model."
AUX_SKIP = ("README.md", "SHA256SUMS")  # base-model files not copied into llm/


def lora_deltas(release_dir):
    """adapter -> {base tensor key: (A, B)}, plus the scaling factor."""
    from safetensors.torch import load_file
    with open(os.path.join(release_dir, "lora", "adapter_config.json")) as f:
        acfg = json.load(f)
    for k, bad in (("use_rslora", True), ("use_dora", True), ("lora_bias", True), ("bias", "all"),
                   ("bias", "lora_only"), ("fan_in_fan_out", True)):
        if acfg.get(k) == bad:
            raise SystemExit(f"adapter_config.json: {k}={acfg[k]!r} is not supported by this merge")
    for k in ("rank_pattern", "alpha_pattern"):
        if acfg.get(k):
            raise SystemExit(f"adapter_config.json: non-empty {k} is not supported by this merge "
                             f"(per-module r / alpha would need per-module scaling)")
    scaling = acfg["lora_alpha"] / acfg["r"]
    ad = load_file(os.path.join(release_dir, "lora", "adapter_model.safetensors"))
    pairs = {}
    for k, t in ad.items():
        if not k.startswith(LORA_PREFIX):
            raise SystemExit(f"unexpected LoRA key {k}")
        stem, _, ab = k[len(LORA_PREFIX):].rpartition(".lora_")
        if ab not in ("A.weight", "B.weight"):
            raise SystemExit(f"unexpected LoRA key {k}")
        pairs.setdefault(BASE_PREFIX + stem + ".weight", {})[ab[0]] = t
    for bk, p in pairs.items():
        if set(p) != {"A", "B"}:
            raise SystemExit(f"{bk}: incomplete LoRA pair")
    return pairs, scaling


def merge(release_dir, base_dir, out_dir, verify=False, forbid=None):
    import torch
    from safetensors.torch import load_file, save_file

    with open(os.path.join(release_dir, "config.json")) as f:
        cfg = json.load(f)
    if cfg.get("format") != C.FORMAT:
        raise SystemExit(f"{release_dir}: not a {C.FORMAT} directory")
    if not cfg.get("lora") or cfg["lora"].get("merged"):
        raise SystemExit(f"{release_dir}: no unmerged LoRA to merge")

    if forbid is not None:
        os.environ["USPACE_EXPORT_FORBID"] = forbid
    pairs, scaling = lora_deltas(release_dir)
    vit = load_file(os.path.join(release_dir, "vit.safetensors")) if "vit.safetensors" in cfg["files"] else {}

    idx_p = os.path.join(base_dir, "model.safetensors.index.json")
    if not os.path.isfile(idx_p):
        raise SystemExit(f"{base_dir}: no model.safetensors.index.json (a sharded base-model directory is required)")
    with open(idx_p) as f:
        index = json.load(f)
    shards = {}
    for key, shard in index["weight_map"].items():
        shards.setdefault(shard, []).append(key)
    missing = (set(pairs) | set(vit)) - set(index["weight_map"])
    if missing:
        raise SystemExit(f"{len(missing)} release tensors have no base counterpart, e.g. {sorted(missing)[:3]}")

    llm = os.path.join(out_dir, "llm")
    os.makedirs(llm, exist_ok=True)
    n_lora = n_vit = 0
    files_cfg = {}
    for shard in sorted(shards):
        sd = load_file(os.path.join(base_dir, shard))
        for key in shards[shard]:
            t = sd[key]
            if key in pairs:
                A, B = pairs[key]["A"], pairs[key]["B"]
                delta = (B.float() @ A.float()) * scaling
                if delta.shape != t.shape:
                    raise SystemExit(f"{key}: LoRA delta {tuple(delta.shape)} vs base {tuple(t.shape)}")
                sd[key] = (t.float() + delta).to(t.dtype).contiguous()
                n_lora += 1
            elif key in vit:
                v = vit[key]
                if v.shape != t.shape:
                    raise SystemExit(f"{key}: ViT {tuple(v.shape)} vs base {tuple(t.shape)}")
                sd[key] = v.to(t.dtype).contiguous()
                n_vit += 1
        save_file(sd, os.path.join(llm, shard), metadata={"format": "pt"})
        files_cfg[f"llm/{shard}"] = {
            "tensors": len(sd), "bytes": int(sum(x.numel() * x.element_size() for x in sd.values())),
            "dtypes": sorted({str(x.dtype).replace("torch.", "") for x in sd.values()})}
        del sd
    if n_lora != len(pairs) or n_vit != len(vit):
        raise SystemExit(f"merged {n_lora}/{len(pairs)} LoRA and {n_vit}/{len(vit)} ViT tensors only")
    shutil.copy2(os.path.join(base_dir, "model.safetensors.index.json"), llm)

    scan_json = ("config.json", "generation_config.json", "tokenizer_config.json", "preprocessor_config.json",
                 "video_preprocessor_config.json", "processor_config.json")
    for name in sorted(os.listdir(base_dir)):
        p = os.path.join(base_dir, name)
        if os.path.isfile(p) and ".safetensors" not in name and name not in AUX_SKIP:
            shutil.copy2(p, llm)
            if name in scan_json:  # a locally re-saved base dir may carry _name_or_path etc. with local paths
                with open(p) as f:
                    C.check_public(json.load(f))
    for name in ("heads.safetensors", "state_head.safetensors"):
        if name in cfg["files"]:
            shutil.copy2(os.path.join(release_dir, name), out_dir)
            files_cfg[name] = cfg["files"][name]

    out_cfg = dict(cfg)
    # Older adapter releases can still carry the original training writer's ViT format tag.
    out_cfg["model_config"] = C.prune_config(cfg["model_config"], cfg["base_model"])
    out_cfg["lora"] = dict(cfg["lora"], merged=True)
    out_cfg["merged_from"] = cfg["base_model"]
    out_cfg["base_model"] = "llm"
    out_cfg["files"] = files_cfg
    C.check_public(out_cfg)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(out_cfg, f, indent=1)
    gb = sum(v["bytes"] for v in files_cfg.values()) / 1024**3
    print(f"wrote {out_dir}: {n_lora} tensors LoRA-merged (scaling {scaling:g}), {n_vit} ViT tensors baked in, "
          f"{gb:.1f} GB")

    if verify:
        bad = 0
        for shard in sorted(shards):
            got = load_file(os.path.join(llm, shard))
            ref = load_file(os.path.join(base_dir, shard))
            for key in shards[shard]:
                g, t = got[key], ref[key]
                if key in pairs:
                    A, B = pairs[key]["A"], pairs[key]["B"]
                    want = (t.float() + (B.float() @ A.float()) * scaling).to(t.dtype)
                elif key in vit:
                    want = vit[key].to(t.dtype)
                else:
                    want = t
                if g.dtype != want.dtype or not torch.equal(g, want):
                    bad += 1
                    print(f"[verify] {shard}:{key} differs")
        for name in ("heads.safetensors", "state_head.safetensors"):
            if name == "state_head.safetensors" and name not in cfg["files"] and not cfg.get("streaming"):
                continue
            a = load_file(os.path.join(out_dir, name))
            b = load_file(os.path.join(release_dir, name))
            if set(a) != set(b) or any(not torch.equal(a[k], b[k]) for k in a):
                bad += 1
                print(f"[verify] {name} differs")
        state = " + state head" if "state_head.safetensors" in cfg["files"] else ""
        print(f"[verify] {'OK' if not bad else f'{bad} MISMATCHES'}: "
              f"{sum(len(v) for v in shards.values())} LLM tensors + heads{state}")
        if bad:
            raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("release", help="adapter-style release directory (tools/export_checkpoint.py --out)")
    ap.add_argument("--base", required=True, help="local directory of the base model named in config.json")
    ap.add_argument("--out", required=True, help="merged release directory to write")
    ap.add_argument("--verify", action="store_true", help="reload every shard and re-check all tensors")
    ap.add_argument("--forbid", default=None, help="words the published config must not contain "
                                                   "(default env USPACE_EXPORT_FORBID)")
    args = ap.parse_args()
    merge(os.path.abspath(args.release), os.path.abspath(args.base), os.path.abspath(args.out),
          verify=args.verify, forbid=args.forbid)


if __name__ == "__main__":
    main()
