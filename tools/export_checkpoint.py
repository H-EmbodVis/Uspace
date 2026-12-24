#!/usr/bin/env python3
"""Convert a training checkpoint into the Uspace release format loaded by uspace_infer (docs/INFERENCE.md).

    python tools/export_checkpoint.py <run>/checkpoints/step_N --out release/Uspace-4B [--base_model Qwen/Qwen3.5-4B]
    python tools/export_checkpoint.py <run>/checkpoints/step_N --dry_run            # list what would be written

Published (see uspace_infer/checkpoint.py): heads.safetensors (fp32 heads + StreamLink), vit.safetensors (trained
vision encoder, bf16), lora/ (unmerged fp32 adapter + config), state_head.safetensors, config.json (model config
without training-only keys, base model id, streaming settings). Not published: optimizer / trainer state, RNG
states, the fp32 ViT master copy, logs.

--verify reloads the written files and compares every tensor bit-exactly with the source checkpoint. The config is
refused if it still holds a local path or a word from --forbid.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from uspace_infer import checkpoint as C  # noqa: E402


def human(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024 or u == "GB":
            return f"{n:.1f} {u}" if u != "B" else f"{n} B"
        n /= 1024.0


def group_of(name):
    for pre, g in (("camera_head.geo_context.", "StreamLink"), ("camera_head.", "camera head"),
                   ("camera_projector.", "camera projector"), ("camera_scale_head.", "scale head"),
                   ("depth_head.", "depth head (DPT)"), ("camera_tokens", "<camera> embeddings")):
        if name.startswith(pre):
            return g
    return None


def summarize(rel):
    rows = []
    for fname, ts in rel["tensors"].items():
        groups = {}
        for n, t in ts.items():
            g = group_of(n) if fname == "heads.safetensors" else {
                "vit.safetensors": "vision encoder", "state_head.safetensors": "state head"}.get(
                fname, "LoRA" if fname.startswith("lora/") else fname)
            e = groups.setdefault(g, [0, 0, 0, set()])
            e[0] += 1
            e[1] += t.numel()
            e[2] += t.numel() * t.element_size()
            e[3].add(str(t.dtype).replace("torch.", ""))
        for g, (n, numel, b, dt) in groups.items():
            rows.append((fname, g, n, numel, b, ",".join(sorted(dt))))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", help="training step directory (checkpoints/step_N) or its camera_head.pt")
    ap.add_argument("--out", help="release directory to write")
    ap.add_argument("--base_model", default=None, help="Hugging Face id of the base MLLM (default from the arch)")
    ap.add_argument("--model_name", default=None, help="default: Uspace-<size of the base model>, e.g. Uspace-4B")
    ap.add_argument("--dry_run", action="store_true", help="list tensors and sizes, write nothing")
    ap.add_argument("--verify", action="store_true", help="after writing, reload and compare bit-exactly")
    ap.add_argument("--json", default=None, help="also write the summary as JSON here")
    ap.add_argument("--forbid", default=None,
                    help="comma-separated words the published config must not contain (user / cluster names; "
                         "default env USPACE_EXPORT_FORBID); local paths are always refused")
    args = ap.parse_args()
    if args.forbid is not None:
        os.environ["USPACE_EXPORT_FORBID"] = args.forbid

    pt = C.find_training_ckpt(args.ckpt)
    if pt is None:
        raise SystemExit(f"{args.ckpt}: no camera_head.pt")
    rel = C.collect_release(pt, base_model=args.base_model, model_name=args.model_name)
    C.check_public(rel["config"])
    rows = summarize(rel)
    tot = sum(r[4] for r in rows)
    print(f"{'file':32s} {'group':22s} {'tensors':>8s} {'params':>14s} {'size':>10s}  dtype")
    for f, g, n, numel, b, dt in rows:
        print(f"{f:32s} {g:22s} {n:8d} {numel:14,d} {human(b):>10s}  {dt}")
    print(f"{'total':32s} {'':22s} {sum(r[2] for r in rows):8d} {sum(r[3] for r in rows):14,d} {human(tot):>10s}")
    print(f"base model: {rel['config']['base_model']} (not redistributed) | step {rel['step']} | "
          f"LoRA {'unmerged r=%s alpha=%s' % (rel['config']['lora']['r'], rel['config']['lora']['alpha']) if rel['config']['lora'] else 'none'}")
    rng = [x for x in rel["skipped"] if x.startswith("rng_rank")]
    other = [x for x in rel["skipped"] if x not in rng]
    print("not published (training state): " + ", ".join(other) + (f", {len(rng)} x rng_rank*.pt" if rng else ""))
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"rows": [dict(zip(("file", "group", "tensors", "params", "bytes", "dtype"), r)) for r in rows],
                       "total_bytes": tot, "config": rel["config"], "skipped": rel["skipped"]}, f, indent=1)
    if args.dry_run:
        print("[dry run] nothing written")
        return
    if not args.out:
        raise SystemExit("--out is required unless --dry_run")
    C.write_release(rel, args.out)
    print(f"wrote {args.out}")
    if args.verify:
        import torch
        from safetensors.torch import load_file
        bad = 0
        for fname, ts in rel["tensors"].items():
            got = load_file(os.path.join(args.out, fname))
            if set(got) != set(ts):
                bad += 1
                print(f"[verify] {fname}: key mismatch")
                continue
            for n, t in ts.items():
                if got[n].dtype != t.dtype or not torch.equal(got[n], t):
                    bad += 1
                    print(f"[verify] {fname}:{n} differs")
        print(f"[verify] {'OK' if not bad else f'{bad} MISMATCHES'}: "
              f"{sum(len(t) for t in rel['tensors'].values())} tensors")
        if bad:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
