"""Merge a sharded weight save (legacy format, <file>.shard<r>of<W>.safetensors +
<file>.index.json) into one safetensors file, for portability.

    python3 scene_recon/tools/merge_weight_shards.py <dir>/weights_step<N>.index.json [--out <file>.safetensors]

Default --out: <file>.safetensors next to the index (refused if it exists). Refuses an incomplete shard set.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from safetensors.torch import save_file
    from semantic.weight_io import read_weights
    real = os.path.realpath(a.index)
    idx = json.load(open(real))
    out = a.out or os.path.join(os.path.dirname(real), idx["file"])
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    sd, metadata = read_weights(a.index, with_metadata=True)
    meta = {k: str(v) for k, v in metadata.items()}
    meta["merged_from"] = os.path.basename(real)
    tmp = f"{out}.tmp{os.getpid()}"
    save_file(sd, tmp, metadata=meta)
    os.replace(tmp, out)
    print(f"[merge_weight_shards] {len(sd)} tensors from {idx['world_size']} shards -> {out}")


if __name__ == "__main__":
    main()
