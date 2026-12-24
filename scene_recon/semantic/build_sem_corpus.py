"""Fixed language corpus for epoch-mode semantic training (one pass, no replacement; see trainer_hooks.py).

Per source, `quota` index rows are chosen without replacement (seeded; "all" = every row), the rows of all
sources are concatenated and shuffled once, and written as a manifest: <out>.jsonl rows {"uid", "src", "line"}
(uid = row number) + <out>.stats.json (per-source index path / rows / md5 / quota, seed, manifest sha256).
The trainer's sampler reshuffles per epoch, so the manifest order does not matter.

    cd scene_recon && python3 -m semantic.build_sem_corpus --cfg <semantic cfg json with resolved index paths> \\
        --quota s3d=36383,ost=all,vsi=34564,spar=12733,mindcube=all --seed 0 \\
        --out $USPACE_DATA_ROOT/uspace_index/language/corpus/my_corpus.jsonl
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import zlib

import numpy as np


def md5_file(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def parse_quota(text):
    out = {}
    for part in text.split(","):
        name, q = part.split("=")
        out[name.strip()] = "all" if q.strip() == "all" else int(q)
    return out


def build(sources, quota, seed):
    """sources: {name: index path}; quota: {name: int | "all"}. Returns (rows [(src, line)], stats)."""
    rows, per = [], {}
    for name, q in quota.items():
        path = sources[name]
        n_index = len(np.load(path[:-len(".jsonl")] + ".offsets.npy"))
        if q == "all":
            sel = np.arange(n_index)
        else:
            if not 0 < q <= n_index:
                raise SystemExit(f"{name}: quota {q} not in (0, {n_index}] (no replacement within a source)")
            rng = np.random.default_rng([int(seed), zlib.crc32(name.encode())])
            sel = np.sort(rng.choice(n_index, size=q, replace=False))
        rows += [(name, int(x)) for x in sel]
        per[name] = {"index": os.path.abspath(path), "n_index": int(n_index), "quota": q, "n": int(len(sel)),
                     "index_md5": md5_file(path)}
    order = np.random.default_rng([int(seed), 7]).permutation(len(rows))
    return [rows[k] for k in order], per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True, help="semantic cfg whose 'sources' give the index paths")
    ap.add_argument("--quota", required=True, help="name=N|all,... (sources left out are not in the corpus)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="<name>.jsonl")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    if not a.out.endswith(".jsonl"):
        raise SystemExit("--out must end in .jsonl")
    cfg = json.load(open(a.cfg))
    sources = {s["name"]: s["index"] for s in cfg["sources"]}
    quota = parse_quota(a.quota)
    missing = sorted(set(quota) - set(sources))
    if missing:
        raise SystemExit(f"sources {missing} not in {a.cfg}")
    for p in (a.out, a.out[:-len(".jsonl")] + ".stats.json"):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists (manifests are immutable; pick a new version name)")
    rows, per = build(sources, quota, a.seed)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    h = hashlib.sha256()
    with open(a.out, "w") as f:
        for uid, (src, line) in enumerate(rows):
            raw = json.dumps({"uid": uid, "src": src, "line": line}) + "\n"
            h.update(raw.encode())
            f.write(raw)
    stats = {"version": 1, "n": len(rows), "seed": a.seed, "cfg": os.path.abspath(a.cfg), "quota_arg": a.quota,
             "created": datetime.datetime.now().isoformat(timespec="seconds"), "note": a.note,
             "manifest_sha256": h.hexdigest(), "sources": per}
    json.dump(stats, open(a.out[:-len(".jsonl")] + ".stats.json", "w"), indent=1)
    print(f"{a.out}: {len(rows)} records | " + ", ".join(f"{k} {v['n']}/{v['n_index']}" for k, v in per.items())
          + f" | sha256 {h.hexdigest()[:12]}")


if __name__ == "__main__":
    main()
