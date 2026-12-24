"""Lazy scene records and jsonl weights for SceneReconDataset.

Eager loading keeps every parsed jsonl record (every frame's paths, intrinsics, extrinsics: ~3.3x the json size) in every
training process: for the full geometry mix (tens of GB of json) that is tens of GB per rank and minutes of parsing.
With `lazy_records`:
  * a record is a LazyRecord: its top-level fields (source, scene, num_frames, prompt, ...: ~0.5 KB) plus the byte span of
    its line; `frames` is read and parsed from the jsonl when accessed and not kept (one-entry cache, so the two reads
    of one __getitem__ parse once);
  * the per-file index (spans + top-level fields + the static-reweight `_max_rot_deg`) is cached in INDEX_DIR, keyed by
    the file's path, size and mtime, so a start reads ~1% of the json and parses none of it.
Records compare and sample exactly as the eager ones for a fixed RNG state.

`path@w` jsonl entries (eager or lazy): weight w >= 0 = floor(w) copies of every record + a fixed subset of
round(frac(w) * n) records (seeded by the file name), i.e. fractional source weights without repeating the list entry.

CLI: python3 scene_recon/record_store.py --build a.jsonl b.jsonl ...   (pre-build the index before a multi-node start)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random

INDEX_DIR = os.environ.get(
    "USPACE_RECORD_INDEX_DIR", os.path.join(os.path.expanduser("~"), ".cache", "uspace", "record_index"))
INDEX_VERSION = 1
_LAST = [None, None]          # (span, frames) of the last parsed record in this process

# Frozen salt from the original training runs. Both Random.seed and BLAKE2 hash
# these exact bytes. Deriving it from the project name would change the samples
# on resume, even with the same seed, rank and step.
_SAMPLER_V1_SALT = bytes.fromhex("6c69763372")


def sampling_key(key):
    """Domain and sample identifiers for the v1 training sampler, encoded as in the paper runs."""
    return _SAMPLER_V1_SALT + b"-" + key.encode("utf-8")


class LazyRecord(dict):
    """A scene record whose `frames` list stays on disk. Reads of rec["frames"], rec.get("frames") and
    "frames" in rec behave as on the eager dict; everything else is the eager record's top-level fields."""
    __slots__ = ("_span",)

    def __init__(self, meta, span):
        super().__init__(meta)
        self._span = span                      # (path, byte offset, byte length)

    def _frames(self):
        if _LAST[0] is self._span:
            return _LAST[1]
        path, off, n = self._span
        with open(path, "rb") as f:
            f.seek(off)
            fr = json.loads(f.read(n))["frames"]
        _LAST[0], _LAST[1] = self._span, fr
        return fr

    def __missing__(self, key):
        if key == "frames":
            return self._frames()
        raise KeyError(key)

    def get(self, key, default=None):
        if key == "frames" and not dict.__contains__(self, "frames"):
            return self._frames()
        return dict.get(self, key, default)

    def __contains__(self, key):
        return key == "frames" or dict.__contains__(self, key)

    def __reduce__(self):                      # spawn-started DataLoader workers pickle the dataset
        return (LazyRecord, (dict(self), self._span))


def split_weight(entry):
    """"path@w" -> (path, w); "path" -> (path, None)."""
    if "@" in os.path.basename(entry):
        p, w = entry.rsplit("@", 1)
        w = float(w)
        if not (w >= 0 and math.isfinite(w)):
            raise ValueError(f"jsonl weight must be finite and >= 0: {entry!r}")
        return p, w
    return entry, None


def apply_weight(recs, w, path):
    """floor(w) copies of recs + a fixed subset of round(frac(w) * len(recs)) of them (order kept within each part)."""
    if w is None:
        return list(recs)
    k = int(math.floor(w))
    out = list(recs) * k
    m = int(round((w - k) * len(recs)))
    if m:
        rng = random.Random(sampling_key(f"jsonl-weight/{os.path.basename(path)}"))
        out += [recs[i] for i in sorted(rng.sample(range(len(recs)), m))]
    return out


def _index_path(path, st):
    key = f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}|v{INDEX_VERSION}"
    return os.path.join(INDEX_DIR, hashlib.sha1(key.encode()).hexdigest()[:20] + ".json")


def build_index(path):
    """[(offset, length, meta)] over the NON-EMPTY lines of a jsonl (meta = top-level fields + _max_rot_deg)."""
    out = []
    with open(path, "rb") as f:
        off = 0
        for line in f:
            n = len(line)
            if line.strip():
                rec = json.loads(line)
                fr = rec.pop("frames")
                from dataset_scene_recon import _record_max_rot_deg
                rec["_max_rot_deg"] = _record_max_rot_deg({"frames": fr})
                out.append((off, n, rec))
            off += n
    return out


def load_index(path, write=True):
    """The cached index of `path` (built and, if `write`, cached on a miss)."""
    st = os.stat(path)
    ip = _index_path(path, st)
    if os.path.isfile(ip):
        try:
            with open(ip) as f:
                d = json.load(f)
            if d.get("size") == st.st_size and d.get("mtime_ns") == st.st_mtime_ns:
                return [tuple(e) for e in d["records"]]
        except (OSError, ValueError, KeyError):
            pass
    idx = build_index(path)
    if write:
        try:
            os.makedirs(INDEX_DIR, exist_ok=True)
            tmp = f"{ip}.tmp{os.getpid()}"
            with open(tmp, "w") as f:
                json.dump({"path": os.path.abspath(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns,
                           "version": INDEX_VERSION, "records": idx}, f)
            os.replace(tmp, ip)
        except OSError as exc:
            print(f"[record_store] index cache not written ({type(exc).__name__}: {exc})", flush=True)
    return idx


def lazy_records(path):
    """LazyRecords of one jsonl, in file order (non-empty lines), without the dataset's per-record fields."""
    return [LazyRecord(meta, (path, off, n)) for off, n, meta in load_index(path)]


if __name__ == "__main__":
    import sys
    import time
    if len(sys.argv) < 3 or sys.argv[1] != "--build":
        raise SystemExit("usage: record_store.py --build a.jsonl [b.jsonl ...]   (path@w entries are accepted)")
    for e in dict.fromkeys(split_weight(a)[0] for a in sys.argv[2:]):
        t = time.time()
        n = len(load_index(e))
        print(f"{n:7d} records  {time.time() - t:6.1f} s  {e}", flush=True)
