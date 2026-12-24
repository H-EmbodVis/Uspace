"""Shared helpers for the DERIVED scene-recon indices built under USPACE_DATA_ROOT
(make_co3dv2_train_index.py, make_scannet_split.py).

Path rule. A derived jsonl usually lives in a different directory than the jsonl
it was cut from, so it must not keep relative paths. SceneReconDataset resolves a
relative frame path against `dirname(abspath(<jsonl being read>))` (abspath, NOT
realpath, so a symlinked source dir keeps its USPACE_DATA_ROOT spelling), and for
images falls back to the PARENT of that directory (legacy records such as
`./waymo_scene_recon/rgb/...`). `absolutize_record` applies exactly these rules
relative to the SOURCE jsonl, so the derived record opens the same files from any
directory. Depth paths have no parent fallback in the loader; here the fallback
is only taken when the primary candidate does not exist, i.e. exactly where the
loader itself would have failed. `<npz>::<key>::<i>` refs are never resolved by
the loader (it opens them as given); a relative npz part is resolved with the
same rule.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import random
import sys

NPZ_REF = "::"
FRAME_PATH_KEYS = ("image", "depth_path", "mask_path")
RECORD_PATH_KEYS = ("npz",)


def uspace_root() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    return os.environ.get("USPACE_ROOT", os.path.abspath(os.path.join(here, "..", "..")))


def raw_root() -> str:
    """USPACE_DATA_ROOT (raw datasets; docs/DATA.md), default <repo>/data."""
    return os.environ.get("USPACE_DATA_ROOT", os.path.join(uspace_root(), "data"))


def data_root_default() -> str:
    """Directory of the scene_recon lists and packs: $USPACE_DATA_ROOT/scene_recon."""
    return os.path.join(raw_root(), "scene_recon")


def su_root() -> str:
    """Parent directory of the raw datasets: the `data` subdirectory of it is $USPACE_DATA_ROOT."""
    return os.path.dirname(raw_root())


def check_out_path(path: str) -> None:
    """Derived indices must be REAL files/dirs: refuse to write through a symlink (a per-source entry of the
    scene_recon directory may be a symlink into another, read-only tree)."""
    real = os.path.realpath(path)
    if os.path.islink(path):
        raise SystemExit(f"refusing to write a derived index through a symlink: {path} -> {real}")


def _resolve(rel: str, data_root: str) -> tuple[str, bool]:
    while rel.startswith("./"):
        rel = rel[2:]
    cand = os.path.join(data_root, rel)
    if os.path.exists(cand):
        return cand, True
    alt = os.path.join(os.path.dirname(data_root), rel)
    if os.path.exists(alt):
        return alt, True
    return cand, False


def _abs_field(val, data_root: str, stats: dict):
    if not isinstance(val, str) or not val:
        return val
    if NPZ_REF in val:
        head, rest = val.split(NPZ_REF, 1)
        if head.endswith(".npz") and not os.path.isabs(head):
            new, ok = _resolve(head, data_root)
            stats["rewritten"] += 1
            stats["unresolved"] += 0 if ok else 1
            return new + NPZ_REF + rest
        return val
    if os.path.isabs(val):
        return val
    new, ok = _resolve(val, data_root)
    stats["rewritten"] += 1
    stats["unresolved"] += 0 if ok else 1
    return new


def new_stats() -> dict:
    return {"rewritten": 0, "unresolved": 0}


def absolutize_record(rec: dict, src_jsonl: str, stats: dict) -> bool:
    """Rewrite relative paths of `rec` (in place) as SceneReconDataset would resolve
    them when reading `src_jsonl`. Returns True if anything changed."""
    data_root = os.path.dirname(os.path.abspath(src_jsonl))
    before = stats["rewritten"]
    for k in RECORD_PATH_KEYS:
        if k in rec:
            rec[k] = _abs_field(rec[k], data_root, stats)
    for fr in rec.get("frames", []):
        for k in FRAME_PATH_KEYS:
            if k in fr:
                fr[k] = _abs_field(fr[k], data_root, stats)
    return stats["rewritten"] != before


def write_lines_atomic(path: str, lines: list[str]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for ln in lines:
            f.write(ln if ln.endswith("\n") else ln + "\n")
    os.replace(tmp, path)


def _ref_file(p: str) -> str:
    return p.split(NPZ_REF, 1)[0] if NPZ_REF in p else p


def verify_with_dataset(paths: list[str], n_per_file: int = 3, seed: int = 0) -> int:
    """Load `n_per_file` random records of every derived jsonl through uspace's
    SceneReconDataset (default data_root = the derived file's own dir) and check
    that every frame path of those records exists. Returns the number of failures."""
    root = uspace_root()
    for p in (root, os.path.join(root, "scene_recon")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from dataset_scene_recon import SceneReconDataset  # noqa: E402

    import numpy as np

    rng = random.Random(seed)
    n_fail = 0
    for jp in paths:
        with contextlib.redirect_stdout(io.StringIO()):
            ds = SceneReconDataset(jp, frames=8, min_interval=1, max_interval=4)
        if len(ds) == 0:
            print(f"  [verify] {os.path.basename(jp)}: EMPTY")
            continue
        picks = rng.sample(range(len(ds)), min(n_per_file, len(ds)))
        info = []
        for i in picks:
            rec = ds.scenes[i]
            missing = [fr[k] for fr in rec["frames"] for k in ("image", "depth_path")
                       if k in fr and not os.path.exists(_ref_file(fr[k]))]
            try:
                it = ds[i]
                d = it["depth_maps"]
                vf = float(np.mean([np.mean(np.isfinite(x) & (x > 0)) for x in d]))
                w, h = it["images"][0].size
                ok = not missing
                info.append(f"#{i} {rec['scene']} n={len(rec['frames'])} img={w}x{h} "
                            f"valid={vf:.2f}{'' if ok else ' MISSING=' + str(len(missing))}")
                n_fail += 0 if ok else 1
            except Exception as ex:  # noqa: BLE001
                info.append(f"#{i} {rec.get('scene')} FAILED: {ex}")
                n_fail += 1
        print(f"  [verify] {os.path.basename(jp)} ({len(ds)} recs): " + " | ".join(info), flush=True)
    return n_fail


def iter_jsonl_lines(path: str):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield line


def dumps(rec: dict) -> str:
    return json.dumps(rec)
