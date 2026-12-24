"""Code identity of an evaluation: which scoring code produced an eval JSON. Stdlib only.

eval_code_stamp() -> {
  "scoring_sha256": sha256 over '<sha256>  <relpath>' lines of SCORING_FILES (sorted) =
                    the decisive identity: two JSONs with different values were scored by
                    different code,
  "files":          {relpath: sha256} (to see WHICH file differs),
  "git_rev", "git_dirty", "git_diff_sha256" (sha256 of `git diff HEAD`, tracked files; informational),
  "snapshot":       series id + tree sha256 when the code runs from a code snapshot with a SNAPSHOT_INFO.json,
                    else None,
  "root":           the code root}

SCORING_FILES: every file whose content changes a per-window number: the eval / dataset code and the whole model
package (the forward).
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))

SCORING_GLOBS = (
    "scene_recon/eval_scene_recon.py",
    "scene_recon/dataset_scene_recon.py",
    "scene_recon/code_stamp.py",
    "scene_recon/semantic/weight_io.py",       # trained ViT checkpoint loader
    "scene_recon/vit_train.py",                 # trained-ViT weights loaded into the eval model
    "model/qwen35/*.py",                        # Qwen3.5 fork (not matched by model/*.py)
    "model/*.py",
    "model/vggt_imports/*.py",
)


def sha256_file(path, chunk=8 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def md5_file(path, chunk=8 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def scoring_files(root=ROOT):
    out = []
    for pat in SCORING_GLOBS:
        for p in sorted(glob.glob(os.path.join(root, pat))):
            # glob already skips dot-files (e.g. macOS "._x.py" AppleDouble copies); be explicit
            if os.path.isfile(p) and not os.path.basename(p).startswith("."):
                out.append(os.path.relpath(p, root).replace(os.sep, "/"))
    return sorted(dict.fromkeys(out))


def _git(root, *a, timeout=60):
    try:
        r = subprocess.run(["git", "-C", root, *a], capture_output=True, timeout=timeout)
    except Exception:  # noqa: BLE001  (no git / timeout: the file hashes still identify the code)
        return None
    return r.stdout if r.returncode == 0 else None


def eval_code_stamp(root=ROOT, with_git=True):
    files = {rel: sha256_file(os.path.join(root, rel)) for rel in scoring_files(root)}
    h = hashlib.sha256()
    for rel in sorted(files):
        h.update(f"{files[rel]}  {rel}\n".encode())
    stamp = {"scoring_sha256": h.hexdigest(), "files": files, "root": root,
             "git_rev": None, "git_dirty": None, "git_diff_sha256": None, "snapshot": None}
    snap = os.path.join(root, "SNAPSHOT_INFO.json")
    if os.path.isfile(snap):
        try:
            info = json.load(open(snap))
            stamp["snapshot"] = {"series_id": info.get("series_id"), "tree_sha256": info.get("tree_sha256")}
        except (OSError, ValueError):
            stamp["snapshot"] = {"series_id": None, "error": "unreadable SNAPSHOT_INFO.json"}
    if with_git and stamp["snapshot"] is None:
        rev = _git(root, "rev-parse", "HEAD")
        if rev is not None:
            stamp["git_rev"] = rev.decode().strip()
            st = _git(root, "status", "--porcelain")
            stamp["git_dirty"] = bool(st and st.strip())
            d = _git(root, "diff", "HEAD", "--binary")
            stamp["git_diff_sha256"] = hashlib.sha256(d).hexdigest() if d is not None else None
    return stamp


def stamp_diff(a, b):
    """Relpaths whose sha256 differs between two stamps' "files" (incl. missing ones)."""
    fa, fb = (a or {}).get("files") or {}, (b or {}).get("files") or {}
    return sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))
