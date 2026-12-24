#!/usr/bin/env python3
"""Rewrite the path prefixes inside the Uspace training index (geometry lists, language indices, corpus stats,
joint-geometry lookups) and rebuild the byte-offset files.

The published index (docs/DATA.md: uspace_index/ and the geometry lists under scene_recon/) stores every path as
"${USPACE_DATA_ROOT}/...". Localize it once after download:

    python data_process/relocate_index.py --src Uspace-train-index --dst $USPACE_DATA_ROOT \\
        --map '${USPACE_DATA_ROOT}'=$USPACE_DATA_ROOT --check

The same tool exports an index built on another machine (--map <old prefix>=<new prefix>, several allowed, longest
prefix first). For each file under --src (relative layout kept under --dst):
  *.jsonl         every mapped prefix replaced in every line; frame paths that are relative (resolved against the
                  file's directory, images also against its parent, as SceneReconDataset does) are made absolute
                  first, so the file can live anywhere; <name>.offsets.npy is rebuilt when the source has one
                  (language indices: byte offset of every line)
  *.json          prefixes replaced in the text (corpus *.stats.json, configs)
  anything else   copied (or symlinked with --symlink_other: covis sidecars, npz packs)
Line order is kept and lines change only in their paths (a line with relative frame paths is re-serialised): the
training sampler depends on the order of the records.
--check reports the absolute paths that no --map covers (first 20) and exits non-zero if there are any.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys

import numpy as np

def parse_maps(items):
    maps = []
    for it in items:
        if "=" not in it:
            raise SystemExit(f"--map needs OLD=NEW, got {it!r}")
        a, b = it.split("=", 1)
        if b != "/":                       # keep the separator: OLD/ -> NEW/, OLD -> NEW
            b = b.rstrip("/") + ("/" if a.endswith("/") else "")
        maps.append((a, b))
    return sorted(maps, key=lambda m: -len(m[0]))


def apply_maps(text, maps):
    for a, b in maps:
        if a in text:
            text = text.replace(a, b)
    return text


def absolutize(line, src_path, realpath=False):
    """Make relative frame paths of a geometry record absolute (only parses lines that have one). The base is the
    list's directory as SceneReconDataset sees it (abspath); realpath=True resolves a symlinked list first (export
    from a staging tree of symlinks)."""
    if _all_abs(line, "image") and _all_abs(line, "depth_path"):
        return line
    rec = json.loads(line)
    root = os.path.dirname(os.path.realpath(src_path) if realpath else os.path.abspath(src_path))
    changed = False
    for fr in rec.get("frames", []):
        for k in ("image", "depth_path"):
            p = fr.get(k)
            if not isinstance(p, str) or os.path.isabs(p) or p.startswith("${") or "::" in p:
                continue
            q = os.path.normpath(os.path.join(root, p))
            if k == "image" and not os.path.exists(q):
                q = os.path.normpath(os.path.join(os.path.dirname(root), p))
            fr[k] = q
            changed = True
    return json.dumps(rec, ensure_ascii=False) + "\n" if changed else line


def _all_abs(line, key):
    """True if every '"key": "<value>"' of the line holds an absolute path or a ${...} placeholder."""
    for m in re.finditer(r'"%s"\s*:\s*"([^"]*)"' % re.escape(key), line):
        if not (m.group(1).startswith("/") or m.group(1).startswith("${")):
            return False
    return True


_ABS = re.compile(r'"(/[^"\\]+)"')


def unmapped(line, maps_new, out):
    """Collect absolute paths (any JSON string value starting with "/") that start with none of the new prefixes."""
    for m in _ABS.finditer(line):
        p = m.group(1)
        if len(out) < 20 and not any(p.startswith(b) for _, b in maps_new):
            out.add(p)


def relocate_jsonl(src, dst, maps, check, realpath=False):
    offs, off, bad = [], 0, set()
    with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as g:
        for line in f:
            line = apply_maps(absolutize(line, src, realpath) if line.strip() else line, maps)
            if check:
                unmapped(line, maps, bad)
            offs.append(off)
            g.write(line)
            off += len(line.encode("utf-8"))
    src_off = src[:-len(".jsonl")] + ".offsets.npy"
    if os.path.isfile(src_off):
        np.save(dst[:-len(".jsonl")] + ".offsets.npy", np.asarray(offs, dtype=np.int64))
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--map", action="append", default=[], metavar="OLD=NEW")
    ap.add_argument("--symlink_other", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--realpath_src", action="store_true",
                    help="resolve symlinked source lists before making relative frame paths absolute (export)")
    a = ap.parse_args()
    maps = parse_maps(a.map)
    if not maps:
        raise SystemExit("give at least one --map OLD=NEW")
    bad = set()
    for d, _, files in os.walk(a.src, followlinks=True):
        rel = os.path.relpath(d, a.src)
        od = os.path.normpath(os.path.join(a.dst, rel))
        os.makedirs(od, exist_ok=True)
        for fn in sorted(files):
            s, t = os.path.join(d, fn), os.path.join(od, fn)
            if fn.endswith(".offsets.npy"):
                continue                                   # rebuilt with its jsonl
            if fn.endswith(".jsonl"):
                bad |= relocate_jsonl(s, t, maps, a.check, a.realpath_src)
                print(f"[jsonl] {os.path.join(rel, fn)}", flush=True)
            elif fn.endswith(".json") or fn.endswith(".txt"):
                with open(s, encoding="utf-8") as f:
                    txt = apply_maps(f.read(), maps)
                with open(t, "w", encoding="utf-8") as g:
                    g.write(txt)
            elif a.symlink_other:
                if os.path.lexists(t):
                    os.remove(t)
                os.symlink(os.path.abspath(s), t)
            else:
                shutil.copy2(s, t)
    if a.check and bad:
        print("unmapped absolute paths (first 20):\n  " + "\n  ".join(sorted(bad)[:20]))
        sys.exit(1)


if __name__ == "__main__":
    main()
