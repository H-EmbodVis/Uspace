#!/usr/bin/env python3
"""Table-2 evaluation-scene blocklist + filtered (``*_noeval``) training lists.

Paper Table 2 = VSI-Bench / MindCube(-Tiny) / OST-Bench / OVO-S-Bench / Stream3D-Bench.
Every scene of these five benchmarks is removed from all training sources (geometry + language) before
training (paper supplement, "Test-scene exclusion").

What this script does (non-destructive; stdlib + pandas for the OVO-S parquet):
  1. Reads the benchmark annotation files, extracts their scene ids and maps them to
     the id spaces the training data uses ("namespaces", see NAMESPACES below).
  2. Writes <out_json> (default $USPACE_DATA_ROOT/uspace_index/eval_blocklist_v1.json): per benchmark the scene ids
     with provenance (file, field, md5), the union per namespace, and per training
     list the blocked ids it actually contains plus row/scene counts before/after.
  3. Writes a filtered copy of every affected training list with suffix ``_noeval``.
     Kept rows of a jsonl are byte-identical to the original lines; JSON-array files are
     re-serialised (same records, same order). Existing files are never modified; a
     list whose directory lies in a read-only tree (USPACE_FROZEN_TREE) gets its copy under
     <data_root>/derived_noeval/<dir>/ instead.

Rules:
  * ScanNet by ROOM (``sceneXXXX``: all ``_NN`` rescans of an affected room).
  * ARKitScenes / CA-1M by video id, expanded to all videos of the same ARKitScenes
    visit (same room, ARKitScenes raw_train_val_splits.csv; ``--arkit_unit video`` disables).
  * ScanNet++ by scene hash.  MP3D by house hash (OST regions -> EmbodiedScan
    ``1mp3d_XXXX`` -> house, resolved through the panorama uuids in the image names and
    the MP3D ``undistorted_camera_parameters/<house>.conf`` files).
  * WildRGB-D by ``<category>/scene_<NNN>`` (MindCube among groups ``<category>_<NNN>``).
  * MindCube-Tiny is the evaluated split; the full MindCube.jsonl (a superset of
    MindCube_train) is listed separately and NOT part of the union.

Usage (CPU, ~10-15 min, most of it Stream3D-1M JSON I/O):
    python3 data_process/make_eval_blocklist.py                 # blocklist + _noeval copies
    python3 data_process/make_eval_blocklist.py --dry_run       # counts + json only
    python3 data_process/make_eval_blocklist.py --only scannet_geom,ost_train
"""
from __future__ import annotations

import argparse
import ast
import collections
import csv
import datetime
import glob
import hashlib
import json
import os
import re
import sys

# Layout (docs/DATA.md): raw datasets and benchmark annotations under $USPACE_DATA_ROOT, geometry training lists under
# $USPACE_DATA_ROOT/scene_recon. Override the pieces with USPACE_RAW_DATA / USPACE_EVAL_DATA if they live elsewhere.
DATA_ROOT = os.environ.get("USPACE_DATA_ROOT", "data")
DATA = os.environ.get("USPACE_RAW_DATA", DATA_ROOT)
EVAL = os.environ.get("USPACE_EVAL_DATA", os.path.join(DATA, "SpatialEval"))
DEFAULT_DP = os.path.join(DATA_ROOT, "scene_recon")
FROZEN_TREE = os.path.realpath(os.environ.get("USPACE_FROZEN_TREE", "/nonexistent"))

NAMESPACES = {
    "scannet_room": "ScanNet room id sceneXXXX (all _NN scans of the room are blocked)",
    "scannet_scan": "ScanNet scan sceneXXXX_YY as used by the benchmark (informational; the unit is the room)",
    "scannetpp": "ScanNet++ scene hash",
    "arkit_video": "ARKitScenes video id (CA-1M uses the same ids)",
    "mp3d_house": "Matterport3D house hash",
    "wildrgbd": "WildRGB-D <category>/scene_<NNN>",
    "dl3dv": "DL3DV-10K 64-hex scene hash (no DL3DV in any training list)",
    "youtube": "YouTube video id (OVO-S RoomTour3D / Sekai clips; checked against VSI-590K ytb_roomtour)",
}

RE_SCANNET = re.compile(r"(scene\d{4})_(\d{2})")
RE_HEX64 = re.compile(r"[0-9a-f]{64}")
RE_PANO = re.compile(r"([0-9a-f]{32})_[id]\d_\d")
RE_MP3D_REGION = re.compile(r"(1mp3d_\d{4})_(region\d+)")


# ----------------------------------------------------------------------------- utils
def md5_file(path, chunk=8 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def scannet_scan(s):
    m = RE_SCANNET.search(s or "")
    return f"{m.group(1)}_{m.group(2)}" if m else None


def scannet_room(scan):
    return scan[:9]


def log(*a):
    print(*a, flush=True)


def sorted_ids(xs):
    return sorted(xs, key=lambda x: (len(x), x)) if all(x.isdigit() for x in xs) else sorted(xs)


class Bench:
    """Scene ids of one benchmark, per namespace, with provenance."""

    def __init__(self, name, files, fields, in_union=True, note=""):
        self.name, self.files, self.fields, self.in_union, self.note = name, files, fields, in_union, note
        self.native = collections.defaultdict(set)   # source -> native ids (as in the benchmark)
        self.keys = collections.defaultdict(set)     # namespace -> ids
        self.unmapped = collections.defaultdict(set)  # reason -> ids
        self.rows = 0
        self.extra = {}

    def to_json(self):
        return {
            "files": [{"path": p, "md5": md5_file(p), "bytes": os.path.getsize(p)} for p in self.files],
            "fields": self.fields,
            "rows": self.rows,
            "in_union": self.in_union,
            "note": self.note,
            "native_counts": {k: len(v) for k, v in sorted(self.native.items())},
            "native_ids": {k: sorted_ids(v) for k, v in sorted(self.native.items())},
            "key_counts": {k: len(v) for k, v in sorted(self.keys.items())},
            "keys": {k: sorted_ids(v) for k, v in sorted(self.keys.items())},
            "unmapped": {k: sorted(v) for k, v in sorted(self.unmapped.items())},
            **self.extra,
        }


# ------------------------------------------------------------------- reference maps
def load_mp3d_pano_map(mp3d_scans):
    """panorama uuid -> MP3D house hash, from undistorted_camera_parameters/<house>.conf."""
    pano2house = {}
    confs = sorted(glob.glob(os.path.join(mp3d_scans, "*", "undistorted_camera_parameters", "*.conf")))
    for c in confs:
        house = os.path.basename(c)[:-5]
        with open(c) as f:
            for line in f:
                if line.startswith("scan "):
                    m = RE_PANO.search(line)
                    if m:
                        pano2house[m.group(1)] = house
    return pano2house, len(confs)


class Mp3dResolver:
    """EmbodiedScan '1mp3d_XXXX' house index -> MP3D house hash, by panorama uuids."""

    def __init__(self, pano2house):
        self.pano2house = pano2house
        self.votes = collections.defaultdict(collections.Counter)   # 1mp3d_XXXX -> house -> n
        self.unknown = collections.Counter()

    def add(self, region_id, image_names):
        m = RE_MP3D_REGION.search(region_id)
        if not m:
            return
        for name in image_names:
            p = RE_PANO.search(name)
            if not p:
                continue
            h = self.pano2house.get(p.group(1))
            if h is None:
                self.unknown[m.group(1)] += 1
            else:
                self.votes[m.group(1)][h] += 1

    def mapping(self):
        out, conflicts = {}, {}
        for idx, c in self.votes.items():
            (h, n), = c.most_common(1)
            out[idx] = h
            if len(c) > 1:
                conflicts[idx] = dict(c)
        return out, conflicts


def load_arkit_visits(csv_path):
    v2visit, visit2v, fold = {}, collections.defaultdict(set), {}
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            vid, visit = r["video_id"].strip(), r["visit_id"].strip()
            fold[vid] = r["fold"].strip()
            if visit and visit != "NA":
                v2visit[vid] = visit
                visit2v[visit].add(vid)
    return v2visit, visit2v, fold


def wildrgbd_categories(dp):
    d = os.path.join(dp, "wildrgbd_scene_recon")
    return {x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x))} if os.path.isdir(d) else set()


# ---------------------------------------------------------------- benchmark readers
def read_vsi(path):
    b = Bench("vsi_bench", [path], {"source": "dataset", "scene": "scene_name"})
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            b.rows += 1
            src, sid = r["dataset"], str(r["scene_name"])
            b.native[src].add(sid)
            if src == "scannet":
                b.keys["scannet_room"].add(scannet_room(scannet_scan(sid)))
                b.keys["scannet_scan"].add(scannet_scan(sid))
            elif src == "scannetpp":
                b.keys["scannetpp"].add(sid)
            elif src == "arkitscenes":
                b.keys["arkit_video"].add(sid)
            else:
                b.unmapped[f"source:{src}"].add(sid)
    return b


def read_stream3d(path):
    b = Bench("stream3d_bench", [path], {"source": "dataset_type", "scene": "scene_id"})
    with open(path) as f:
        data = json.load(f)
    for r in data:
        b.rows += 1
        src, sid = r["dataset_type"], str(r["scene_id"])
        b.native[src].add(sid)
        if src == "scannet":
            b.keys["scannet_room"].add(scannet_room(scannet_scan(sid)))
            b.keys["scannet_scan"].add(scannet_scan(sid))
        elif src == "scannetpp":
            b.keys["scannetpp"].add(sid)
        elif src == "ca1m":
            b.keys["arkit_video"].add(sid)
        else:
            b.unmapped[f"source:{src}"].add(sid)
    return b


def _ost_images(r):
    v = r.get("new_observations") or r.get("image_paths") or []
    if isinstance(v, str):
        try:
            v = ast.literal_eval(v)
        except Exception:  # noqa: BLE001
            v = re.findall(r"[^'\",\[\] ]+\.(?:jpg|png)", v)
    return v


def read_ost(path, mp3d, scannet_split):
    b = Bench("ost_bench", [path], {"scene": "scan_id", "mp3d_house": "panorama uuid in new_observations"})
    with open(path) as f:
        data = json.load(f)
    regions = collections.defaultdict(set)
    for r in data:
        b.rows += 1
        sid = r["scan_id"]
        if sid.startswith("scene"):
            b.native["scannet"].add(sid)
            b.keys["scannet_room"].add(scannet_room(scannet_scan(sid)))
            b.keys["scannet_scan"].add(scannet_scan(sid))
        elif sid.startswith("Validation_") or sid.startswith("Training_"):
            vid = sid.split("_", 1)[1]
            b.native["arkitscenes"].add(sid)
            b.keys["arkit_video"].add(vid)
        elif sid.startswith("1mp3d_"):
            b.native["mp3d_region"].add(sid)
            mp3d.add(sid, _ost_images(r))
            regions[RE_MP3D_REGION.search(sid).group(1)].add(sid)
        else:
            b.unmapped["scan_id"].add(sid)
    b.extra["mp3d_regions_by_house_index"] = {k: sorted(v) for k, v in sorted(regions.items())}
    sc = b.native.get("scannet", set())
    b.extra["scannet_official_split"] = {
        "val_scans": len(sc & scannet_split["val"]), "train_scans": len(sc & scannet_split["train"]),
        "train_rooms": len({scannet_room(s) for s in sc & scannet_split["train"]}),
        "val_rooms": len({scannet_room(s) for s in sc & scannet_split["val"]}),
    }
    return b


def classify_mindcube_group(g, wild_cats):
    """MindCube image group -> (namespace, id) or (None, reason)."""
    if RE_HEX64.fullmatch(g):
        return "dl3dv", g
    m = re.fullmatch(r"arkitscenes_(\d{8})", g)
    if m:
        return "arkit_video", m.group(1)
    if re.fullmatch(r"\d{8}", g):
        return "arkit_video", g
    m = re.fullmatch(r"(?:scannet_)?(?:scene)?(\d{4})_(\d{2})(?:_\d+)?", g)
    if m:
        return "scannet_room", f"scene{m.group(1)}"
    m = re.fullmatch(r"(.+)_(\d{3})", g)
    if m and m.group(1) in wild_cats:
        return "wildrgbd", f"{m.group(1)}/scene_{m.group(2)}"
    if re.fullmatch(r"group\d+", g):
        return None, "self_captured_group"
    return None, "unknown_group"


def mindcube_groups(r):
    out = set()
    for im in r.get("images", []):
        p = im.split("/")
        if len(p) >= 4 and p[0] == "other_all_image":
            out.add((p[1], p[2]))
    return out


def read_mindcube(path, name, wild_cats, arkit_fold, in_union, note):
    b = Bench(name, [path], {"scene": "images -> other_all_image/<setting>/<group>/"}, in_union, note)
    groups = collections.defaultdict(set)
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            b.rows += 1
            for setting, g in mindcube_groups(r):
                groups[setting].add(g)
    gmap = {}
    for setting, gs in groups.items():
        for g in gs:
            ns, sid = classify_mindcube_group(g, wild_cats)
            b.native[f"{setting}"].add(g)
            if ns is None:
                b.unmapped[f"{setting}:{sid}"].add(g)
                continue
            b.keys[ns].add(sid)
            gmap[f"{setting}/{g}"] = f"{ns}:{sid}"
            if ns == "scannet_room":
                m = re.search(r"(\d{4})_(\d{2})", g)
                b.keys["scannet_scan"].add(f"scene{m.group(1)}_{m.group(2)}")
            if ns == "arkit_video" and not g.startswith("arkitscenes_"):
                b.extra.setdefault("inferred_arkit_bare_ids", {})[g] = arkit_fold.get(g, "NOT_IN_ARKITSCENES_CSV")
    b.extra["group_to_key"] = dict(sorted(gmap.items()))
    b.extra["arkit_folds"] = {v: arkit_fold.get(v, "?") for v in sorted(b.keys.get("arkit_video", ()))}
    return b


def read_ovos(path):
    import pandas as pd  # noqa: PLC0415  (only this reader needs it)
    b = Bench("ovo_s_bench", [path], {"source": "source_dataset", "scene": "video_id / video_path"})
    df = pd.read_parquet(path, columns=["source_dataset", "video_id", "video_path"])
    b.rows = len(df)
    for src, vid, vp in df.itertuples(index=False):
        vid = str(vid)
        if src == "VSI-Bench":
            sub = vp.split("/")[1]
            b.native[f"VSI-Bench/{sub}"].add(vid)
            if sub == "scannet":
                b.keys["scannet_room"].add(scannet_room(scannet_scan(vid)))
                b.keys["scannet_scan"].add(scannet_scan(vid))
            elif sub == "scannetpp":
                b.keys["scannetpp"].add(vid)
            elif sub == "arkitscenes":
                b.keys["arkit_video"].add(vid)
        elif src == "ARKitScenes":
            b.native["ARKitScenes"].add(vid)
            b.keys["arkit_video"].add(vid)
        elif src in ("RoomTour3D", "Sekai"):
            b.native[src].add(vid)
            b.keys["youtube"].add(vid)
        else:
            b.native[src].add(vid)
            b.unmapped[f"no_training_counterpart:{src}"].add(vid)
    return b


def verify_wildrgbd_groups(bench, dp, mc_img_root):
    """Pixel check of the MindCube '<category>_<NNN>' -> WildRGB-D '<category>/scene_<NNN>' mapping:
    one MindCube view vs the nearest extracted frame of that scene (grey 64x64 Pearson r),
    with the same-index frame of the neighbouring scene as a negative control."""
    import io  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    def grey(img):
        a = np.asarray(img.convert("L").resize((64, 64), Image.BILINEAR), dtype=np.float64).ravel()
        return (a - a.mean()) / (a.std() + 1e-9)

    def frame(npz_path, want):
        z = np.load(npz_path, allow_pickle=True)
        fidx = [int(x) for x in z["frame_idx"]]
        j = min(range(len(fidx)), key=lambda k: abs(fidx[k] - want))
        return grey(Image.open(io.BytesIO(bytes(z["rgb_jpeg"][j])))), fidx[j]

    out = {}
    for gkey, key in sorted(bench.extra.get("group_to_key", {}).items()):
        if not key.startswith("wildrgbd:"):
            continue
        setting, g = gkey.split("/", 1)
        cat, scene = key.split(":", 1)[1].split("/")
        npz = os.path.join(dp, "wildrgbd_scene_recon", cat, scene + ".npz")
        if not os.path.isfile(npz):
            out[g] = {"status": "scene_not_extracted"}
            continue
        gdir = os.path.join(mc_img_root, setting, g)
        ims = sorted(x for x in os.listdir(gdir) if re.search(r"_(\d+)\.(jpg|png)$", x))
        im = min(ims, key=lambda x: int(re.search(r"_(\d+)\.", x).group(1)) % 10)  # closest to the stride-10 grid
        n = int(re.search(r"_(\d+)\.", im).group(1))
        a = grey(Image.open(os.path.join(gdir, im)))
        b, fn = frame(npz, n)
        rec = {"status": "ok", "image": im, "frame": fn, "r": round(float(a @ b / a.size), 4)}
        num = int(scene.split("_")[1])
        for other in (num + 1, num - 1):
            onpz = os.path.join(dp, "wildrgbd_scene_recon", cat, f"scene_{other:03d}.npz")
            if os.path.isfile(onpz):
                c, _ = frame(onpz, n)
                rec["control_scene"], rec["r_control"] = f"scene_{other:03d}", round(float(a @ c / a.size), 4)
                break
        out[g] = rec
    return out


# ------------------------------------------------------------- training list specs
def geom_keys_scannet(r):
    s = scannet_scan(r.get("scene", "")) or scannet_scan(r.get("npz", ""))
    return {("scannet_room", scannet_room(s))}, s


def geom_keys_scannetpp(r):
    h = r["scene"].split("__")[0]
    return {("scannetpp", h)}, h


def geom_keys_mp3d(r):
    h = r["scene"].split("__")[0]
    return {("mp3d_house", h)}, h


def geom_keys_ca1m(r):
    v = str(r.get("video_id") or r["scene"].split("__")[0])
    return {("arkit_video", v)}, v


def geom_keys_wildrgbd(r):
    npz = r.get("npz", "")
    if npz:
        cat, stem = npz.split("/")[-2], os.path.basename(npz)[:-4]
    else:
        cat = r["category"]
        stem = r["scene"][len(cat) + 1:].split("__")[0]
    k = f"{cat}/{stem}"
    return {("wildrgbd", k)}, k


def s3d_keys(r):
    src, sid = r.get("dataset_type"), str(r.get("scene_id"))
    if src == "scannet":
        return {("scannet_room", scannet_room(scannet_scan(sid)))}, sid
    if src == "scannetpp":
        return {("scannetpp", sid)}, sid
    if src == "ca1m":
        return {("arkit_video", sid)}, sid
    return set(), sid


def make_ost_train_keys(mp3d_map):
    def keys(r):
        sid = r.get("scan_id")
        if sid is None:  # interleave_llava format
            ims = r.get("image_paths") or []
            sid = ims[0].split("/")[0] if ims else str(r.get("prompt_id", "")).split("__")[0]
        if sid.startswith("scene"):
            return {("scannet_room", scannet_room(scannet_scan(sid)))}, sid
        if sid.startswith(("Training_", "Validation_")):
            return {("arkit_video", sid.split("_", 1)[1])}, sid
        m = RE_MP3D_REGION.search(sid)
        if m:
            h = mp3d_map.get(m.group(1))
            return ({("mp3d_house", h)} if h else {("mp3d_index_unresolved", m.group(1))}), sid
        return set(), sid
    return keys


def make_mindcube_keys(wild_cats):
    def keys(r):
        out, scene = set(), []
        for setting, g in sorted(mindcube_groups(r)):
            ns, sid = classify_mindcube_group(g, wild_cats)
            scene.append(f"{setting}/{g}")
            if ns:
                out.add((ns, sid))
        return out, "|".join(scene)
    return keys


def vsi590k_keys(r):
    out, scene = set(), []
    for k in ("video", "image"):
        v = r.get(k)
        for p in (v if isinstance(v, list) else [v] if v else []):
            parts = p.split("/")
            src, base = parts[0], os.path.splitext(parts[-1])[0]
            if src == "scannet":
                s = scannet_scan(p)
                out.add(("scannet_room", scannet_room(s)))
                scene.append(s)
            elif src in ("scannetppv2", "scannetpp"):
                out.add(("scannetpp", base))
                scene.append(f"scannetpp/{base}")
            elif src == "arkitscenes":
                out.add(("arkit_video", base))
                scene.append(f"arkit/{base}")
            elif src == "ytb_roomtour":
                m = re.match(r"(.+)_frame_\d+$", base)
                yid = m.group(1) if m else base
                out.add(("youtube", yid))
                scene.append(f"yt/{yid}")
            else:
                scene.append(f"{src}/{parts[1] if len(parts) > 2 else base}")
    return out, "|".join(sorted(set(scene)))


# ------------------------------------------------------------------ list filtering
def out_path_for(path, dp):
    """<stem>_noeval<ext> next to the original, unless the directory resolves into the
    read-only tree (USPACE_FROZEN_TREE); then $DP/derived_noeval/<parent dir name>/."""
    d, base = os.path.split(path)
    stem, ext = os.path.splitext(base)
    new = f"{stem}_noeval{ext}"
    if os.path.realpath(d).startswith(FROZEN_TREE + os.sep):
        return os.path.join(dp, "derived_noeval", os.path.basename(d), new)
    return os.path.join(d, new)


def _write_atomic(path, write_fn):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "wb") as f:
        write_fn(f)
    os.replace(tmp, path)


def filter_list(spec, block, dp, dry_run):
    path, fmt, keyfn = spec["path"], spec["format"], spec["keys"]
    t0 = datetime.datetime.now()
    rows_in = rows_out = 0
    scenes_in, scenes_out = set(), set()
    rooms_in, rooms_out = set(), set()
    hit = collections.defaultdict(set)          # namespace -> blocked ids present
    removed_by_bench = collections.Counter()
    removed_scenes_by_bench = collections.defaultdict(set)
    scan_level_rows, scan_level_scenes = 0, set()
    scan_block = block.get("scannet_scan", set())
    kept_lines, kept_recs = [], []
    unresolved = collections.Counter()

    def judge(rec):
        keys, scene = keyfn(rec)
        bad = [(ns, i) for ns, i in keys if i in block.get(ns, ())]
        for ns, i in keys:
            if ns.endswith("_unresolved"):
                unresolved[i] += 1
        return keys, scene, bad

    def account(keys, scene, bad):
        nonlocal rows_in, rows_out, scan_level_rows
        rows_in += 1
        scenes_in.add(scene)
        sc = scannet_scan(scene)
        if sc and sc in scan_block:
            scan_level_rows += 1
            scan_level_scenes.add(scene)
        for ns, i in keys:
            if ns == "scannet_room":
                rooms_in.add(i)
        if bad:
            row_benches = set()
            for ns, i in bad:
                hit[ns].add(i)
                row_benches |= block["_who"].get((ns, i), set())
            for bn in row_benches:
                removed_by_bench[bn] += 1
                removed_scenes_by_bench[bn].add(scene)
            return False
        rows_out += 1
        scenes_out.add(scene)
        for ns, i in keys:
            if ns == "scannet_room":
                rooms_out.add(i)
        return True

    if fmt == "jsonl":
        with open(path, "rb") as f:
            for line in f:
                if not line.strip():
                    continue
                keys, scene, bad = judge(json.loads(line))
                if account(keys, scene, bad) and not dry_run:
                    kept_lines.append(line if line.endswith(b"\n") else line + b"\n")
    else:  # json array
        with open(path, "rb") as f:
            head = f.read(4096).decode("utf-8", "replace")
        m = re.search(r"\n( +)[\[{\"]", head)
        indent = len(m.group(1)) if m else None
        with open(path) as f:
            data = json.load(f)
        for rec in data:
            keys, scene, bad = judge(rec)
            if account(keys, scene, bad) and not dry_run:
                kept_recs.append(rec)
        del data

    affected = rows_out < rows_in
    out = out_path_for(path, dp) if affected else None
    res = {
        "path": path, "format": fmt, "role": spec["role"], "namespaces": spec["namespaces"],
        "env_override": spec.get("env"), "in_default_mix": spec.get("in_mix", ""),
        "md5_in": md5_file(path),
        "rows_before": rows_in, "rows_after": rows_out, "rows_removed": rows_in - rows_out,
        "scenes_before": len(scenes_in), "scenes_after": len(scenes_out),
        "scenes_removed": len(scenes_in) - len(scenes_out), "scene_unit": spec["scene_unit"],
        "blocked_ids_present": {ns: sorted_ids(v) for ns, v in sorted(hit.items())},
        "blocked_ids_present_counts": {ns: len(v) for ns, v in sorted(hit.items())},
        "rows_removed_attributed_to_benchmark": dict(sorted(removed_by_bench.items())),
        "scenes_removed_attributed_to_benchmark": {k: len(v) for k, v in sorted(removed_scenes_by_bench.items())},
        "affected": affected, "noeval_path": out,
    }
    if rooms_in:
        res.update(rooms_before=len(rooms_in), rooms_after=len(rooms_out),
                   scan_level_alternative={"rows_removed": scan_level_rows, "scenes_removed": len(scan_level_scenes),
                                           "note": "what an exact-scan (not room) filter would remove"})
    if unresolved:
        res["unresolved_keys"] = dict(unresolved)
    if affected and not dry_run:
        if fmt == "jsonl":
            _write_atomic(out, lambda f: f.writelines(kept_lines))
        else:
            def w(f):
                f.write(json.dumps(kept_recs, ensure_ascii=False, indent=indent).encode("utf-8"))
                f.write(b"\n")
            _write_atomic(out, w)
        res["md5_out"] = md5_file(out)
    res["seconds"] = round((datetime.datetime.now() - t0).total_seconds(), 1)
    return res


# -------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", default=DEFAULT_DP,
                    help="geometry jsonl root (default $USPACE_DATA_ROOT/scene_recon)")
    ap.add_argument("--out_json", default=os.path.join(DATA_ROOT, "uspace_index", "eval_blocklist_v1.json"))
    ap.add_argument("--arkit_unit", choices=("visit", "video"), default="visit",
                    help="visit (default): block every ARKitScenes video of an affected visit")
    ap.add_argument("--dry_run", action="store_true", help="count only, write no _noeval files (json still written)")
    ap.add_argument("--only", default="", help="comma list of training-list names to process (default all)")
    ap.add_argument("--no_verify", action="store_true", help="skip the MindCube->WildRGB-D pixel check")
    args = ap.parse_args()
    dp = os.path.abspath(args.data_root)

    # --- reference metadata
    scannet_split = {s: set(open(os.path.join(DATA, "ScanNet-v2/metadata", f"scannetv2_{s}.txt")).read().split())
                     for s in ("train", "val")}
    spp_split = {os.path.basename(p)[:-4]: set(open(p).read().split())
                 for p in sorted(glob.glob(os.path.join(DATA, "scannetppv2/splits/*.txt")))}
    ca1m_split = {}
    for s in ("train", "val"):
        with open(os.path.join(DATA, f"CA-1M/metadata/official_{s}.txt")) as f:
            ca1m_split[s] = {re.search(r"-(\d+)\.tar", u).group(1) for u in f if u.strip()}
    arkit_csv = os.path.join(DATA, "ARKitScenes/tools/raw/raw_train_val_splits.csv")
    v2visit, visit2v, arkit_fold = load_arkit_visits(arkit_csv)
    mp3d_scans = os.path.join(DATA, "MatterPort3D/v1/scans")
    pano2house, n_conf = load_mp3d_pano_map(mp3d_scans)
    mp3d_split = {s: set(open(os.path.join(DATA, f"MatterPort3D/scenes_{s}.txt")).read().split())
                  for s in ("train", "val", "test")}
    wild_cats = wildrgbd_categories(dp)
    log(f"[ref] ScanNet train/val {len(scannet_split['train'])}/{len(scannet_split['val'])}; "
        f"ARKit videos {len(arkit_fold)} ({len(visit2v)} visits); MP3D confs {n_conf} "
        f"({len(pano2house)} panoramas); WildRGB-D categories {len(wild_cats)}")

    # --- benchmarks
    mp3d_res = Mp3dResolver(pano2house)
    mc_dir = os.path.join(DATA, "MindCube/data/raw")
    benches = [
        read_vsi(os.path.join(EVAL, "VSI-Bench/test.jsonl")),
        read_stream3d(os.path.join(EVAL, "Stream3D-Bench/stream3d_bench.json")),
        read_ost(os.path.join(EVAL, "OST-Bench/OST_bench.json"), mp3d_res, scannet_split),
        read_mindcube(os.path.join(mc_dir, "MindCube_tinybench.jsonl"), "mindcube_tiny", wild_cats, arkit_fold,
                      True, "the evaluated MindCube split (Table 2)"),
        read_ovos(os.path.join(EVAL, "OVO-S-Bench/ovo_s_bench.parquet")),
        read_mindcube(os.path.join(mc_dir, "MindCube.jsonl"), "mindcube_full", wild_cats, arkit_fold,
                      False, "full MindCube (superset of MindCube_train); informational, NOT in the union"),
    ]
    bmap = {b.name: b for b in benches}

    # OST-train MP3D regions also vote for the 1mp3d_XXXX -> house map (same EmbodiedScan index)
    ost_train_json = os.path.join(DATA, "OST-Bench/OST_bench_train.json")
    with open(ost_train_json) as f:
        ost_train = json.load(f)
    for r in ost_train:
        if r["scan_id"].startswith("1mp3d_"):
            ims = [im for t in r.get("user_message", []) for im in t.get("image_paths", [])]
            mp3d_res.add(r["scan_id"], ims)
    del ost_train
    mp3d_map, mp3d_conflicts = mp3d_res.mapping()
    ost = bmap["ost_bench"]
    for idx in sorted(ost.extra["mp3d_regions_by_house_index"]):
        if idx in mp3d_map:
            ost.keys["mp3d_house"].add(mp3d_map[idx])
        else:
            ost.unmapped["mp3d_house_index_unresolved"].add(idx)
    ost.extra["mp3d_index_to_house"] = {k: mp3d_map[k] for k in sorted(ost.extra["mp3d_regions_by_house_index"])
                                        if k in mp3d_map}
    ost.extra["mp3d_house_split"] = {h: next((s for s, v in mp3d_split.items() if h in v), "?")
                                     for h in sorted(ost.keys["mp3d_house"])}

    # split audits
    for b in benches:
        aud = {}
        if "arkit_video" in b.keys:
            vids = b.keys["arkit_video"]
            aud["arkit_fold"] = dict(collections.Counter(arkit_fold.get(v, "not_in_csv") for v in vids))
            aud["arkit_in_ca1m_official"] = {s: len(vids & ca1m_split[s]) for s in ("train", "val")}
        if "scannetpp" in b.keys:
            aud["scannetpp_split"] = {s: len(b.keys["scannetpp"] & v) for s, v in spp_split.items()
                                      if b.keys["scannetpp"] & v}
        if "scannet_room" in b.keys:
            rooms = b.keys["scannet_room"]
            aud["scannet_rooms_in_official"] = {
                s: len(rooms & {scannet_room(x) for x in v}) for s, v in scannet_split.items()}
        b.extra["split_audit"] = aud
    if not args.no_verify:
        img_root = os.path.join(DATA, "MindCube/data/other_all_image")
        bmap["mindcube_tiny"].extra["wildrgbd_pixel_check"] = verify_wildrgbd_groups(bmap["mindcube_tiny"], dp, img_root)

    # --- union per namespace (+ ARKit visit expansion)
    union = collections.defaultdict(set)
    who = collections.defaultdict(set)    # (ns, id) -> benchmarks
    for b in benches:
        if not b.in_union:
            continue
        for ns, ids in b.keys.items():
            union[ns] |= ids
            for i in ids:
                who[(ns, i)].add(b.name)
    arkit_direct = set(union.get("arkit_video", ()))
    visit_added = {}
    if args.arkit_unit == "visit":
        for v in sorted(arkit_direct):
            for o in visit2v.get(v2visit.get(v, ""), ()):
                if o not in arkit_direct:
                    visit_added[o] = v
                    for bn in who[("arkit_video", v)]:
                        who[("arkit_video", o)].add(f"{bn}(visit)")
        union["arkit_video"] |= set(visit_added)
    block = {ns: set(v) for ns, v in union.items()}
    block["_who"] = who

    # --- training lists
    Q = lambda *p: os.path.join(dp, *p)  # noqa: E731
    S3 = os.path.join(DATA, "Stream3D-1M-Dataset")
    G2 = DATA   # VSI-590K / OST-Bench / MindCube / SPAR-7M directly under the data root
    specs = [
        dict(name="scannet_geom", path=Q("scannet_split/scene_recon_scannet_train.jsonl"), format="jsonl",
             role="geometry", keys=geom_keys_scannet, namespaces=["scannet_room"], scene_unit="ScanNet scan",
             env="SCANNET_JSONL", in_mix="v10/v11 default"),
        dict(name="scannetpp_geom", path=Q("scannetpp_scene_recon_full16/scene_recon_train.jsonl"), format="jsonl",
             role="geometry", keys=geom_keys_scannetpp, namespaces=["scannetpp"], scene_unit="ScanNet++ scene",
             env="SCANNETPP_JSONL", in_mix="v10/v11 default"),
        dict(name="mp3d_geom", path=Q("mp3d_habitat_scene_recon/scene_recon_train.jsonl"), format="jsonl",
             role="geometry", keys=geom_keys_mp3d, namespaces=["mp3d_house"], scene_unit="MP3D house",
             env="MP3D_JSONL", in_mix="v10/v11 default (x4)"),
        dict(name="ca1m_geom", path=Q("ca1m_split/scene_recon_ca1m_train.jsonl"), format="jsonl",
             role="geometry", keys=geom_keys_ca1m, namespaces=["arkit_video"], scene_unit="CA-1M capture (video id)",
             env="CA1M_JSONL", in_mix="v11 default"),
        dict(name="wildrgbd_capped_geom", path=Q("derived_v11/wildrgbd_train_capped_4000.jsonl"), format="jsonl",
             role="geometry", keys=geom_keys_wildrgbd, namespaces=["wildrgbd"], scene_unit="WildRGB-D category/scene",
             env="WILDRGBD_JSONL", in_mix="v11 default"),
        dict(name="wildrgbd_full_geom", path=Q("wildrgbd_split/scene_recon_wildrgbd_train.jsonl"), format="jsonl",
             role="geometry", keys=geom_keys_wildrgbd, namespaces=["wildrgbd"], scene_unit="WildRGB-D category/scene",
             env="WILDRGBD_JSONL", in_mix="v11 fallback when the capped file is absent"),
    ]
    for p in sorted(glob.glob(os.path.join(S3, "*_train.json"))):
        specs.append(dict(name="stream3d_1m:" + os.path.basename(p)[:-11], path=p, format="json", role="semantic",
                          keys=s3d_keys, namespaces=["scannet_room", "scannetpp", "arkit_video"],
                          scene_unit="Stream3D-1M scene_id", in_mix="not wired into a launcher yet"))
    ost_keys = make_ost_train_keys(mp3d_map)
    specs += [
        dict(name="ost_train", path=ost_train_json, format="json", role="semantic", keys=ost_keys,
             namespaces=["scannet_room", "arkit_video", "mp3d_house"], scene_unit="OST scan_id",
             env="OST_JSON (scripts/ostbench_smoke.sh) / --ostbench_json", in_mix="ostbench smoke path"),
        dict(name="ost_train_interleave_llava", path=os.path.join(G2, "OST-Bench/OST_bench_train_interleave_llava.json"),
             format="json", role="semantic", keys=ost_keys, namespaces=["scannet_room", "arkit_video", "mp3d_house"],
             scene_unit="OST scan (image dir)", in_mix="not wired into a launcher"),
        dict(name="mindcube_train", path=os.path.join(mc_dir, "MindCube_train.jsonl"), format="jsonl",
             role="semantic", keys=make_mindcube_keys(wild_cats),
             namespaces=["scannet_room", "arkit_video", "wildrgbd", "dl3dv"], scene_unit="MindCube group set",
             in_mix="not wired into a launcher"),
        dict(name="vsi_590k", path=os.path.join(G2, "VSI-590K/vsi_590k.jsonl"), format="jsonl", role="semantic",
             keys=vsi590k_keys, namespaces=["scannet_room", "scannetpp", "arkit_video", "youtube"],
             scene_unit="video / image scene", in_mix="not wired into a launcher"),
    ]
    only = {x for x in args.only.split(",") if x}
    results = {}
    for spec in specs:
        if only and spec["name"] not in only and spec["name"].split(":")[0] not in only:
            continue
        if not os.path.isfile(spec["path"]):
            log(f"[skip] {spec['name']}: missing {spec['path']}")
            continue
        r = filter_list(spec, block, dp, args.dry_run)
        results[spec["name"]] = r
        rooms = (f"  rooms {r['rooms_before']}->{r['rooms_after']}" if "rooms_before" in r else "")
        log(f"[list] {spec['name']:<48} rows {r['rows_before']:>7} -> {r['rows_after']:>7} (-{r['rows_removed']})"
            f"  scenes {r['scenes_before']:>5} -> {r['scenes_after']:>5} (-{r['scenes_removed']}){rooms}"
            f"  hits {r['blocked_ids_present_counts']}  {r['seconds']}s"
            + (f"\n       -> {r['noeval_path']}" if r["affected"] else "  (unaffected, no copy)"))

    # --- per training-source union: the blocklist that applies to each source (union over the
    # five benchmarks, restricted to the source's id spaces) and the part actually present in it
    families = collections.OrderedDict()
    for name, r in results.items():
        fam = (r["role"] + ":" + (name.split(":")[0] if name.startswith("stream3d_1m") else
                                  "wildrgbd" if name.startswith("wildrgbd") else
                                  "ost_train" if name.startswith("ost_train") else name.replace("_geom", "")))
        families.setdefault(fam, []).append(name)
    per_source = {}
    for fam, names in families.items():
        nss = sorted({ns for n in names for ns in results[n]["namespaces"]})
        present = collections.defaultdict(set)
        for n in names:
            for ns, ids in results[n]["blocked_ids_present"].items():
                present[ns] |= set(ids)
        per_source[fam] = {
            "lists": names,
            "blocklist_counts": {ns: len(union.get(ns, ())) for ns in nss},
            "blocklist": {ns: sorted_ids(union.get(ns, ())) for ns in nss},
            "present_counts": {ns: len(v) for ns, v in sorted(present.items())},
            "present": {ns: sorted_ids(v) for ns, v in sorted(present.items())},
        }

    out = {
        "version": "eval_blocklist_v1",
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "generator": "uspace/data_process/make_eval_blocklist.py",
        "decision": "every scene of the five Table-2 benchmarks is removed from all training "
                    "sources (geometry + semantic) before the final training run",
        "data_root": dp,
        "rules": {
            "scannet": "by room sceneXXXX (all _NN rescans)",
            "arkit_video": f"ARKitScenes/CA-1M video id; unit={args.arkit_unit}"
                           + (" (all videos of an affected ARKitScenes visit)" if args.arkit_unit == "visit" else ""),
            "scannetpp": "scene hash", "mp3d_house": "house hash (OST region -> 1mp3d index -> house)",
            "wildrgbd": "<category>/scene_<NNN>", "mindcube": "Tiny in the union; full listed separately",
        },
        "namespaces": NAMESPACES,
        "reference": {
            "scannet_split": os.path.join(DATA, "ScanNet-v2/metadata/scannetv2_{train,val}.txt"),
            "arkit_visits_csv": {"path": arkit_csv, "md5": md5_file(arkit_csv)},
            "ca1m_official_split": os.path.join(DATA, "CA-1M/metadata/official_{train,val}.txt"),
            "mp3d_conf_files": n_conf, "mp3d_panoramas": len(pano2house),
            "mp3d_split": os.path.join(DATA, "MatterPort3D/scenes_{train,val,test}.txt"),
            "mp3d_index_to_house_all": dict(sorted(mp3d_map.items())),
            "mp3d_index_conflicts": mp3d_conflicts,
            "mp3d_unknown_panoramas": dict(mp3d_res.unknown),
            "scannetpp_splits": os.path.join(DATA, "scannetppv2/splits/*.txt"),
        },
        "benchmarks": {b.name: b.to_json() for b in benches},
        "union": {
            "members": [b.name for b in benches if b.in_union],
            "counts": {ns: len(v) for ns, v in sorted(union.items())},
            "ids": {ns: sorted_ids(v) for ns, v in sorted(union.items())},
            "arkit_video_direct": len(arkit_direct),
            "arkit_video_added_by_visit": dict(sorted(visit_added.items())),
        },
        "training_lists": results,
        "per_training_source": per_source,
    }
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    tmp = args.out_json + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, args.out_json)
    log(f"[done] {args.out_json}  union {out['union']['counts']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
