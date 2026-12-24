"""Joint geometry + language supervision on the same sample (semantic_cfg "joint_geo"): language samples whose scene has
ground-truth geometry also supervise the camera / depth of their frames.

As in Cambrian-P (--interleaved_training --force_bp_rec --rec_loss_weight 0.2): a VQA video
from a scene dataset with ground truth loads the poses of the SAME frames and one forward trains the answer and the per-
frame camera tokens. Here: a Stream3D (s3d) stream item whose scene is in our geometry data gets geometry labels for the
frames it feeds; the stream layout already carries one <camera> token per frame and the heads already run on semantic
items (zero targets), so the extra cost is reading the depth maps.

  * Ground truth = the frame dicts of our geometry records (depth_path, depth_scale, intrinsics, extrinsics_w2c, image),
    gathered once per corpus into a lookup (build below), and the data session's per-frame files from the raw datasets
    (<joint_geo dir>/s3d_gt_<ds>.jsonl, same line format; docs/DATA.md). List them after the built lookup: the last file
    holding a scene supplies the whole scene.
  * A fed frame with ground truth uses the geometry record's own image (the pairing the geometry pipeline validated);
    a frame without it keeps the s3d image, gets an all-zero depth map (no depth loss) and is masked out of the camera
    loss (CTX.frame_valid, applied by the compute_camera_loss wrapper; the model files are not touched).
  * The first fed frame must have ground truth (it is the pose reference and gives the anchor unit sigma0), and at least
    min_valid_frames frames; otherwise the item stays a plain language sample.
  * Only training reads this module (not in code_stamp.SCORING_GLOBS).

semantic_cfg:
  "joint_geo": {"lookup": ".../s3d_gt_v1.jsonl" | [paths, later ones win], "sources": ["s3d"], "min_valid_frames": 2,
                "w_geo": 1.0}       # w_geo scales the geometry loss of joint items (Cambrian-P: 0.2 of its LM loss)

    cd scene_recon && python3 -m semantic.joint_geo --build --cfg <semantic_cfg with corpus> [--out <jsonl>]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import time

import numpy as np

# Lookup builder defaults (--build only; training reads the lookup files named in the semantic_cfg).
_DATA_ROOT = os.environ.get("USPACE_DATA_ROOT", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")))
D = os.path.join(_DATA_ROOT, "scene_recon")
OUT_DIR = os.path.join(_DATA_ROOT, "uspace_index", "language", "joint_geo")
# geometry jsonls that may hold the s3d scenes (training splits only: val / eval scenes never get joint labels)
GEOMETRY_FILES = {
    "ca1m": [f"{D}/ca1m_split/scene_recon_ca1m_train_noeval.jsonl"],
    "scannet": [f"{D}/scannet_split/scene_recon_scannet_train_noeval.jsonl"],
    "scannetpp": [f"{D}/scannetpp_scene_recon_full16/scene_recon_train.jsonl"],
}
# offline sub-datasets (spar:<sub>, vsi:<sub>): depth / translation in metres? (real scans and metric synthetic renders;
# a frame dict's own boolean "is_metric" wins)
OFFLINE_METRIC = {"scannet": True, "scannetpp": True, "scannetppv2": True, "arkitscenes": True, "hypersim": True,
                  "structured3d": True, "adt": True, "s3dis": True, "procthor": True}
FRAME_KEYS = ("image", "depth_path", "depth_scale", "depth_format", "width", "height", "intrinsics", "extrinsics_w2c",
              "frame")
_NUM = re.compile(r"(\d+)\D*$")


def norm_key(k):
    """Lookup frame key: an int for digit-only keys (s3d frame numbers, SPAR image stems, VSI positions), else the str."""
    k = str(k)
    return int(k) if k.isdigit() else k


def frame_number(s):
    """Trailing integer of a frame name / file name ('frame_000060' -> 60, 'ca1m/x/104594014208083.png' -> ...)."""
    m = _NUM.search(os.path.splitext(os.path.basename(str(s)))[0])
    return int(m.group(1)) if m else None


def s3d_frame_numbers(row, idx):
    """Source frame numbers of the s3d history positions idx (s3d_item's fed frames)."""
    if "imgs" in row:
        return [frame_number(row["imgs"][i]) for i in idx]
    f0, step = int(row["f0"]), int(row["step"])
    return [f0 + step * int(i) for i in idx]


# ---------------------------------------------------------------- camera-loss mask (trainer process)
class _Ctx:
    frame_valid = None           # list (per sample) of bool tensors (N,) or None, set by the trainer per batch


CTX = _Ctx()
_ORIG = {}


def install_camera_mask(log=print):
    """Wrap model.vggt_imports.compute_camera_loss (the model imports it inside forward) so that CTX.frame_valid is
    ANDed into its valid_frame_mask. CTX.frame_valid None = the original call, unchanged."""
    import model.vggt_imports as vi
    if "compute_camera_loss" in _ORIG:
        return
    orig = vi.compute_camera_loss
    _ORIG["compute_camera_loss"] = orig

    def compute_camera_loss(*args, valid_frame_mask=None, **kwargs):
        fv = CTX.frame_valid
        if fv is not None and valid_frame_mask is not None:
            import torch
            m = valid_frame_mask.clone()
            for b, v in enumerate(fv[:m.shape[0]]):
                if v is not None:
                    n = min(int(v.numel()), m.shape[1])
                    m[b, :n] &= v[:n].to(device=m.device, dtype=torch.bool)
            valid_frame_mask = m
        return orig(*args, valid_frame_mask=valid_frame_mask, **kwargs)

    vi.compute_camera_loss = compute_camera_loss
    log("  [joint_geo] model.vggt_imports.compute_camera_loss wrapped: per-frame ground-truth mask of joint items")


# ---------------------------------------------------------------- lookup
def ensure_index(path):
    """<path>.scenes.json = [(ds, scene, byte offset)] of a lookup jsonl (one line per scene); (re)built when missing or
    older than the jsonl (the data session's s3d_gt_<ds>.jsonl files come without it)."""
    ip = path + ".scenes.json"
    if os.path.isfile(ip) and os.path.getmtime(ip) >= os.path.getmtime(path):
        return ip
    index = []
    with open(path, "rb") as f:
        off = 0
        for raw in f:
            if raw.strip():
                r = json.loads(raw)
                index.append((r["ds"], str(r["scene"]), off))
            off += len(raw)
    tmp = f"{ip}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump({"scenes": index, "indexed": time.strftime("%Y-%m-%dT%H:%M:%S")}, f)
    os.replace(tmp, ip)
    return ip


# pose_src of ground-truth frames whose extrinsics are not a real pose (identity w2c of single-image ground truth): they
# supervise only an item of that one image; in a multi-block item they count as missing
NO_POSE_SRC = frozenset({"none_single"})


class GTLookup:
    """(ds, scene) -> {frame number: frame dict (+ "_data_root")}; lines read lazily by byte offset. With several lookup
    files the LAST one holding a scene supplies the whole scene (one ground-truth source per window: conventions and
    depth resolutions are never mixed)."""

    def __init__(self, paths):
        self.paths = [paths] if isinstance(paths, str) else list(paths)
        self.where = {}                                    # (ds, scene) -> (path index, offset)
        for k, p in enumerate(self.paths):
            with open(ensure_index(p)) as f:
                for ds, scene, off in json.load(f)["scenes"]:
                    self.where[(ds, str(scene))] = (k, int(off))
        self._fh, self._pid, self._cache = {}, None, collections.OrderedDict()

    def scene(self, ds, scene):
        key = (ds, str(scene))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        loc = self.where.get(key)
        if loc is None:
            return None
        if self._pid != os.getpid():
            self._fh, self._pid = {}, os.getpid()
        k, off = loc
        fh = self._fh.get(k)
        if fh is None:
            fh = self._fh[k] = open(self.paths[k], "rb")
        fh.seek(off)
        rec = json.loads(fh.readline())
        root = rec.get("data_root") or os.path.dirname(os.path.abspath(self.paths[k]))
        frames = {}
        for num, fr in rec["frames"].items():
            fr = dict(fr)
            fr["_data_root"] = root
            frames[norm_key(num)] = fr
        self._cache[key] = frames
        if len(self._cache) > 8:
            self._cache.popitem(last=False)
        return frames


class JointGeo:
    def __init__(self, cfg):
        self.cfg = dict(cfg)
        self.sources = tuple(self.cfg.get("sources", ["s3d"]))
        self.min_valid = int(self.cfg.get("min_valid_frames", 2))
        self.lookup = GTLookup(self.cfg["lookup"])

    def attach(self, item, row, open_rgb):
        """In place: item (s3d_item(load=False) output, meta["idx"] = fed history positions) gets item["frames"] (the
        geometry record's image where a frame has ground truth, else the s3d frame via open_rgb), item["geom"] (a
        SceneReconDataset-style dict for build_geometry_labels) and item["frame_valid"]. Returns False (item untouched,
        frames not loaded) when the first fed frame has no ground truth or fewer than min_valid_frames frames do."""
        from dataset_scene_recon import _load_frame_depth, _load_frame_image, source_is_metric
        ds = row.get("ds")
        gt = self.lookup.scene(ds, row.get("scene"))
        if not gt:
            return False
        nums = s3d_frame_numbers(row, item["meta"]["idx"])
        hits = [gt.get(n) for n in nums]
        need = min(self.min_valid, len(hits))          # a 1-frame window needs its frame
        if hits[0] is None or sum(h is not None for h in hits) < need:
            return False
        is_metric = source_is_metric(ds)
        depth0, K0 = _load_frame_depth(hits[0], hits[0]["_data_root"])
        frames, depths, extr, intr, valid = [], [], [], [], []
        for k, fr in enumerate(hits):
            if fr is None:
                frames.append(open_rgb(item["paths"][k]))
                depths.append(np.zeros_like(depth0))
                extr.append(np.array(hits[0]["extrinsics_w2c"], dtype=np.float64)[:3])
                intr.append(K0)
                valid.append(False)
                continue
            frames.append(_load_frame_image(fr, fr["_data_root"]))
            if k == 0:
                d, K = depth0, K0
            else:
                d, K = _load_frame_depth(fr, fr["_data_root"])
            if d.shape != depth0.shape:                    # mixed depth resolutions inside one scene: skip the frame
                frames[-1] = open_rgb(item["paths"][k])
                d, K, ok = np.zeros_like(depth0), K0, False
            else:
                ok = True
            depths.append(d)
            extr.append(np.array(fr["extrinsics_w2c"], dtype=np.float64)[:3])
            intr.append(K)
            valid.append(ok)
        if sum(valid) < need:
            return False
        item["frames"] = frames
        item["geom"] = {"depth_maps": depths, "extrinsics": extr, "intrinsics": intr, "is_metric": is_metric,
                        "source": ds, "frame_ids": [int(n) for n in nums]}
        item["frame_valid"] = valid
        item["meta"]["joint_valid"] = int(sum(valid))
        return True


    # ---- offline items (semantic_cfg "offline_camera": one <camera> per visual block, semantic/offline_camera.py)
    @staticmethod
    def offline_blocks(name, row, as_images=False):
        """[(ds, scene, key)] per visual block of an offline item, in block order, and depth_off (True = camera-only
        supervision: a Qwen3.5 video block merges 2 frames; its camera gets the pose of the block's first frame).
        as_images (semantic_cfg video_as_images): the video was fed as per-frame images -> one block per frame,
        depth + camera."""
        if name == "spar":
            out = []
            for p in row["images"]:
                parts = p.split("/")
                scene = parts[parts.index("images") + 1] if "images" in parts else parts[-3]
                out.append((f"spar:{row.get('sub')}", scene, norm_key(os.path.splitext(parts[-1])[0])))
            return out, False
        if name == "vsi":
            ds = f"vsi:{row.get('sub')}"
            if row.get("kind") == "video":
                from .data import VSI_F32
                meta = json.load(open(os.path.join(VSI_F32, row["media"], "meta.json")))
                n = len(meta["indices"])
                if as_images:
                    return [(ds, row["media"], k) for k in range(n)], False
                n += n % 2                                    # prep_messages pads an odd frame count
                return [(ds, row["media"], k) for k in range(0, n, 2)], True
            return [(ds, row["media"], 0)], False
        return None, False

    def attach_offline(self, item, row, name):
        """In place on a built offline item (inputs tokenised with the cameras, item["n_camera"]): item["geom"],
        item["frame_valid"], item["depth_off"]. The fed images stay as they are (the ground truth's intrinsics are at
        the fed image size). Returns False (item untouched) when the block count does not match the inserted cameras,
        the first block has no ground truth, or fewer than min_valid_frames blocks have it."""
        from dataset_scene_recon import _load_frame_depth
        blocks, depth_off = self.offline_blocks(name, row, bool(item.get("video_images")))
        if not blocks or len(blocks) != int(item.get("n_camera", -1)):
            return False
        hits = []
        for ds, scene, key in blocks:
            gt = self.lookup.scene(ds, scene)
            fr = gt.get(key) if gt else None
            if fr is not None and len(blocks) > 1 and fr.get("pose_src") in NO_POSE_SRC:
                fr = None                              # no real pose: no relative camera to supervise
            hits.append(fr)
        need = min(self.min_valid, len(hits))          # a single image needs its own ground truth
        if hits[0] is None or sum(h is not None for h in hits) < need:
            return False
        depth0, K0 = _load_frame_depth(hits[0], hits[0]["_data_root"])
        depths, extr, intr, valid = [], [], [], []
        for k, fr in enumerate(hits):
            d = K = None
            if fr is not None:
                d, K = (depth0, K0) if k == 0 else _load_frame_depth(fr, fr["_data_root"])
            if fr is None or d.shape != depth0.shape:
                depths.append(np.zeros_like(depth0))
                extr.append(np.array(hits[0]["extrinsics_w2c"], dtype=np.float64)[:3])
                intr.append(K0)
                valid.append(False)
                continue
            depths.append(d)
            extr.append(np.array(fr["extrinsics_w2c"], dtype=np.float64)[:3])
            intr.append(K)
            valid.append(True)
        if sum(valid) < need:
            return False
        ds0 = blocks[0][0]
        m0 = hits[0].get("is_metric")
        is_metric = m0 if isinstance(m0, bool) else OFFLINE_METRIC.get(ds0.split(":", 1)[-1], False)
        item["geom"] = {"depth_maps": depths, "extrinsics": extr, "intrinsics": intr,
                        "is_metric": is_metric, "source": ds0,
                        "frame_ids": [k * (2 if depth_off else 1) for k in range(len(blocks))]}
        item["frame_valid"] = valid
        item["depth_off"] = bool(depth_off)
        item["meta"]["joint_valid"] = int(sum(valid))
        return True


# ---------------------------------------------------------------- build
def _needed(cfg, max_frames=32):
    """{(ds, scene): set(frame numbers)} of every frame the corpus' s3d records can feed (all n history frames)."""
    from .data import LineIndex, load_corpus
    man = load_corpus(cfg["corpus"])
    src = np.array(man["src"])
    s3d = next(s for s in cfg["sources"] if s["name"] == "s3d")
    lines = set(man["line"][src == "s3d"].tolist())
    need = collections.defaultdict(set)
    n_rec = 0
    with open(s3d["index"], "rb") as f:
        for ln, raw in enumerate(f):
            if ln not in lines:
                continue
            r = json.loads(raw)
            n_rec += 1
            need[(r["ds"], str(r["scene"]))].update(x for x in s3d_frame_numbers(r, range(int(r["n"]))) if x is not None)
    return need, n_rec


def build(cfg_path, out=None, log=print):
    t0 = time.time()
    cfg = json.load(open(cfg_path))
    need, n_rec = _needed(cfg)
    log(f"  [joint_geo] {n_rec} s3d records, {len(need)} scenes, {sum(len(v) for v in need.values())} frames needed "
        f"({time.time() - t0:.0f} s)")
    out = out or os.path.join(OUT_DIR, "s3d_gt_v1.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    found = collections.defaultdict(dict)                # (ds, scene) -> {num: frame}
    roots = {}
    for ds, files in GEOMETRY_FILES.items():
        scenes = {s for d, s in need if d == ds}
        for p in files:
            root = os.path.dirname(os.path.abspath(p))
            with open(p) as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    sc = str(r.get("scene", "")).split("__")[0]
                    if sc not in scenes:
                        continue
                    want = need[(ds, sc)]
                    for fr in r["frames"]:
                        num = frame_number(fr.get("frame", fr.get("image")))
                        if num in want and fr.get("depth_path"):
                            found[(ds, sc)][num] = {k: fr[k] for k in FRAME_KEYS if k in fr}
                            roots[(ds, sc)] = root
        log(f"  [joint_geo] {ds}: scanned {len(files)} file(s) ({time.time() - t0:.0f} s)")
    index, stats = [], collections.defaultdict(lambda: [0, 0, 0])
    with open(out + ".tmp", "w") as f:
        for (ds, sc), want in sorted(need.items()):
            fr = found.get((ds, sc), {})
            st = stats[ds]
            st[0] += len(want)
            st[1] += len(fr)
            st[2] += 1 if fr else 0
            if not fr:
                continue
            index.append((ds, sc, f.tell()))
            f.write(json.dumps({"ds": ds, "scene": sc, "data_root": roots[(ds, sc)],
                                "frames": {str(k): v for k, v in sorted(fr.items())}}) + "\n")
    os.replace(out + ".tmp", out)
    meta = {"version": 1, "corpus": cfg["corpus"], "cfg": os.path.abspath(cfg_path), "geometry_files": GEOMETRY_FILES,
            "coverage": {ds: {"frames_needed": a, "frames_found": b, "frame_coverage": round(b / max(a, 1), 4),
                              "scenes_with_gt": c} for ds, (a, b, c) in stats.items()},
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "build_s": round(time.time() - t0, 1)}
    json.dump({"scenes": index, **meta}, open(out + ".scenes.json", "w"))
    json.dump(meta, open(out + ".meta.json", "w"), indent=1)
    log(f"  [joint_geo] -> {out}: " + " | ".join(f"{ds} {v['frames_found']}/{v['frames_needed']} frames "
                                                  f"({v['frame_coverage']:.1%}), {v['scenes_with_gt']} scenes"
                                                  for ds, v in meta["coverage"].items()))
    return out, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.build:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        build(a.cfg, a.out)


if __name__ == "__main__":
    main()
