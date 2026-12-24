"""Semantic-stream training data: Stream3D-1M / OST-Bench train streams, mixed with the geometry windows.

Indices: scene_recon/semantic/build_index.py (*.jsonl + *.offsets.npy, read lazily per sample).
A semantic item is a dict(kind="sem", frames=[PIL], times=[s]|None, states=[0/1/2], questions={k: text},
answers={k: text}, system_extra=str|None, source=str). Geometry items are SceneReconDataset items plus
kind="geom" and turn=bool (turn layout with all-Silence states, else the plain bench layout).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re

import numpy as np
import torch

from .layout import RESPONSE, SILENCE, STANDBY

# Image roots of the language sources (docs/DATA.md, "Language data"). Index rows of these sources store paths
# relative to these roots; rows of the general sources (img_qa, vid_*, os_*) store absolute paths.
DATA_ROOT = os.environ.get("USPACE_DATA_ROOT",
                           os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")))
S3D_FRAMES = os.environ.get("USPACE_S3D_FRAMES", os.path.join(DATA_ROOT, "stream3d_frames"))
OST_IMG = os.environ.get("USPACE_OST_IMG", os.path.join(DATA_ROOT, "OST-Bench", "img_train"))
SEM_SOURCE_IDS = {"s3d": 40, "ost": 41, "vsi": 42, "spar": 43, "mindcube": 44}
# offline (non-streaming) sources: the official offline evaluation format, see offline_format.py
VSI_ROOT = os.environ.get("USPACE_VSI_ROOT", os.path.join(DATA_ROOT, "VSI-590K"))
VSI_F32 = os.environ.get("USPACE_VSI_F32", os.path.join(DATA_ROOT, "VSI-590K_f32"))   # 32 extracted frames per video
SPAR_ROOT = os.environ.get("USPACE_SPAR_ROOT", os.path.join(DATA_ROOT, "SPAR-7M-RGBD"))
MC_ROOT = os.environ.get("USPACE_MINDCUBE_ROOT", os.path.join(DATA_ROOT, "MindCube", "data"))
VSI_SYSTEM = "You are a helpful assistant."          # = the VSI-Bench runner's system prompt
MULTI_IMAGE_MAX_PIXELS = 480 * 480                   # = MindCube's official engine setting (also used for SPAR)
OFFLINE_SOURCES = ("vsi", "spar", "mindcube")
# ---- general sources (only used when a cfg / corpus names them) ----
LEGACY_SOURCES = ("s3d", "ost", "vsi", "spar", "mindcube")   # builders keep their hard-coded item["source"]
SEM_SOURCE_IDS.update({"vid_llava": 45, "vid_cinepile": 46, "os_pm": 47, "os_pqa": 48, "os_pint": 49,
                       "os_pcap": 50, "img_qa": 51})
# img_qa pixel budget (Qwen3.5 patch 16 x merge 2 -> 1 visual token per 32x32 px): one image <= 2048 tokens
# (~1448^2 px, OCR / documents / charts); n images share 4096 tokens, >= 256 tokens each (8 images -> 512).
IMG_QA_TOKEN_PX = 32 * 32
IMG_QA_SINGLE_TOKENS = 2048
IMG_QA_MULTI_TOKENS = 4096
IMG_QA_MIN_TOKENS = 64                               # = the processor default shortest_edge 65536 px
IMG_QA_MAX_IMAGES = 8
# general offline video (LLaVA-Video / CinePile): 32 frames pre-extracted at <= 384 tokens per frame
VIDEO_QA_MAX_PIXELS = 384 * 32 * 32


def _open_rgb(path, tries=4):
    from PIL import Image
    import time
    err = None
    for i in range(tries):
        try:
            with Image.open(path) as im:
                return im.convert("RGB")
        except Exception as e:  # noqa: BLE001  (transient read failures on network storage)
            err = e
            time.sleep(0.2 * (i + 1))
    raise RuntimeError(f"cannot read {path}: {err}")


class LineIndex:
    """Lazy JSONL reader (byte offsets in <name>.offsets.npy)."""

    def __init__(self, path):
        self.path = path
        self.offs = np.load(path[:-len(".jsonl")] + ".offsets.npy")
        self._fh = None
        self._pid = None

    def __len__(self):
        return len(self.offs)

    def __getitem__(self, i):
        if self._fh is None or self._pid != os.getpid():
            self._fh = open(self.path, "rb")
            self._pid = os.getpid()
        self._fh.seek(int(self.offs[i]))
        return json.loads(self._fh.readline())


def pick_frames(n, q, a, max_frames):
    """Indices into frames 0..n-1 (a = n-1): all if n <= max_frames, else a uniform grid over [0, a] that
    contains q and a exactly."""
    if n <= max_frames:
        return list(range(n))
    idx = np.unique(np.round(np.linspace(0, a, max_frames)).astype(int)).tolist()
    if q not in idx:
        j = int(np.argmin([abs(x - q) for x in idx[:-1]]))   # never replace the last (= a)
        idx[j] = q
        idx = sorted(set(idx))
    return idx


def s3d_item(row, max_frames, rng=None, load=True, contig_modes=(), p_contig=0.0):
    """Frames: uniform grid over the whole history 0..a (label-safe for every mode); for modes in
    contig_modes (forward / realtime: the answer depends on frames q..a only), with prob p_contig the
    contiguous 1 fps window ending at a instead (when it contains q)."""
    n, q, a = int(row["n"]), int(row["q"]), int(row["a"])
    if (n > max_frames and row["mode"] in contig_modes and a - q < max_frames
            and random.random() < p_contig):
        idx = list(range(a - max_frames + 1, a + 1))
    else:
        idx = pick_frames(n, q, a, max_frames)
    if "imgs" in row:
        paths = [row["imgs"][i] for i in idx]
    else:
        f0, step, fmt = int(row["f0"]), int(row["step"]), row["fmt"]
        paths = [f"{row['dir']}/" + fmt.format(f0 + step * i) for i in idx]
    fps = float(row.get("fps") or 1.0)
    times = [i / fps for i in idx]
    states = []
    for i in idx:
        if i < q:
            states.append(SILENCE)
        elif i < a:
            states.append(STANDBY)
        else:
            states.append(RESPONSE)
    kq = idx.index(q)
    ka = idx.index(a)
    item = {"kind": "sem", "source": "s3d", "paths": [os.path.join(S3D_FRAMES, p) for p in paths],
            "times": times, "states": states, "questions": {kq: row["Q"]}, "answers": {ka: row["A"]},
            "system_extra": None, "meta": {"qid": row.get("qid"), "mode": row["mode"], "qtype": row["qtype"],
                                           "n_src": n, "idx": idx}}
    if load:
        item["frames"] = [_open_rgb(p) for p in item["paths"]]
    return item


def ost_item(row, max_frames, rng=None, load=True):
    paths, states, questions, answers = [], [], {}, {}
    for t in row["turns"]:
        if paths and len(paths) + len(t["imgs"]) > max_frames:
            break
        for j, p in enumerate(t["imgs"]):
            paths.append(os.path.join(OST_IMG, p))
            last = j == len(t["imgs"]) - 1
            states.append(RESPONSE if last else SILENCE)
            if last:
                questions[len(paths) - 1] = t["prompt"]
                answers[len(paths) - 1] = t["answer"]
    item = {"kind": "sem", "source": "ost", "paths": paths, "times": None, "states": states,
            "questions": questions, "answers": answers, "system_extra": row.get("system") or None,
            "meta": {"scan": row.get("scan"), "n_turns": len(answers)}}
    if load:
        item["frames"] = [_open_rgb(p) for p in paths]
    return item


def vsi_item(row):
    if row["kind"] == "video":
        d = os.path.join(VSI_F32, row["media"])
        meta = json.load(open(os.path.join(d, "meta.json")))
        frames = [os.path.join(d, f"{k:02d}.jpg") for k in range(len(meta["indices"]))]
        ts = [i / float(meta["fps"]) for i in meta["indices"]]
        media = {"type": "video", "video": frames, "timestamps": ts}
    else:
        media = {"type": "image", "image": os.path.join(VSI_ROOT, row["media"])}
    msgs = [{"role": "system", "content": VSI_SYSTEM},
            {"role": "user", "content": [media, {"type": "text", "text": row["q"]}]}]
    return {"kind": "offline", "source": "vsi", "messages": msgs, "answer": row["a"], "budgets": {},
            "meta": {"sub": row.get("sub"), "qt": row.get("qt")}}


def spar_item(row):
    pieces = row["q"].split("<image>")
    content = []
    for i, piece in enumerate(pieces):
        if piece.strip():
            content.append({"type": "text", "text": piece.strip()})
        if i < len(row["images"]):
            content.append({"type": "image", "image": os.path.join(SPAR_ROOT, row["images"][i])})
    return {"kind": "offline", "source": "spar", "messages": [{"role": "user", "content": content}],
            "answer": row["a"], "budgets": {"image_max_pixels": MULTI_IMAGE_MAX_PIXELS},
            "meta": {"sub": row.get("sub"), "qa_type": row.get("qa_type")}}


def mindcube_item(row):
    content = [{"type": "image", "image": os.path.join(MC_ROOT, p)} for p in row["images"]]
    content.append({"type": "text", "text": row["prompt"]})
    return {"kind": "offline", "source": "mindcube", "messages": [{"role": "user", "content": content}],
            "answer": row["a"], "budgets": {"image_max_pixels": MULTI_IMAGE_MAX_PIXELS}, "meta": {"id": row.get("id")}}


def _open_image_any(path, tries=4):
    """img_qa loader: huge images (PIL's 89.5 MP bomb limit lifted), 16-bit / CMYK / palette / alpha -> RGB."""
    from PIL import Image
    import time
    Image.MAX_IMAGE_PIXELS = None
    err = None
    for i in range(tries):
        try:
            with Image.open(path) as im:
                im.load()
                if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
                    a = np.asarray(im, dtype=np.float64)
                    hi = float(a.max()) if a.size else 0.0
                    a = (a / hi * 255.0) if hi > 0 else a
                    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGB")
                if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
                    rgba = im.convert("RGBA")
                    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    return Image.alpha_composite(bg, rgba).convert("RGB")
                return im.convert("RGB")
        except Exception as e:  # noqa: BLE001  (transient read failures on network storage)
            err = e
            time.sleep(0.2 * (i + 1))
    raise RuntimeError(f"cannot read {path}: {err}")


def img_qa_item(row):
    """General image QA (Honey-Data-1M / FineVision). row = {"images": [abs path] (1..8), "q", "a"}:
    one user turn [images + question] -> answer, official offline format (offline_format.py). "<image>"
    placeholders in q place the images (as in spar_item), else all images come first (Qwen order)."""
    paths = list(row["images"])
    if not 1 <= len(paths) <= IMG_QA_MAX_IMAGES:
        raise SampleTooLong(f"img_qa: {len(paths)} images")
    tok = IMG_QA_SINGLE_TOKENS if len(paths) == 1 else max(256, IMG_QA_MULTI_TOKENS // len(paths))
    px = {"max_pixels": tok * IMG_QA_TOKEN_PX, "min_pixels": IMG_QA_MIN_TOKENS * IMG_QA_TOKEN_PX}
    imgs = [dict(type="image", image=_open_image_any(p), **px) for p in paths]
    q = row["q"]
    if "<image>" in q:
        pieces, content = q.split("<image>"), []
        for i, piece in enumerate(pieces):
            if piece.strip():
                content.append({"type": "text", "text": piece.strip()})
            if i < len(imgs):
                content.append(imgs[i])
        content += imgs[len(pieces):]
    else:
        content = imgs + [{"type": "text", "text": q.strip()}]
    return {"kind": "offline", "source": "img_qa", "messages": [{"role": "user", "content": content}],
            "answer": row["a"], "budgets": {}, "meta": {"id": row.get("id"), "cat": row.get("cat")}}


def video_qa_item(row):
    """General offline video QA (LLaVA-Video / CinePile) = vsi_item's video path with an absolute frames
    dir (32 JPEGs + meta.json, extract convention of extract_vsi590k_frames.py) and a per-frame pixel cap."""
    item = vsi_item({"kind": "video", "media": row["frames_dir"], "q": row["q"], "a": row["a"]})
    item["budgets"] = {"video_max_pixels": VIDEO_QA_MAX_PIXELS}
    item["meta"] = {"id": row.get("id"), "group": row.get("group")}
    return item


# ost_chat: OST train in the OFFICIAL multi-round chat format = what the OST-Bench evaluation feeds (the OST-Bench
# runner of the evaluation code): per turn user content = [system prompt text, the turn's new images, prompt], the
# ground-truth answer as the assistant turn, add_vision_id=True, 128-256 visual tokens per image.
OST_CHAT_MIN_PIXELS, OST_CHAT_MAX_PIXELS = 128 * 32 * 32, 256 * 32 * 32
# The train rows carry the bare-answer instruction ("Only return your answer as a <T> type."), the official evaluation
# asks for JSON with a reason (ostbench prompts, OST_evaluator.process_answer). Training the bare form under the official
# chat layout teaches "3.25, <reason>" answers the official scorer cannot parse, so ost_chat uses the evaluation
# instruction and a JSON target with an empty reason (no reasons in the train data); turns without that instruction
# (no-question turns) are unchanged.
OST_CHAT_JSON_INSTR = {
    "Only return your answer as a str type.":
        "Give me your answer and your reason in a JSON format({answer:str, reason:str})",
    "Only return your answer as a float/int type.":
        "Give me your answer and your reason in a JSON format({answer:float/int, reason:str})",
}
_OST_NUM = re.compile(r"^-?\d+(\.\d+)?$")


def ost_chat_turn(prompt, answer):
    """(prompt, assistant text) of one ost_chat turn in the evaluation's JSON answer format."""
    a = str(answer).strip()
    for bare, js in OST_CHAT_JSON_INSTR.items():
        if bare in prompt:
            val = a if ("float/int" in js and _OST_NUM.match(a)) else json.dumps(a, ensure_ascii=False)
            return prompt.replace(bare, js), '{"answer": %s, "reason": ""}' % val
    return prompt, str(answer)


def ost_chat_item(row, max_frames=32):
    msgs, n = [], 0
    for t in row["turns"]:
        if n and n + len(t["imgs"]) > max_frames:      # = ost_item's truncation (whole turns, <= max_frames images)
            break
        content = [{"type": "text", "text": row.get("system") or ""}]
        content += [{"type": "image", "image": os.path.join(OST_IMG, p), "min_pixels": OST_CHAT_MIN_PIXELS,
                     "max_pixels": OST_CHAT_MAX_PIXELS} for p in t["imgs"]]
        prompt, reply = ost_chat_turn(t["prompt"], t["answer"])
        content.append({"type": "text", "text": prompt})
        msgs.append({"role": "user", "content": content})
        msgs.append({"role": "assistant", "content": reply})
        n += len(t["imgs"])
    return {"kind": "offline", "source": "ost_chat", "messages": msgs, "answer": None, "multiturn": True,
            "budgets": {}, "meta": {"scan": row.get("scan"), "n_turns": len(msgs) // 2, "n_images": n}}


def events_item(row, max_frames, rng=None, load=True):
    """Streaming "events" rows (OneStreamer-1M proactive interactions):
    {"fmt": "events", "imgs": [abs], "times": [s] | None, "events": [{"k", "q", "open"?} | {"k", "a", "close"?}],
    "system"?}. Per frame k: its questions are shown (open=False: shown only, e.g. subtitles), then
      answer at k -> RESPONSE (answers of a frame merged), closing the questions with close=True (default);
      else a question is still open -> STANDBY; else SILENCE.
    One question + one closing answer gives exactly s3d_item's states (Silence < q <= Standby < a = Response)."""
    paths = list(row["imgs"])
    n = len(paths)
    if not 0 < n <= max_frames:
        raise SampleTooLong(f"events row with {n} frames (max_frames {max_frames})")
    qs, ans, opens, closes = {}, {}, [0] * n, [0] * n
    for e in row["events"]:
        k = int(e["k"])
        if not 0 <= k < n:
            raise ValueError(f"event frame {k} outside 0..{n - 1}")
        if "q" in e:
            qs.setdefault(k, []).append(e["q"])
            opens[k] += int(bool(e.get("open", True)))
        else:
            ans.setdefault(k, []).append(e["a"])
            closes[k] += int(bool(e.get("close", True)))
    states, pending = [], 0
    for k in range(n):
        pending += opens[k]
        if k in ans:
            states.append(RESPONSE)
            pending -= closes[k]
            if pending < 0:
                raise ValueError(f"answer at frame {k} closes a question that is not open")
        else:
            states.append(STANDBY if pending > 0 else SILENCE)
    times = row.get("times")
    if times is not None and len(times) != n:
        raise ValueError("events row: len(times) != len(imgs)")
    item = {"kind": "sem", "source": row.get("src") or "events", "paths": paths,
            "times": None if times is None else [float(t) for t in times], "states": states,
            "questions": {k: "\n".join(v) for k, v in qs.items()},
            "answers": {k: "\n".join(v) for k, v in ans.items()},
            "system_extra": row.get("system") or None,
            "meta": {"id": row.get("id"), "task": row.get("task"), "n_answers": sum(len(v) for v in ans.values())}}
    if load:
        item["frames"] = [_open_rgb(p) for p in paths]
    return item


OFFLINE_ITEM = {"vsi": vsi_item, "spar": spar_item, "mindcube": mindcube_item,
                "img_qa": img_qa_item, "vid_llava": video_qa_item, "vid_cinepile": video_qa_item,
                "ost_chat": ost_chat_item}      # ost_chat: official multi-round chat (only when a corpus names it)
SEM_SOURCE_IDS["ost_chat"] = 52


class SampleTooLong(ValueError):
    """A deterministic rejection (the same record fails every time): epoch mode skips it without retrying."""


def load_corpus(path):
    """Language corpus manifest of build_sem_corpus.py: <path> = JSONL rows {"uid", "src", "line"} (uid = row
    number, line = row of that source's index) + <path without .jsonl>.stats.json (per-source index / rows /
    quota). Returns {"src": [name], "line": int64 array, "stats": dict, "sha256": hex of the manifest file}."""
    src, line = [], []
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for k, raw in enumerate(f):
            h.update(raw)
            r = json.loads(raw)
            if int(r["uid"]) != k:
                raise ValueError(f"{path}: row {k} has uid {r['uid']}")
            src.append(r["src"])
            line.append(int(r["line"]))
    stats = json.load(open(path[:-len(".jsonl")] + ".stats.json"))
    return {"src": src, "line": np.asarray(line, dtype=np.int64), "stats": stats, "sha256": h.hexdigest()}


class MixedStreamDataset(torch.utils.data.Dataset):
    """Legacy mode: index i of the geometry dataset -> with prob p_sem a semantic stream (drawn at random, WITH
    replacement, from the weighted sources), else geometry window i (turn layout with prob p_geom_turn).

    Epoch mode (cfg "corpus"): a fixed language corpus traversed once per epoch without replacement, plus a
    fixed number of geometry slots sampled as before -- see _init_corpus."""

    def __init__(self, geom_ds, cfg):
        self.geom = geom_ds
        self.p_sem = float(cfg.get("p_sem", 0.5))
        self.p_geom_turn = float(cfg.get("p_geom_turn", 0.5))
        self.max_frames = int(cfg.get("max_frames", 32))
        self.epoch_mode = bool(cfg.get("corpus"))
        self.sources = []
        for s in cfg.get("sources", []):
            if float(s.get("weight", 0)) <= 0 and not self.epoch_mode:   # epoch mode: weights unused
                continue
            self.sources.append((s["name"], LineIndex(s["index"]), float(s.get("weight", 0))))
        if self.p_sem > 0 and not self.sources:
            raise ValueError("semantic_cfg: p_sem > 0 but no source with weight > 0")
        w = np.array([x[2] for x in self.sources], dtype=np.float64)
        self.cum = np.cumsum(w / w.sum()) if len(w) and w.sum() > 0 else np.zeros(0)
        self.max_tries = 5
        self.contig_modes = tuple(cfg.get("contig_modes", ("forward", "realtime")))
        self.p_contig = float(cfg.get("p_contig", 0.5))
        self.max_offline_tokens = int(cfg.get("max_offline_tokens", 12288))
        self.base_ckpt = cfg.get("_base_ckpt")          # set by the trainer (processor for offline samples)
        self._offline_proc = None
        self.corpus_info = None
        if self.epoch_mode:
            self._init_corpus(cfg)
        self.joint = None                               # semantic_cfg "joint_geo" (semantic/joint_geo.py)
        if cfg.get("joint_geo"):
            from .joint_geo import JointGeo
            self.joint = JointGeo(cfg["joint_geo"])
        # semantic_cfg "offline_camera" (semantic/offline_camera.py): <camera> after every <|vision_end|> of offline items
        self.offline_camera = bool(cfg.get("offline_camera"))
        # semantic_cfg "video_as_images": every offline video as its frames as images (offline_camera.video_to_images)
        from .offline_camera import video_budget, video_rep2_px
        self.video_budget = video_budget(cfg)
        # semantic_cfg "video_rep2": GeoVR video format, one frame per temporal patch (offline_camera.video_rep2)
        self.video_rep2 = video_rep2_px(cfg)
        self.camera_token_id = cfg.get("_camera_token_id")
        self._cam_ids = None
        if self.offline_camera and self.camera_token_id is None:
            raise ValueError("semantic_cfg offline_camera: no _camera_token_id (the trainer sets it)")

    def _init_corpus(self, cfg):
        """Epoch mode. Every record of the corpus manifest is ONE dataset index, so the trainer's shuffled
        distributed sampler (no replacement, disjoint per rank, a resume skips the used prefix) visits each
        record exactly once per epoch; train with --steps 0 --epochs 1. Geometry keeps its own sampling: a
        fixed number of extra indices (cfg "geom_slots", else from p_sem = the language share of samples),
        each mapped to a geometry window through a seeded permutation of the geometry list (the window inside
        a sequence is drawn at random, as before). The geometry count is padded so that the total divides
        world_size: the sampler then adds no padding of its own (its padding repeats indices)."""
        man = load_corpus(cfg["corpus"])
        names = [n for n, _, _ in self.sources]
        for name, st in man["stats"]["sources"].items():
            if name not in names:
                raise ValueError(f"semantic corpus {cfg['corpus']}: source {name} is not in the cfg sources")
            idx = self.sources[names.index(name)][1]
            if (os.path.realpath(idx.path) != os.path.realpath(st["index"])
                    or len(idx) != int(st["n_index"])):
                raise ValueError(f"semantic corpus {cfg['corpus']}: source {name} index {idx.path} ({len(idx)} "
                                 f"rows) != the manifest's {st['index']} ({st['n_index']} rows)")
        unknown = sorted(set(man["src"]) - set(man["stats"]["sources"]))
        if unknown:
            raise ValueError(f"semantic corpus {cfg['corpus']}: rows of sources {unknown} missing from the stats")
        self.c_src = np.array([names.index(x) for x in man["src"]], dtype=np.int16)
        self.c_line = man["line"]
        self.n_sem = int(len(self.c_line))
        per = {}
        for k, name in enumerate(names):
            lines = self.c_line[self.c_src == k]
            if not len(lines):
                continue
            if len(np.unique(lines)) != len(lines):
                raise ValueError(f"semantic corpus {cfg['corpus']}: source {name} repeats index rows")
            if lines.min() < 0 or lines.max() >= len(self.sources[k][1]):
                raise ValueError(f"semantic corpus {cfg['corpus']}: source {name} rows out of range")
            per[name] = int(len(lines))
        ws = max(1, int(cfg.get("_world_size", 1)))
        if cfg.get("geom_slots") is not None:
            n_geom = int(cfg["geom_slots"])
        elif self.p_sem >= 1:
            n_geom = 0
        elif self.p_sem > 0:
            n_geom = int(round(self.n_sem * (1.0 - self.p_sem) / self.p_sem))
        else:
            raise ValueError("semantic corpus: epoch mode needs p_sem in (0, 1] or geom_slots")
        pad = (-(self.n_sem + n_geom)) % ws
        self.n_geom = n_geom + pad
        if self.n_geom and not len(self.geom):
            raise ValueError("semantic corpus: geometry slots but an empty geometry dataset")
        seed = int(cfg.get("_seed", 0))
        self.geom_perm = np.random.default_rng([seed, 4099]).permutation(len(self.geom))
        self.corpus_info = {
            "corpus": os.path.abspath(cfg["corpus"]), "manifest_sha256": man["sha256"], "n_sem": self.n_sem,
            "per_source": per, "n_geom": self.n_geom, "geom_pad": int(pad), "world_size": ws,
            "lang_share": self.n_sem / max(1, self.n_sem + self.n_geom), "geom_perm_seed": seed,
            "geom_len": int(len(self.geom))}

    def __len__(self):
        if self.epoch_mode:
            return self.n_sem + self.n_geom
        return len(self.geom)

    def _build(self, name, row):
        if name == "s3d":
            joint = getattr(self, "joint", None)      # absent on instances built without __init__ (tests)
            if joint is not None and "s3d" in joint.sources:
                # joint_geo: the same frames with geometry ground truth where our geometry records have it
                it = s3d_item(row, self.max_frames, contig_modes=self.contig_modes, p_contig=self.p_contig, load=False)
                if not joint.attach(it, row, _open_rgb):
                    it["frames"] = [_open_rgb(p) for p in it["paths"]]
                return it
            return s3d_item(row, self.max_frames, contig_modes=self.contig_modes, p_contig=self.p_contig)
        if name in OFFLINE_ITEM:
            it = OFFLINE_ITEM[name](row)
            if name not in LEGACY_SOURCES:
                it["source"] = name
            if getattr(self, "video_budget", None) is not None:   # every evaluation converts its videos the same way
                from .offline_camera import video_to_images
                it["messages"], n_vid = video_to_images(it["messages"], *self.video_budget)
                it["video_images"] = n_vid > 0
            elif getattr(self, "video_rep2", None) is not None:
                from .offline_camera import video_rep2
                it["messages"], n_vid = video_rep2(it["messages"], self.video_rep2)
                # one visual block per frame, as in image mode: joint_geo per-frame blocks (depth + camera)
                it["video_images"] = n_vid > 0
                it["video_rep2"] = n_vid > 0
            it = self._build_offline(it)
            joint = getattr(self, "joint", None)
            if joint is not None and name in joint.sources and it.get("n_camera"):
                it.setdefault("meta", {})
                joint.attach_offline(it, row, name)      # geometry labels of the visual blocks (if ground truth)
            return it
        if name not in LEGACY_SOURCES:      # general streaming sources (os_pm: OST-style rows; os_p*: events rows)
            it = events_item(row, self.max_frames) if row.get("fmt") == "events" else ost_item(row, self.max_frames)
            it["source"] = name
            return it
        return ost_item(row, self.max_frames)

    def _sem(self):
        err = None
        for _ in range(self.max_tries):
            j = int(np.searchsorted(self.cum, random.random(), side="right"))
            j = min(j, len(self.sources) - 1)
            name, idx, _ = self.sources[j]
            row = idx[random.randrange(len(idx))]
            try:
                return self._build(name, row)
            except Exception as e:  # noqa: BLE001  (unreadable frame: draw another stream)
                err = e
        raise RuntimeError(f"semantic sample failed {self.max_tries}x: {err}")

    def _geom_item(self, gi, n=None, turn=None):
        it = self.geom[gi] if n is None else self.geom[(int(gi), int(n))]   # n: the sampler's window size
        it["kind"] = "geom"
        # turn: fixed by the plan of --sem_mix_schedule (ScheduledMixBatchSampler), else drawn with p_geom_turn
        it["turn"] = (bool(turn) if turn is not None
                      else bool(self.p_geom_turn > 0 and random.random() < self.p_geom_turn))
        return it

    def _epoch_item(self, i, n=None, turn=None):
        """Epoch mode: index i < n_sem = corpus record i (uid), else geometry slot i - n_sem. Every item carries
        "_trace" (the collator moves it to batch["sem_trace"], the trainer logs it per step). n: the window size of
        a geometry slot given by the sampler (--sem_group_steps), None = drawn by the geometry dataset."""
        if i >= self.n_sem:
            gi = int(self.geom_perm[(i - self.n_sem) % len(self.geom_perm)])
            it = self._geom_item(gi, n, turn)
            it["_trace"] = {"status": "geom", "uid": -1, "src": "geom", "gi": gi, "tries": 0}
            return it
        name, idx, _ = self.sources[int(self.c_src[i])]
        err, tries = None, 0
        for tries in range(1, self.max_tries + 1):
            try:
                it = self._build(name, idx[int(self.c_line[i])])
                it["_trace"] = {"status": "ok", "uid": i, "src": name, "gi": -1, "tries": tries}
                return it
            except SampleTooLong as e:      # deterministic: retrying the same record cannot help
                err = e
                break
            except Exception as e:  # noqa: BLE001  (transient read failure: retry the SAME record)
                err = e
        # Never replaced by another language record (that would be a draw with replacement): the record stays
        # unconsumed, the trace / audit count it as a skip, and this slot trains a geometry window instead.
        gi = int(self.geom_perm[i % len(self.geom_perm)])
        it = self._geom_item(gi)
        it["_trace"] = {"status": "skip", "uid": i, "src": name, "gi": gi, "tries": tries,
                        "err": f"{type(err).__name__}: {err}"[:300]}
        return it

    def _build_offline(self, item):
        """Tokenise + preprocess an offline sample in the worker (failures / over-long samples -> resample)."""
        from .offline_format import build_offline_inputs
        if self._offline_proc is None:
            from transformers import AutoProcessor
            # a fresh processor: the geometry collator re-configures its own image processor
            self._offline_proc = AutoProcessor.from_pretrained(self.base_ckpt)
        multi = bool(item.get("multiturn"))
        if multi:      # ost_chat: every assistant turn is supervised (answer_spans on the final ids, below)
            from .offline_format import build_offline_multiturn_inputs
            inputs, _ = build_offline_multiturn_inputs(self._offline_proc, item["messages"], **item["budgets"])
            L0, ans = 0, []
        else:
            inputs, L0, ans = build_offline_inputs(self._offline_proc, item["messages"], item["answer"],
                                                   **item["budgets"])
        if getattr(self, "offline_camera", False):     # the evaluation inserts them the same way (offline_camera.py)
            from .offline_camera import insert_camera, token_ids
            if self._cam_ids is None:
                self._cam_ids = token_ids(self._offline_proc.tokenizer, self.camera_token_id)
            inputs, cnt = insert_camera(inputs, self._cam_ids)
            L0 += int(cnt[0])
            item["n_camera"] = int(cnt[0])
        if multi:
            from .offline_format import answer_spans
            ids = inputs["input_ids"][0].tolist()
            spans = answer_spans(ids, self._offline_proc.tokenizer)
            if len(spans) != len(item["messages"]) // 2:
                raise ValueError(f"ost_chat: {len(spans)} answer spans for {len(item['messages']) // 2} turns")
            item["ans_pos_multi"] = [p - 1 for s, e in spans for p in range(s, e)]
            item["ans_tgt_multi"] = [ids[p] for s, e in spans for p in range(s, e)]
            L0 = spans[0][0]
        n = int(inputs["input_ids"].shape[1])
        if n > self.max_offline_tokens:
            raise SampleTooLong(f"offline sample too long ({n} tokens)")
        inputs.pop("_text", None)
        item["inputs"] = inputs
        item["L0"] = L0
        item["ans"] = ans
        item.pop("messages", None)
        return item

    def preflight(self, collator, n_per_source=2, log=print):
        """Build + collate a few samples of every weighted source in THIS process before training starts, so an
        environment problem (missing / wrong package in the job image, unreadable media) fails in the first minute
        with a full traceback instead of in a DataLoader worker hours into the queue."""
        out = {}
        for name, idx, _ in self.sources:
            ntok = []
            for j in range(n_per_source):
                row = idx[(j * 7919) % len(idx)]
                if name == "s3d":
                    it = s3d_item(row, self.max_frames)
                elif name in OFFLINE_ITEM or name not in LEGACY_SOURCES:
                    it = self._build(name, row)
                else:
                    it = ost_item(row, self.max_frames)
                b = collator([it])
                ntok.append(int(b["input_ids"].shape[1]))
            out[name] = ntok
        log("  [semantic] preflight OK (tokens per sample): " + ", ".join(f"{k} {v}" for k, v in out.items()))
        return out

    def __getitem__(self, i):
        if self.epoch_mode:
            if isinstance(i, tuple):        # (index, window size[, turn]): --sem_group_steps / --sem_mix_schedule
                return self._epoch_item(int(i[0]), int(i[1]), (bool(i[2]) if len(i) > 2 else None))
            return self._epoch_item(int(i))
        if self.p_sem > 0 and random.random() < self.p_sem:
            return self._sem()
        return self._geom_item(i)


def _sem_geometry_fields(n_frames):
    """Inert geometry fields of a semantic sample: the depth head runs (zero-valid GT -> no loss) so every
    rank builds the same graph; geom_ok / is_metric are python lists (excluded from the geometry batch stats)."""
    return {
        "pixel_depth_labels": [torch.zeros(n_frames, 2, 2, dtype=torch.float32)],
        "pose_scales": [1.0],
        "is_metric": [False],
        "geom_ok": [False],
        "anchor_mask": [torch.zeros(2, 2, dtype=torch.bool)],
        "anchor_raynorm": [torch.ones(2, 2, dtype=torch.float32)],
    }


class MixedStreamCollator:
    """batch_size 1. Geometry items -> SceneReconCollator (+ turn layout rewrite); semantic items -> turn layout.
    Formats: plain geometry windows follow the geometry collator (--geom_video_rep2: one rep2 video per window);
    the STREAM format (s3d / ost stream items and stream-turn geometry windows) follows stream_rep2 (semantic_cfg
    "stream_rep2"): off = per-frame images, on = per-frame one-temporal-patch videos with their Qwen timestamps
    (semantic/stream_rep2.py, StreamLayout rep2). A stream-turn geometry window uses a twin of the geometry collator
    with video_rep2 = stream_rep2 when the two differ."""

    def __init__(self, processor, geom_collator, layout, merge=2, stream_rep2=False, rep2_px=None):
        self.proc = processor
        self.geom = geom_collator
        self.layout = layout
        self.merge = int(merge)
        self.stream_rep2 = bool(stream_rep2)
        if bool(getattr(layout, "rep2", False)) != self.stream_rep2:
            raise ValueError(f"MixedStreamCollator: stream_rep2={self.stream_rep2} but the layout has rep2="
                             f"{getattr(layout, 'rep2', False)}")
        self.rep2_px = int(rep2_px or getattr(geom_collator, "max_pixels", None) or 262144)
        self.geom_turn = geom_collator
        if geom_collator is not None and bool(getattr(geom_collator, "video_rep2", False)) != self.stream_rep2:
            from dataset_scene_recon import SceneReconCollator
            if type(geom_collator) is not SceneReconCollator:
                raise NotImplementedError(f"stream turns in a format other than the geometry windows need a plain "
                                          f"SceneReconCollator, got {type(geom_collator).__name__}")
            import copy
            self.geom_turn = copy.copy(geom_collator)
            self.geom_turn.video_rep2 = self.stream_rep2

    def _joint_labels(self, batch, it):
        """joint_geo: real geometry labels of the item's frames / visual blocks (blocks without ground truth masked:
        zero depth + camera_frame_valid False; depth_off = camera-only, e.g. 2-frame video blocks) + sem joint flags.
        Only joint items get the flags: every other sem dict keeps its pre-joint_geo keys."""
        from dataset_scene_recon import build_geometry_labels
        g = self.geom
        lb = build_geometry_labels(it["geom"], g.geom_norm, g.anchor_stat, g.anchor_max_range_m, g.anchor_min_valid)
        depth = lb["depth"].zero_() if it.get("depth_off") else lb["depth"]
        batch.update(pixel_depth_labels=[depth], camera_pose_labels=[lb["pose9"]], pose_scales=[lb["scale"]],
                     is_metric=torch.tensor([lb["is_metric"]], dtype=torch.bool),
                     geom_ok=torch.tensor([lb["geom_ok"]], dtype=torch.bool), frame_ids=[lb["frame_ids"]],
                     camera_frame_valid=[torch.tensor(it["frame_valid"], dtype=torch.bool)])
        if g.geom_norm == "anchor":
            batch["anchor_mask"] = [lb["anchor_mask"]]
            batch["anchor_raynorm"] = [lb["anchor_raynorm"]]
        batch["sem"]["joint"] = True
        batch["sem"]["joint_valid"] = int(sum(it["frame_valid"]))

    def _sem_tensors(self, lay, kind, n_frames, source):
        return {"dec_pos": torch.tensor(lay["dec_pos"], dtype=torch.long),
                "dec_tgt": torch.tensor(lay["dec_tgt"], dtype=torch.long),
                "ans_pos": torch.tensor(lay["ans_pos"], dtype=torch.long),
                "ans_tgt": torch.tensor(lay["ans_tgt"], dtype=torch.long),
                "kind": kind, "source": source, "n_frames": n_frames}

    def __call__(self, items):
        if len(items) > 1:      # --sem_mix_schedule: one geometry rank-step of k windows
            return self._collate_geom_k(items)
        trace = items[0].pop("_trace", None)
        batch = self._collate(items)
        if trace is not None:
            batch["sem_trace"] = trace     # epoch mode: popped by the trainer before the forward
        return batch

    def _collate_geom_k(self, items):
        """k plain geometry windows of one --sem_mix_schedule rank-step -> the geometry collator as in stage 1 (no turn
        layout: a turn rank-step is a single window); trace = the first window's + k."""
        bad = [(it.get("kind"), bool(it.get("turn"))) for it in items if it.get("kind") != "geom" or it.get("turn")]
        if bad:
            raise ValueError(f"semantic stream training: a multi-sample batch must be plain geometry windows "
                             f"(--sem_mix_schedule), got {bad[:3]}")
        traces = [it.pop("_trace", None) for it in items]
        for it in items:
            it.pop("kind", None)
            it.pop("turn", None)
        batch = self.geom(items)
        if traces[0] is not None:
            batch["sem_trace"] = dict(traces[0], k=len(items))
        return batch

    def _collate(self, items):
        if len(items) != 1:
            raise ValueError("semantic stream training needs --batch_size 1")
        it = items[0]
        if it.get("kind") == "offline":
            inp = it["inputs"]
            batch = dict(inp)
            batch["sources"] = [it["source"]]
            batch["source_ids"] = torch.tensor([SEM_SOURCE_IDS.get(it["source"], 0)], dtype=torch.long)
            L0, ans = int(it["L0"]), list(it["ans"])
            if "ans_pos_multi" in it:        # ost_chat: every assistant turn (positions predict the next token)
                apos = torch.tensor(it["ans_pos_multi"], dtype=torch.long)
                atgt = torch.tensor(it["ans_tgt_multi"], dtype=torch.long)
            else:
                apos = torch.arange(L0 - 1, L0 - 1 + len(ans), dtype=torch.long)
                atgt = torch.tensor(ans, dtype=torch.long)
            batch["sem"] = {"dec_pos": torch.zeros(0, dtype=torch.long), "dec_tgt": torch.zeros(0, dtype=torch.long),
                            "ans_pos": apos, "ans_tgt": atgt, "kind": "offline",
                            "source": it["source"], "n_frames": 0}
            if it.get("geom") is not None:
                self._joint_labels(batch, it)
            return batch
        if it.get("kind") == "sem":
            if self.stream_rep2:      # every frame a one-temporal-patch video (its timestamp is in the layout)
                from .stream_rep2 import rep2_frames
                pv, grid = rep2_frames(self.proc, it["frames"], self.rep2_px)
                vis = {"pixel_values_videos": pv, "video_grid_thw": grid}
            else:
                out = self.proc.image_processor(images=it["frames"], return_tensors="pt")
                grid = out["image_grid_thw"]
                vis = {"pixel_values": out["pixel_values"], "image_grid_thw": grid}
            n_img = (grid.prod(-1) // (self.merge ** 2)).tolist()
            lay = self.layout.build(n_img, it["states"], it["times"], it["questions"], it["answers"],
                                    system_extra=it.get("system_extra"))
            ids = torch.tensor([lay["ids"]], dtype=torch.long)
            batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids), **vis,
                     "sources": [it["source"]],
                     "source_ids": torch.tensor([SEM_SOURCE_IDS.get(it["source"], 0)], dtype=torch.long)}
            if it.get("geom") is None:
                batch.update(_sem_geometry_fields(len(n_img)))
            batch["sem"] = self._sem_tensors(lay, "sem", len(n_img), it["source"])
            if it.get("geom") is not None:
                self._joint_labels(batch, it)
            return batch
        turn = bool(it.pop("turn", False))
        it.pop("kind", None)
        batch = (self.geom_turn if turn else self.geom)([it])
        if turn:
            if self.stream_rep2:      # the window's rep2 video: frames = grid rows x t; timestamps 0..N-1 (layout)
                g = batch["video_grid_thw"]
                n_img = [int(r[1] * r[2]) // (self.merge ** 2) for r in g for _ in range(int(r[0]))]
            else:
                ids0 = batch["input_ids"][0].tolist()
                n_img = self.layout.split_plain_blocks(ids0)
            lay = self.layout.build(n_img, [SILENCE] * len(n_img))
            ids = torch.tensor([lay["ids"]], dtype=torch.long)
            batch["input_ids"] = ids
            batch["attention_mask"] = torch.ones_like(ids)
            batch["sem"] = self._sem_tensors(lay, "geom_turn", len(n_img), "geom")
        return batch
