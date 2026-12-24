"""High-level streaming inference API for Uspace.

    from uspace_infer import UspacePipeline
    pipe = UspacePipeline.from_pretrained("Catalan258/Uspace-4B")            # or a local release / training checkpoint
    sess = pipe.session()
    for t, frame in frames:                                             # causal: one frame at a time
        if t == 3.0:
            sess.ask("Where is the chair relative to me?")
        out = sess.add_frame(frame, t)                                  # depth, pose, intrinsics, decision, answer
    sess.finish()                                                       # force an answer to a still-pending question
    res = pipe.run_video("clip.mp4", fps=1.0, questions=[(3.0, "...")])  # batch helper (benchmark protocol)

This is a thin layer over the evaluation engine (``scene_recon/semantic/engine.py`` + ``stream_gc.py`` for StreamLink
+ ``infer_incremental.py`` for the KV-cache / Gated-DeltaNet state continuation). The model is loaded by the same
loader as every evaluation in the paper (fp32 camera / scale heads; for an adapter-style or training checkpoint also
the unmerged fp32 LoRA and the trained ViT -- the published full-weights checkpoints carry both inside ``llm/``);
nothing here re-implements the network.

Streaming protocol (as in the paper's streaming benchmarks):
  * frames are fed one at a time; every output of frame t depends only on frames 0..t;
  * per frame the model reads a ``<camera>`` query -> camera pose + field of view (camera head over the causal
    sequence of camera features) and a DPT depth map; metric scale = per-frame scale head, normalised by the
    GT-free frame-0 statistic (fixed after frame 0);
  * "turn" layout (default when questions are asked): one chat turn per frame with its timestamp ``<t s>``; the
    question is appended to the turn of the frame at which it is asked; after every frame the model predicts a
    state (Silence / Standby / Response). While no question is pending, Silence is committed (as in the benchmark
    protocol); once a question is pending the model's own state is committed until it responds, then the answer is
    decoded greedily;
  * "plain" layout: frames + ``<camera>`` only, no chat turns: the geometry benchmark protocol (paper Tab. 1).
"""
from __future__ import annotations

import dataclasses
import os
import sys
import time
from typing import List, Optional, Tuple

import numpy as np

from . import checkpoint as C
from .video import iter_frames, question_frame, to_pil

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CKPT = "Catalan258/Uspace-4B"
STATE_NAMES = ("silence", "standby", "response")
SILENCE, STANDBY, RESPONSE = 0, 1, 2


# ------------------------------------------------------------------------------------------------ results
@dataclasses.dataclass
class QARecord:
    question: str
    asked_t: Optional[float] = None          # time of the frame the question was attached to
    asked_frame: Optional[int] = None
    answer: Optional[str] = None
    answer_t: Optional[float] = None
    answer_frame: Optional[int] = None
    forced: bool = False                     # answer forced (end of stream / max_wait_s), not the model's decision
    decisions: List[Tuple[int, str, float]] = dataclasses.field(default_factory=list)  # (frame, state, p_response)

    def to_dict(self):
        return dataclasses.asdict(self)


@dataclasses.dataclass
class FrameResult:
    index: int
    time: Optional[float]
    image: np.ndarray                 # (H, W, 3) uint8, the input frame resized to the depth resolution
    depth: np.ndarray                 # (H, W) float32, metric z-depth in metres (normalised depth if no scale)
    depth_raw: np.ndarray             # (H, W) float32, raw DPT output (frame-0-normalised units)
    c2w: np.ndarray                   # (4, 4) camera-to-world, OpenCV convention, world = frame-0 camera, metres
    w2c: np.ndarray                   # (4, 4) inverse of c2w
    intrinsics: np.ndarray            # (3, 3) pinhole K at the depth resolution (from the predicted FoV)
    fov: Tuple[float, float]          # (fov_h, fov_w) radians
    scale: Optional[float]            # metric scale s_t of this frame
    metric: bool                      # depth / translation in metres
    layout: str                       # "turn" or "plain"
    state: Optional[str] = None       # the model's own state decision at this frame (turn layout)
    state_probs: Optional[List[float]] = None
    committed: Optional[str] = None   # the state committed to the stream (teacher-forced Silence when nothing pending)
    question: Optional[str] = None    # question attached at this frame
    answer: Optional[str] = None      # answer decoded at this frame
    latency_s: Optional[float] = None
    confidence: Optional[np.ndarray] = None   # Uspace has no confidence head; always None (see valid_mask())

    def valid_mask(self, edge_thr=0.08, max_depth=None):
        """Pixels kept by the point-cloud fusion (finite, > 0, not a flying pixel, optional depth cap)."""
        from .pointcloud import edge_mask
        m = np.isfinite(self.depth) & (self.depth > 1e-3)
        if max_depth:
            m &= self.depth < max_depth
        return m & ~edge_mask(self.depth, edge_thr) if edge_thr else m

    def pose_dict(self):
        return {"index": self.index, "time": self.time, "c2w": self.c2w.tolist(), "intrinsics": self.intrinsics.tolist(),
                "fov_hw_rad": list(self.fov), "scale": self.scale, "metric": self.metric,
                "image_hw": list(self.depth.shape)}


@dataclasses.dataclass
class VideoResult:
    frames: List[FrameResult]
    qa: List[QARecord]
    info: dict

    @property
    def c2ws(self):
        return np.stack([f.c2w for f in self.frames]) if self.frames else np.zeros((0, 4, 4))

    def point_cloud(self, **kw):
        from .pointcloud import fuse
        return fuse(self.frames, **kw)


# ------------------------------------------------------------------------------------------------ loading
def _setup_paths():
    for p in (REPO_ROOT, os.path.join(REPO_ROOT, "scene_recon")):
        if p not in sys.path:
            sys.path.insert(0, p)


def _enable_fold(eng):
    """Fold the committed Silence / Standby token into the next frame's forward (one LLM pass per frame instead of
    two). Same token sequence and positions; outputs equal up to bf16 kernel numerics. Used for the latency numbers
    of the paper (together with a merged LoRA)."""
    lay = eng.layout
    if getattr(lay, "_uspace_fold", None) is not None:
        return lay._uspace_fold
    holder = []
    orig = lay.user_turn

    def user_turn(n_img, t=None, question=None, k=None):
        ids = orig(n_img, t, question, k=k)
        pre = list(holder)
        holder.clear()
        return pre + ids

    lay.user_turn = user_turn
    lay._uspace_fold = holder
    return holder


class UspacePipeline:
    """Loaded model + streaming engine. Create sessions with :meth:`session`."""

    def __init__(self, engine, info, config, device, fast=False, graph=None):
        self.engine = engine
        self.info = info
        self.config = config
        self.device = device
        self.fast = fast
        self.graph = graph                 # uspace_infer.graph.GraphRuntime or None
        self._fold = _enable_fold(engine) if fast else None
        self._busy = False

    # ---------------------------------------------------------------------------------------- construction
    @classmethod
    def from_pretrained(cls, ckpt=None, base_model=None, device=None, fast=False, attn_impl=None,
                        max_pixels=262144, max_new_tokens=512, cache_dir=None, graph=False, graph_kwargs=None):
        """Load Uspace.

        ckpt: a release directory (``tools/export_checkpoint.py``), a Hugging Face repo id of one, or a training
            checkpoint (``.../checkpoints/step_N/`` or its ``camera_head.pt``). Default: env USPACE_CKPT, else
            ``Catalan258/Uspace-4B``.
        base_model: local directory or Hugging Face id of the base MLLM. Default: env USPACE_BASE_MODEL, else the id
            recorded in the checkpoint (``Qwen/Qwen3.5-4B``). A merged full-weights checkpoint carries its LLM in
            ``llm/``: base_model must not be passed (raises) and USPACE_BASE_MODEL is ignored.
        device: "cuda" (default when available) or "cpu" (slow; for tests).
        fast: merge the LoRA into the base weights and fold the committed state token into the next frame's forward
            (one LLM pass per frame). Default False = the evaluation configuration (unmerged fp32 LoRA as in
            training, separate state-token pass).
        graph: fast=True plus the per-frame path replayed as CUDA graphs (uspace_infer/graph: language-model pass,
            ViT + StreamLink, incremental camera head). This is the configuration of the paper's latency measurement.
            CUDA only; applies to the "turn" layout (sessions in the "plain" layout run the standard path).
        graph_kwargs: options of uspace_infer.graph.enable_graph (attn, fused, bucket, vis_bucket, cam_bucket, log).
        attn_impl: "sdpa" (default) or "flash_attention_2".
        max_pixels: per-frame pixel budget of the image processor (training / evaluation: 262144 = 512 x 512).
        max_new_tokens: answer length cap (generation stops at <|im_end|>; 512 = the Stream3D-Bench setting).
        cache_dir: where a release directory is unpacked into the loader's layout (default env USPACE_CACHE, else
            ~/.cache/uspace).
        """
        import torch
        ckpt = ckpt or os.environ.get("USPACE_CKPT") or DEFAULT_CKPT
        path = C.resolve_local(ckpt, "checkpoint")
        if os.path.isdir(path) and C.is_release_dir(path):
            cfg = C.read_release_config(path)
            pt = C.materialize(path, cache_dir)
        else:
            pt = C.find_training_ckpt(path)
            if pt is None:
                raise FileNotFoundError(f"{ckpt}: not a Uspace release directory or training checkpoint")
            cfg = C.read_release_config(pt)
        if (cfg.get("lora") or {}).get("merged"):
            # full-weights release: llm/ inside the checkpoint is the LLM (LoRA merged, trained ViT baked in)
            if base_model:
                raise ValueError("this checkpoint ships its LLM merged in (llm/); do not pass base_model")
            if os.environ.get("USPACE_BASE_MODEL"):
                print("[uspace] merged full-weights checkpoint: ignoring USPACE_BASE_MODEL")
            base = os.path.join(path, "llm")
        else:
            base = base_model or os.environ.get("USPACE_BASE_MODEL") or cfg.get("base_model")
        if not base:
            raise ValueError("base_model not given and not recorded in the checkpoint")
        base_dir = C.resolve_local(base, "base model")
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if graph:
            if str(device).startswith("cpu"):
                raise ValueError("graph=True needs a CUDA device")
            fast = True

        os.environ["USPACE_BASE_ARCH"] = "qwen3_5"
        if "eval_scene_recon" in sys.modules and os.environ.get("USPACE_BASE_CKPT") not in (None, base_dir):
            raise RuntimeError("a Uspace model with another base was already loaded in this process")
        os.environ["USPACE_BASE_CKPT"] = base_dir
        if str(device).startswith("cpu"):
            # the Triton kernels of flash-linear-attention need a GPU: use the torch Gated-DeltaNet fallback
            os.environ.setdefault("USPACE_QWEN35_PYDEPS", "none")
        _setup_paths()
        from semantic import engine as E   # noqa: E402  (scene_recon on sys.path)

        loader_kw = {"device": device}
        if fast:
            loader_kw["merge_lora"] = True
        t0 = time.time()
        kw = dict(code_root=REPO_ROOT, attn_impl=attn_impl, max_pixels=max_pixels, max_new_tokens=max_new_tokens)
        eng, info = E.load_streaming(pt, **kw, **loader_kw)
        info = dict(info, load_s=round(time.time() - t0, 1), device=str(device), base_model=base,
                    checkpoint=ckpt, fast=bool(fast))
        if eng.gcs is None:
            raise RuntimeError("checkpoint loaded without StreamLink (geo_context); not a Uspace release model")
        rt = None
        if graph:
            from .graph import enable_graph
            rt = enable_graph(eng, **(graph_kwargs or {}))
            info["graph"] = dict(rt.info)
        return cls(eng, info, cfg, device, fast=fast, graph=rt)

    # ---------------------------------------------------------------------------------------- sessions
    def session(self, layout="turn", max_wait_s=None, system_extra=None, keep_images=True, t0=0.0):
        """A new causal stream (resets the engine state; one live session per pipeline at a time).

        t0: time of the stream start; the model sees frame times relative to it (streams start at 0 s in training
        and evaluation), while all returned times stay in the caller's clock."""
        return StreamSession(self, layout=layout, max_wait_s=max_wait_s, system_extra=system_extra,
                             keep_images=keep_images, t0=t0)

    def run_video(self, source, fps=1.0, max_frames=None, questions=None, layout="auto", isolate_questions=True,
                  start_s=0.0, callback=None, max_wait_s=None):
        """See uspace_infer.pipeline.run_video."""
        return run_video(self, source, fps=fps, max_frames=max_frames, questions=questions, layout=layout,
                         isolate_questions=isolate_questions, start_s=start_s, callback=callback,
                         max_wait_s=max_wait_s)

    def iter_video(self, source, **kw):
        """See uspace_infer.pipeline.iter_video."""
        return iter_video(self, source, **kw)


# ------------------------------------------------------------------------------------------------ session
class StreamSession:
    """One causal stream. Not thread-safe; a pipeline runs one session at a time (they share the engine state)."""

    def __init__(self, pipe, layout="turn", max_wait_s=None, system_extra=None, keep_images=True, t0=0.0):
        if layout not in ("turn", "plain"):
            raise ValueError(f"layout must be 'turn' or 'plain', got {layout!r}")
        self.pipe = pipe
        self.eng = pipe.engine
        self.layout = layout
        self.max_wait_s = max_wait_s
        self.system_extra = system_extra
        self.keep_images = keep_images
        self.t0 = float(t0 or 0.0)
        self.reset()

    # ---- state ----
    def reset(self):
        torch = self.eng.torch
        if self.pipe.graph is not None:
            self.pipe.graph.set_enabled(self.layout == "turn")
        with torch.no_grad():
            if self.layout == "turn":
                if self.pipe._fold is not None:
                    self.pipe._fold.clear()
                self.eng.reset(system_extra=self.system_extra)
            else:
                self.eng.reset_plain()
        self.frames: List[FrameResult] = []
        self.qa: List[QARecord] = []
        self._queue: List[QARecord] = []
        self._active: Optional[QARecord] = None
        self._uncommitted: Optional[int] = None

    def snapshot(self):
        """Fork point (KV cache + Gated-DeltaNet state + StreamLink cache + session bookkeeping)."""
        return {"eng": self.eng.snapshot(), "n_frames": len(self.frames), "qa": len(self.qa),
                "queue": list(self._queue), "active": self._active, "uncommitted": self._uncommitted,
                "fold": None if self.pipe._fold is None else list(self.pipe._fold)}

    def restore(self, snap):
        self.eng.restore(snap["eng"])
        del self.frames[snap["n_frames"]:]
        del self.qa[snap["qa"]:]
        self._queue = list(snap["queue"])
        self._active = snap["active"]
        self._uncommitted = snap["uncommitted"]
        if self.pipe._fold is not None:
            self.pipe._fold[:] = snap["fold"]

    @property
    def pending(self):
        return ([self._active] if self._active else []) + list(self._queue)

    # ---- questions ----
    def ask(self, question):
        """Queue a question; it is attached to the next frame passed to add_frame (one pending question at a time;
        later questions wait until the current one is answered)."""
        if self.layout != "turn":
            raise RuntimeError("ask() needs the 'turn' layout (pipe.session(layout='turn'))")
        rec = QARecord(question=question)
        self._queue.append(rec)
        self.qa.append(rec)
        return rec

    def _commit(self, state, max_new_tokens=None):
        eng = self.eng
        if state != RESPONSE and self.pipe._fold is not None:
            self.pipe._fold[:] = [eng.layout.state_ids[state]] + list(eng.layout.after_state)
            return None
        return eng.commit(state, max_new_tokens=max_new_tokens)

    def _flush(self):
        if self._uncommitted is not None:
            self._commit(self._uncommitted)
            self._uncommitted = None

    # ---- frames ----
    def add_frame(self, image, t=None, question=None, max_new_tokens=None):
        """Feed one frame (PIL / ndarray / path) at time t (seconds; default = t0 + frame index). Optionally attach a
        question to this frame. Returns a FrameResult (geometry of this frame + the model's state / answer).

        The frame's turn carries the timestamp t - t0 (rounded to 0.1 s), as in the streaming benchmarks."""
        eng, torch = self.eng, self.eng.torch
        pil = to_pil(image)
        idx = len(self.frames)
        t = float(self.t0 + idx if t is None else t)
        t0 = time.perf_counter()
        if self.layout == "plain":
            if question:
                raise RuntimeError("questions need the 'turn' layout")
            g = eng.observe_plain(pil)
            fr = _frame_result(g, idx, t, pil, "plain", self.keep_images)
        else:
            self._flush()
            q = None
            if question:
                self.ask(question)
            if self._active is None and self._queue:
                self._active = self._queue.pop(0)
                q = self._active.question
                self._active.asked_t, self._active.asked_frame = t, idx
            ev = eng.observe(pil, t - self.t0, q)
            st_model = int(ev["state"])
            probs = [float(x) for x in ev["probs"]]
            st = st_model
            act = self._active
            if act is None:
                st = SILENCE                     # nothing pending: Silence is committed (benchmark protocol)
            else:
                act.decisions.append((idx, STATE_NAMES[st_model], round(probs[RESPONSE], 4)))
                if (st != RESPONSE and self.max_wait_s is not None and act.asked_t is not None
                        and t - act.asked_t >= float(self.max_wait_s)):
                    st, act.forced = RESPONSE, True
            answer = None
            if st == RESPONSE:
                with torch.no_grad():
                    answer = self._commit(RESPONSE, max_new_tokens=max_new_tokens)
                act.answer, act.answer_t, act.answer_frame = answer, t, idx
                self._active = None
            else:
                self._uncommitted = st
            fr = _frame_result(ev["geom"], idx, t, pil, "turn", self.keep_images)
            fr.state, fr.state_probs, fr.committed = STATE_NAMES[st_model], probs, STATE_NAMES[st]
            fr.question, fr.answer = q, answer
        if torch.cuda.is_available() and str(self.pipe.device).startswith("cuda"):
            torch.cuda.synchronize()
        fr.latency_s = time.perf_counter() - t0
        self.frames.append(fr)
        return fr

    def finish(self, force_answer=True, max_new_tokens=None):
        """End of stream: a question that is still pending gets a Response forced at the last frame (as the
        benchmark protocol does at the end of a video). Returns all QA records."""
        if self.layout == "turn" and self._active is not None and self._uncommitted is not None and force_answer:
            with self.eng.torch.no_grad():
                ans = self._commit(RESPONSE, max_new_tokens=max_new_tokens)
            act = self._active
            last = self.frames[-1] if self.frames else None
            act.answer, act.forced = ans, True
            act.answer_t = last.time if last else None
            act.answer_frame = last.index if last else None
            if last is not None:
                last.answer, last.committed = ans, "response"
            self._active, self._uncommitted = None, None
        return list(self.qa)


def _frame_result(g, idx, t, pil, layout, keep_image=True):
    import torch
    from model.vggt_imports.pose_enc import pose_encoding_to_extri_intri
    depth_raw = g["depth"].float().cpu()
    if depth_raw.dim() == 3:
        depth_raw = depth_raw[0]
    H, W = depth_raw.shape
    cam9 = g["cam9"].float().cpu()
    extr, K = pose_encoding_to_extri_intri(cam9[None, None], image_size_hw=(H, W))
    w2c = np.eye(4)
    w2c[:3, :] = extr[0, 0].double().numpy()
    s = g.get("s")
    metric = s is not None and g.get("depth_metric") is not None
    if metric:
        s = float(s)
        w2c[:3, 3] *= s
        depth = g["depth_metric"].float().cpu().numpy()
    else:
        s = None
        depth = depth_raw.numpy()
    if depth.ndim == 3:
        depth = depth[0]
    c2w = np.linalg.inv(w2c)
    img = np.asarray(pil.resize((W, H), resample=3)) if keep_image else np.zeros((H, W, 3), np.uint8)
    return FrameResult(index=idx, time=t, image=img, depth=depth.astype(np.float32),
                       depth_raw=depth_raw.numpy().astype(np.float32), c2w=c2w, w2c=w2c,
                       intrinsics=K[0, 0].double().numpy(), fov=(float(cam9[7]), float(cam9[8])), scale=s,
                       metric=bool(metric), layout=layout)


# ------------------------------------------------------------------------------------------------ batch helper
def _norm_questions(questions):
    out = []
    for q in questions or []:
        if isinstance(q, dict):
            out.append((float(q["t"]), str(q["question"])))
        else:
            t, text = q
            out.append((float(t), str(text)))
    return sorted(out, key=lambda x: x[0])


def iter_video(pipe, source, fps=1.0, max_frames=None, questions=None, layout="auto", isolate_questions=True,
               start_s=0.0, max_wait_s=None):
    """Generator version of run_video: yields ("frame", FrameResult) per frame, ("answer", QARecord) when a question
    is answered (benchmark protocol: at the question's frame, after its fork has run ahead), ("question", QARecord)
    when a question enters the shared stream (isolate_questions=False; the record is live and fills in later), and
    finally ("done", VideoResult)."""
    qs = _norm_questions(questions)
    if layout == "auto":
        layout = "turn" if qs else "plain"
    if qs and layout != "turn":
        raise ValueError("questions need layout='turn'")
    frames = list(iter_frames(source, fps=fps, max_frames=max_frames, start_s=start_s))
    n = len(frames)
    sess = pipe.session(layout=layout, max_wait_s=max_wait_s, t0=start_s)
    t_start = time.time()
    qa_out: List[QARecord] = []
    by_k = {}
    for tq, text in qs:
        by_k.setdefault(question_frame(tq, fps, n, start_s), []).append(text)
    for k, (t, im) in enumerate(frames):
        if isolate_questions and k in by_k:
            snap = sess.snapshot()
            for text in by_k[k]:
                sess.restore(snap)
                rec = None
                for kk in range(k, n):
                    tk, imk = frames[kk]
                    sess.add_frame(imk, tk, question=text if kk == k else None)
                    if kk == k:
                        rec = sess.qa[-1]
                    if rec.answer is not None:
                        break
                if rec.answer is None:
                    sess.finish(force_answer=True)
                qa_out.append(dataclasses.replace(rec, decisions=list(rec.decisions)))
                yield "answer", qa_out[-1]
            sess.restore(snap)
            fr = sess.add_frame(im, t)
        else:
            for text in (by_k.get(k) or []) if not isolate_questions else []:
                sess.ask(text)
            fr = sess.add_frame(im, t)
            if fr.question is not None:
                yield "question", next(r for r in sess.qa if r.asked_frame == k)
            if fr.answer is not None:
                yield "answer", next(r for r in sess.qa if r.answer_frame == k)
        yield "frame", fr
    if not isolate_questions and layout == "turn":
        before = {id(r) for r in sess.qa if r.answer is not None}
        sess.finish(force_answer=True)
        for r in sess.qa:
            if r.answer is not None and id(r) not in before:
                yield "answer", r
        qa_out = list(sess.qa)
    info = {"n_frames": n, "fps": fps, "layout": layout, "isolate_questions": bool(isolate_questions),
            "seconds": round(time.time() - t_start, 2),
            "model": {k: v for k, v in pipe.info.items() if k in ("device", "base_model", "fast", "graph", "load_s")}}
    yield "done", VideoResult(frames=sess.frames, qa=qa_out, info=info)


def run_video(pipe, source, fps=1.0, max_frames=None, questions=None, layout="auto", isolate_questions=True,
              start_s=0.0, callback=None, max_wait_s=None):
    """Run a whole video (path, image directory or list of frames) causally. Returns a VideoResult.

    questions: [(t_seconds, text), ...]; each is attached to the frame shown at t (frames are sampled at `fps`
        from start_s; the paper's streaming QA protocol uses 1 fps).
    layout: "auto" = "turn" if questions are given, else "plain" (the geometry benchmark layout); or force one.
    isolate_questions: True = streaming-benchmark protocol: the main stream commits Silence on every frame; each
        question runs on its own fork of the stream from its frame until the model responds (or a Response is
        forced at the last frame), so questions never see each other. False = one shared stream (live-demo
        behaviour: one pending question at a time, later ones queue).
    callback(kind, payload): optional progress hook; kind in {"frame", "question", "answer"} (see iter_video).
    Geometry (depth / poses) always comes from the main stream."""
    for kind, payload in iter_video(pipe, source, fps=fps, max_frames=max_frames, questions=questions,
                                    layout=layout, isolate_questions=isolate_questions, start_s=start_s,
                                    max_wait_s=max_wait_s):
        if kind == "done":
            return payload
        if callback:
            callback(kind, payload)
