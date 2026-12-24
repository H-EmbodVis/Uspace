"""Model adapter interfaces of the spatial-eval harness.

Two kinds of models are evaluated:

1. ChatVLM (offline VLMs: Qwen3-VL, G2VLM, ...). One call = one conversation -> one assistant reply.
   `messages` is a Qwen/OpenAI-style list:
       [{"role": "system", "content": "..."},                       # optional
        {"role": "user", "content": [
            {"type": "video", "video": [<frame path | PIL.Image>, ...], "timestamps": [t0, t1, ...]},  # seconds
            {"type": "image", "image": <path | PIL.Image>},
            {"type": "text", "text": "..."}]},
        {"role": "assistant", "content": [{"type": "text", "text": "..."}]},   # multi-turn history
        ...]
   A "video" item is always a list of already-sampled frames plus their real timestamps (the benchmark runner does
   the frame sampling exactly as the official code does, so every model sees the same frames). Adapters that have no
   video notion (G2VLM) treat the frames as an image sequence.

2. StreamingVLM (state tokens </Silence> </Standby> </Response>). The runner drives a session
   frame by frame at the benchmark's rate and inserts the question at its timestamp; the model decides when to answer.
   This is what Stream3D-Bench's Answer-Timing Accuracy needs and what OVO-S-Bench's "streaming mode" / OST-Bench's
   rounds map to. See StreamingVLM below for the exact call signature.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


class ChatVLM:
    name: str = "base"
    # free-form dict written into every result file (weights path, revision, dtype, pixel budget ...)
    info: dict = {}

    def generate(self, messages: list[dict], max_new_tokens: int = 64, **kw) -> str:
        raise NotImplementedError


@dataclass
class StreamEvent:
    """What a streaming model emits after consuming one frame (or one user turn)."""
    t: float                       # stream time in seconds at which the event was emitted
    state: str                     # "silence" | "standby" | "response"
    text: Optional[str] = None     # answer text, only for state == "response"
    extra: dict = field(default_factory=dict)  # e.g. per-frame pose / depth from the geometry stream


class StreamingVLM:
    """Interface for streaming (causal, state-token) models.

    Session protocol used by the runners (all times in seconds of video time):
        model.reset(meta)                                   # new video / dialogue; meta = {"bench", "video_id", "fps", ...}
        for (frame, t) in stream:                           # frames in temporal order at the benchmark rate
            if a question is due at t_q <= t:
                model.query(text, t_q, meta=q)              # user turn inserted into the stream at t_q
            ev = model.observe(frame, t)                    # model consumes the frame, returns a StreamEvent
            if ev.state == "response": record (ev.text, ev.t) for the pending question
        model.finish()                                      # end of stream: may flush a pending Response

    The runner never shows a frame later than the current stream time, so the protocol is causal by construction.
    For benchmarks that need an answer for every question (OST-Bench rounds, OVO-S-Bench, MindCube, VSI-Bench), the
    runner calls `model.force_response(t)` at the end of the question's frames if the model is still silent; the
    returned StreamEvent must carry an answer. Stream3D-Bench uses the model's own response time for ATA.
    """
    name: str = "streaming_base"
    info: dict = {}

    def reset(self, meta: dict) -> None:
        raise NotImplementedError

    def observe(self, frame: Any, t: float) -> StreamEvent:
        raise NotImplementedError

    def query(self, text: str, t: float, meta: Optional[dict] = None) -> None:
        raise NotImplementedError

    def force_response(self, t: float) -> StreamEvent:
        raise NotImplementedError

    def finish(self) -> Optional[StreamEvent]:
        return None


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(c.get("text", "") for c in content if c.get("type") == "text")
