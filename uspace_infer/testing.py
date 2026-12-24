"""A synthetic stand-in for the streaming engine (no weights, CPU, instant).

Implements the subset of ``scene_recon/semantic/engine.StreamingUspace`` that ``StreamSession`` uses, with a camera
circling inside a box-shaped room, exact depth of that room, and a state machine that stays in Standby for two
frames after a question and then responds. Used by the demo's ``--stub`` mode (UI development without a GPU) and by
the CPU tests of the session / export logic. Nothing here is a model output.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .pointcloud import rotmat_to_quat_xyzw

ROOM = np.array([[-3.0, -1.5, -3.0], [3.0, 1.2, 3.0]])   # x, y (down), z bounds of the synthetic room


class _Layout:
    def __init__(self):
        self.state_ids = (1000, 1001, 1002)
        self.after_state = [7, 8]

    def user_turn(self, n_img, t=None, question=None, k=None):
        return [1] * 4


def _look_at(c, target):
    f = target - c
    f = f / np.linalg.norm(f)
    down = np.array([0.0, 1.0, 0.0])
    r = np.cross(down, f)
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    return np.stack([r, d, f], 1)   # columns = camera x, y, z in world (c2w rotation)


def _room_depth(c, R, H, W, K):
    """z-depth of the axis-aligned room seen from camera centre c with c2w rotation R."""
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    dirs_c = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    dirs = dirs_c @ R.T
    tmax = np.full((H, W), np.inf)
    for ax in range(3):
        d = dirs[..., ax]
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (ROOM[0, ax] - c[ax]) / d
            t2 = (ROOM[1, ax] - c[ax]) / d
        t = np.where(d > 0, t2, t1)
        tmax = np.minimum(tmax, np.where(np.isfinite(t) & (t > 0), t, np.inf))
    # a box in the room centre
    lo, hi = np.array([-0.5, 0.3, -0.5]), np.array([0.5, 1.2, 0.5])
    with np.errstate(divide="ignore", invalid="ignore"):
        ta = (lo - c) / dirs
        tb = (hi - c) / dirs
    tn = np.nanmax(np.minimum(ta, tb), -1)
    tf = np.nanmin(np.maximum(ta, tb), -1)
    hit = (tf >= tn) & (tn > 0)
    tmax = np.where(hit & (tn < tmax), tn, tmax)
    return (tmax * dirs_c[..., 2]).astype(np.float32)   # ray length -> z-depth


class StubEngine:
    def __init__(self, H=192, W=256, fov_w_deg=70.0, radius=1.8):
        import torch
        self.torch = torch
        self.layout = _Layout()
        self.gcs = object()
        self.H, self.W = H, W
        self.fov_w = math.radians(fov_w_deg)
        self.fov_h = 2 * math.atan(math.tan(self.fov_w / 2) * H / W)
        self.radius = radius
        self.reset_plain()

    # ---- engine API ----
    def reset_plain(self):
        self.t = 0
        self.n_frames = 0
        self.n_tok = 0
        self._q = None
        self._wait = 0
        self.log = []
        self.seen_t = []      # frame times passed to observe() (turn layout)

    def reset(self, system_extra=None):
        self.reset_plain()

    def _geom(self):
        torch = self.torch
        a = 0.35 * self.t
        c = np.array([self.radius * math.sin(a), -0.2, -self.radius * math.cos(a)])
        R = _look_at(c, np.array([0.0, 0.2, 0.0]) + np.array([math.cos(a), 0, math.sin(a)]) * 0.8)
        fx = (self.W / 2) / math.tan(self.fov_w / 2)
        fy = (self.H / 2) / math.tan(self.fov_h / 2)
        K = np.array([[fx, 0, self.W / 2], [0, fy, self.H / 2], [0, 0, 1]])
        depth = _room_depth(c, R, self.H, self.W, K)
        if self.t == 0:
            self.T0 = (R.copy(), c.copy())
        R0, c0 = self.T0
        # world = first camera
        Rw = R0.T @ R
        cw = R0.T @ (c - c0)
        w2c_R, w2c_t = Rw.T, -Rw.T @ cw
        q = rotmat_to_quat_xyzw(w2c_R)
        s = 1.0
        cam9 = torch.tensor(list(w2c_t / s) + list(q) + [self.fov_h, self.fov_w], dtype=torch.float32)
        d = torch.from_numpy(depth)
        return {"t": self.t, "cam9": cam9, "log_s": torch.tensor(0.0), "s": torch.tensor(s),
                "sig_hat": 1.0, "depth": d, "depth_metric": d.clone(), "t_metric": cam9[:3] * s}

    def observe_plain(self, pil):
        g = self._geom()
        self.t += 1
        self.n_frames += 1
        return g

    def observe(self, pil, t=None, question=None):
        self.seen_t.append(t)
        if question:
            self._q, self._wait = question, 2
        g = self._geom()
        if self._q is None:
            st, probs = 0, [0.97, 0.02, 0.01]
        elif self._wait > 0:
            st, probs = 1, [0.1, 0.8, 0.1]
            self._wait -= 1
        else:
            st, probs = 2, [0.05, 0.1, 0.85]
        self.t += 1
        self.n_frames += 1
        return {"state": st, "probs": probs, "geom": g}

    def commit(self, state, max_new_tokens=None, force_answer=None):
        self.log.append(state)
        if state != 2:
            return None
        q, self._q = self._q, None
        return f"(stub answer to: {q})"

    def snapshot(self):
        return copy.deepcopy({"t": self.t, "n_frames": self.n_frames, "q": self._q, "wait": self._wait,
                              "T0": getattr(self, "T0", None)})

    def restore(self, s):
        s = copy.deepcopy(s)
        self.t, self.n_frames, self._q, self._wait = s["t"], s["n_frames"], s["q"], s["wait"]
        if s["T0"] is not None:
            self.T0 = s["T0"]


def stub_pipeline(fast=False, **kw):
    from .pipeline import UspacePipeline, _setup_paths
    _setup_paths()
    return UspacePipeline(StubEngine(**kw), {"device": "cpu", "base_model": "stub", "fast": fast, "load_s": 0.0},
                         {"format": "stub"}, "cpu", fast=fast)


def synthetic_frames(n=8, H=192, W=256):
    """Plain gradient images (inputs are ignored by the stub engine)."""
    from PIL import Image
    out = []
    for k in range(n):
        x = np.linspace(0, 255, W, dtype=np.float32)[None].repeat(H, 0)
        img = np.stack([x, np.full_like(x, 40 + 20 * k % 200), 255 - x], -1).astype(np.uint8)
        out.append(Image.fromarray(img))
    return out
