"""GeoContext (StreamLink in the paper) in the STREAMING engine (semantic/engine.py).

The engine feeds one frame per LLM chunk and calls `get_image_features` directly, so the training-time
GeoContextScope (one scope per outer forward over a whole sample) never exists there and the merger hook refuses
(model/qwen35/geo_context.py). GC is causal by construction: frame t of a sample attends to the sinks, the anchor
frame 0 (once outside the window), the window frames max(0, t-W+1) .. t and the GC camera tokens 0 .. t. GCStream
keeps exactly those keys / values per layer, so frame t computed alone here equals frame t of the full-sample forward
(GeoContext.forward + build_plan): same queries, same keys in the same order, same per-role key offsets.

  * keys / values are cached after RoPE and BEFORE the role offset (a frame's window age changes every step);
  * the sinks attend only to themselves, so their per-layer keys / values are computed once;
  * snapshot() / restore() fork the stream like the engine's KV-cache snapshot (cached tensors are never mutated
    in place, so list copies are enough);
  * USPACE_GC_ABLATE (off / noinject) behaves as in training and in offline_gc;
  * the aux pose head is diagnostic only and is not run.

    gcs = GCStream(model.camera_head.geo_context, model.model.visual)
    with gcs.frame(grid) as sc:                  # one chunk's frames (engine: one image)
        vis = model.model.get_image_features(pv, grid)
    emb = gcs.inject(emb, cam_idx, sc)           # + cam_out(c_t) on the frame's <camera> row
"""
from __future__ import annotations

import os
from contextlib import contextmanager

import torch
import torch.nn.functional as F


def _gc_mod():
    from model.qwen35 import geo_context as G   # code root on sys.path via the engine loader
    return G


class _FrameScope:
    """Stands in for GeoContextScope on one engine chunk: the merger hook calls run(visual, x)."""

    def __init__(self, stream, grid):
        self.s, self.grid = stream, grid
        self.ran = False
        self.cams = None

    def run(self, visual, x):
        if self.ran:
            raise RuntimeError("stream GC: the ViT merger ran twice in one chunk")
        self.ran = True
        g = self.grid
        sizes = (g[:, 1] * g[:, 2]).repeat_interleave(g[:, 0]).tolist()
        if sum(sizes) != x.shape[0]:
            raise RuntimeError(f"stream GC: grid {g.tolist()} gives {sum(sizes)} patches, merger input {x.shape[0]}")
        if self.s.mode == "off":
            self.s.t += len(sizes)
            return x
        rot = visual.rot_pos_emb(g)
        emb = torch.cat((rot, rot), dim=-1).reshape(x.shape[0], -1)
        cos, sin = emb.cos(), emb.sin()
        outs, cams, lo = [], [], 0
        for n in sizes:
            o, c = self.s.step(x[lo:lo + n], cos[lo:lo + n], sin[lo:lo + n])
            outs.append(o)
            cams.append(c)
            lo += n
        self.cams = torch.cat(cams)
        return torch.cat(outs)


class GCStream:
    def __init__(self, gc, visual, mode=None):
        G = _gc_mod()
        self.G = G
        mode = os.environ.get("USPACE_GC_ABLATE", "").strip().lower() if mode is None else mode
        if mode not in G.ABLATE_MODES:
            raise ValueError(f"USPACE_GC_ABLATE={mode!r}; expected one of {G.ABLATE_MODES}")
        self.gc, self.vis, self.mode = gc, visual, mode
        self.W, self.L = int(gc.window), len(gc.blocks)
        with torch.no_grad():
            self.sink_kv = self._sink_kv()
        self.reset()

    # ---- state ----
    def reset(self):
        self.t = 0
        self.anchor = [None] * self.L                 # (k, v) of frame 0, per layer
        self.win = [[] for _ in range(self.L)]        # [(frame, k, v)] of the frames the next frame's window needs
        self.cam = [None] * self.L                    # (k, v) of the GC camera tokens 0 .. t-1, per layer

    def snapshot(self):
        return {"t": self.t, "anchor": list(self.anchor), "win": [list(w) for w in self.win], "cam": list(self.cam)}

    def restore(self, s):
        self.t = s["t"]
        self.anchor = list(s["anchor"])
        self.win = [list(w) for w in s["win"]]
        self.cam = list(s["cam"])

    # ---- compute ----
    def _split(self, blk, pool):
        n, dim = pool.shape
        h = self.gc.heads
        return blk.attn.qkv(blk.norm1(pool)).view(n, 3, h, dim // h).unbind(1)

    @staticmethod
    def _attn(q, k, v):
        o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None])
        return o[0].transpose(0, 1).reshape(q.shape[0], -1)

    def _sink_kv(self):
        gc, G = self.gc, self.G
        if gc.sinks is None:
            return [None] * self.L
        s = gc.sinks.to(gc.out_proj.weight.dtype)
        d = gc.dim // gc.heads
        ones = torch.ones(s.shape[0], d, device=s.device, dtype=torch.float32)
        zeros = torch.zeros_like(ones)
        out = []
        for i, blk in enumerate(gc.blocks):
            q, k, v = self._split(blk, s)
            q, k = G._rope(q, k, ones, zeros)        # unrotated, but through the same fp32 round trip as the pool
            out.append((k, v))
            role = gc.role_key[i].to(k.dtype).view(-1, gc.heads, d)
            s = s + blk.attn.proj(self._attn(q, k + role[G.ROLE_SINK], v))
            s = s + blk.mlp(blk.norm2(s))
        return out

    def step(self, x, cos, sin):
        """One frame: x (n, C) merger-input patches, cos / sin (n, d). Returns (x_out (n, C), c (1, C) normed)."""
        gc, G, W, t = self.gc, self.G, self.W, self.t
        wdt = gc.out_proj.weight.dtype
        n = x.shape[0]
        cq = gc.cam_query[0 if t == 0 else 1][None]
        pool = torch.cat([x.to(wdt), cq.to(wdt)])
        d = cos.shape[-1]
        cos_p = torch.cat([cos.float(), cos.new_ones(1, d, dtype=torch.float32)])
        sin_p = torch.cat([sin.float(), sin.new_zeros(1, d, dtype=torch.float32)])
        w0 = max(0, t - W + 1)
        for i, blk in enumerate(gc.blocks):
            q, k, v = self._split(blk, pool)
            q, k = G._rope(q, k, cos_p, sin_p)
            role = gc.role_key[i].to(k.dtype).view(-1, gc.heads, gc.dim // gc.heads)
            ks, vs = [], []
            if self.sink_kv[i] is not None:
                sk, sv = self.sink_kv[i]
                ks.append(sk + role[G.ROLE_SINK])
                vs.append(sv)
            if w0 > 0:
                ak, av = self.anchor[i]
                ks.append(ak + role[G.ROLE_ANCHOR])
                vs.append(av)
            for j, wk, wv in self.win[i]:
                if j >= w0:
                    ks.append(wk + role[G.ROLE_AGE0 + (t - j)])
                    vs.append(wv)
            kp, vp = k[:n], v[:n]
            ks.append(kp + role[G.ROLE_AGE0])
            vs.append(vp)
            ck = k[n:] if self.cam[i] is None else torch.cat([self.cam[i][0], k[n:]])
            cv = v[n:] if self.cam[i] is None else torch.cat([self.cam[i][1], v[n:]])
            ks.append(ck + role[G.ROLE_AGE0 + W])
            vs.append(cv)
            o = self._attn(q, torch.cat(ks), torch.cat(vs))
            # caches for the next frame (t+1 needs window frames >= t+1-W+1)
            self.win[i] = [e for e in self.win[i] if e[0] >= t - W + 2] + ([(t, kp, vp)] if W > 1 else [])
            if t == 0:
                self.anchor[i] = (kp, vp)
            self.cam[i] = (ck, cv)
            pool = pool + blk.attn.proj(o)
            pool = pool + blk.mlp(blk.norm2(pool))
        xg, cg = pool[:n], pool[n:]
        delta = gc.out_proj(xg - x.to(xg.dtype))
        self.t += 1
        return x + delta.to(x.dtype), gc.cam_norm(cg)

    # ---- engine glue ----
    @contextmanager
    def frame(self, grid):
        sc = _FrameScope(self, grid)
        self.vis.__dict__["_uspace_gc_scope"] = sc
        try:
            yield sc
        finally:
            self.vis.__dict__.pop("_uspace_gc_scope", None)
        if not sc.ran:
            raise RuntimeError("stream GC: the ViT merger did not run for a frame chunk")

    def inject(self, emb, cam_idx, sc):
        """+ cam_out(c_t) on the chunk's <camera> row (training: index_put accumulate in the embedding dtype)."""
        if self.mode in ("off", "noinject") or self.gc.cam_out is None:
            return emb
        if sc is None or sc.cams is None or sc.cams.shape[0] != 1:
            raise RuntimeError("stream GC: <camera> injection needs exactly one GC frame in the chunk")
        dlt = self.gc.cam_out(sc.cams)[0].to(emb.dtype)
        emb[0, cam_idx] = emb[0, cam_idx] + dlt
        return emb
