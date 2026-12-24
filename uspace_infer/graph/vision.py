"""CUDA-graph replay of the ViT + StreamLink + merger of the Uspace streaming engine.

Why: in the standard path the frame's ViT + StreamLink issue about a thousand kernels (24 ViT blocks, 4 StreamLink
layers, merger) and the vision forward syncs with the host several times (``grid.tolist()`` in the position-embedding
/ rotary code, ``lengths.tolist()`` before every SDPA call), so its wall time is well above its GPU time.

What is captured: patch embed + position embed + ViT blocks + StreamLink step + merger of one frame, i.e. what the
engine gets from ``model.model.get_image_features`` / ``get_video_features`` inside ``gcs.frame(grid)``. The engine is
not modified: both methods are replaced on this model instance by GraphVis, which returns the same ``pooler_output``
list, marks the frame scope as run and sets its camera feature (``sc.cams``, read by ``gcs.inject``).

StreamLink state in fixed buffers (one set per (grid, camera capacity)), per layer, keys after RoPE and before the role
offset, exactly the tensors GCStream (scene_recon/semantic/stream_gc.py) keeps in lists:
    rows [0, S)                sinks (computed once, GCStream.sink_kv)
         [S, S + n)            anchor = frame 0 (copied from ring slot 0 when t == W, before frame W overwrites it)
         ring, W slots x n     frames t-W+1 .. t, frame j in slot j mod W (the frame's own keys are written first)
         camera rows           StreamLink camera tokens 0 .. t (capacity grows in buckets), padded to 16 rows
The role offset of a ring slot depends on its age (t - slot) mod W, so the per-row role index is an input (one table
per phase t mod W); an additive mask (also an input, plus the camera rows > t masked in the graph) removes the anchor
for t < W, the ring slots not filled yet (t < W - 1) and the unused camera rows. With that one graph serves every frame
t >= 0 of a stream. The key ORDER differs from GCStream (which concatenates sinks, anchor, window by age, own frame,
cameras); attention is order-invariant, so outputs agree up to fp32 rounding (``tools/time_stream.py --check``).

Forks (GCStream.snapshot / restore, called by engine.snapshot / restore): the sink / anchor / ring rows are copied
(they are overwritten as the stream goes on), the camera rows are append-only.

Not supported (refused loudly): ViT-tap depth heads, USPACE_GC_ABLATE modes, several images in one chunk, a grid change
inside a stream.
"""
import types


class GCState:
    def __init__(self, torch, gcs, grid, ccap):
        G, gc = gcs.G, gcs.gc
        dev = gc.out_proj.weight.device
        wdt = gc.out_proj.weight.dtype
        self.grid = grid
        self.n = n = int(grid[0] * grid[1] * grid[2])
        self.W, self.L = W, L = int(gcs.W), int(gcs.L)
        H = int(gc.heads)
        d = int(gc.dim) // H
        S = 0 if gc.sinks is None else int(gc.sinks.shape[0])
        self.S, self.off_anchor, self.off_ring = S, S, S + n
        self.off_cam = S + n + W * n
        tot = (self.off_cam + int(ccap) + 15) // 16 * 16
        self.Ktot, self.ccap = tot, tot - self.off_cam
        self.K = [torch.zeros(tot, H, d, dtype=wdt, device=dev) for _ in range(L)]
        self.V = [torch.zeros(tot, H, d, dtype=wdt, device=dev) for _ in range(L)]
        for i in range(L):
            if gcs.sink_kv[i] is not None:
                sk, sv = gcs.sink_kv[i]
                self.K[i][:S].copy_(sk)
                self.V[i][:S].copy_(sv)
        self.karange = torch.arange(tot, device=dev)
        ar = torch.arange(n)
        self.ridx, self.wpos, self.base = [], [], []
        for p in range(W):                                    # phase p = t mod W
            r = torch.zeros(tot, dtype=torch.long)
            r[:S] = G.ROLE_SINK
            r[S:S + n] = G.ROLE_ANCHOR
            for s in range(W):
                r[self.off_ring + s * n: self.off_ring + (s + 1) * n] = G.ROLE_AGE0 + (p - s) % W
            r[self.off_cam:] = G.ROLE_AGE0 + W
            self.ridx.append(r.to(dev))
            self.wpos.append((self.off_ring + p * n + ar).to(dev))
        for t in range(W + 1):                                # t < W: no anchor, ring slots 0..t; t >= W (index W): all
            m = torch.zeros(tot, dtype=torch.float32)
            if t < W:
                m[S:S + n] = float("-inf")
                m[self.off_ring + (t + 1) * n: self.off_cam] = float("-inf")
            self.base.append(m.to(dev, wdt))

    def load_rows(self, other, rows):
        for i in range(self.L):
            self.K[i][:rows].copy_(other.K[i][:rows])
            self.V[i][:rows].copy_(other.V[i][:rows])

    def bytes(self):
        return sum(t.numel() * t.element_size() for d in (self.K, self.V) for t in d)


class GraphVis:
    def __init__(self, eng, cam_bucket=128, log=print):
        import torch
        import torch.nn.functional as F
        from transformers.models.qwen3_5 import modeling_qwen3_5 as hf35
        self.torch, self.F, self.hf35, self.log = torch, F, hf35, log
        self.eng = eng
        self.model = eng.m.model
        self.vis = self.model.visual
        self.gcs = eng.gcs
        if self.gcs is None:
            raise RuntimeError("GraphVis: needs a checkpoint with StreamLink")
        if getattr(eng, "vit_taps", None) is not None:
            raise RuntimeError("GraphVis: checkpoints with a ViT-tap depth head are not supported")
        if self.gcs.mode != "":
            raise RuntimeError(f"GraphVis: USPACE_GC_ABLATE={self.gcs.mode!r} is not supported")
        if self.gcs.W < 2:
            raise RuntimeError("GraphVis: StreamLink window >= 2 expected")
        self.G, self.gc = self.gcs.G, self.gcs.gc
        wdt = self.gc.out_proj.weight.dtype
        self.cq = [self.gc.cam_query[r][None].detach().to(wdt).clone() for r in (0, 1)]
        self.cam_bucket = int(cam_bucket)
        self.enabled = True
        self.grids, self.states, self.graphs = {}, {}, {}
        self.cur = None
        self.owns_stream = False                 # True while the graph holds the StreamLink state of the stream
        self.stats = {"replay": 0, "capture": 0, "passthrough": 0, "grow": 0}
        self.pool_version = 0                 # bumped on every capture (tools/time_stream.py --mem_pools)
        self.orig_img = self.model.get_image_features
        self.model.get_image_features = self.image
        self.model.get_video_features = self.image      # HF: get_video_features = get_image_features
        gcs = self.gcs
        orig_snap, orig_restore = gcs.snapshot, gcs.restore

        def snapshot():
            if not (self.owns_stream and int(gcs.t) > 0):
                return orig_snap()                # nothing streamed yet (or a stream of the standard path)
            st = self.cur
            return {"graph_vis": True, "t": int(gcs.t), "grid": st.grid, "rows": st.off_cam,
                    "K": [k[:st.off_cam].clone() for k in st.K], "V": [v[:st.off_cam].clone() for v in st.V]}

        def restore(s):
            if not s.get("graph_vis"):
                self.owns_stream = False
                return orig_restore(s)
            st = self.cur                         # the current buffers hold every camera row written so far
            if st is None or st.grid != s["grid"]:
                raise RuntimeError("GraphVis: snapshot of another stream / grid")
            for i in range(st.L):
                st.K[i][:s["rows"]].copy_(s["K"][i])
                st.V[i][:s["rows"]].copy_(s["V"][i])
            gcs.t = s["t"]
            self.owns_stream = True
        gcs.snapshot, gcs.restore = snapshot, restore

    # ---------------------------------------------------------------- per-grid constants (eager, once)
    def _grid(self, g, grid_dev):
        gp = self.grids.get(g)
        if gp is None:
            torch, vis = self.torch, self.vis
            with torch.no_grad():
                pos = vis.fast_pos_embed_interpolate(grid_dev)
                rot = vis.rot_pos_emb(grid_dev)
                emb = torch.cat((rot, rot), dim=-1).reshape(pos.shape[0], -1)
                cos, sin = emb.cos(), emb.sin()
                d = cos.shape[-1]
                cos_p = torch.cat([cos.float(), cos.new_ones(1, d, dtype=torch.float32)])
                sin_p = torch.cat([sin.float(), sin.new_zeros(1, d, dtype=torch.float32)])
            gp = types.SimpleNamespace(pos=pos, cos=cos, sin=sin, cos_p=cos_p, sin_p=sin_p)
            self.grids[g] = gp
        return gp

    # ---------------------------------------------------------------- static forward (the captured region)
    def _vit_attn(self, attn, x, cos, sin):
        n = x.shape[0]
        q, k, v = attn.qkv(x).reshape(n, 3, attn.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        q, k = self.hf35.apply_rotary_pos_emb_vision(q, k, cos, sin)
        q, k, v = (z.transpose(0, 1).unsqueeze(0) for z in (q, k, v))
        o = self.F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, scale=attn.scaling)
        return attn.proj(o.transpose(1, 2).reshape(n, -1))

    def _forward_static(self, st, gp, ent):
        torch, F, G, gc, vis = self.torch, self.F, self.G, self.gc, self.vis
        h = vis.patch_embed(ent.pv) + gp.pos
        for blk in vis.blocks:
            h = h + self._vit_attn(blk.attn, blk.norm1(h), gp.cos, gp.sin)
            h = h + blk.mlp(blk.norm2(h))
        x = h                                                       # merger input (bf16)
        n = st.n
        wdt = gc.out_proj.weight.dtype
        pool = torch.cat([x.to(wdt), ent.cq])
        maskf = ent.base.masked_fill(st.karange > ent.cpos, float("-inf")).view(1, 1, 1, -1)
        hh = gc.heads
        for i, blk in enumerate(gc.blocks):
            q, k, v = self.gcs._split(blk, pool)
            q, k = G._rope(q, k, gp.cos_p, gp.sin_p)
            Kb, Vb = st.K[i], st.V[i]
            Kb.index_copy_(0, ent.wpos, k[:n])
            Vb.index_copy_(0, ent.wpos, v[:n])
            Kb.index_copy_(0, ent.cpos, k[n:])
            Vb.index_copy_(0, ent.cpos, v[n:])
            role = gc.role_key[i].to(k.dtype).view(-1, hh, gc.dim // hh)
            kk = Kb + role.index_select(0, ent.ridx)
            o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], kk.transpose(0, 1)[None],
                                               Vb.transpose(0, 1)[None], attn_mask=maskf)
            o = o[0].transpose(0, 1).reshape(q.shape[0], -1)
            pool = pool + blk.attn.proj(o)
            pool = pool + blk.mlp(blk.norm2(pool))
        xg, cg = pool[:n], pool[n:]
        delta = gc.out_proj(xg - x.to(xg.dtype))
        x_out = x + delta.to(x.dtype)
        cams = gc.cam_norm(cg)
        emb = type(vis.merger).forward(vis.merger, x_out)          # bypasses the GC pre-hook on the merger
        return emb, cams

    # ---------------------------------------------------------------- state plumbing
    def _state(self, g, need):
        cap = self.cam_bucket * ((need + self.cam_bucket - 1) // self.cam_bucket)
        key = (g, cap)
        if key not in self.states:
            self.states[key] = GCState(self.torch, self.gcs, g, cap)
        return self.states[key], key

    def _set_inputs(self, ent, st, pv, t):
        W = st.W
        p = t % W
        ent.pv.copy_(pv)
        ent.cpos.fill_(st.off_cam + t)
        ent.ridx.copy_(st.ridx[p])
        ent.wpos.copy_(st.wpos[p])
        ent.base.copy_(st.base[min(t, W)])
        ent.cq.copy_(self.cq[0 if t == 0 else 1])

    def _capture(self, key, st, gp, pv, t):
        torch = self.torch
        W = st.W
        p = t % W
        ent = types.SimpleNamespace(pv=pv.clone(), cpos=torch.full((1,), st.off_cam + t, dtype=torch.long,
                                                                    device=pv.device),
                                    ridx=st.ridx[p].clone(), wpos=st.wpos[p].clone(), base=st.base[min(t, W)].clone(),
                                    cq=self.cq[0 if t == 0 else 1].clone())
        with torch.no_grad():
            self._forward_static(st, gp, ent)                     # warm-up; its writes are idempotent
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(g):
            ent.emb, ent.cams = self._forward_static(st, gp, ent)
        ent.g = g
        self.graphs[key] = ent
        self.stats["capture"] += 1
        self.pool_version += 1
        self.log(f"[graph-vis] captured grid={list(key[0])} camera capacity={st.ccap} keys={st.Ktot} "
                 f"(graphs {len(self.graphs)}, state {st.bytes() / 2 ** 20:.0f} MiB)")
        return ent

    # ---------------------------------------------------------------- the get_image_features call
    def image(self, pixel_values, image_grid_thw=None, **kw):
        gcs = self.gcs
        t = int(gcs.t)
        if not self.enabled:
            if self.owns_stream and t > 0:
                raise RuntimeError("GraphVis disabled in the middle of a stream it owns")
            self.owns_stream = False
            self.stats["passthrough"] += 1
            return self.orig_img(pixel_values, image_grid_thw, **kw)
        sc = self.vis.__dict__.get("_uspace_gc_scope")
        if sc is None or image_grid_thw is None or image_grid_thw.shape[0] != 1:
            raise RuntimeError("GraphVis: expected one image / one-temporal-patch video inside gcs.frame(grid)")
        g = tuple(int(v) for v in image_grid_thw[0].tolist())
        if g[0] != 1:
            raise RuntimeError(f"GraphVis: grid {g}: one temporal patch expected")
        if t == 0:
            self.cur, self.owns_stream = None, True
        elif not self.owns_stream:
            raise RuntimeError("GraphVis enabled in the middle of a stream (the standard GCStream holds its state)")
        gp = self._grid(g, image_grid_thw)
        st = self.cur
        if st is not None and st.grid != g:
            raise RuntimeError(f"GraphVis: grid changed inside a stream {st.grid} -> {g}")
        if st is None or t + 1 > st.ccap:
            st2, _ = self._state(g, t + 1)
            if st is not None:                                    # grow: carry every row written so far
                st2.load_rows(st, st.off_cam + t)
                self.stats["grow"] += 1
            st = st2
        self.cur = st
        if t == st.W:                                             # frame 0 leaves the ring: it becomes the anchor
            a0, a1, r0 = st.off_anchor, st.off_anchor + st.n, st.off_ring
            for i in range(st.L):
                st.K[i][a0:a1].copy_(st.K[i][r0:r0 + st.n])
                st.V[i][a0:a1].copy_(st.V[i][r0:r0 + st.n])
        key = (g, st.ccap)
        pv = pixel_values.to(self.vis.dtype)
        ent = self.graphs.get(key)
        if ent is None:
            ent = self._capture(key, st, gp, pv, t)
        else:
            self._set_inputs(ent, st, pv, t)
        ent.g.replay()
        self.stats["replay"] += 1
        gcs.t = t + 1
        sc.ran = True
        sc.cams = ent.cams
        return types.SimpleNamespace(pooler_output=[ent.emb])

    def bytes(self):
        return {f"{list(k[0])}x{k[1]}": s.bytes() / 2 ** 20 for k, s in self.states.items()}


def enable(eng, **kw):
    """Replace get_image_features / get_video_features of this engine's model by the CUDA-graph wrapper."""
    return GraphVis(eng, **kw)
