"""Incremental, CUDA-graph replayed camera head of the Uspace streaming engine.

Why: the engine re-runs the whole camera head on the projected camera tokens of ALL frames every frame
(``m.camera_head([stack(cam_feats)], num_iterations=4)``, some hundred small fp32 kernels, growing with the stream)
and keeps only the last frame's output. The trunk is causal (rec_camera_causal_attn=True) and the iterative
refinement is per token (modulation from the token's own previous pose), so frame j's trajectory through all
iterations and blocks depends only on frames 0..j: the rows of earlier frames are the same every time they are
recomputed. Caching their keys / values per (iteration, block) gives the new frame's output from ONE token per block.

Static state: K / V buffers (1, heads, capacity, head_dim) per (iteration, block); the new token's row is written with
index_copy_ at a static position, the attention masks the rows beyond it (capacity grows in buckets, one graph per
capacity). The block math is the vendored VGGT Block in eval mode (no drop path, LayerScale, Identity qk-norm, no
RoPE); fp32 like the head itself. Equivalence with the full recompute: ``tools/time_stream.py --check``.

The wrapper replaces ``camera_head.forward`` on this instance, so module hooks still fire.
Returned: one (1, 1, 9) tensor per iteration for the LAST frame only (the engine reads pe[-1][0, -1]). Calls with
use_cache / past_key_values_camera or a batch > 1 go to the original forward. If rows are missing (a call was served
by the original forward in the middle of a stream) they are recomputed before the new frame. Rows are append-only,
so a fork of the stream (engine.snapshot / restore) needs no copy here: after a rewind the rows beyond the new frame
are masked and then overwritten.
"""
import sys
import types


class CamState:
    def __init__(self, torch, ch, n_iter, cap):
        blk = ch.trunk[0]
        dev, dt = blk.attn.qkv.weight.device, blk.attn.qkv.weight.dtype
        H, hd = blk.attn.num_heads, blk.attn.head_dim
        self.cap = int(cap)
        self.K = [[torch.zeros(1, H, self.cap, hd, dtype=dt, device=dev) for _ in ch.trunk] for _ in range(n_iter)]
        self.V = [[torch.zeros(1, H, self.cap, hd, dtype=dt, device=dev) for _ in ch.trunk] for _ in range(n_iter)]
        self.karange = torch.arange(self.cap, device=dev)

    def load_rows(self, other, rows):
        for a, b in zip(self.K + self.V, other.K + other.V):
            for x, y in zip(a, b):
                x[:, :, :rows].copy_(y[:, :, :rows])

    def bytes(self):
        return sum(x.numel() * x.element_size() for a in self.K + self.V for x in a)


class GraphCam:
    def __init__(self, eng, bucket=128, log=print):
        import torch
        import torch.nn.functional as F
        self.torch, self.F, self.log = torch, F, log
        ch = eng.m.camera_head
        self.ch = ch
        if not ch.is_causal:
            raise RuntimeError("GraphCam: the incremental camera head needs rec_camera_causal_attn=True")
        if ch.training:
            raise RuntimeError("GraphCam: eval mode expected")
        for blk in ch.trunk:
            if blk.attn.rope is not None or not isinstance(blk.attn.q_norm, torch.nn.Identity):
                raise RuntimeError("GraphCam: RoPE / qk-norm in the camera trunk are not supported")
        mod = sys.modules[type(ch).__module__]
        self.modulate, self.activate_pose = mod.modulate, mod.activate_pose
        self.bucket = int(bucket)
        self.enabled = True
        self.states, self.graphs = {}, {}
        self.cur = None
        self.n = 0                                   # rows of the running stream held in the cache
        self.stats = {"replay": 0, "capture": 0, "passthrough": 0, "catch_up": 0, "grow": 0}
        self.pool_version = 0                 # bumped on every capture (tools/time_stream.py --mem_pools)
        self.orig = ch.forward
        ch.forward = self.forward

    # ---------------------------------------------------------------- static forward (the captured region)
    def _block(self, blk, x, Kb, Vb, pos, maskf):
        a = blk.attn
        y = blk.norm1(x)
        q, k, v = a.qkv(y).reshape(1, 1, 3, a.num_heads, a.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        Kb.index_copy_(2, pos, k)
        Vb.index_copy_(2, pos, v)
        o = self.F.scaled_dot_product_attention(q, Kb, Vb, attn_mask=maskf)
        o = a.proj(o.transpose(1, 2).reshape(1, 1, -1))
        x = x + blk.ls1(o)
        return x + blk.ls2(blk.mlp(blk.norm2(x)))

    def _forward_static(self, st, tok, pos, n_iter):
        torch, ch = self.torch, self.ch
        pt = ch.token_norm(tok)                                            # (1, 1, C)
        maskf = torch.zeros(st.cap, dtype=tok.dtype, device=tok.device).masked_fill(st.karange > pos, float("-inf"))
        maskf = maskf.view(1, 1, 1, -1)
        pred, outs = None, []
        for it in range(n_iter):
            mi = ch.embed_pose(ch.empty_pose_tokens.expand(1, 1, -1) if pred is None else pred)
            shift, scale, gate = ch.poseLN_modulation(mi).chunk(3, dim=-1)
            x = gate * self.modulate(ch.adaln_norm(pt), shift, scale) + pt
            for b, blk in enumerate(ch.trunk):
                x = self._block(blk, x, st.K[it][b], st.V[it][b], pos, maskf)
            delta = ch.pose_branch(ch.trunk_norm(x))
            pred = delta if pred is None else pred + delta
            outs.append(self.activate_pose(pred, trans_act=ch.trans_act, quat_act=ch.quat_act, fl_act=ch.fl_act))
        return torch.stack(outs, 0)                                        # (n_iter, 1, 1, 9)

    # ---------------------------------------------------------------- state plumbing
    def _state(self, need, n_iter):
        cap = self.bucket * ((need + self.bucket - 1) // self.bucket)
        key = (cap, n_iter)
        if key not in self.states:
            self.states[key] = CamState(self.torch, self.ch, n_iter, cap)
        return self.states[key], key

    def _capture(self, key, st, tok, pos, n_iter):
        torch = self.torch
        ent = types.SimpleNamespace(tok=tok.clone(), pos=pos.clone())
        with torch.no_grad():
            self._forward_static(st, ent.tok, ent.pos, n_iter)          # warm-up; its writes are idempotent
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(g):
            ent.out = self._forward_static(st, ent.tok, ent.pos, n_iter)
        ent.g = g
        self.graphs[key] = ent
        self.stats["capture"] += 1
        self.pool_version += 1
        self.log(f"[graph-cam] captured capacity={st.cap} iterations={n_iter} (graphs {len(self.graphs)}, "
                 f"state {st.bytes() / 2 ** 20:.1f} MiB)")
        return ent

    # ---------------------------------------------------------------- camera_head.forward
    def forward(self, aggregated_tokens_list, num_iterations=4, past_key_values_camera=None, use_cache=False):
        torch = self.torch
        tokens = aggregated_tokens_list[-1]
        if (not self.enabled or use_cache or past_key_values_camera is not None or tokens.dim() != 4
                or tokens.shape[0] != 1):
            self.stats["passthrough"] += 1
            return self.orig(aggregated_tokens_list, num_iterations=num_iterations,
                             past_key_values_camera=past_key_values_camera, use_cache=use_cache)
        S = int(tokens.shape[1])
        n_iter = int(num_iterations)
        if S == 1:
            self.n = 0
        st = self.cur
        if st is None or S > st.cap or len(st.K) != n_iter:
            st2, _ = self._state(S, n_iter)
            if st is not None and len(st.K) == n_iter and self.n > 0:     # grow: carry the rows held so far
                st2.load_rows(st, min(self.n, S - 1))
                self.stats["grow"] += 1
            else:
                self.n = 0
            st = st2
        self.cur = st
        x = tokens[:, :, 0]                                                # (1, S, C)
        if self.n < S - 1:                                                 # rows missing: recompute them eagerly
            for j in range(self.n, S - 1):
                self._forward_static(st, x[:, j:j + 1], torch.full((1,), j, dtype=torch.long, device=x.device), n_iter)
            self.stats["catch_up"] += S - 1 - self.n
        key = (st.cap, n_iter)
        ent = self.graphs.get(key)
        if ent is None:
            ent = self._capture(key, st, x[:, S - 1:S], torch.full((1,), S - 1, dtype=torch.long, device=x.device),
                                n_iter)
        else:
            ent.tok.copy_(x[:, S - 1:S])
            ent.pos.fill_(S - 1)
        ent.g.replay()
        self.n = S
        self.stats["replay"] += 1
        return list(ent.out.clone().unbind(0))                             # n_iter x (1, 1, 9), not aliasing the graph

    def bytes(self):
        return {f"{k[0]}x{k[1]}": s.bytes() / 2 ** 20 for k, s in self.states.items()}


def enable(eng, **kw):
    """Replace this engine's camera_head.forward by the incremental CUDA-graph wrapper."""
    return GraphCam(eng, **kw)
