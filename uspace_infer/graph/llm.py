"""CUDA-graph replay of the language-model pass of the Uspace streaming engine.

Why: the streaming engine is bound by kernel launches on the host, not by the GPU. One frame issues a few thousand
small CUDA kernels whose GPU time is about half of the wall time, and the language model accounts for about two
thirds of them. A CUDA graph replays all kernels of one language-model pass with a single launch, so the wall time
drops to the GPU time.

What is captured: only the language-model forward of a frame chunk (inputs_embeds -> last hidden states + DPT taps).
The engine code is untouched: the engine's ``lm`` attribute is replaced by GraphLM, which is called exactly like the
language model.

A CUDA graph needs static shapes and static memory, so the stream state lives in fixed buffers instead of the
Qwen3_5DynamicCache:
  * Gated-DeltaNet layers: conv state (B, C, K) and recurrent state, constant size, updated in place;
  * full-attention layers: K / V buffers of a fixed capacity (tokens); a chunk writes its rows with index_copy_ at the
    positions given by a static index tensor and attends causally over the rows written so far.
    attn="flash" (default): FlashAttention-2 ``flash_attn_with_kvcache`` on the buffers, with the stream length as a
    device tensor computed in the graph (cache_seqlens = last position + 1), so only the filled rows are read and no
    (chunk x capacity) score matrix exists. attn="matmul" (no flash-attn needed): explicit matmul-softmax-matmul over
    the whole capacity with an additive mask; its scores live in the graph pool (a few GiB after some hundred frames).
    Grouped-query attention never repeats K / V.
  Capacity grows in steps of ``bucket`` tokens; each (chunk length, capacity, taps) has its own graph, captured the
  first time the key is seen (about 0.3 s, once). Chunk lengths recur (a frame turn has a fixed length up to the
  digits of its timestamp), so a stream needs a handful of graphs; turns that carry a question have one-off lengths,
  and the least recently used graphs are dropped beyond ``max_graphs``.
Everything that is not a frame chunk (system prompt, the tokens of an answer) runs through the original language
model on a Qwen3_5DynamicCache view of the same buffers, so the stream state has one source of truth.

Forks: the engine forks a stream with ``copy.deepcopy(engine.cache)`` (engine.snapshot / restore, used to answer
several questions from one shared prefix). K / V rows are append-only, so a fork is the token count plus a copy of the
Gated-DeltaNet states (Proxy.__deepcopy__ / Fork). A fork stays valid as long as no EARLIER fork has been restored
and continued in between (that overwrites its rows); this case is refused.

Numerics: same weights and the same kernels for the DeltaNet layers / MLPs / norms; the full-attention layers use
FlashAttention-2 (or the explicit matmul) in bf16 while the standard path is torch's SDPA with the causal mask, so
outputs agree up to bf16 rounding (``tools/time_stream.py --check``).
"""
import math
import types


class Store:
    """The physical stream state: K / V of every full-attention layer at the LARGEST capacity needed so far + the
    Gated-DeltaNet conv / recurrent states. The per-capacity StaticStates are views of it, so the graphs of every
    smaller capacity stay valid and no superseded buffer is kept. It grows (new buffers, rows copied, all graphs
    dropped) only when a stream needs more than it holds."""

    def __init__(self, torch, tm, C, like):
        self.C, self._n, self.hw = int(C), 0, 0     # hw: rows that may still be needed by a fork
        self.types = list(tm.config.layer_types)
        self.K, self.V, self.conv, self.rec = {}, {}, {}, {}
        old = isinstance(like, Store)
        for i, tp in enumerate(self.types):
            if tp == "full_attention":
                k = like.K[i] if old else like.key_cache[i]
                v = like.V[i] if old else like.value_cache[i]
                shp = (k.shape[0], k.shape[1], self.C, k.shape[3])
                self.K[i] = torch.zeros(shp, dtype=k.dtype, device=k.device)
                self.V[i] = torch.zeros(shp, dtype=v.dtype, device=k.device)
            else:
                self.conv[i] = torch.zeros_like(like.conv[i] if old else like.conv_states[i])
                self.rec[i] = torch.zeros_like(like.rec[i] if old else like.recurrent_states[i])
        self.karange = torch.arange(self.C, device=next(iter(self.K.values())).device)

    @property
    def n(self):
        return self._n

    @n.setter
    def n(self, v):
        self._n = int(v)
        self.hw = max(self.hw, self._n)

    def grow(self, torch, C, keep):
        """In-place growth to capacity C, one K or V buffer at a time: allocate the larger buffer, copy rows
        [0, keep), drop the old one, so the transient is one layer's buffer instead of a second store.
        The Gated-DeltaNet states keep their tensors. The caller
        must have dropped every view of the old buffers (StaticStates, graphs), or the old memory stays alive."""
        C, keep = int(C), int(keep)
        for d in (self.K, self.V):
            for i in list(d):
                old = d[i]
                new = torch.zeros(old.shape[:2] + (C,) + old.shape[3:], dtype=old.dtype, device=old.device)
                if keep:
                    new[:, :, :keep].copy_(old[:, :, :keep])
                d[i] = new
                del old, new
        self.C = C
        self.karange = torch.arange(self.C, device=next(iter(self.K.values())).device)

    def bytes(self):
        return sum(t.numel() * t.element_size() for d in (self.K, self.V, self.conv, self.rec) for t in d.values())


class StaticState:
    """LLM stream state at capacity C: views of the Store (graphs keep pointers into it)."""

    def __init__(self, torch, tm, store, capacity):
        self.torch, self.tm, self.store, self.C = torch, tm, store, int(capacity)
        self.types = store.types
        self.K = {i: t[:, :, :self.C] for i, t in store.K.items()}
        self.V = {i: t[:, :, :self.C] for i, t in store.V.items()}
        self.conv, self.rec = store.conv, store.rec
        self.karange = store.karange[:self.C]

    @property
    def n(self):
        return self.store.n

    @n.setter
    def n(self, v):
        self.store.n = int(v)

    def load_dynamic(self, dyn, n):
        """Copy a Qwen3_5DynamicCache holding n tokens into the buffers."""
        for i, tp in enumerate(self.types):
            if tp == "full_attention":
                assert dyn.key_cache[i].shape[2] == n, (dyn.key_cache[i].shape, n)
                self.K[i][:, :, :n].copy_(dyn.key_cache[i])
                self.V[i][:, :, :n].copy_(dyn.value_cache[i])
            else:
                self.conv[i].copy_(dyn.conv_states[i])
                self.rec[i].copy_(dyn.recurrent_states[i])
        self.n = int(n)

    def to_dynamic(self, hf35):
        dyn = hf35.Qwen3_5DynamicCache(config=self.tm.config)
        for i, tp in enumerate(self.types):
            if tp == "full_attention":
                dyn.key_cache[i] = self.K[i][:, :, :self.n]
                dyn.value_cache[i] = self.V[i][:, :, :self.n]
            else:
                dyn.conv_states[i] = self.conv[i].clone()
                dyn.recurrent_states[i] = self.rec[i].clone()
        return dyn

    def gdn_snapshot(self):
        return {i: (self.conv[i].clone(), self.rec[i].clone()) for i in self.conv}

    def gdn_restore(self, snap):
        for i, (c, r) in snap.items():
            self.conv[i].copy_(c)
            self.rec[i].copy_(r)

    def bytes(self):
        return self.store.bytes()


class Proxy:
    """What the engine holds as `cache` once the stream state is static. The engine forks a stream with
    copy.deepcopy(cache): the copy is a Fork (token count + Gated-DeltaNet states), not a copy of the buffers."""

    def __init__(self, state, owner):
        self.state, self.owner = state, owner

    def __deepcopy__(self, memo):
        return Fork(self.owner, self.state.n, self.state.gdn_snapshot(), self.owner.epoch, self.owner.stream)


class Fork:
    """A fork point of the static stream state; copy.deepcopy(fork) (engine.restore) rewinds the stream to it."""

    def __init__(self, owner, n, gdn, epoch, stream):
        self.owner, self.n, self.gdn, self.epoch, self.stream = owner, int(n), gdn, epoch, stream

    def __deepcopy__(self, memo):
        return self.owner.resume(self)


class GraphLM:
    def __init__(self, eng, bucket=8192, min_len=64, log=print, attn="flash", eager_sights=0, max_graphs=24):
        import torch
        from transformers.models.qwen3_5 import modeling_qwen3_5 as hf35
        self.torch, self.hf35, self.eng, self.log = torch, hf35, eng, log
        if attn not in ("flash", "matmul"):
            raise ValueError(f"attn={attn}")
        self.attn, self.eager_sights = attn, int(eager_sights)
        if attn == "flash":
            from flash_attn import flash_attn_with_kvcache
            self.fa_kvcache = flash_attn_with_kvcache
        self.lm = eng.lm                       # the original callable (merged LoRA or PEFT wrapper)
        self.tm = eng.text_model
        if hasattr(self.lm, "get_base_model"):
            raise RuntimeError("GraphLM needs the LoRA merged into the base model (merge_lora=True)")
        if getattr(eng, "route", None) is not None or getattr(eng, "moe", None) is not None:
            raise RuntimeError("GraphLM: token-role routing / modality experts are not supported")
        self.bucket, self.min_len = int(bucket), int(min_len)
        self.enabled = True
        self.store = None
        self.states, self.graphs, self.seen = {}, {}, {}
        # one private memory pool for all LLM graphs: exactly one LLM graph replays per chunk and its outputs are
        # consumed before the next LLM call, so the graphs can reuse each other's intermediate memory
        self.pool = torch.cuda.graph_pool_handle()
        self.pool_version = 0                 # bumped on every capture / drop (tools/time_stream.py --mem_pools)
        self.max_graphs = int(max_graphs)
        self.epoch, self.rewinds = 0, []      # fork bookkeeping: (epoch, n) of every rewind, see resume()
        self.stream = 0                       # counts the streams that entered the static state
        self.stats = {"replay": 0, "eager": 0, "capture": 0, "passthrough": 0, "regrow": 0}

    # ---------------------------------------------------------------- static forward (the captured region)
    def _attn(self, mod, x, cos, sin, st, i, cpos, maskf, seqlens):
        torch = self.torch
        B, L, _ = x.shape
        hd = mod.head_dim
        q, gate = torch.chunk(mod.q_proj(x).view(B, L, -1, hd * 2), 2, dim=-1)
        gate = gate.reshape(B, L, -1)
        q = mod.q_norm(q.reshape(B, L, -1, hd)).transpose(1, 2)                  # (B, H, L, hd)
        k = mod.k_norm(mod.k_proj(x).view(B, L, -1, hd)).transpose(1, 2)        # (B, G, L, hd)
        v = mod.v_proj(x).view(B, L, -1, hd).transpose(1, 2)
        q, k = self.hf35.apply_rotary_pos_emb(q, k, cos, sin)
        Kb, Vb = st.K[i], st.V[i]
        Kb.index_copy_(2, cpos, k.to(Kb.dtype))
        Vb.index_copy_(2, cpos, v.to(Vb.dtype))
        if self.attn == "flash":
            # buffers are (B, G, C, hd); FlashAttention takes (B, C, G, hd) with any batch / row / head strides as long
            # as the last dim is contiguous, so the transposed views go in without a copy. causal with seqlen_q = L <
            # cache_seqlens aligns bottom-right: query i (position n0 + i) sees rows [0, n0 + i], as the HF causal mask.
            o = self.fa_kvcache(q.transpose(1, 2).to(Kb.dtype), Kb.transpose(1, 2), Vb.transpose(1, 2),
                                cache_seqlens=seqlens, softmax_scale=mod.scaling, causal=True)   # (B, L, H, hd)
            return mod.o_proj(o.reshape(B, L, -1) * torch.sigmoid(gate))
        G, H = Kb.shape[1], q.shape[1]
        r = H // G
        qg = (q * mod.scaling).reshape(B, G, r * L, hd)                           # heads of one KV group stacked
        s = torch.matmul(qg, Kb.transpose(-1, -2)).view(B, G, r, L, st.C)
        s = torch.softmax(s + maskf, dim=-1).view(B, G, r * L, st.C)
        o = torch.matmul(s, Vb).view(B, H, L, hd).transpose(1, 2).reshape(B, L, -1)
        return mod.o_proj(o * torch.sigmoid(gate))

    def _gdn(self, mod, x, st, i):
        torch = self.torch
        F = torch.nn.functional
        B, L, _ = x.shape
        mixed = mod.in_proj_qkv(x).transpose(1, 2)                                  # (B, C, L)
        z = mod.in_proj_z(x).reshape(B, L, -1, mod.head_v_dim)
        b = mod.in_proj_b(x)
        a = mod.in_proj_a(x)
        K = mod.conv_kernel_size
        conv_buf, rec_buf = st.conv[i], st.rec[i]
        xx = torch.cat([conv_buf.to(mixed.dtype), mixed], dim=-1)                   # (B, C, K + L)
        new_conv = xx[:, :, -K:]
        w = mod.conv1d.weight
        out = F.conv1d(xx, w, mod.conv1d.bias, padding=0, groups=w.shape[0])
        mixed = F.silu(out[:, :, -L:]).transpose(1, 2)
        query, key, value = torch.split(mixed, [mod.key_dim, mod.key_dim, mod.value_dim], dim=-1)
        query = query.reshape(B, L, -1, mod.head_k_dim)
        key = key.reshape(B, L, -1, mod.head_k_dim)
        value = value.reshape(B, L, -1, mod.head_v_dim)
        beta = b.sigmoid()
        g = -mod.A_log.float().exp() * F.softplus(a.float() + mod.dt_bias)
        rep = mod.num_v_heads // mod.num_k_heads
        if rep > 1:
            query = query.repeat_interleave(rep, dim=2)
            key = key.repeat_interleave(rep, dim=2)
        core, last = mod.chunk_gated_delta_rule(query, key, value, g=g, beta=beta, initial_state=rec_buf,
                                                output_final_state=True, use_qk_l2norm_in_kernel=True)
        conv_buf.copy_(new_conv)
        rec_buf.copy_(last)
        core = mod.norm(core.reshape(-1, mod.head_v_dim), z.reshape(-1, mod.head_v_dim))
        return mod.out_proj(core.reshape(B, L, -1))

    def _forward_static(self, st, emb, pos4, cpos, taps, tap_norm):
        torch = self.torch
        tm = self.tm
        h = emb
        cos_sin = tm.rotary_emb(h, pos4[1:])
        B, L = emb.shape[0], emb.shape[1]
        maskf = seqlens = None
        if self.attn == "flash":
            seqlens = (cpos[-1:] + 1).to(torch.int32).expand(B).contiguous()        # rows filled after this chunk
        else:
            maskf = torch.zeros((L, st.C), dtype=emb.dtype, device=emb.device)
            maskf.masked_fill_(st.karange.unsqueeze(0) > cpos.unsqueeze(1), float("-inf"))
        tap_set, tapped = set(taps), {}
        for i, layer in enumerate(tm.layers[: tm.config.num_hidden_layers]):
            res = h
            x = layer.input_layernorm(h)
            if layer.layer_type == "linear_attention":
                x = self._gdn(layer.linear_attn, x, st, i)
            else:
                x = self._attn(layer.self_attn, x, cos_sin[0], cos_sin[1], st, i, cpos, maskf, seqlens)
            h = res + x
            h = h + layer.mlp(layer.post_attention_layernorm(h))
            if i in tap_set:
                tapped[i] = h
        out_h = tm.norm(h)
        out_taps = tuple(tm.norm(tapped[i]) if tap_norm == "final" else tapped[i].clone() for i in taps)
        return out_h, out_taps

    # ---------------------------------------------------------------- state plumbing
    def _state(self, need, like, carry=None):
        """View at the bucket capacity for `need` tokens. like = the dynamic cache (new stream) or the current state;
        carry = the running state whose rows / Gated-DeltaNet states move when the store has to grow."""
        C = self.bucket * int(math.ceil(need / self.bucket))
        if self.store is None:
            self.store = Store(self.torch, self.tm, C, like)
            self.states = {}
        elif C > self.store.C:
            # every graph and every StaticState view points into the old buffers: drop them first (views keep the
            # whole old buffer alive), then grow the store in place, one buffer at a time
            self.graphs.clear()
            for s in self.states.values():
                s.K = s.V = None
            self.states = {}
            self.pool = self.torch.cuda.graph_pool_handle()
            self.pool_version += 1
            self.stats["regrow"] += 1
            self.store.grow(self.torch, C, self.store.hw)
        if C not in self.states:
            self.states[C] = StaticState(self.torch, self.tm, self.store, C)
        return self.states[C]

    def _eager_on_state(self, st, L, call_kw):
        dyn = st.to_dynamic(self.hf35)
        out = self.lm(past_key_values=dyn, **call_kw)
        n = st.n
        for i, tp in enumerate(st.types):
            if tp == "full_attention":
                st.K[i][:, :, n:n + L].copy_(dyn.key_cache[i][:, :, n:n + L])
                st.V[i][:, :, n:n + L].copy_(dyn.value_cache[i][:, :, n:n + L])
            else:
                st.conv[i].copy_(dyn.conv_states[i])
                st.rec[i].copy_(dyn.recurrent_states[i])
        st.n = n + L
        self.stats["eager"] += 1
        return out

    def _capture(self, key, st, emb, pos4, cpos):
        torch = self.torch
        L, C, taps, tap_norm = key
        ent = types.SimpleNamespace(emb=emb.clone(), pos=pos4.clone(), cpos=cpos.clone())
        snap = st.gdn_snapshot()
        with torch.no_grad():
            self._forward_static(st, ent.emb, ent.pos, ent.cpos, taps, tap_norm)      # warm-up (lazy inits, kernels)
        st.gdn_restore(snap)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(g, pool=self.pool):
            ent.h, ent.taps = self._forward_static(st, ent.emb, ent.pos, ent.cpos, taps, tap_norm)
        ent.g = g
        self.graphs[key] = ent
        while len(self.graphs) > self.max_graphs:                 # least recently used first (dict order)
            del self.graphs[next(iter(self.graphs))]
        self.pool_version += 1
        self.stats["capture"] += 1
        self.log(f"[graph-llm] captured graph L={L} capacity={C} taps={list(taps)} (graphs {len(self.graphs)}, "
                 f"state buffers {st.bytes() / 2 ** 20:.0f} MiB)")
        return ent

    # ---------------------------------------------------------------- forks
    def resume(self, fork):
        """Rewind the stream to a fork (engine.restore). Rows [0, fork.n) must be the ones the fork saw: they are, unless
        a rewind to an earlier point happened after the fork was taken (the continuation overwrote them)."""
        if fork.stream != self.stream:
            raise RuntimeError("GraphLM: this snapshot belongs to an earlier stream")
        if any(e > fork.epoch and n < fork.n for e, n in self.rewinds):
            raise RuntimeError("GraphLM: this snapshot was invalidated by restoring an earlier snapshot; "
                               "restore snapshots in LIFO order or load the pipeline with graph=False")
        st = self._state(max(fork.n, 1), like=None)
        st.gdn_restore(fork.gdn)
        st.n = fork.n
        self.epoch += 1
        self.rewinds.append((self.epoch, fork.n))
        if len(self.rewinds) > 64:
            del self.rewinds[:-64]
        return Proxy(st, self)

    # ---------------------------------------------------------------- the language-model call
    def __call__(self, input_ids=None, inputs_embeds=None, position_ids=None, attention_mask=None,
                 past_key_values=None, use_cache=True, cache_position=None, **kw):
        eng = self.eng
        call_kw = dict(input_ids=input_ids, inputs_embeds=inputs_embeds, position_ids=position_ids,
                       attention_mask=attention_mask, use_cache=use_cache, cache_position=cache_position, **kw)
        L = int(inputs_embeds.shape[1])
        n0 = int(eng.n_tok)
        st = past_key_values.state if isinstance(past_key_values, Proxy) else None
        graphable = (self.enabled and L >= self.min_len and attention_mask is None and bool(kw.get("tap_layers"))
                     and position_ids is not None and position_ids.shape[0] == 4)
        if st is None and not graphable:
            self.stats["passthrough"] += 1
            return self.lm(past_key_values=past_key_values, **call_kw)
        need = n0 + L
        if st is None:                                   # dynamic -> static at the first frame chunk of a stream
            self.stream += 1
            self.rewinds = []
            if self.store is not None:
                self.store.hw = 0
            st = self._state(need, like=past_key_values)
            st.load_dynamic(past_key_values, n0)
            eng.cache = Proxy(st, self)
        elif need > st.C:                                # next capacity bucket (a view; the store grows if needed)
            st = self._state(need, like=st, carry=st)
            eng.cache = Proxy(st, self)
        assert st.n == n0, (st.n, n0)
        if not graphable:
            return self._eager_on_state(st, L, call_kw)
        taps = tuple(int(t) for t in kw["tap_layers"])
        key = (L, st.C, taps, kw.get("tap_norm", "final"))
        ent = self.graphs.get(key)
        if ent is None:
            seen = self.seen.get(key, 0)
            self.seen[key] = seen + 1
            if seen < self.eager_sights:                 # eager_sights=0: capture at the first sight
                return self._eager_on_state(st, L, call_kw)
            ent = self._capture(key, st, inputs_embeds, position_ids, cache_position)
        else:
            self.graphs[key] = self.graphs.pop(key)       # most recently used last
        ent.emb.copy_(inputs_embeds)
        ent.pos.copy_(position_ids)
        ent.cpos.copy_(cache_position)
        ent.g.replay()
        st.n = n0 + L
        self.stats["replay"] += 1
        return types.SimpleNamespace(last_hidden_state=ent.h, tap_hidden_states=ent.taps, past_key_values=eng.cache)


def enable(eng, **kw):
    """Replace the engine's language-model call by the CUDA-graph wrapper (this engine instance only)."""
    g = GraphLM(eng, **kw)
    eng.lm = g
    return g


def apply_fused(eng, log=print):
    """Liger fused RMSNorm / SiLU*mul kernels on the language model (the kernels of the training fast path,
    scene_recon/fastpath.py, bound here on the inference model): fewer, larger kernels per layer. Needs
    liger-kernel (requirements-train.txt)."""
    import fastpath as FP
    import transformers.models.qwen3_5.modeling_qwen3_5 as hf35
    rms_fn, silu_fn, src = FP._import_liger()
    n = {"rms_norm": 0, "swiglu": 0}
    for mod in eng.text_model.modules():
        if isinstance(mod, hf35.Qwen3_5RMSNorm):
            mod._uspace_liger_rms = rms_fn
            mod.forward = types.MethodType(FP._rms_norm_forward, mod)
            n["rms_norm"] += 1
        elif isinstance(mod, hf35.Qwen3_5MLP):
            mod._uspace_liger_silu_mul = silu_fn
            mod.forward = types.MethodType(FP._mlp_forward, mod)
            n["swiglu"] += 1
    log(f"[graph] fused kernels on the language model: {n} (liger-kernel at {src})")
    return n
