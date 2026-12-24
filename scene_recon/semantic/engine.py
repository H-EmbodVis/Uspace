"""Streaming inference of the joint model: per frame geometry (depth / camera / scale) AND a state decision
(Silence / Standby / Response + answer) in the same causal stream (turn layout, semantic/layout.py).

    from semantic.engine import load_streaming
    eng, info = load_streaming(ckpt)           # ckpt = <run>/checkpoints/step_N/camera_head.pt (+ sem_state.pt)
    eng.reset(system_extra=None)
    ev = eng.observe(pil, t=3.0, question=None)   # -> {"state", "probs", "geom": {...}} (state NOT yet committed)
    ans = eng.commit(ev["state"])                 # appends the state token (+ greedy answer for Response)
    # plain bench layout (frames + <camera> only, = infer_incremental.IncrementalUspace.step):
    eng.reset_plain(); g = eng.observe_plain(pil)

Chunks: system prompt (text) | per frame: user turn = [<ts>] frame block <camera> [\\n question] ... assistant\\n
(decision = last position) | state (+ answer) | <|im_end|>\\n. mrope ids per chunk = get_rope_index(chunk) +
running offset; text-position row = absolute token index (as infer_incremental). Qwen3.5 Gated-DeltaNet layers
continue the cached state for multi-token chunks (infer_incremental.enable_chunked_gdn).
DPT inputs: LLM taps (released models) or the optional ViT taps (blocks 5/11/17 captured per frame -> mergers, + gated
LLM fuse).
A model without semantic training (no sem_state.pt) runs with init_state="words": state rows from the word
embeddings, and answers are decoded right after "assistant\\n" with Qwen3.5's non-thinking prefix.
"""
from __future__ import annotations

import contextlib
import copy
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCENE_RECON = os.path.dirname(HERE)
USPACE = os.path.dirname(SCENE_RECON)
if SCENE_RECON not in sys.path:
    sys.path.insert(0, SCENE_RECON)

import infer_incremental as II  # noqa: E402

from .layout import QWEN35_STATE_IDS, RESPONSE, SILENCE, STANDBY, STATE_NAMES, StreamLayout  # noqa: E402,F401
from .loss import StateHead  # noqa: E402

DEFAULT_CODE_ROOT = USPACE   # the repository root (model/ + scene_recon/); USPACE_SEM_CODE_ROOT overrides


class StreamingUspace:
    def __init__(self, model, proc, sem_state=None, max_pixels=262144, init_state="file", geometry=True,
                 max_new_tokens=64, timestamp_fmt=None, system_prompt=None, no_state_answer=False, stream_rep2=None):
        import torch
        from infer_relpose_distance import build_collator
        self.torch = torch
        self.m = model
        self.cfg = cfg = model.config
        self.proc = proc
        self.collator = build_collator(proc, model, max_pixels)   # sets the image-processor budget
        self.ip = proc.image_processor
        self.dev = next(model.parameters()).device
        self.arch = "qwen3_5" if getattr(cfg, "uspace_base_arch", None) == "qwen3_5" else "qwen3_vl"
        self.ids = {"img": int(cfg.image_token_id), "vs": int(cfg.vision_start_token_id),
                    "ve": int(cfg.vision_end_token_id), "cam": int(cfg.camera_token_id),
                    "vid": int(getattr(cfg, "video_token_id", -1))}
        self.max_pixels = int(max_pixels)
        # rep2: plain layout = the geometry windows' format (ckpt config geom_video_rep2); turn layout = the
        # stream format of the semantic training (sem_state cfg "stream_rep2", or the stream_rep2 kwarg)
        self.geom_rep2 = bool(getattr(cfg, "geom_video_rep2", False))
        self.merge = int(cfg.vision_config.spatial_merge_size)
        self.eff_patch = int(cfg.vision_config.patch_size) * self.merge
        self.metric = getattr(cfg, "geom_norm", "traj") == "anchor"
        if getattr(cfg, "enable_stream_attn", False):
            from model.stream_mask import stream_mask_is_trivial
            if not stream_mask_is_trivial(cfg):
                raise NotImplementedError("streaming engine needs K=1 plain causal streaming")
        self.vit_taps = getattr(model.depth_head, "vit_taps", None)
        lm = model.model.language_model
        self.lm = lm
        base = lm.get_base_model() if hasattr(lm, "get_base_model") else lm
        self.text_model = base
        self.embed = base.embed_tokens
        self.n_gdn = II.enable_chunked_gdn(model) if self.arch == "qwen3_5" else 0
        state_ids = QWEN35_STATE_IDS
        sp = {}
        if sem_state is not None:
            sp = torch.load(sem_state, map_location="cpu", weights_only=False)
            state_ids = tuple(sp.get("state_ids") or state_ids)
        kw = {}
        if system_prompt or sp.get("system_prompt"):
            kw["system_prompt"] = system_prompt or sp["system_prompt"]
        if timestamp_fmt is not None or sp.get("timestamp_fmt"):
            kw["timestamp_fmt"] = timestamp_fmt if timestamp_fmt is not None else sp["timestamp_fmt"]
        if stream_rep2 is None:
            stream_rep2 = bool((sp.get("cfg") or {}).get("stream_rep2", False))
        self.stream_rep2 = bool(stream_rep2)
        vid = getattr(cfg, "video_token_id", None)
        self.layout = StreamLayout(proc.tokenizer, cfg.camera_token_id, cfg.image_token_id,
                                   cfg.vision_start_token_id, cfg.vision_end_token_id, state_ids=state_ids,
                                   video_token_id=vid, rep2=self.stream_rep2, **kw)
        self.layout_plain = StreamLayout(proc.tokenizer, cfg.camera_token_id, cfg.image_token_id,
                                         cfg.vision_start_token_id, cfg.vision_end_token_id, state_ids=state_ids,
                                         video_token_id=vid, rep2=self.geom_rep2)
        self.prefix_ids = self._plain_prefix_ids()
        hidden = int(getattr(cfg, "text_config", cfg).hidden_size)
        self.head = StateHead(hidden).to(self.dev)
        if sp:
            self.head.load_state_dict(sp["state_head"])
        elif init_state == "words":
            self.head.init_from_words(self.embed.weight.detach(), proc.tokenizer)
        else:
            raise FileNotFoundError("no sem_state.pt (pass init_state='words' for a zero-shot reference)")
        self.head.eval()
        self.geometry = geometry
        self.max_new_tokens = int(max_new_tokens)
        self.lm_head = model.lm_head
        self.no_state_answer = bool(no_state_answer)
        self.answer_prefix = self.layout.enc("<think>\n\n</think>\n\n") if no_state_answer else []
        self.ids_log = None          # set to [] to record every fed token id (equivalence checks)
        # GeoContext checkpoints (camera_head.geo_context): GC frame by frame with its own per-layer cache, reset /
        # forked with the KV cache (semantic/stream_gc.py); None = the pre-GC path, unchanged
        gc = getattr(getattr(model, "camera_head", None), "geo_context", None)
        self.gcs = None
        if gc is not None and getattr(cfg, "geo_context", None):
            from .stream_gc import GCStream
            self.gcs = GCStream(gc, model.model.visual)
        self.reset()

    # ---- layout helpers ----
    def _plain_prefix_ids(self):
        from PIL import Image
        from infer_relpose_distance import build_item
        b = self.collator([build_item([Image.new("RGB", (64, 64))])])
        ids = b["input_ids"][0].tolist()
        pre = ids[: ids.index(self.ids["vs"])]
        if self.geom_rep2:    # rep2 window: "<0.0 seconds>" before frame 0's block belongs to the frame chunk
            ts = self.layout_plain.video_ts(0)
            if pre[-len(ts):] != ts:
                raise RuntimeError(f"rep2 plain prefix: expected the frame-0 timestamp {ts} before <|vision_start|>, "
                                   f"got {pre[-len(ts) - 2:]}")
            pre = pre[: -len(ts)]
        return pre

    def preprocess(self, pil_img, rep2=False):
        if rep2:              # one-temporal-patch video (semantic/stream_rep2.py)
            from .stream_rep2 import rep2_frames
            return rep2_frames(self.proc, [pil_img], self.max_pixels)
        out = self.ip(images=[pil_img], return_tensors="pt")
        return out["pixel_values"], out["image_grid_thw"]

    def _cache(self):
        tcfg = self.text_model.config
        if self.arch == "qwen3_5":
            from transformers.models.qwen3_5 import modeling_qwen3_5 as hf35
            return hf35.Qwen3_5DynamicCache(config=tcfg)
        from transformers import DynamicCache
        return DynamicCache(config=tcfg)

    # ---- low level ----
    def _embed(self, ids_t):
        emb = self.embed(ids_t)
        lo = self.layout.state_lo
        m = (ids_t >= lo) & (ids_t <= lo + 2)
        if bool(m.any()):
            emb = emb.clone()
            emb[m] = self.head.weight[(ids_t[m] - lo)].to(emb.dtype)
        return emb

    def _run(self, ids, grid=None, pixel_values=None, cam_idx=None, want_geometry=False, video=False):
        """Run one chunk through the LLM with the cache. Returns (out, h, img_lo, img_hi, vis_feats).
        video: the chunk's frame is a rep2 video (pixel_values_videos / video_grid_thw, <|video_pad|>)."""
        torch = self.torch
        m = self.m
        ids_t = torch.tensor([ids], dtype=torch.long)
        L = len(ids)
        pad = self.ids["vid"] if video else self.ids["img"]
        feat_fn = m.model.get_video_features if video else m.model.get_image_features
        if grid is not None:
            pos3, _ = (m.model.get_rope_index(ids_t, video_grid_thw=grid) if video
                       else m.model.get_rope_index(ids_t, image_grid_thw=grid))
        else:
            pos3 = torch.arange(L).view(1, 1, L).expand(3, 1, L)
        span = int(pos3.max().item()) + 1
        ids_d = ids_t.to(self.dev)
        emb = self._embed(ids_d)
        img_lo = img_hi = None
        vis_feats = None
        gsc = None
        if grid is not None:
            pv = pixel_values.to(self.dev, m.model.visual.dtype, non_blocking=True)
            with (self.gcs.frame(grid.to(self.dev)) if self.gcs is not None else contextlib.nullcontext()) as gsc:
                if self.vit_taps is not None:
                    from model.qwen35.modeling_qwen35_uspace import _VitBlockCapture
                    with _VitBlockCapture(m.model.visual, self.vit_taps.layers) as cap:
                        vis = feat_fn(pv, grid.to(self.dev), return_dict=True)
                    vis_feats = [self.vit_taps.merge(i, h) for i, h in enumerate(cap.result())] if want_geometry else None
                else:
                    vis = feat_fn(pv, grid.to(self.dev), return_dict=True)
                    vis_feats = getattr(vis, "deepstack_features", None)       # Qwen3-VL DeepStack
            img_emb = torch.cat(list(vis.pooler_output), dim=0)
            img_mask = ids_d == pad
            emb = emb.masked_scatter(img_mask.unsqueeze(-1).expand_as(emb), img_emb.to(emb.dtype))
            img_lo = ids.index(pad)
            img_hi = img_lo + int(img_mask.sum())
        if cam_idx is not None:
            emb[0, cam_idx] = m.camera_tokens[0 if self.t == 0 else 1].to(emb.dtype)
        if self.gcs is not None and grid is not None:
            if cam_idx is None:
                raise RuntimeError("stream GC: a frame chunk without its <camera> row")
            emb = self.gcs.inject(emb, cam_idx, gsc)
        pos3 = pos3.to(self.dev) + self.next_pos
        cache_position = torch.arange(self.n_tok, self.n_tok + L, device=self.dev)
        pos4 = torch.cat([cache_position.view(1, 1, L), pos3], dim=0)
        kw = {}
        if self.arch == "qwen3_5":
            need_llm_taps = want_geometry and (self.vit_taps is None or self.vit_taps.fuse == "gated")
            if need_llm_taps:
                kw = {"tap_layers": list(self.cfg.dpt_tap_layers), "tap_norm": getattr(self.cfg, "dpt_tap_norm", "final")}
        elif grid is not None:
            kw = {"visual_pos_masks": ids_d == pad, "deepstack_visual_embeds": vis_feats}
        out = self.lm(input_ids=None, inputs_embeds=emb, position_ids=pos4, attention_mask=None,
                      past_key_values=self.cache, use_cache=True, cache_position=cache_position, **kw)
        self.n_tok += L
        self.next_pos += span
        if self.ids_log is not None:
            self.ids_log.extend(ids)
        return out, out.last_hidden_state, img_lo, img_hi, vis_feats

    def _geometry(self, out, h, lo, hi, vis_feats, grid, cam_idx):
        torch = self.torch
        m, cfg = self.m, self.cfg
        t = self.t
        if self.vit_taps is not None:
            llm = [x[0, lo:hi] for x in out.tap_hidden_states] if self.vit_taps.fuse == "gated" else [None] * 3
            feats = [self.vit_taps.combine(i, f, l) for i, (f, l) in enumerate(zip(vis_feats, llm))]
        elif self.arch == "qwen3_5":
            feats = [x[0, lo:hi] for x in out.tap_hidden_states]
        else:
            feats = list(vis_feats)
        feats = feats + [h[0, lo:hi]]
        ph, pw = int(grid[0, 1]) // self.merge, int(grid[0, 2]) // self.merge
        depth = m.depth_head([f.unsqueeze(0) for f in feats], ph, pw,
                             output_size=(ph * self.eff_patch, pw * self.eff_patch)).squeeze(0)
        from model.modeling_qwen3_vl import _module_dtype
        with torch.autocast(device_type=self.dev.type, enabled=False):
            cs = h[0, cam_idx].float()
            p = m.camera_projector(cs.to(_module_dtype(m.camera_projector)))
            self.cam_feats.append(p)
            x = torch.stack(self.cam_feats, 0)[None, :, None, :]
            pe = m.camera_head([x.float().to(_module_dtype(m.camera_head))],
                               num_iterations=getattr(cfg, "rec_camera_num_iterations", 4))
            cam9 = pe[-1][0, -1]
            log_s = None
            sh = getattr(m, "camera_scale_head", None)
            if sh is not None:
                log_s = sh(p.float().to(_module_dtype(sh))[None, None]).reshape(()).float()
        res = {"t": t, "cam9": cam9, "log_s": log_s, "depth": depth}
        if self.metric and log_s is not None:
            s = log_s.clamp(-10.0, 10.0).exp()
            if t == 0:
                from eval_scene_recon import gtfree_sig_hat
                self.sig_hat, self.sig_info = gtfree_sig_hat(
                    depth.float(), getattr(cfg, "anchor_stat", "median"),
                    cap=getattr(cfg, "anchor_max_range_m", None), s0=float(s), fov=cam9[7:9].float().tolist(),
                    raynorm=None)
            res.update(s=s, sig_hat=self.sig_hat, t_metric=cam9[:3].float() * s)
            if self.sig_hat is not None:
                res["depth_metric"] = depth.float() / self.sig_hat * s
        return res

    # ---- public ----
    def reset_plain(self):
        """New stream in the plain bench layout (no system prompt / turns)."""
        torch = self.torch
        self.cache = self._cache()
        self.t = 0
        self.n_tok = 0
        self.next_pos = 0
        self.cam_feats = []
        self.sig_hat = None
        self.sig_info = None
        self.n_frames = 0
        self._last_h = None
        if self.gcs is not None:
            self.gcs.reset()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def reset(self, system_extra=None):
        self.reset_plain()
        with self.torch.no_grad():
            self._run(self.layout.system_ids(system_extra))

    def _frame(self, ids, pv, grid, video=False):
        cam_idx = len(ids) - 1 - ids[::-1].index(self.layout.cam)
        out, h, lo, hi, vf = self._run(ids, grid, pv, cam_idx=cam_idx, want_geometry=self.geometry, video=video)
        geom = self._geometry(out, h, lo, hi, vf, grid, cam_idx) if self.geometry else None
        return h, geom

    def observe_plain(self, pil_img):
        """One frame in the plain bench layout (= IncrementalUspace.step): returns the geometry dict."""
        pv, grid = self.preprocess(pil_img, rep2=self.geom_rep2)
        grid = grid.cpu()
        n_img = int(grid[0].prod().item()) // (self.merge ** 2)
        ids = (self.prefix_ids if self.t == 0 else []) + self.layout_plain.frame_block(n_img, float(self.t))
        with self.torch.no_grad():
            _, geom = self._frame(ids, pv, grid, video=self.geom_rep2)
        self.t += 1
        self.n_frames += 1
        return geom

    def observe(self, pil_img, t=None, question=None):
        """Feed one frame (+ an optional question asked at this frame). Returns the decision (not committed)."""
        torch = self.torch
        pv, grid = self.preprocess(pil_img, rep2=self.stream_rep2)
        grid = grid.cpu()
        n_img = int(grid[0].prod().item()) // (self.merge ** 2)
        ids = self.layout.user_turn(n_img, t, question, k=self.t)
        with torch.no_grad():
            h, geom = self._frame(ids, pv, grid, video=self.stream_rep2)
            probs = torch.softmax(self.head.logits(h[0, -1]), -1).float().cpu()
            self._last_h = h[:, -1:]
        self.t += 1
        self.n_frames += 1
        return {"state": int(probs.argmax()), "probs": probs.tolist(), "geom": geom}

    def commit(self, state, max_new_tokens=None, force_answer=None):
        """Append the state token; for Response decode the answer greedily (or teacher-force `force_answer`:
        the per-token log-probs of the forced answer are kept in self.last_forced_logp). Returns the text."""
        torch = self.torch
        lay = self.layout
        sid = lay.state_ids[state]
        with torch.no_grad():
            if state != RESPONSE:
                if self.no_state_answer:
                    # zero-shot reference: an empty non-thinking assistant reply, no (untrained) state token
                    self._run(list(self.answer_prefix) + lay.after_state)
                else:
                    self._run([sid] + lay.after_state)
                return None
            if self.no_state_answer:
                h = self._last_h
                if self.answer_prefix:
                    _, h, *_ = self._run(list(self.answer_prefix))
            else:
                _, h, *_ = self._run([sid])
            out_ids = []
            forced = None if force_answer is None else lay.enc(force_answer) + [lay.im_end]
            self.last_forced_logp = []
            for i in range(len(forced) if forced is not None else int(max_new_tokens or self.max_new_tokens)):
                logits = self.lm_head(h[0, -1:]).float()
                nxt = int(logits.argmax(-1).item()) if forced is None else forced[i]
                if forced is not None:
                    self.last_forced_logp.append(float(torch.log_softmax(logits, -1)[0, nxt]))
                out_ids.append(nxt)
                if nxt == lay.im_end:
                    break
                _, h, *_ = self._run([nxt])
            # the last predicted token (normally <|im_end|>) has not been fed yet: close the turn as in training
            self._run([lay.im_end] + lay.nl)
        text = self.proc.tokenizer.decode([x for x in out_ids if x != lay.im_end], skip_special_tokens=False)
        return text.strip()

    # ---- cache fork (shared prefix across questions of one video) ----
    def snapshot(self):
        return {"cache": copy.deepcopy(self.cache), "t": self.t, "n_tok": self.n_tok, "next_pos": self.next_pos,
                "cam_feats": list(self.cam_feats), "sig_hat": self.sig_hat, "sig_info": self.sig_info,
                "n_frames": self.n_frames, "gcs": None if self.gcs is None else self.gcs.snapshot()}

    def restore(self, snap):
        self.cache = copy.deepcopy(snap["cache"])
        for k in ("t", "n_tok", "next_pos", "sig_hat", "sig_info", "n_frames"):
            setattr(self, k, snap[k])
        self.cam_feats = list(snap["cam_feats"])
        if self.gcs is not None:
            self.gcs.restore(snap["gcs"])


def load_model(ckpt, code_root=None, attn_impl=None, device="cuda", merge_lora=None):
    """(processor, model, info) as the benchmark dumpers load it (eval_scene_recon.load_model: LoRA unmerged + fp32
    heads for master_fp32 ckpts), Qwen3.5 through the run_qwen35-style class swap incl. the optional ViT DPT taps.
    device / merge_lora are passed to eval_scene_recon.load_model (defaults = the evaluation setting)."""
    root = II.setup_code_root(code_root or os.environ.get("USPACE_SEM_CODE_ROOT") or DEFAULT_CODE_ROOT)
    ck = II._ckpt_config(ckpt)
    arch = ck.get("base_arch") or "qwen3_vl"
    if attn_impl:
        os.environ["USPACE_ATTN_IMPL"] = attn_impl
    os.environ.setdefault("SCENE_RECON_IMAGE_RESAMPLE", "bicubic")
    os.environ.setdefault("SCENE_RECON_DEPTH_INTERP", "bilinear")
    if arch == "qwen3_5":
        os.environ["USPACE_BASE_ARCH"] = "qwen3_5"
        os.environ.setdefault("USPACE_BASE_CKPT", ck.get("base_ckpt") or II.QWEN35_BASE)
        import model as model_pkg
        from model.qwen35 import UspaceQwen35ForConditionalGeneration, fast_kernel_status
        taps = list(ck.get("dpt_tap_layers") or []) or None
        tap_norm = ck.get("dpt_tap_norm")
        dpt_taps = ck.get("dpt_taps") or "llm"
        dpt_fuse = ck.get("dpt_llm_fuse") or "none"
        vit_layers = list(ck.get("dpt_vit_layers") or []) or None
        # GeoContext (absent = off): on the config before load_model builds the camera head, whose assignment
        # attaches camera_head.geo_context (strict load with it), as scene_recon/run_qwen35.py
        geo_ctx = ck.get("geo_context") or None

        class UspaceQwen35Eval(UspaceQwen35ForConditionalGeneration):
            @classmethod
            def from_pretrained(cls, *a, **k):
                m = super().from_pretrained(*a, **k)
                if taps:
                    m.config.dpt_tap_layers = taps
                if tap_norm:
                    m.config.dpt_tap_norm = tap_norm
                if dpt_taps != "llm":
                    m.setup_dpt_taps(dpt_taps, dpt_fuse, merger_init=None,
                                     log=lambda msg: print(f"[sem-load] {msg.strip()}", flush=True),
                                     **({"vit_layers": vit_layers} if vit_layers else {}))
                if geo_ctx:
                    m.config.geo_context = dict(geo_ctx)
                print(f"[sem-load] Qwen3.5 | DPT {dpt_taps}/{dpt_fuse} taps {m.config.dpt_tap_layers} | "
                      f"kernels {fast_kernel_status()}", flush=True)
                return m

        UspaceQwen35Eval.__name__ = "UspaceQwen35ForConditionalGeneration"
        model_pkg.Qwen3VLForConditionalGeneration = UspaceQwen35Eval
    from eval_scene_recon import load_model as _load
    proc, model, _ = _load(ckpt, device=device, merge_lora=merge_lora)
    if ck.get("vit_train") and not (getattr(model, "uspace_load", None) or {}).get("vit_train"):
        raise SystemExit(f"{ckpt}: trained-ViT checkpoint (vit_train), but the loader of code root {root} does not load "
                         f"the ViT file (USPACE_SEM_CODE_ROOT / code_root)")
    if ck.get("geo_context") and getattr(getattr(model, "camera_head", None), "geo_context", None) is None:
        raise SystemExit(f"{ckpt}: GeoContext checkpoint (geo_context), but the loader of code root {root} did not "
                         f"attach it (USPACE_SEM_CODE_ROOT / code_root)")
    info = {"arch": arch, "code_root": root, "attn_impl": model.config._attn_implementation,
            "load": getattr(model, "uspace_load", None), "ckpt": os.path.abspath(ckpt),
            "dpt_taps": ck.get("dpt_taps") or "llm", "dpt_llm_fuse": ck.get("dpt_llm_fuse") or "none",
            "geo_context": ck.get("geo_context") or None}
    return proc, model, info


def load_streaming(ckpt, code_root=None, attn_impl=None, init_state="file", device="cuda", merge_lora=None, **kw):
    """ckpt = .../step_N/camera_head.pt; the state head is read from sem_state.pt next to it.
    init_state="words": zero-shot reference (state head from the word embeddings, answers decoded without a
    state token after Qwen3.5's non-thinking prefix). device / merge_lora: see load_model."""
    if init_state == "words":
        kw.setdefault("no_state_answer", True)
    proc, model, info = load_model(ckpt, code_root=code_root, attn_impl=attn_impl, device=device,
                                   merge_lora=merge_lora)
    sem = os.path.join(os.path.dirname(os.path.abspath(ckpt)), "sem_state.pt")
    use = sem if (os.path.isfile(sem) and init_state == "file") else None
    eng = StreamingUspace(model, proc, sem_state=use, init_state=init_state, **kw)
    info["sem_state"] = use
    return eng, info
