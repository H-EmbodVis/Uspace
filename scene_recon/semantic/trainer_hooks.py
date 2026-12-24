"""Glue between scene_recon/train_scene_recon.py and the semantic stream (active only with --semantic_cfg).

semantic_cfg (JSON):
  {"p_sem": 0.5, "p_geom_turn": 0.5, "max_frames": 32,
   "sources": [{"name": "s3d", "index": ".../s3d_train_noeval_v1.jsonl", "weight": 0.7},
               {"name": "ost", "index": ".../ost_train_noeval_v1.jsonl", "weight": 0.3}],
   "state_ids": [248316, 248317, 248318], "focal_gamma": 2.0, "focal_alpha": "dynamic",
   "w_state": 1.0, "w_answer": 1.0, "w_sem": 1.0,
   "init_lora_from": "<run>/checkpoints/step_N/lora_stepN",   # optional: LoRA warm start (heads: --init_from)
   "init_state_from": null}                                     # optional: sem_state.pt of an earlier run

Epoch mode (the language part is LLM-SFT style, one pass over a fixed shuffled corpus, no replacement within a
source, no repeats across ranks; geometry is sampled as before):
  "corpus": ".../language/corpus/<name>.jsonl"   # build_sem_corpus.py manifest; source weights unused
  "p_sem": 0.6        # language share of the samples -> geometry slots = n_sem * (1 - p_sem) / p_sem
  "geom_slots": N     # optional: explicit geometry slot count instead
Train with --steps 0 --epochs 1 (refused otherwise unless "allow_partial_epoch": true, for smoke tests).
Each rank appends one line per step to <output_dir>/sem_trace/rank<R>.tsv; audit_sem_epoch.py checks the pass.
"""
from __future__ import annotations

import hashlib
import json
import os

import torch
import torch.distributed as dist

from .layout import QWEN35_STATE_IDS, StreamLayout
from .loss import SemanticHooks, StateHead, find_input_embedding, semantic_loss

STATE_FILE = "sem_state.pt"


def load_cfg(path):
    cfg = json.load(open(path))
    cfg["_path"] = os.path.abspath(path)
    cfg["_sha256"] = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return cfg


def joint_depth_part(out, config):
    """Depth part of the model's geometry loss (model/modeling_qwen3_vl.py Step 5: depth_loss_weight * depth_loss
    + depth_loss_weight * dscale_w * depth_scale_reg_loss), None when the forward computed no depth term."""
    if out is None:
        raise ValueError("joint_geo w_geo_depth needs the model output (add_loss(..., out=out))")
    dl, reg = getattr(out, "depth_loss", None), getattr(out, "depth_scale_reg_loss", None)
    if dl is None and reg is None:
        return None
    dw = float(getattr(config, "depth_loss_weight", 1.0))
    part = 0.0
    if dl is not None:
        part = part + dw * dl
    if reg is not None:
        part = part + dw * float(getattr(config, "depth_scale_reg", 0.0) or 0.0) * reg
    return part


class SemanticTrainer:
    def __init__(self, cfg, core, processor, log):
        self.cfg = cfg
        self.core = core
        self.processor = processor
        self.log = log
        self.state_ids = tuple(cfg.get("state_ids") or QWEN35_STATE_IDS)
        tc = core.config
        self.layout = StreamLayout(processor.tokenizer, tc.camera_token_id, tc.image_token_id,
                                   tc.vision_start_token_id, tc.vision_end_token_id, state_ids=self.state_ids,
                                   video_token_id=getattr(tc, "video_token_id", None),
                                   rep2=bool(cfg.get("stream_rep2", False)))     # rep2 stream format
        vocab = int(getattr(tc, "text_config", tc).vocab_size)
        if max(self.state_ids) >= vocab or int(tc.camera_token_id) in self.state_ids:
            raise SystemExit(f"semantic: bad state ids {self.state_ids} (vocab {vocab}, camera {tc.camera_token_id})")
        self.hooks = None
        self.state_head = None
        self.seed = 0
        self.out_dir = None
        self._trace_fh = None
        self.joint = None           # semantic_cfg "joint_geo"

    # ---- model ----
    @classmethod
    def build(cls, args, model, processor, groups, device, log, load_lora_into, resume_dir=None):
        cfg = load_cfg(args.semantic_cfg)
        if args.batch_size != 1:
            raise SystemExit("--semantic_cfg needs --batch_size 1")
        self = cls(cfg, model, processor, log)
        self.seed = int(args.seed)
        self.out_dir = args.output_dir
        if cfg.get("corpus") and not cfg.get("allow_partial_epoch"):
            if int(args.steps) != 0 or float(args.epochs) != 1.0:
                raise SystemExit(f"semantic_cfg corpus (epoch mode): run exactly one pass with --steps 0 --epochs 1 "
                                 f"(got --steps {args.steps} --epochs {args.epochs})")
        hidden = int(getattr(model.config, "text_config", model.config).hidden_size)
        head = StateHead(hidden).to(device)
        emb = find_input_embedding(model)
        head.init_from_words(emb.weight.detach(), processor.tokenizer)
        src = None
        if resume_dir and os.path.isfile(os.path.join(resume_dir, STATE_FILE)):
            src = os.path.join(resume_dir, STATE_FILE)
        elif cfg.get("init_state_from"):
            src = cfg["init_state_from"]
        if src:
            sd = torch.load(src, map_location="cpu", weights_only=False)
            head.load_state_dict(sd["state_head"])
            log(f"  [semantic] state head restored from {src}")
        if cfg.get("offline_camera"):          # <camera> in offline items (semantic/offline_camera.py): the id goes
            cfg["_camera_token_id"] = int(model.config.camera_token_id)   # to the ckpt config for the evaluation
            log(f"  [offline_camera] offline items: <camera> ({cfg['_camera_token_id']}) after every <|vision_end|>; "
                f"the offline evaluation of this run's checkpoints inserts them the same way")
        if cfg.get("joint_geo"):               # joint geometry + language items (semantic/joint_geo.py)
            from .joint_geo import install_camera_mask
            install_camera_mask(log)
            self.joint = dict(cfg["joint_geo"])
            log(f"  [joint_geo] s3d items get geometry labels of their frames: lookup {self.joint.get('lookup')} | "
                f"min_valid_frames {self.joint.get('min_valid_frames', 2)} | w_geo {self.joint.get('w_geo', 1.0)}")
        model.sem_state_head = head            # submodule before DDP: DDP syncs its grads
        head.weight.requires_grad = True
        groups["heads"].append(head.weight)
        self.state_head = head
        self.hooks = SemanticHooks(model, head, self.state_ids)
        if cfg.get("init_lora_from") and not resume_dir:
            if not args.use_lora:
                raise SystemExit("semantic_cfg init_lora_from needs --use_lora")
            n = load_lora_into(model.model.language_model, cfg["init_lora_from"])
            log(f"  [semantic] LoRA warm start: {n} tensors from {cfg['init_lora_from']}")
        log(f"  [semantic] cfg {cfg['_path']} (sha {cfg['_sha256'][:12]}) | p_sem {cfg.get('p_sem', 0.5)} "
            f"p_geom_turn {cfg.get('p_geom_turn', 0.5)} max_frames {cfg.get('max_frames', 32)} | state ids "
            f"{self.state_ids} | sources " + ", ".join(f"{s['name']}:{s.get('weight')}" for s in cfg.get('sources', [])))
        return self

    # ---- data ----
    def wrap_data(self, ds, collator):
        from .data import MixedStreamCollator, MixedStreamDataset
        merge = int(self.core.config.vision_config.spatial_merge_size)
        cfg = dict(self.cfg)
        cfg["_base_ckpt"] = os.environ.get("USPACE_BASE_CKPT") or getattr(self.core.config, "_name_or_path", None)
        cfg["_world_size"] = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        cfg["_seed"] = self.seed
        mds = MixedStreamDataset(ds, cfg)
        self.log(f"  [semantic] mixed dataset: {len(mds)} items/epoch | " + ", ".join(
            f"{n} {len(ix)} streams" for n, ix, _ in mds.sources))
        if mds.corpus_info is not None:
            ci = mds.corpus_info
            self.cfg["_corpus"] = ci       # -> ckpt config "semantic" (cfg_record) and sem_state.pt
            self.log(f"  [semantic] EPOCH MODE corpus {ci['corpus']} (sha {ci['manifest_sha256'][:12]}): "
                     f"{ci['n_sem']} language records once each (" + ", ".join(
                         f"{k} {v}" for k, v in ci["per_source"].items()) + f") + {ci['n_geom']} geometry slots "
                     f"(pad {ci['geom_pad']}) | language share {ci['lang_share']:.4f} | world_size "
                     f"{ci['world_size']} -> {len(mds) // ci['world_size']} steps/epoch at batch 1")
        col = MixedStreamCollator(self.processor, collator, self.layout, merge=merge,
                                  stream_rep2=bool(self.cfg.get("stream_rep2", False)))
        if col.stream_rep2:
            self.log("  [semantic] stream_rep2: stream items / stream-turn geometry windows = per-frame one-temporal-"
                     "patch videos with their Qwen timestamps (semantic/stream_rep2.py)")
        if mds.sources and not self.cfg.get("skip_preflight"):
            try:
                mds.preflight(col, log=self.log)
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                raise SystemExit(f"[semantic] preflight failed: {type(e).__name__}: {e}")
        return mds, col

    # ---- step ----
    def begin_batch(self, batch):
        """Before the forward: the per-frame camera-loss mask of a joint item (the collator's camera_frame_valid, not a
        model input) -> joint_geo.CTX; None for every other batch."""
        fv = batch.pop("camera_frame_valid", None)
        if self.joint is not None:
            from .joint_geo import CTX
            CTX.frame_valid = fv

    def trace(self, step, tr):
        """Epoch mode: one line per optimizer step and rank (step, status, uid, source, geometry index, tries,
        error). A resume appends; audit_sem_epoch.py keeps the last line per (rank, step)."""
        if tr is None:
            return
        if self._trace_fh is None:
            rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
            d = os.path.join(self.out_dir, "sem_trace")
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, f"rank{rank:03d}.tsv")
            new = not os.path.isfile(path) or os.path.getsize(path) == 0
            self._trace_fh = open(path, "a", buffering=1)
            if new:
                self._trace_fh.write("#step\tstatus\tuid\tsrc\tgi\ttries\terr\n")
        err = str(tr.get("err", "")).replace("\t", " ").replace("\n", " ")
        self._trace_fh.write(f"{step}\t{tr['status']}\t{tr['uid']}\t{tr['src']}\t{tr['gi']}\t{tr.get('tries', 0)}"
                             f"\t{err}\n")

    def add_loss(self, loss, sem, acc, device, out=None):
        """loss = geometry loss of the forward (may be None); adds w_sem * semantic loss of this batch. out = the model
        output (joint_geo "w_geo_depth": the depth part of a joint item's geometry loss gets its own weight)."""
        # DDP (find_unused_parameters=True): a plain geometry batch has no state token, so the state head is
        # not in the forward graph and DDP marks it ready (zero grad) at the end of the forward. It must then
        # NOT be touched outside the forward (no zero anchor here: that fires its grad hook a second time).
        if sem is None:
            self.hooks.hidden = None
            acc.add("stat/sem_frac", 0.0)
            acc.add("stat/sem_offline_frac", 0.0)
            acc.add("stat/sem_geom_turn_frac", 0.0)
            if self.joint is not None:
                acc.add("stat/sem_joint_frac", 0.0)
            return loss
        if self.joint is not None:
            joint = bool(sem.get("joint"))
            acc.add("stat/sem_joint_frac", 1.0 if joint else 0.0)
            if joint:
                acc.add("stat/sem_joint_valid_frames", float(sem.get("joint_valid", 0)))
                if loss is not None:
                    w_geo = float(self.joint.get("w_geo", 1.0))
                    if "w_geo_depth" in self.joint:
                        # camera / pose terms x w_geo, depth terms x w_geo_depth. The
                        # model's total = depth_w * (depth + dscale_w * dscale_reg) + camera terms (linear), so
                        # w_geo * total + (w_geo_depth - w_geo) * depth part is exact.
                        dpart = joint_depth_part(out, self.core.config)
                        loss = w_geo * loss
                        if dpart is not None:
                            loss = loss + (float(self.joint["w_geo_depth"]) - w_geo) * dpart
                    else:
                        loss = w_geo * loss
        sl, st = semantic_loss(self.core, self.hooks, sem, self.cfg, device)
        self.hooks.hidden = None
        for k, (v, c) in st.items():
            acc.add(k, v, count=c)
        acc.add("stat/sem_frac", 1.0 if sem.get("kind") == "sem" else 0.0)
        acc.add("stat/sem_offline_frac", 1.0 if sem.get("kind") == "offline" else 0.0)
        acc.add("stat/sem_geom_turn_frac", 1.0 if sem.get("kind") == "geom_turn" else 0.0)
        if sl is not None:
            acc.add("stat/sem_loss", float(sl.detach()))
            if sem.get("kind") in ("sem", "offline"):
                acc.add(f"stat/sem_loss_{sem.get('source')}", float(sl.detach()))
            sl = float(self.cfg.get("w_sem", 1.0)) * sl
            return sl if loss is None else loss + sl
        return loss

    def log_line(self, m, merged_mean):
        keys = [("sem_loss", "L"), ("sem_loss_s3d", "s3d"), ("sem_loss_ost", "ost"), ("sem_loss_vsi", "vsi"),
                ("sem_loss_spar", "spar"), ("sem_loss_mindcube", "mc"), ("sem_state_ce", "stCE"),
                ("sem_ans_ce", "ansCE"), ("sem_ans_tokacc", "ansAcc"), ("sem_acc_sil", "accSil"),
                ("sem_acc_stb", "accStb"), ("sem_acc_rsp", "accRsp"), ("sem_prec_rsp", "precRsp"),
                ("sem_frac", "frac"), ("sem_offline_frac", "offFrac")]
        return "         sem " + " ".join(f"{s} {merged_mean(m, 'stat/' + k):.4f}" for k, s in keys)

    # ---- checkpoint ----
    def cfg_record(self):
        return {k: v for k, v in self.cfg.items()}

    def save(self, step_dir):
        torch.save({"state_head": self.state_head.state_dict(), "state_ids": list(self.state_ids),
                    "cfg": self.cfg_record(), "system_prompt": self.layout.system_prompt,
                    "timestamp_fmt": self.layout.timestamp_fmt}, os.path.join(step_dir, STATE_FILE))
