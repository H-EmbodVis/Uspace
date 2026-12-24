"""State head, model hooks and the semantic loss (Streamo-style focal state CE + LM CE on answers)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layout import STATE_INIT_WORDS


class StateHead(nn.Module):
    """3 x H matrix: input embedding of the 3 state tokens AND their output rows (tied, like Qwen's lm_head).
    At a decision position the state distribution is softmax(h W^T) over the 3 states only."""

    def __init__(self, hidden_size, n_states=3):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(n_states, hidden_size, dtype=torch.float32))

    @torch.no_grad()
    def init_from_words(self, embed_weight, tokenizer, words=STATE_INIT_WORDS):
        rows = []
        for w in words:
            ids = tokenizer.encode(w, add_special_tokens=False)
            rows.append(embed_weight[ids].float().mean(0))
        self.weight.copy_(torch.stack(rows).to(self.weight.device))

    def logits(self, h):
        return h.float() @ self.weight.float().t()


def find_input_embedding(core):
    emb = core.get_input_embeddings()
    if not isinstance(emb, nn.Embedding):
        raise RuntimeError(f"unexpected input embedding module {type(emb)}")
    return emb


class SemanticHooks:
    """Forward hooks on the wrapped model (no model file is edited):
      * input embedding: rows of the 3 reserved state ids -> StateHead.weight (gradient flows to it);
      * backbone (core.model): keeps the final-normed last hidden state (B, L, H) of the latest forward.
    """

    def __init__(self, core, state_head, state_ids):
        self.core = core
        self.state_head = state_head
        self.lo = int(min(state_ids))
        self.hi = int(max(state_ids))
        self.hidden = None
        self.enabled = True
        self._h = [find_input_embedding(core).register_forward_hook(self._embed_hook),
                   core.model.register_forward_hook(self._hidden_hook)]

    def _embed_hook(self, module, inputs, output):
        if not self.enabled:
            return output
        ids = inputs[0] if inputs else None
        if ids is None or not torch.is_tensor(ids):
            return output
        m = (ids >= self.lo) & (ids <= self.hi)
        if not bool(m.any()):
            return output
        out = output.clone()
        w = self.state_head.weight
        out[m] = w[(ids[m] - self.lo)].to(out.dtype)
        return out

    def _hidden_hook(self, module, inputs, output):
        h = output[0] if isinstance(output, (tuple, list)) else getattr(output, "last_hidden_state", None)
        if h is None:
            h = output[0]
        self.hidden = h

    def remove(self):
        for h in self._h:
            h.remove()


def focal_state_loss(logits, tgt, gamma=2.0, alpha="dynamic"):
    """Streamo: CE * alpha_k * (1 - p_t)^gamma; alpha_k = (sum_j n_j / n_k) / |S| over the states present."""
    logp = F.log_softmax(logits.float(), dim=-1)
    lp_t = logp.gather(1, tgt[:, None]).squeeze(1)
    p_t = lp_t.exp()
    w = (1.0 - p_t).clamp_min(0.0) ** gamma if gamma > 0 else torch.ones_like(p_t)
    if alpha == "dynamic":
        cnt = torch.bincount(tgt, minlength=logits.shape[-1]).float()
        present = (cnt > 0).sum().clamp_min(1)
        a = torch.where(cnt > 0, cnt.sum() / cnt.clamp_min(1) / present, torch.zeros_like(cnt))
        w = w * a[tgt]
    return -(w * lp_t)


def semantic_loss(core, hooks, sem, cfg, device):
    """Returns (loss, stats dict {key: (value, count)}). sem: the collator's `sem` dict (tensors on device)."""
    h = hooks.hidden
    if h is None:
        raise RuntimeError("semantic loss: no hidden state captured (hook not called?)")
    h0 = h[0]
    st = {}
    terms = []
    n_tot = 0
    dpos, dtgt = sem["dec_pos"].to(device), sem["dec_tgt"].to(device)
    if dpos.numel():
        hd = h0[dpos]
        lg = hooks.state_head.logits(hd)
        fl = focal_state_loss(lg, dtgt, gamma=float(cfg.get("focal_gamma", 2.0)),
                              alpha=cfg.get("focal_alpha", "dynamic"))
        terms.append(float(cfg.get("w_state", 1.0)) * fl.sum())
        n_tot += dpos.numel()
        with torch.no_grad():
            ce = F.cross_entropy(lg.float(), dtgt, reduction="mean")
            pred = lg.argmax(-1)
            st["stat/sem_state_ce"] = (float(ce), 1)
            for k, nm in enumerate(("sil", "stb", "rsp")):
                m = dtgt == k
                if bool(m.any()):
                    st[f"stat/sem_acc_{nm}"] = (float((pred[m] == k).float().sum()), int(m.sum()))
                mp = pred == k
                if bool(mp.any()) and k > 0:
                    st[f"stat/sem_prec_{nm}"] = (float((dtgt[mp] == k).float().sum()), int(mp.sum()))
    apos, atgt = sem["ans_pos"].to(device), sem["ans_tgt"].to(device)
    if apos.numel():
        lm = core.lm_head(h0[apos].to(core.lm_head.weight.dtype)).float()
        ce = F.cross_entropy(lm, atgt, reduction="none")
        terms.append(float(cfg.get("w_answer", 1.0)) * ce.sum())
        n_tot += apos.numel()
        st["stat/sem_ans_ce"] = (float(ce.detach().mean()), 1)
        st["stat/sem_ans_tokacc"] = (float((lm.argmax(-1) == atgt).float().sum()), int(apos.numel()))
    loss = (sum(terms) / max(n_tot, 1)) if terms else None
    return loss, st
