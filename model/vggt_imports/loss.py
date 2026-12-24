# Minimal camera-only loss, trimmed from cambrian-p-main/vggt/vggt/loss/loss.py.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# Adapted for Uspace under CC BY-NC 4.0. See LICENSE.txt in this directory.
#
# Drops sim3 alignment, trajectory balance, and the in-loss accuracy-metric collection
# (those are upstream features used for non-metric / multi-dataset experiments;
# DepthVLM trains on metric data so they're unnecessary here).
#
# v10 additions. Every new kwarg defaults to the legacy
# behaviour, so existing call sites (and the dormant distillation caller) compute
# exactly the same loss:
#   - quat_sign_invariant: per-frame rotation term min(|q̂-q|, |q̂+q|) (q and -q are
#     the same rotation; the GT is standardised to w>=0, which flips discontinuously
#     near 180 deg — matters for Co3D full orbits / BlendedMVS).
#   - t_valid_mask: drops the absolute-translation term for samples whose geometry
#     normalisation fell back to a placeholder scale (geom_ok=False).
#   - pairwise relative-pose terms over frame pairs, per refinement stage with the
#     same gamma weighting: geodesic relative-rotation error (atan2 form, finite
#     gradients at 0 and 180 deg) and a weighted relative translation-direction
#     error. Repeated frames (same source frame id, e.g. pad_short copies) never pair.
#     New terms are sanitised (where/nan_to_num), never routed through
#     check_and_fix_inf_nan (which raises and kills the run).

import math
from typing import List, Optional, Sequence, Union

import torch
import torch.nn.functional as F

from .pose_enc import extri_intri_to_pose_encoding
from .rotation import quat_to_mat
from ._general import check_and_fix_inf_nan


# Frames whose RAW predicted quaternion norm is below this are excluded from the
# pairwise terms: normalising a near-zero quaternion gives an arbitrary rotation.
REL_QUAT_MIN_NORM = 0.1


def compute_camera_loss(
    pred_pose_enc_list: List[torch.Tensor],
    gt_pose_encoding: torch.Tensor,
    valid_frame_mask: Optional[torch.Tensor] = None,
    loss_type: str = "l1",
    gamma: float = 0.6,
    weight_trans: float = 1.0,
    weight_rot: float = 1.0,
    weight_focal: float = 0.5,
    components: str = "all",  # one of: 'all', 'translation', 'rotation', 'focal'
    # ----- v10 additions (defaults = legacy loss, bit-identical) -----
    quat_sign_invariant: bool = False,
    w_rel_rot: float = 0.0,
    w_rel_tdir: float = 0.0,
    frame_ids: Optional[Union[torch.Tensor, Sequence]] = None,
    pair_valid_extra: Optional[torch.Tensor] = None,
    rel_tdir_min_baseline: float = 0.05,
    rel_tdir_tau: float = 0.1,
    rel_tdir_pred_min_norm: float = 0.05,
    t_valid_mask: Optional[torch.Tensor] = None,
):
    """
    Compute the per-iteration weighted camera loss across all refinement stages.

    Args:
        pred_pose_enc_list: list of (B, S, 9) — output of CameraHead.forward
            (one entry per iterative refinement stage).
        gt_pose_encoding: (B, S, 9) pre-encoded GT.
            Build via `extri_intri_to_pose_encoding(extrinsics, intrinsics, image_hw)`
            on the data side and pad to S = pred_pose_enc.shape[1].
        valid_frame_mask: (B, S) bool. None = all frames valid. Use this to
            mask out (a) per-sample frames beyond GT length, and (b) entire
            samples where camera GT is missing.
        loss_type: "l1" or "l2".
        gamma: per-stage weighting (later stages weight 1.0, earlier discounted).
        weight_*: combine weights for translation / rotation / focal-length.
        components: which components to backprop on ('all' includes T, R, FoV).
        quat_sign_invariant: rotation term per frame = min(|q̂-q|, |q̂+q|) (L1 /4, so
            its scale matches the legacy per-element mean).
        w_rel_rot / w_rel_tdir: weights of the pairwise relative-rotation geodesic
            and relative translation-direction terms (added to the objective).
            The pair terms are also computed (detached, logging only) when their
            weight is 0 but `frame_ids` is given; with neither, nothing changes.
        frame_ids: per-sample source frame indices in fed order — a list of (N_b,)
            tensors/lists or a padded (B, S) LongTensor. Only the first occurrence
            of an id forms pairs (padded duplicates never pair). None = all distinct.
        pair_valid_extra: (B,) bool, samples allowed in the direction term
            (geom_ok: the min-baseline threshold is in normalised units).
        rel_tdir_min_baseline / rel_tdir_tau / rel_tdir_pred_min_norm: direction-term
            pair filter |t_ij_gt| >= min_baseline, weight min(1, |t_ij_gt|/tau), and
            the clamp on |t̂_ij| that bounds the gradient by 1/pred_min_norm.
        t_valid_mask: (B,) bool; False drops that sample from the ABSOLUTE
            translation term (rotation / FoV / pairwise-rotation terms stay).

    Returns:
        Dict with:
          - 'objective': weighted scalar tensor (the value to backprop)
          - 'loss_T', 'loss_R', 'loss_FL': per-component scalar tensors
            ('loss_T' is None when t_valid_mask removes every frame)
          - 'loss_relR', 'loss_relT': pairwise terms, or None (no valid pair /
            not requested); detached when their weight is 0
          - 'counts': {'T', 'R', 'relR', 'relT'} valid frame / pair counts (ints;
            pair counts are those of the final refinement stage)
    """
    n_stages = len(pred_pose_enc_list)
    B, S = pred_pose_enc_list[0].shape[:2]
    device = pred_pose_enc_list[0].device

    if valid_frame_mask is None:
        valid_frame_mask = torch.ones(B, S, dtype=torch.bool, device=device)
    assert gt_pose_encoding.shape == (B, S, 9), (
        f"gt_pose_encoding shape {tuple(gt_pose_encoding.shape)} != ({B}, {S}, 9). "
        "Caller must pre-pad GT to match the prediction's S dimension."
    )

    use_translation = components in ("all", "translation")
    use_rotation = components in ("all", "rotation")
    use_focal = components in ("all", "focal")

    # Absolute-T frame mask (v10 geom_ok): whole samples drop out of the T term.
    t_frame_mask = None
    if t_valid_mask is not None:
        tv = torch.as_tensor(t_valid_mask, device=device).to(torch.bool).reshape(B)
        t_frame_mask = valid_frame_mask & tv[:, None]
    n_valid = int(valid_frame_mask.sum().item())
    n_T = n_valid if t_frame_mask is None else int(t_frame_mask.sum().item())

    # Pairwise relative-pose terms: requested by a weight, or for logging when the
    # caller ships frame ids. Legacy callers pass neither -> skipped entirely.
    want_rel = (w_rel_rot > 0) or (w_rel_tdir > 0) or (frame_ids is not None)
    pair_mask = tdir_valid = None
    if want_rel:
        fid = pad_frame_ids(frame_ids, B, S, device)
        pair_mask = build_rel_pair_mask(valid_frame_mask, fid)
        if pair_valid_extra is not None:
            tdir_valid = torch.as_tensor(pair_valid_extra, device=device).to(torch.bool).reshape(B)

    total_T = total_R = total_FL = 0.0
    total_relR = total_relT = 0.0
    got_relR = got_relT = False
    n_relR = n_relT = 0

    for stage_idx in range(n_stages):
        # Later stages get higher weight (gamma**0 = 1 for the final stage).
        stage_weight = gamma ** (n_stages - stage_idx - 1)
        pred_pose_stage = pred_pose_enc_list[stage_idx]

        if valid_frame_mask.sum() == 0:
            zero = (pred_pose_stage * 0).mean()
            loss_T_s = loss_R_s = loss_FL_s = zero
        else:
            loss_T_s, loss_R_s, loss_FL_s = camera_loss_single(
                pred_pose_stage[valid_frame_mask].clone(),
                gt_pose_encoding[valid_frame_mask].clone(),
                loss_type=loss_type,
                quat_sign_invariant=quat_sign_invariant,
                t_mask=None if t_frame_mask is None else t_frame_mask[valid_frame_mask],
            )

        if loss_T_s is not None:
            total_T = total_T + loss_T_s * stage_weight
        total_R = total_R + loss_R_s * stage_weight
        total_FL = total_FL + loss_FL_s * stage_weight

        if want_rel:
            relR_s, relT_s, n_relR, n_relT = relative_pose_losses(
                pred_pose_stage, gt_pose_encoding, pair_mask, tdir_valid=tdir_valid,
                min_baseline=rel_tdir_min_baseline, tau=rel_tdir_tau,
                pred_min_norm=rel_tdir_pred_min_norm,
            )
            if relR_s is not None:
                total_relR = total_relR + relR_s * stage_weight
                got_relR = True
            if relT_s is not None:
                total_relT = total_relT + relT_s * stage_weight
                got_relT = True

    T_supervised = t_frame_mask is None or n_T > 0
    if use_translation:
        avg_T = total_T / n_stages if T_supervised else None
    else:
        avg_T = 0.0
    avg_R = total_R / n_stages if use_rotation else 0.0
    avg_FL = total_FL / n_stages if use_focal else 0.0

    if avg_T is None:
        objective = avg_R * weight_rot + avg_FL * weight_focal
    else:
        objective = (
            avg_T * weight_trans
            + avg_R * weight_rot
            + avg_FL * weight_focal
        )

    # Stages without a valid pair contribute 0 (same /n_stages normaliser).
    loss_relR = total_relR / n_stages if got_relR else None
    loss_relT = total_relT / n_stages if got_relT else None
    if loss_relR is not None:
        if w_rel_rot > 0:
            objective = objective + w_rel_rot * loss_relR
        else:
            loss_relR = loss_relR.detach()  # logging only
    if loss_relT is not None:
        if w_rel_tdir > 0:
            objective = objective + w_rel_tdir * loss_relT
        else:
            loss_relT = loss_relT.detach()  # logging only

    return {
        "objective": objective,
        "loss_T": avg_T,
        "loss_R": avg_R,
        "loss_FL": avg_FL,
        "loss_relR": loss_relR,
        "loss_relT": loss_relT,
        "counts": {
            "T": n_T if T_supervised else 0,
            "R": n_valid,
            "relR": n_relR if got_relR else 0,
            "relT": n_relT if got_relT else 0,
        },
    }


def camera_loss_single(pred_pose_enc, gt_pose_enc, loss_type: str = "l1",
                       quat_sign_invariant: bool = False, t_mask=None):
    """
    Computes translation, rotation, and focal loss for a batch of pose encodings.

    Note: upstream paper used smooth-l1 but VGGT authors found L1 most stable.

    v10: `quat_sign_invariant` scores each frame by min(|q̂-q|, |q̂+q|) (L1 divided
    by 4 so the mean matches the legacy per-element mean); `t_mask` (N,) bool keeps
    only those frames in the translation term, which is None if it keeps none.
    """
    if loss_type == "l1":
        loss_T = (pred_pose_enc[..., :3] - gt_pose_enc[..., :3]).abs()
        if quat_sign_invariant:
            q_hat, q = pred_pose_enc[..., 3:7], gt_pose_enc[..., 3:7]
            loss_R = torch.minimum((q_hat - q).abs().sum(dim=-1), (q_hat + q).abs().sum(dim=-1)) / 4.0
        else:
            loss_R = (pred_pose_enc[..., 3:7] - gt_pose_enc[..., 3:7]).abs()
        loss_FL = (pred_pose_enc[..., 7:] - gt_pose_enc[..., 7:]).abs()
    elif loss_type == "l2":
        loss_T = (pred_pose_enc[..., :3] - gt_pose_enc[..., :3]).norm(dim=-1, keepdim=True)
        if quat_sign_invariant:
            q_hat, q = pred_pose_enc[..., 3:7], gt_pose_enc[..., 3:7]
            loss_R = torch.minimum((q_hat - q).norm(dim=-1), (q_hat + q).norm(dim=-1))
        else:
            loss_R = (pred_pose_enc[..., 3:7] - gt_pose_enc[..., 3:7]).norm(dim=-1)
        loss_FL = (pred_pose_enc[..., 7:] - gt_pose_enc[..., 7:]).norm(dim=-1)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

    if t_mask is not None:
        loss_T = loss_T[t_mask]

    loss_T = check_and_fix_inf_nan(loss_T, "loss_T")
    loss_R = check_and_fix_inf_nan(loss_R, "loss_R")
    loss_FL = check_and_fix_inf_nan(loss_FL, "loss_FL")

    # Clamp outlier translation loss to prevent instability, then average.
    loss_T = loss_T.clamp(max=100).mean() if loss_T.numel() > 0 else None
    loss_R = loss_R.mean()
    loss_FL = loss_FL.mean()

    return loss_T, loss_R, loss_FL


# ---------------------------------------------------------------------------
# v10 pairwise relative-pose terms
# ---------------------------------------------------------------------------


def pad_frame_ids(frame_ids, B: int, S: int, device) -> Optional[torch.Tensor]:
    """Normalise `frame_ids` (list of (N_b,) tensors / lists, or a (B, S') tensor)
    to a (B, S) LongTensor. Missing entries get distinct negative ids (-1-s), so
    they never collide with real ids (>= 0) or with each other."""
    if frame_ids is None:
        return None
    fid = -1 - torch.arange(S, device=device, dtype=torch.long).unsqueeze(0).repeat(B, 1)
    if torch.is_tensor(frame_ids) and frame_ids.dim() == 2:
        src = frame_ids.to(device=device, dtype=torch.long)
        n_b = min(B, src.shape[0])
        n_s = min(S, src.shape[1])
        fid[:n_b, :n_s] = src[:n_b, :n_s]
        return fid
    for b, f in enumerate(frame_ids):
        if b >= B:
            break
        if f is None:
            continue
        f = torch.as_tensor(f, device=device).to(torch.long).reshape(-1)[:S]
        fid[b, : f.numel()] = f
    return fid


def build_rel_pair_mask(valid_frame_mask: torch.Tensor,
                        frame_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
    """(B, S) valid frames + optional (B, S) frame ids -> (B, S, S) bool mask of the
    admissible pairs i<j. A frame whose id already appeared at an EARLIER valid
    position (a pad_short copy / repeated frame) is dropped, so pairs satisfy
    frame_id_i != frame_id_j and every unordered pair of distinct source frames is
    counted once."""
    B, S = valid_frame_mask.shape
    device = valid_frame_mask.device
    keep = valid_frame_mask.to(torch.bool)
    if frame_ids is not None:
        same = frame_ids[:, :, None] == frame_ids[:, None, :]                  # (B, S, S)
        earlier = torch.ones(S, S, dtype=torch.bool, device=device).tril(-1)  # [i, j]: j < i
        repeat = (same & earlier[None] & keep[:, None, :]).any(dim=-1)        # (B, S)
        keep = keep & ~repeat
    upper = torch.ones(S, S, dtype=torch.bool, device=device).triu(1)
    return keep[:, :, None] & keep[:, None, :] & upper[None]


def rotation_angle(R: torch.Tensor) -> torch.Tensor:
    """Geodesic angle (rad, in [0, pi]) of rotation matrices (..., 3, 3) in the atan2
    form theta = atan2(sqrt(|v|^2 + 1e-12), (tr(R) - 1) / 2), v = vee((R - R^T)/2).
    Unlike acos(clamp(.)) its gradient stays finite at 0 and at 180 deg."""
    v = torch.stack(
        (R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]),
        dim=-1,
    ) * 0.5
    cos = (R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1.0) * 0.5
    sin = torch.sqrt((v * v).sum(dim=-1) + 1e-12)
    return torch.atan2(sin, cos)


def relative_pose_losses(
    pred: torch.Tensor,
    gt: torch.Tensor,
    pair_mask: torch.Tensor,
    tdir_valid: Optional[torch.Tensor] = None,
    min_baseline: float = 0.05,
    tau: float = 0.1,
    pred_min_norm: float = 0.05,
):
    """Pairwise relative-pose losses for ONE refinement stage.

    pred, gt: (B, S, 9) absT_quaR_FoV encodings (world->cam, frame 0 = anchor;
        T in normalised units, quaternion xyzw). pair_mask: (B, S, S) bool (i<j).
    For each admissible pair: R_ij = R_j R_i^T, t_ij = t_j - R_ij t_i (pred and GT).
      relR = mean over pairs of the geodesic angle of R̂_ij R_ij^T;
      relT = sum w_ij (1 - cos(t̂_ij, t_ij)) / sum w_ij over pairs with
             |t_ij| >= min_baseline (and tdir_valid), w_ij = min(1, |t_ij|/tau),
             |t̂_ij| clamped >= pred_min_norm in the cosine denominator.
    Frames with a non-finite entry or |q_raw| < REL_QUAT_MIN_NORM are dropped.
    Returns (relR, relT, n_relR, n_relT); a loss is None when it has no pair.
    Never raises on non-finite values (sanitised with where / nan_to_num).
    """
    pred = pred.float()
    gt = gt.float()
    # Sanitise via `where` (its backward masks instead of multiplying, so a NaN
    # entry cannot leak NaN gradients); frames with any non-finite entry are dropped.
    pred_finite = torch.isfinite(pred)
    gt_finite = torch.isfinite(gt)
    pred = torch.where(pred_finite, pred, torch.zeros_like(pred))
    gt = torch.where(gt_finite, gt, torch.zeros_like(gt))

    q_raw = pred[..., 3:7]
    q_gt_raw = gt[..., 3:7]
    with torch.no_grad():
        frame_ok = (
            pred_finite.all(dim=-1) & gt_finite.all(dim=-1)
            & (q_raw.norm(dim=-1) >= REL_QUAT_MIN_NORM)
            & (q_gt_raw.norm(dim=-1) >= REL_QUAT_MIN_NORM)
        )
    pm = pair_mask & frame_ok[:, :, None] & frame_ok[:, None, :]
    if not bool(pm.any()):
        return None, None, 0, 0
    b_idx, i_idx, j_idx = pm.nonzero(as_tuple=True)

    # Normalised quaternions (dropped frames -> identity so nothing downstream is
    # ill-defined); R via the vendored quat_to_mat (xyzw).
    ident = q_raw.new_tensor([0.0, 0.0, 0.0, 1.0])
    q_hat = torch.where(frame_ok[..., None], F.normalize(q_raw, dim=-1, eps=1e-3), ident)
    q_gt = torch.where(frame_ok[..., None], F.normalize(q_gt_raw, dim=-1, eps=1e-3), ident)
    R_hat = quat_to_mat(q_hat)
    R_gt = quat_to_mat(q_gt)

    Ri_hat, Rj_hat = R_hat[b_idx, i_idx], R_hat[b_idx, j_idx]   # (P, 3, 3)
    Ri_gt, Rj_gt = R_gt[b_idx, i_idx], R_gt[b_idx, j_idx]
    Rij_hat = Rj_hat @ Ri_hat.transpose(-1, -2)
    Rij_gt = Rj_gt @ Ri_gt.transpose(-1, -2)

    # --- relative rotation: geodesic angle of R̂_ij R_ij^T ---
    theta = rotation_angle(Rij_hat @ Rij_gt.transpose(-1, -2))
    theta = torch.nan_to_num(theta, nan=0.0, posinf=math.pi, neginf=0.0)
    loss_relR = theta.mean()
    n_relR = int(theta.numel())

    # --- relative translation direction ---
    t_hat = pred[..., :3]
    t_gt = gt[..., :3]
    tij_hat = t_hat[b_idx, j_idx] - (Rij_hat @ t_hat[b_idx, i_idx].unsqueeze(-1)).squeeze(-1)
    tij_gt = t_gt[b_idx, j_idx] - (Rij_gt @ t_gt[b_idx, i_idx].unsqueeze(-1)).squeeze(-1)
    with torch.no_grad():
        n_gt = tij_gt.norm(dim=-1)
        keep = torch.isfinite(n_gt) & (n_gt >= min_baseline)
        if tdir_valid is not None:
            keep = keep & tdir_valid[b_idx]
    if not bool(keep.any()):
        return loss_relR, None, n_relR, 0
    w = (n_gt[keep] / tau).clamp(max=1.0)
    th = tij_hat[keep]
    tg = tij_gt[keep]
    # sqrt(.+eps): finite gradient at |t̂_ij| = 0; the clamp bounds the per-pair
    # gradient by w_ij / pred_min_norm (short/degenerate predicted baselines).
    n_hat = torch.sqrt((th * th).sum(dim=-1) + 1e-12).clamp_min(pred_min_norm)
    cos = (th * tg).sum(dim=-1) / (n_hat * n_gt[keep].clamp_min(1e-12))
    cos = torch.nan_to_num(cos, nan=1.0, posinf=1.0, neginf=-1.0)
    loss_relT = (w * (1.0 - cos)).sum() / w.sum()
    return loss_relR, loss_relT, n_relR, int(keep.sum().item())
