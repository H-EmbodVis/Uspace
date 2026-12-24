"""
Evaluation for the scene-reconstruction experiment (multi-frame camera pose +
dense metric depth on DepthVLM-4B).

WHY this script: training only logs aggregate losses; it cannot tell us whether
the camera head learned *rotation* (the identity-collapse failure mode) or how
good the metric depth is. This runs the trained heads on a held-out split and
reports the standard pose + depth metrics, BROKEN DOWN BY SOURCE so the indoor
rotation-rich set (MP3D) is scored separately from the driving sets (nuScenes /
Waymo) — that per-source split is the whole point of the joint experiment.

It reuses the exact inference plumbing proven in diag_pose.py (load heads, build
a deterministic SceneReconDataset window, single forward) and the same GT
normalization the dataset applies (anchor->frame0, scale by mean translation),
so PRED and GT live in the same frame and are directly comparable.

POSE metrics (per-frame, anchored to frame 0; MonST3R / VGGT / Cambrian-P style):
  - rot_err_deg   : geodesic angle between PRED and GT rotation matrices.
  - RRA@{5,15}    : Relative Rotation Accuracy — % of frames with rot_err < thresh.
  - trans_ang_deg : angle between PRED and GT translation DIRECTION (scale-free,
                    so it is meaningful even though absolute scale is normalized).
  - RTA@{5,15}    : Relative Translation Accuracy — % of frames with trans_ang < thresh.
  - ATE           : Absolute Trajectory Error of camera centers after a Sim3
                    (scale+R+t) align of the PRED trajectory onto GT.

DEPTH metrics (only where GT lidar/sensor depth > 0):
  - AbsRel, RMSE  : metric error (DepthVLM is a METRIC depth model -> no scaling).
  - delta1/2/3    : % pixels with max(p/g, g/p) < 1.25 / 1.25^2 / 1.25^3.
  Also reports the same after per-frame MEDIAN scale alignment ("*_si",
  scale-invariant) for reference, since a frozen-backbone warmup head can be
  off by a global scale even when the relative depth is right.

v10. The legacy tables above are computed exactly as
before on the fed window (old checkpoints under the legacy flags give identical
numbers). On top of them, per window and over UNIQUE frames (first occurrence of
every frame id, so a padded window scores like its unpadded version):
  - load_model restores every v10 config key (legacy defaults for old ckpts),
    builds the scale head with init_camera_scale_head, forces the causal camera
    trunk in anchor mode, refuses anchor + linear_pool, and the eval dataset AND
    collator get the checkpoint's anchor settings (geom_norm / anchor_stat /
    anchor_max_range_m / anchor_min_valid).
  - to_metric(out, batch, cfg, mode, normalizer): "causal" (primary) = per-frame
    s_t = exp(log_s[t]) (anchor + mlp_frame); "offline" = the last-frame s for all
    frames. Anchor: depth_norm = pred / sig_hat, metric depth = depth_norm * s,
    t_metric = t * s. sig_hat (the self-normalisation statistic of the predicted
    frame-0 depth): normalizer "gtfree" (default, deployable) = gtfree_sig_hat — the
    checkpoint's anchor statistic over the stride-2 grid of the PREDICTED frame-0
    depth (ray norms from the predicted FoV), with the metric cap applied once to the
    predicted metric distance (pred / sig * s_0); normalizer "oracle" = the same
    statistic over the collator's anchor_mask, which is built from GT (valid GT &
    stride-2 & GT distance < cap) and so is NOT available at inference. The checkpoint's
    anchor_selfnorm_mask says which one TRAINING used: "gt" (rev2: the oracle mask, so
    the deployable metric depth carries a normaliser mismatch training never saw) or
    "pred_grid" (the GT-free statistic: deployable output == training normaliser).
    Traj ckpts: depth = raw prediction (meters, both modes; no normalizer),
    t * camera_scale_pred only in "offline" (non-causal; labelled so).
  - depth families (frame-weighted): depth_metric_causal / depth_metric_offline
    (metric samples only, GT capped at 80 m, no alignment; anchor ckpts use the
    GT-free normalizer, so this is the deployable metric depth), the diagnostics
    depth_metric_{causal,offline}_oraclemask (anchor: the GT-mask normalizer; traj:
    identical to the primary rows, which use no normalizer), depth_norm (pred and GT
    each divided by their frame-0 anchor statistic over the GT anchor mask: a
    frame-0 evaluation alignment, not a deployable output), depth_si (per-frame
    median alignment). AbsRel / RMSE / d1. Anchor rows also carry sig_hat_gtfree,
    sig_hat_oracle and log_sig_ratio_gtfree_oracle (= log of their ratio).
  - trajectory / scale endpoints (per window): ATE_metric = Sim3 ATE x pose_scale
    (GT units), ATE_se3_m_{causal,offline} = SE(3)-aligned (no scale) ATE of the
    metric camera centres, abs_log_len_ratio_{causal,offline} = |log(pred / GT path
    length)|, scale_err_f0 = |log(s_hat_0 / sigma0)| (anchor: exp(log_s_0); traj:
    anchor statistic of the raw predicted frame-0 metric depth, evaluated on the same
    GT anchor-mask pixels as sigma0 — an evaluation mask on an unmodified
    prediction), scale_err_last /
    _f7 / _f15 / _f31 (anchor), traj_scale_err = |log(camera_scale_pred / traj
    scale)| (traj). Metric-only endpoints are NaN for non-metric samples.
  - rotation on TURNING frames (GT rotation to frame 0 > 5 deg): turn_RRA@5/15,
    turn_rot_deg_mean (pooled over frames); unique-frame rot_deg_med_u / RRA@*_u.
  - --identity_baseline: the identity-rotation predictor scored on the same windows.
  - per-source rows + a MACRO row (mean over sources) for every table.
  - --record_list: a frozen record list (jsonl of record_key + jsonl); --pad_short False: n = min(frames, total).
  - metric statistic: anchor ckpts use their own anchor_stat / anchor_max_range_m; traj
    ckpts use their config's (the v10 launcher writes the series' mean / 50 m into
    every arm) unless --traj_anchor_stat / --traj_anchor_cap override it (needed for
    pre-v10 ckpts: median / 80). The effective pair is report["metric_anchor"]; compare only runs with the same pair.
  - load (fidelity to training): checkpoints trained with --master_fp32 keep the LoRA
    adapter UNMERGED (base(x) + B(A(x)), as in training; merging into the bf16 base
    weights rounds most of a small delta away) and run the projector / camera head /
    scale head in fp32 with the checkpoint's fp32 weights. Legacy checkpoints merge
    and run bf16 heads as before (v9 parity). --merge_lora / --no_merge_lora and
    --heads_fp32 / --no_heads_fp32 override; report["load"] records the choice.

Usage (held-out splits per source — MP3D test / nuScenes official val / Waymo val):
  python eval_scene_recon.py \
      --ckpt   <run>/camera_head_final.pt \
      --jsonl  mp3d_scene_recon/scene_recon_test.jsonl,nuscenes_scene_recon_6cam/scene_recon_val.jsonl,waymo_scene_recon/scene_recon_validation.jsonl \
      --frames 8 --limit 200
  # v10 in-domain protocol (frozen held-out record list, no padding, identity rows):
  python eval_scene_recon.py --ckpt <run>/camera_head_final.pt --frames 32 --pad_short False \
      --record_list <record_list.jsonl> --identity_baseline
  # metrics are dumped to outputs/metric/<exp>/scene_recon_eval.json by default,
  # where <exp> is the ckpt's parent dir name,
  # so each experiment's numbers land in their own subdir (override via --out_json).
"""
import argparse
import hashlib
import inspect
import json
import math
import os
import sys
from collections import defaultdict


def _depth_interp_kwargs():
    mode = os.environ.get("SCENE_RECON_DEPTH_INTERP", "bilinear").strip().lower()
    if mode in ("nearest", "nearest_neighbor"):
        return {"mode": "nearest"}
    if mode == "bilinear":
        return {"mode": "bilinear", "align_corners": True}
    raise ValueError(f"Unsupported SCENE_RECON_DEPTH_INTERP={mode!r}")

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
# uspace layout: repo root (holding `model`) is one level up from scene_recon/.
PROJECT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, PROJECT)
sys.path.insert(0, HERE)

from transformers import AutoProcessor  # noqa: E402

from model import Qwen3VLForConditionalGeneration  # noqa: E402
from model.camera_head_wrapper import (  # noqa: E402
    GTFREE_MIN_PX,
    anchor_statistic,
    fov_raynorm as _wrapper_fov_raynorm,
    gtfree_anchor_statistic,
    init_camera_head_modules,
    init_camera_scale_head,
)
from model.vggt_imports import quat_to_mat  # noqa: E402
from dataset_scene_recon import SceneReconDataset, SceneReconCollator  # noqa: E402
import dataset_scene_recon as _dsr  # noqa: E402
# Torch-free aggregation shared with the shard merger (merged == single run).
from merge_eval_shards import avg, ratio_stats, finish_report  # noqa: E402

# Base MLLM weights (HF id or local directory). scene_recon/run_qwen35.py sets USPACE_BASE_CKPT for Qwen3.5-base
# checkpoints (Uspace-4B: Qwen/Qwen3.5-4B, Uspace-9B: Qwen/Qwen3.5-9B).
CKPT_BASE = os.environ.get("USPACE_BASE_CKPT", "Qwen/Qwen3.5-4B")
# Default data root for --record_list entries (paths relative to it).
DATA_ROOT = os.environ.get("USPACE_DATA_ROOT", os.path.join(PROJECT, "data_process", "nuscenes_scene_recon"))

# Geometry settings: config key -> legacy default. A key missing from a checkpoint
# config means this default, except scale_head_type ("linear_pool" iff the
# checkpoint carries a camera_scale_head, else no head).
V10_DEFAULTS = {
    "geom_norm": "traj",
    "anchor_stat": "median",
    "anchor_max_range_m": 80.0,
    "anchor_min_valid": 256,
    "depth_pred_selfnorm": False,
    "anchor_selfnorm_mask": "gt",
    "depth_scale_reg": 0.0,
    "scale_head_type": "linear_pool",
    "scale_head_hidden": 512,
    "scale_head_bias_init": 1.25,
    "scale_metric_only": False,
    "depth_loss_type": "silog",
    "depth_silog_lambda": 0.5,
    "quat_sign_invariant": False,
    "weight_rel_rot": 0.0,
    "weight_rel_tdir": 0.0,
    "rel_tdir_min_baseline": 0.05,
    "rel_tdir_tau": 0.1,
    "rel_tdir_pred_min_norm": 0.05,
    "sampling_profile": "legacy",
    "frames": 32,
    "pad_short": True,
    "master_fp32": False,
}
# The anchor settings the eval dataset AND collator must share with training.
GEOM_KEYS = ("geom_norm", "anchor_stat", "anchor_max_range_m", "anchor_min_valid")
DEPTH_CAP_M = 80.0      # GT cap of the metric depth families (metric samples only)
NORMALIZERS = ("gtfree", "oracle")
DEPTH_FAMILIES = ("metric_causal", "metric_offline", "metric_causal_oraclemask",
                  "metric_offline_oraclemask", "norm", "si")
TURN_FRAME_DEG = 5.0    # "turning frame": GT rotation to frame 0 above this
SCALE_CURVE_FRAMES = (7, 15, 31)  # anchor per-frame scale-error curve (k-th unique fed frame)

# Device / pixel dtype used by to_cuda; CPU tests override these.
EVAL_DEVICE = "cuda"
PIXEL_DTYPE = torch.bfloat16


def str2bool(v):
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("1", "true", "t", "yes", "y"):
        return True
    if s in ("0", "false", "f", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {v!r}")


# ----------------------------- pose metrics --------------------------------
def rotation_angle_deg(R_pred, R_gt):
    """Geodesic angle (deg) between two 3x3 rotation matrices, per frame.
    R_*: (S,3,3) numpy. Returns (S,) degrees."""
    Rrel = np.matmul(R_pred.transpose(0, 2, 1), R_gt)  # pred^T @ gt
    tr = np.trace(Rrel, axis1=1, axis2=2)
    cos = np.clip((tr - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def translation_angle_deg(t_pred, t_gt, eps=1e-6):
    """Angle (deg) between PRED and GT translation directions, per frame.
    Scale-free: only direction is compared. t_*: (S,3). Returns (S,) deg.
    Frames whose GT translation is ~0 (e.g. the frame-0 anchor) are returned NaN
    so they can be dropped from the average."""
    pn = np.linalg.norm(t_pred, axis=1)
    gn = np.linalg.norm(t_gt, axis=1)
    cos = (t_pred * t_gt).sum(1) / np.clip(pn * gn, eps, None)
    cos = np.clip(cos, -1.0, 1.0)
    ang = np.degrees(np.arccos(cos))
    ang[gn < eps] = np.nan
    return ang


def umeyama_sim3(src, dst):
    """Least-squares Sim3 (scale s, rotation R, translation t) mapping src->dst.
    src,dst: (N,3). Returns aligned src and the per-point residual norms."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    Sc, Dc = src - mu_s, dst - mu_d
    cov = Dc.T @ Sc / src.shape[0]
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (Sc ** 2).sum() / src.shape[0]
    s = float(np.trace(np.diag(D) @ S) / var_s) if var_s > 1e-12 else 1.0
    t = mu_d - s * R @ mu_s
    aligned = (s * (R @ src.T).T) + t
    return aligned, np.linalg.norm(aligned - dst, axis=1)


def umeyama_se3(src, dst):
    """Least-squares SE(3) (rotation + translation, NO scale) mapping src->dst.
    src,dst: (N,3). Returns aligned src and the per-point residual norms."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    Sc, Dc = src - mu_s, dst - mu_d
    U, _, Vt = np.linalg.svd(Dc.T @ Sc / src.shape[0])
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    aligned = (R @ src.T).T + (mu_d - R @ mu_s)
    return aligned, np.linalg.norm(aligned - dst, axis=1)


def cam_centers(R, t):
    """Camera centers in world from cam-from-world (R,t): C = -R^T t. (S,3)."""
    return -np.einsum("sij,sj->si", R.transpose(0, 2, 1), t)


def _tum_from_cw_rt(R_cw, t_cw, metric_scale=None):
    """Convert cam-from-world (R,t) pose encoding to evo/TUM c2w poses."""
    from scipy.spatial.transform import Rotation

    scale = float(metric_scale) if metric_scale is not None and np.isfinite(metric_scale) else 1.0
    centers = cam_centers(R_cw, t_cw) * scale
    R_wc = R_cw.transpose(0, 2, 1)
    rows = []
    for R, C in zip(R_wc, centers):
        qx, qy, qz, qw = Rotation.from_matrix(R).as_quat()
        rows.append([C[0], C[1], C[2], qw, qx, qy, qz])
    return np.asarray(rows, dtype=np.float64), np.arange(len(rows), dtype=float)


def cambrian_aligned_metrics(pred9, gt9, gt_scale=None):
    """Cambrian-P-compatible evo metrics: Sim(3) ATE / RPE trans / RPE rot."""
    Rp = quat_to_mat(torch.tensor(pred9[:, 3:7])).numpy()
    Rg = quat_to_mat(torch.tensor(gt9[:, 3:7])).numpy()
    tp, tg = pred9[:, :3], gt9[:, :3]
    if pred9.shape[0] < 2:
        return {"ATE_m": float("nan"), "RPE_T_m": float("nan"), "RPE_R_deg": float("nan")}

    pred_traj = _tum_from_cw_rt(Rp, tp, metric_scale=None)
    gt_traj = _tum_from_cw_rt(Rg, tg, metric_scale=gt_scale)

    try:
        from evo.core import sync
        from evo.core.metrics import PoseRelation, Unit
        from evo.core.trajectory import PoseTrajectory3D
        import evo.main_ape as main_ape
        import evo.main_rpe as main_rpe
    except ImportError as e:
        raise RuntimeError(
            "Cambrian-aligned metrics require evo in this environment. "
            "Install with `pip install evo` and rerun eval (or pass --no_cambrian)."
        ) from e

    def make_traj(traj):
        poses, ts = traj
        return PoseTrajectory3D(
            positions_xyz=poses[:, :3],
            orientations_quat_wxyz=poses[:, 3:],
            timestamps=ts,
        )

    try:
        pred_evo, gt_evo = make_traj(pred_traj), make_traj(gt_traj)
        pred_evo.timestamps = gt_evo.timestamps
        gt_evo, pred_evo = sync.associate_trajectories(gt_evo, pred_evo)
        ate = main_ape.ape(
            gt_evo, pred_evo, est_name="traj",
            pose_relation=PoseRelation.translation_part,
            align=True, correct_scale=True,
        ).stats["rmse"]
        rpe_r = main_rpe.rpe(
            gt_evo, pred_evo, est_name="traj",
            pose_relation=PoseRelation.rotation_angle_deg,
            align=True, correct_scale=True,
            delta=1, delta_unit=Unit.frames,
            rel_delta_tol=0.01, all_pairs=True,
        ).stats["rmse"]
        rpe_t = main_rpe.rpe(
            gt_evo, pred_evo, est_name="traj",
            pose_relation=PoseRelation.translation_part,
            align=True, correct_scale=True,
            delta=1, delta_unit=Unit.frames,
            rel_delta_tol=0.01, all_pairs=True,
        ).stats["rmse"]
        return {"ATE_m": float(ate), "RPE_T_m": float(rpe_t), "RPE_R_deg": float(rpe_r)}
    except Exception:
        # Full eval can include degenerate stationary/near-stationary trajectories.
        # evo's Sim(3) Umeyama alignment is undefined for those; mark this scene as
        # invalid instead of aborting the whole full split.
        return {"ATE_m": float("nan"), "RPE_T_m": float("nan"), "RPE_R_deg": float("nan")}


def _traj_len_and_endpoint(C):
    if C.shape[0] < 2:
        return 0.0, 0.0
    return float(np.linalg.norm(np.diff(C, axis=0), axis=1).sum()), float(np.linalg.norm(C[-1] - C[0]))


def pose_metrics(pred9, gt9, pred_scale=None, gt_scale=None):
    """pred9, gt9: (S,9) numpy [T(3), quat xyzw(4), fov(2)]. -> dict of scalars."""
    Rp = quat_to_mat(torch.tensor(pred9[:, 3:7])).numpy()
    Rg = quat_to_mat(torch.tensor(gt9[:, 3:7])).numpy()
    tp, tg = pred9[:, :3], gt9[:, :3]

    rot = rotation_angle_deg(Rp, Rg)            # (S,)
    tang = translation_angle_deg(tp, tg)        # (S,) NaN where gt~0
    tang_valid = tang[~np.isnan(tang)]

    # ATE on camera centers after Sim3 align (drops global scale/rot/offset).
    Cp, Cg = cam_centers(Rp, tp), cam_centers(Rg, tg)
    ate = np.nan
    if Cp.shape[0] >= 3:
        _, resid = umeyama_sim3(Cp, Cg)
        ate = float(np.sqrt((resid ** 2).mean()))

    Cp_metric = Cp * float(pred_scale) if pred_scale is not None and np.isfinite(pred_scale) else Cp
    Cg_metric = Cg * float(gt_scale) if gt_scale is not None and np.isfinite(gt_scale) else Cg
    pred_len, pred_end = _traj_len_and_endpoint(Cp_metric)
    gt_len, gt_end = _traj_len_and_endpoint(Cg_metric)

    pred_scale_f = float(pred_scale) if pred_scale is not None and np.isfinite(pred_scale) else float("nan")
    gt_scale_f = float(gt_scale) if gt_scale is not None and np.isfinite(gt_scale) else float("nan")
    scale_ratio = pred_scale_f / gt_scale_f if np.isfinite(pred_scale_f) and np.isfinite(gt_scale_f) and gt_scale_f > 1e-8 else float("nan")

    return {
        "rot_deg_mean": float(rot.mean()),
        "rot_deg_med": float(np.median(rot)),
        "RRA@5": float((rot < 5).mean() * 100),
        "RRA@15": float((rot < 15).mean() * 100),
        "trans_ang_mean": float(tang_valid.mean()) if tang_valid.size else float("nan"),
        "RTA@5": float((tang_valid < 5).mean() * 100) if tang_valid.size else float("nan"),
        "RTA@15": float((tang_valid < 15).mean() * 100) if tang_valid.size else float("nan"),
        "ATE": ate,
        "metric_len_ratio": pred_len / max(gt_len, 1e-8),
        "metric_end_ratio": pred_end / max(gt_end, 1e-8),
        "pred_metric_len": pred_len,
        "gt_metric_len": gt_len,
        "pred_scale": pred_scale_f,
        "gt_scale": gt_scale_f,
        "scale_ratio": scale_ratio,
        "n_frames": int(pred9.shape[0]),
    }


# ----------------------------- depth metrics -------------------------------
def depth_metrics(pred, gt):
    """pred, gt: (H,W) tensors (same size). Valid where gt>0 & pred>0.
    Returns (metric_dict, scale_invariant_dict) or (None,None) if no valid px."""
    p = pred.flatten().float().cpu().numpy()
    g = gt.flatten().float().cpu().numpy()
    m = (g > 0) & (p > 0) & np.isfinite(p) & np.isfinite(g)
    if m.sum() < 10:
        return None, None
    p, g = p[m], g[m]

    def _stats(pp):
        absrel = float(np.mean(np.abs(pp - g) / g))
        rmse = float(np.sqrt(np.mean((pp - g) ** 2)))
        ratio = np.maximum(pp / g, g / pp)
        return {
            "AbsRel": absrel, "RMSE": rmse,
            "delta1": float((ratio < 1.25).mean() * 100),
            "delta2": float((ratio < 1.25 ** 2).mean() * 100),
            "delta3": float((ratio < 1.25 ** 3).mean() * 100),
        }

    metric = _stats(p)
    s = float(np.median(g) / np.median(p)) if np.median(p) > 1e-6 else 1.0
    si = _stats(p * s)
    return metric, si


def _np_median_t(x):
    """numpy-convention median of a 1-D tensor (mean of the two middle values)."""
    xs, _ = torch.sort(x)
    n = xs.numel()
    return 0.5 * (xs[(n - 1) // 2] + xs[n // 2])


def depth_stats(pred, gt, cap=None, align_median=False, min_px=10):
    """v10 depth families on one frame (torch, on the prediction's device). Valid
    where both are finite and > 0 (and gt <= cap). align_median: per-frame median
    scale alignment (si). Returns {"AbsRel", "RMSE", "d1", "n_px"} or None (< min_px)."""
    p = pred.float().flatten()
    g = gt.to(p.device).float().flatten()
    m = torch.isfinite(p) & torch.isfinite(g) & (g > 0) & (p > 0)
    if cap is not None:
        m &= g <= float(cap)
    n = int(m.sum())
    if n < min_px:
        return None
    p, g = p[m], g[m]
    if align_median:
        mp = _np_median_t(p)
        if float(mp) > 1e-6:
            p = p * (_np_median_t(g) / mp)
    ratio = torch.maximum(p / g, g / p)
    return {"AbsRel": float((p - g).abs().div(g).mean()),
            "RMSE": float((p - g).square().mean().sqrt()),
            "d1": float((ratio < 1.25).float().mean() * 100),
            "n_px": n}


def _resize_to(pred, shape):
    """Resize a (h,w) depth map to `shape` (the legacy eval's interpolation rule)."""
    pred = pred.float()
    if tuple(pred.shape) == tuple(shape):
        return pred
    return F.interpolate(pred[None, None], size=tuple(shape), **_depth_interp_kwargs())[0, 0]


# ------------------------------ v10 helpers --------------------------------
def v10_cfg(config):
    """Every geometry key of a model config, legacy default when absent."""
    return {k: getattr(config, k, d) for k, d in V10_DEFAULTS.items()}


def geom_kwargs(config):
    """The anchor settings shared by the eval dataset and collator."""
    cfg = v10_cfg(config)
    return {k: cfg[k] for k in GEOM_KEYS}


def _v10_kwargs(target, **kw):
    """`kw` restricted to the keyword arguments `target` (a callable or a class, via
    its __init__) accepts — so this file also runs against a pre-v10 dataset module."""
    fn = target.__init__ if inspect.isclass(target) else target
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return dict(kw)
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return dict(kw)
    return {k: v for k, v in kw.items() if k in params}


def make_collator(proc, config, max_pixels=262144):
    """SceneReconCollator with the checkpoint's anchor settings."""
    kw = dict(geom_kwargs(config))
    if getattr(config, "geom_video_rep2", False):
        kw["video_rep2"] = True
    coll = SceneReconCollator(
        proc, camera_token_id=config.camera_token_id, with_text_reply=False,
        max_pixels=max_pixels, **_v10_kwargs(SceneReconCollator, **kw))
    return coll


def unique_positions(frame_ids, n=None):
    """Fed positions of the first occurrence of every frame id (among the first n);
    a padded window (repeated last index) keeps its unique frames only."""
    if frame_ids is None:
        return list(range(int(n or 0)))
    ids = [int(x) for x in (frame_ids.tolist() if torch.is_tensor(frame_ids) else frame_ids)]
    if n is not None:
        ids = ids[:n]
    seen, keep = set(), []
    for p, f in enumerate(ids):
        if f not in seen:
            seen.add(f)
            keep.append(p)
    return keep


def _sample_frames(out, batch, b):
    """(lo, hi) of sample b's frames in the flat (sample-major) out.depth_pred list."""
    nf = getattr(out, "camera_num_frames", None)
    if nf is not None:
        counts = [int(x) for x in torch.as_tensor(nf).reshape(-1).tolist()]
    else:
        counts = [int(t.shape[0]) for t in batch["camera_pose_labels"]]
    lo = sum(counts[:b])
    return lo, lo + counts[b]


def _fallback_sig_hat(pred0, raynorm, stat):
    """Self-norm statistic when the model's depth_sig_hat is undefined (empty GT anchor
    mask, e.g. a geom_ok=False fallback sample): the same statistic over the plain
    stride-2 grid (the mask an inference-only item without GT depth gets)."""
    p = pred0.detach().float()
    if raynorm is not None:
        rn = torch.as_tensor(raynorm).to(p.device).float()
        if rn.dim() == 3:
            rn = rn.squeeze(0)
        if tuple(p.shape) != tuple(rn.shape):
            p = F.interpolate(p[None, None], size=tuple(rn.shape), mode="bilinear", align_corners=True)[0, 0]
        dist = p * rn
    else:
        dist = p
    mask = torch.zeros_like(dist, dtype=torch.bool)
    mask[::2, ::2] = True
    mask &= torch.isfinite(dist) & (dist > 0)
    sig = anchor_statistic(dist, mask, stat)
    if sig is None or not bool(torch.isfinite(sig)):
        return None
    return float(sig.clamp_min(1e-6))


def fov_raynorm(fov_h, fov_w, H, W, device=None):
    """(H, W) map of ||K^-1 [u+.5, v+.5, 1]|| for the pinhole K of a field of view
    (principal point at the image centre: the K of pose_encoding_to_extri_intri).
    = model.camera_head_wrapper.fov_raynorm."""
    return _wrapper_fov_raynorm(fov_h, fov_w, H, W, device)


def gtfree_sig_hat(pred0, stat, cap=None, s0=None, fov=None, raynorm=None, min_px=GTFREE_MIN_PX):
    """Deployable (GT-free) frame-0 self-normalisation statistic of an anchor checkpoint.

    The rev2 training normaliser (anchor_selfnorm_mask "gt") reduces the predicted frame-0
    distances over the collator's anchor_mask, which comes from GT (valid GT depth &
    stride-2 grid & GT distance < cap): an inference-time model has no such mask, and on
    LiDAR sources the mask is ~0.2-0.7% of the grid. This uses no GT: the statistic `stat`
    of pred0 * raynorm over the stride-2 grid of the PREDICTION (finite, > 0); with a cap
    and a frame-0 scale s0 (exp(log_s_0)), the pixels whose predicted metric distance
    pred*raynorm / sig * s0 is >= cap are dropped once and the statistic recomputed (the
    training cap, applied to the prediction). Ray norms come from the predicted FoV
    `fov` = (fov_h, fov_w) in radians (camera_pred[..., 7:9]); else from `raynorm` (a K
    map, resized to the prediction); else 1. Runs at the prediction's resolution.
    Delegates to model.camera_head_wrapper.gtfree_anchor_statistic, the definition a
    "pred_grid" checkpoint was TRAINED with (for those, this equals the model's own
    depth_sig_hat).

    Returns (sig or None, {"n_px", "capped", "ray"})."""
    sig, info = gtfree_anchor_statistic(pred0, stat, cap=cap, s0=s0, fov=fov, raynorm=raynorm,
                                        min_px=min_px, with_grad=False)
    return (float(sig) if sig is not None else None), info


def oracle_sig_hat(pred0, anchor_mask, anchor_raynorm, stat):
    """The rev2 ("gt") training normaliser: the anchor statistic of the predicted frame-0
    distances over the collator's GT anchor_mask (Qwen3VLForConditionalGeneration.
    _pred_anchor_stat, detached). Not deployable; None when undefined."""
    if anchor_mask is None or anchor_raynorm is None:
        return None
    sig = Qwen3VLForConditionalGeneration._pred_anchor_stat(
        pred0.detach(), torch.as_tensor(anchor_mask), torch.as_tensor(anchor_raynorm), stat)
    return float(sig) if sig is not None else None


def to_metric(out, batch, cfg, mode="causal", b=0, normalizer="gtfree"):
    """Metric depth / translations of sample b.

    mode "causal" (primary): per-frame s_t = exp(clamp(log_s[t], -10, 10)) from
    camera_log_scale_frames (anchor + mlp_frame) — frame t's metric output uses only
    frames <= t. mode "offline": the last-frame s (= camera_scale_pred) for all frames.
    Anchor: depth_norm = pred / sig_hat, depth = depth_norm * s, t = t_norm * s, where
    sig_hat is the GT-free statistic of gtfree_sig_hat (normalizer "gtfree", default:
    the deployable output; its cap uses s_0 = exp(log_s_0), or the last-frame s without
    per-frame outputs) or the model's depth_sig_hat over the GT-derived anchor_mask
    (normalizer "oracle": the GT-mask statistic, a diagnostic: the model's depth_sig_hat for
    "gt"-trained ckpts, oracle_sig_hat for "pred_grid" ones; a plain stride-2 fallback when
    it is undefined). "pred_grid" checkpoints were trained
    with the GT-free statistic, so for them "gtfree" IS the training normaliser.
    Traj checkpoints: depth = raw prediction (meters) in both modes (no normalizer, so
    both normalizers give the same result); t = t * camera_scale_pred in "offline"
    only (the traj unit and the pooled scale readout are non-causal), None in "causal".

    Returns {"depth": [(h,w)] | None, "depth_norm": [(h,w)] | None, "t": (S,3) | None,
    "s": (S,) | None, "sig_hat": float | None, "sig_hat_fallback": bool,
    "normalizer": str, "sig_info": dict | None, "label": str}
    (fp32 tensors on the output's device; S = the sample's fed frames)."""
    if mode not in ("causal", "offline"):
        raise ValueError(f"to_metric mode must be 'causal' or 'offline', got {mode!r}")
    if normalizer not in NORMALIZERS:
        raise ValueError(f"to_metric normalizer must be one of {NORMALIZERS}, got {normalizer!r}")
    geom_norm = cfg.get("geom_norm", "traj")
    lo, hi = _sample_frames(out, batch, b)
    S = hi - lo
    preds = None
    if getattr(out, "depth_pred", None) is not None:
        preds = [d.float() for d in out.depth_pred[lo:hi]]
    cam = getattr(out, "camera_pred", None)
    t_norm = cam[b, :S, :3].float() if cam is not None else None
    sp = getattr(out, "camera_scale_pred", None)
    s_last = float(torch.as_tensor(sp).reshape(-1)[b].float()) if sp is not None else None
    res = {"depth": None, "depth_norm": None, "t": None, "s": None, "sig_hat": None,
           "sig_hat_fallback": False, "normalizer": normalizer, "sig_info": None, "label": ""}
    if geom_norm != "anchor":
        res["depth"] = preds
        if mode == "offline" and s_last is not None and t_norm is not None:
            res["s"] = torch.full((S,), s_last, device=t_norm.device)
            res["t"] = t_norm * s_last
            res["label"] = "traj/offline: depth = raw prediction (m); t = t_norm x camera_scale_pred (non-causal)"
        else:
            res["label"] = (f"traj/{mode}: depth = raw prediction (m); "
                            + ("t n/a (traj scale is non-causal)" if mode == "causal" else "t n/a (no scale head)"))
        return res
    # ---- anchor ----
    log_s = getattr(out, "camera_log_scale_frames", None)
    dev = t_norm.device if t_norm is not None else torch.device("cpu")
    if mode == "causal" and log_s is not None:
        res["s"] = log_s[b, :S].float().clamp(-10.0, 10.0).exp().to(dev)
    elif mode == "offline" and s_last is not None:
        res["s"] = torch.full((S,), s_last, device=dev)
    if preds is not None and len(preds):
        rn = batch.get("anchor_raynorm")
        rn_b = rn[b] if rn is not None and b < len(rn) else None
        if normalizer == "oracle":
            # The GT-anchor-mask statistic: a "gt"-trained ckpt outputs it as depth_sig_hat
            # (rev2 training normaliser); a "pred_grid" one outputs the GT-free statistic
            # there, so it is recomputed from the batch's anchor_mask (oracle_sig_hat).
            if (cfg.get("anchor_selfnorm_mask") or "gt") == "gt":
                sh = getattr(out, "depth_sig_hat", None)
                sig = float(torch.as_tensor(sh).reshape(-1)[b]) if sh is not None else float("nan")
            else:
                am = batch.get("anchor_mask")
                am_b = am[b] if am is not None and b < len(am) else None
                sig = oracle_sig_hat(preds[0], am_b, rn_b, cfg.get("anchor_stat", "median"))
            if sig is None or not math.isfinite(sig) or sig <= 0:
                sig = _fallback_sig_hat(preds[0], rn_b, cfg.get("anchor_stat", "median"))
                res["sig_hat_fallback"] = True
        else:
            if log_s is not None:
                s0 = float(log_s[b, 0].float().clamp(-10.0, 10.0).exp())
            else:
                s0 = s_last
            fov = cam[b, 0, 7:9].float().tolist() if cam is not None and cam.shape[-1] >= 9 else None
            sig, res["sig_info"] = gtfree_sig_hat(
                preds[0], cfg.get("anchor_stat", "median"), cap=cfg.get("anchor_max_range_m"),
                s0=s0, fov=fov, raynorm=rn_b)
        if sig is not None:
            res["sig_hat"] = float(sig)
            res["depth_norm"] = [p / sig for p in preds]
            if res["s"] is not None:
                res["depth"] = [dn * float(res["s"][k]) for k, dn in enumerate(res["depth_norm"])]
    if res["s"] is not None and t_norm is not None:
        res["t"] = t_norm * res["s"][:, None].to(t_norm.device)
    sig_txt = ("sig_hat = GT-free statistic of the predicted frame-0 depth (stride-2 grid, "
               "predicted-FoV rays, cap on the predicted metric distance)" if normalizer == "gtfree" else
               "sig_hat = statistic of the prediction over the GT anchor mask (ORACLE, not deployable)")
    res["label"] = (("anchor/causal: s_t = exp(log_s[t]) per frame; depth = pred/sig_hat*s_t, t = t_norm*s_t"
                     if mode == "causal" else
                     "anchor/offline: s = last-frame s for all frames; depth = pred/sig_hat*s, t = t_norm*s")
                    + f"; {sig_txt}")
    if res["s"] is None:
        res["label"] += " (no scale head output -> metric n/a)"
    return res


def _quat_R(pose9):
    return quat_to_mat(torch.as_tensor(np.asarray(pose9)[:, 3:7], dtype=torch.float64)).numpy()


def _turn_stats(rot_err, gt_rot0):
    """Turning frames = GT rotation to frame 0 > TURN_FRAME_DEG (pooled-sum form)."""
    turn = gt_rot0 > TURN_FRAME_DEG
    e = rot_err[turn]
    return {"turn_n": int(turn.sum()), "turn_rot_sum": float(e.sum()),
            "turn_hits5": int((e < 5).sum()), "turn_hits15": int((e < 15).sum())}


def identity_metrics(gt9, keep):
    """Identity-rotation predictor (R_hat = I for every frame) on the unique frames `keep`."""
    Rg = _quat_R(np.asarray(gt9)[keep])
    rot0 = rotation_angle_deg(np.repeat(Rg[:1], len(Rg), 0), Rg)          # GT rotation to frame 0
    rot = rotation_angle_deg(np.repeat(np.eye(3)[None], len(Rg), 0), Rg)  # error of R_hat = I
    return {"n_unique": len(keep),
            "rot_deg_mean_u": float(rot.mean()), "rot_deg_med_u": float(np.median(rot)),
            "RRA@5_u": float((rot < 5).mean() * 100), "RRA@15_u": float((rot < 15).mean() * 100),
            **_turn_stats(rot, rot0)}


def traj_anchor_labels(item, cfg, stat=None, cap=None):
    """GT frame-0 anchor statistic (sigma0, mask, raynorm) for a TRAJ checkpoint with the
    dataset's own definition (build_geometry_labels in anchor mode, frame 0 only).
    None when the dataset module predates v10."""
    fn = getattr(_dsr, "build_geometry_labels", None)
    if fn is None or item is None:
        return None
    one = {k: v for k, v in item.items() if k not in ("depth_maps", "extrinsics", "intrinsics", "frame_ids")}
    one.update(depth_maps=item["depth_maps"][:1], extrinsics=item["extrinsics"][:1],
               intrinsics=item["intrinsics"][:1], frame_ids=list(item.get("frame_ids", [0]))[:1])
    lb = fn(one, "anchor", stat or cfg["anchor_stat"],
            float(cfg["anchor_max_range_m"] if cap is None else cap), int(cfg["anchor_min_valid"]))
    return {"sigma0": float(lb["scale"]), "geom_ok": bool(lb["geom_ok"]), "n_valid": int(lb.get("n_valid", 0)),
            "mask": lb["anchor_mask"], "raynorm": lb["anchor_raynorm"]}


def window_v10(out, batch, cfg, b=0, item=None, with_depth=True, traj_anchor=None):
    """All v10 metric families of sample b of one forward, over its UNIQUE frames.

    out: model output; batch: the collated batch (labels on any device); cfg:
    v10_cfg(model.config); item: the dataset item (traj ckpts: frame-0 GT anchor
    statistic for depth_norm / scale_err_f0, see traj_anchor_labels; a precomputed
    `traj_anchor` dict wins). Returns a flat dict of python scalars (keys: see the
    module docstring); NaN where a metric is undefined for this sample."""
    geom_norm = cfg.get("geom_norm", "traj")
    nan = float("nan")
    gt9 = batch["camera_pose_labels"][b].detach().float().cpu().numpy().astype(np.float64)
    lo, hi = _sample_frames(out, batch, b)
    pred9 = out.camera_pred[b, : hi - lo].detach().float().cpu().numpy().astype(np.float64)
    n = min(len(pred9), len(gt9))
    fids = batch["frame_ids"][b] if "frame_ids" in batch else None
    keep = unique_positions(fids, n)
    pose_scale = float(batch["pose_scales"][b])
    if "is_metric" in batch:
        is_metric = bool(torch.as_tensor(batch["is_metric"]).reshape(-1)[b])
    else:
        src = (batch.get("sources") or ["unknown"])[b]
        is_metric = bool(getattr(_dsr, "source_is_metric", lambda s, r=None: False)(src))
    geom_ok = bool(torch.as_tensor(batch["geom_ok"]).reshape(-1)[b]) if "geom_ok" in batch else True
    row = {"n_fed": int(n), "n_unique": len(keep), "is_metric": is_metric, "geom_ok": geom_ok,
           "pose_scale": pose_scale}
    if len(keep) == 0:
        return row

    Rp, Rg = _quat_R(pred9[keep]), _quat_R(gt9[keep])
    tp, tg = pred9[keep, :3], gt9[keep, :3]
    rot = rotation_angle_deg(Rp, Rg)
    rot0 = rotation_angle_deg(np.repeat(Rg[:1], len(Rg), 0), Rg)
    row.update({"rot_deg_med_u": float(np.median(rot)),
                "RRA@5_u": float((rot < 5).mean() * 100), "RRA@15_u": float((rot < 15).mean() * 100),
                **_turn_stats(rot, rot0)})

    Cp, Cg = cam_centers(Rp, tp), cam_centers(Rg, tg)
    ate_u = nan
    if len(keep) >= 3:
        _, resid = umeyama_sim3(Cp, Cg)
        ate_u = float(np.sqrt((resid ** 2).mean()))
    row["ATE_u"] = ate_u
    row["ATE_metric"] = ate_u * pose_scale if math.isfinite(ate_u) else nan

    # ---- metric trajectory endpoints (metric samples) ----
    # mets: the deployable outputs (GT-free depth normalizer); mets_or: the anchor
    # ckpt's GT-anchor-mask normalizer (diagnostic). s and t do not depend on it.
    mets = {m: to_metric(out, batch, cfg, m, b) for m in ("causal", "offline")}
    mets_or = ({m: to_metric(out, batch, cfg, m, b, normalizer="oracle") for m in ("causal", "offline")}
               if geom_norm == "anchor" else mets)
    Cg_m = Cg * pose_scale
    gl = _traj_len_and_endpoint(Cg_m)[0]
    for tag, m in mets.items():
        row[f"ATE_se3_m_{tag}"] = row[f"abs_log_len_ratio_{tag}"] = nan
        if m["s"] is None or not is_metric:
            continue
        s = m["s"].detach().float().cpu().numpy().astype(np.float64)[keep]
        Cp_m = Cp * s[:, None]
        if len(keep) >= 3 and np.isfinite(Cp_m).all():
            _, resid = umeyama_se3(Cp_m, Cg_m)
            row[f"ATE_se3_m_{tag}"] = float(np.sqrt((resid ** 2).mean()))
        pl = _traj_len_and_endpoint(Cp_m)[0]
        if gl > 1e-6 and pl > 0 and math.isfinite(pl):
            row[f"abs_log_len_ratio_{tag}"] = float(abs(math.log(pl / gl)))

    # ---- frame-0 scale error and the per-frame curve ----
    for k in ("scale_err_f0", "scale_err_last", "traj_scale_err") + tuple(
            f"scale_err_f{f}" for f in SCALE_CURVE_FRAMES):
        row[k] = nan
    preds = out.depth_pred[lo:hi] if getattr(out, "depth_pred", None) is not None else None
    s_hat0 = None   # traj: anchor statistic of the predicted frame-0 metric depth
    if geom_norm == "anchor":
        log_s = getattr(out, "camera_log_scale_frames", None)
        if is_metric and geom_ok and pose_scale > 0:
            ls0 = math.log(pose_scale)
            if log_s is not None:
                ls = log_s[b, :n].detach().float().clamp(-10.0, 10.0).cpu().numpy()[keep]
                row["scale_err_f0"] = float(abs(ls[0] - ls0))
                for f in SCALE_CURVE_FRAMES:   # the f-th UNIQUE fed frame
                    if f < len(keep):
                        row[f"scale_err_f{f}"] = float(abs(ls[f] - ls0))
            sp = getattr(out, "camera_scale_pred", None)
            if sp is not None:
                sl = float(torch.as_tensor(sp).reshape(-1)[b].float())
                if sl > 0:
                    row["scale_err_last"] = float(abs(math.log(sl) - ls0))
    else:
        if traj_anchor is None and item is not None:
            traj_anchor = traj_anchor_labels(item, cfg)
        sp = getattr(out, "camera_scale_pred", None)
        if sp is not None and pose_scale > 0:
            sl = float(torch.as_tensor(sp).reshape(-1)[b].float())
            if sl > 0:
                row["traj_scale_err"] = float(abs(math.log(sl / pose_scale)))
        if traj_anchor is not None and traj_anchor["geom_ok"] and preds is not None and len(preds):
            mask = torch.as_tensor(traj_anchor["mask"])
            p0 = _resize_to(preds[0].detach(), mask.shape)
            sh = anchor_statistic(p0 * torch.as_tensor(traj_anchor["raynorm"]).to(p0.device),
                                  mask.to(p0.device), cfg["anchor_stat"])
            if sh is not None and bool(torch.isfinite(sh)) and float(sh) > 0:
                s_hat0 = float(sh)
                if is_metric:
                    row["scale_err_f0"] = float(abs(math.log(s_hat0 / traj_anchor["sigma0"])))

    # ---- depth families (unique frames) ----
    acc = {f: [0, 0.0, 0.0, 0.0] for f in DEPTH_FAMILIES}
    labels = batch.get("pixel_depth_labels")
    if with_depth and preds is not None and labels is not None:
        gt_d = labels[b]
        if gt_d.dim() == 2:
            gt_d = gt_d[None]
        # GT in source units (meters for metric sources): anchor labels are depth / sigma0.
        gt_unit = pose_scale if geom_norm == "anchor" else 1.0
        if geom_norm == "anchor":
            # depth_norm: pred and labels each over their GT-anchor-mask statistic
            norm_pred = mets_or["causal"]["depth_norm"] if geom_ok else None
        else:
            norm_pred = None

        def _add(fam, st):
            if st is not None:
                a = acc[fam]
                a[0] += 1
                a[1] += st["AbsRel"]
                a[2] += st["RMSE"]
                a[3] += st["d1"]

        for pos in keep:
            if pos >= gt_d.shape[0] or pos >= len(preds):
                continue
            dev = preds[pos].device
            g_lab = gt_d[pos].to(dev).float()
            g_m = g_lab * gt_unit
            raw = _resize_to(preds[pos].detach(), g_lab.shape)
            _add("si", depth_stats(raw, g_m, align_median=True))
            if is_metric:
                for tag in ("causal", "offline"):
                    for fam, src in ((f"metric_{tag}", mets), (f"metric_{tag}_oraclemask", mets_or)):
                        dm = src[tag]["depth"]
                        if dm is not None:
                            _add(fam, depth_stats(_resize_to(dm[pos].detach(), g_lab.shape), g_m,
                                                  cap=DEPTH_CAP_M))
            if norm_pred is not None:
                _add("norm", depth_stats(_resize_to(norm_pred[pos].detach(), g_lab.shape), g_lab))
            elif geom_norm != "anchor" and s_hat0 is not None:
                _add("norm", depth_stats(raw / s_hat0, g_m / traj_anchor["sigma0"]))
    for f, (cnt, ar, rm, d1) in acc.items():
        row[f"depth_{f}_n"] = cnt
        row[f"depth_{f}_AbsRel"] = ar / cnt if cnt else nan
        row[f"depth_{f}_RMSE"] = rm / cnt if cnt else nan
        row[f"depth_{f}_d1"] = d1 / cnt if cnt else nan
    row["sig_hat_fallback"] = bool(mets_or["causal"]["sig_hat_fallback"])
    if geom_norm == "anchor":
        sg, so = mets["causal"]["sig_hat"], mets_or["causal"]["sig_hat"]
        row["sig_hat_gtfree"] = sg if sg is not None else nan
        row["sig_hat_oracle"] = so if so is not None else nan
        # signed: > 0 = the GT-free statistic is larger (metric depth biased low by exp(-x))
        row["log_sig_ratio_gtfree_oracle"] = (float(math.log(sg / so)) if sg and so and sg > 0 and so > 0
                                              and not mets_or["causal"]["sig_hat_fallback"] else nan)
    return row


# ------------------------------ main loop ----------------------------------
def to_cuda(batch, device=None, pixel_dtype=None):
    device = EVAL_DEVICE if device is None else device
    pixel_dtype = PIXEL_DTYPE if pixel_dtype is None else pixel_dtype
    mi = {}
    for k, v in batch.items():
        if k == "sources" or (k == "source_ids" and os.environ.get("SCENE_RECON_MODEL_IMPL") not in ("exp12", "exp13")):
            continue
        if k == "pose_scales":
            mi[k] = v
        elif k in ("pixel_depth_labels", "camera_pose_labels"):
            mi[k] = [t.to(device) for t in v]
        elif isinstance(v, torch.Tensor):
            mi[k] = v.to(device)
            if k in ("pixel_values", "pixel_values_videos"):
                mi[k] = mi[k].to(pixel_dtype)
        else:
            mi[k] = v
    return mi


def restore_v10_config(config, ck_cfg, sd):
    """Write every spec-3.1 key onto `config` (checkpoint value, else the legacy default)
    and return them. scale_head_type: the checkpoint's value (None = no head) or, for
    pre-v10 checkpoints, "linear_pool" iff the state dict has camera_scale_head.
    Refuses anchor + linear_pool."""
    vals = {k: (ck_cfg[k] if k in ck_cfg else d) for k, d in V10_DEFAULTS.items()}
    if "scale_head_type" not in ck_cfg:
        vals["scale_head_type"] = "linear_pool" if "camera_scale_head" in sd else None
    if vals["scale_head_type"] in ("none", ""):
        vals["scale_head_type"] = None
    if vals["scale_head_type"] is not None and "camera_scale_head" not in sd:
        print(f"[load] WARNING: config scale_head_type={vals['scale_head_type']!r} but the ckpt has no "
              "camera_scale_head -> no scale head")
        vals["scale_head_type"] = None
    if vals["geom_norm"] not in ("traj", "anchor"):
        raise SystemExit(f"[load] unknown geom_norm={vals['geom_norm']!r}")
    if vals["geom_norm"] == "anchor":
        if vals["scale_head_type"] == "linear_pool":
            # the mean-pooled readout sees future frames; anchor mode is the causal design.
            raise SystemExit("[load] refusing geom_norm='anchor' with scale_head_type='linear_pool' "
                             "(anchor needs the per-frame mlp_frame head)")
        vals["depth_pred_selfnorm"] = True   # anchor mode always self-normalises
    for k, v in vals.items():
        setattr(config, k, v)
    return vals


def load_model(ckpt_path, stream_override=None, heads_fp32=None, device="cuda", merge_lora=None):
    """(processor, model, has_depth) for a camera_head_*.pt checkpoint.

    heads_fp32 / merge_lora: None (default) = from the checkpoint: every head (projector /
    camera head / scale head) runs in the dtype it was saved (= trained) in: fp32 for
    --master_fp32 checkpoints (all v10 arms), fp32 camera + scale head for v10 non-master
    runs, bf16 for v9-era checkpoints (v9 parity); --master_fp32 checkpoints keep the LoRA
    adapter unmerged, like training (merging the fp32 delta into the bf16 base weights
    rounds most of a small delta away); legacy checkpoints merge. The choice is recorded in
    model.uspace_load (heads_dtype per head)."""
    # AutoProcessor's video-processor auto-lookup is broken for Qwen3VL on some
    # transformers builds (video_processor_class_from_name returns None ->
    # "argument of type 'NoneType' is not iterable"). The concrete class exists,
    # so load it directly, falling back to AutoProcessor where Auto works.
    try:
        proc = AutoProcessor.from_pretrained(CKPT_BASE)
    except TypeError:
        from transformers import Qwen3VLProcessor
        proc = Qwen3VLProcessor.from_pretrained(CKPT_BASE)
    # USPACE_ATTN_IMPL (default sdpa): flash_attention_2 only for checkpoints with a trivial stream
    # mask (keyframe_stride 1); the model forward refuses it otherwise.
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        CKPT_BASE, dtype=torch.bfloat16, attn_implementation=os.environ.get("USPACE_ATTN_IMPL", "sdpa"))
    model.config.enable_camera_head = True

    # Peek at the ckpt config BEFORE building the heads: init_camera_head_modules
    # reads rec_camera_causal_attn, and eval MUST reproduce the exact attention
    # regime the checkpoint was trained under (block-causal visual mask +
    # keyframe-sparse language + causal pose). Otherwise a streaming-trained model
    # is silently evaluated under dense bidirectional attention -> wrong numbers.
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ck_cfg = (sd.get("config") if isinstance(sd, dict) else None) or {}
    from semantic.release_config import validate_checkpoint
    validate_checkpoint(ck_cfg, ckpt_path)
    enable_stream = bool(ck_cfg.get("enable_stream_attn", False))
    keyframe_stride = int(ck_cfg.get("keyframe_stride", 1))
    causal_pose = bool(ck_cfg.get("rec_camera_causal_attn", False))
    # Absent in early checkpoints, which were all trained bidirectional;
    # default True there so those ckpts still evaluate under their own regime.
    intra_bidir = bool(ck_cfg.get("stream_intra_frame_bidirectional", True))
    # CLI override (dict) wins over ckpt values, for explicit A/B eval.
    if stream_override:
        if stream_override.get("enable_stream_attn") is not None:
            enable_stream = bool(stream_override["enable_stream_attn"])
        if stream_override.get("keyframe_stride") is not None:
            keyframe_stride = int(stream_override["keyframe_stride"])
        if stream_override.get("rec_camera_causal_attn") is not None:
            causal_pose = bool(stream_override["rec_camera_causal_attn"])
        if stream_override.get("stream_intra_frame_bidirectional") is not None:
            intra_bidir = bool(stream_override["stream_intra_frame_bidirectional"])
    # enable_stream_attn implies a causal pose trunk (mirror train_scene_recon.py).
    if enable_stream:
        causal_pose = True
    # Geometry settings: restore every new config key (legacy defaults for old
    # ckpts) before the heads are built; anchor mode forces the causal camera trunk.
    v10 = restore_v10_config(model.config, ck_cfg, sd)
    # rep2 geometry windows (ckpt config "geom_video_rep2"): make_collator / the bench collators feed the GeoVR video format
    model.config.geom_video_rep2 = bool(ck_cfg.get("geom_video_rep2", False))
    master = bool(v10.get("master_fp32"))
    # Per head: the dtype it was TRAINED (= saved) in. --master_fp32 ckpts save every head
    # fp32; v10 non-master runs (e.g. the v9 two-stage recipe in train_10source.sh) train and
    # save the camera head + scale head in fp32 but the projector in bf16; v9-era ckpts are
    # bf16 throughout (v9 parity). An explicit heads_fp32 True / False applies to all three.
    head_names = ("camera_projector", "camera_head", "camera_scale_head")
    heads_override = heads_fp32
    if heads_fp32 is None:
        heads_fp32_by = {n: _saved_fp32(sd, n) for n in head_names}
    else:
        heads_fp32_by = {n: bool(heads_fp32) for n in head_names}
    heads_fp32 = any(heads_fp32_by.values())
    if merge_lora is None:
        merge_lora = not master
    if v10["geom_norm"] == "anchor" and not causal_pose:
        print("[load] geom_norm=anchor -> forcing rec_camera_causal_attn=True (causal camera trunk)")
        causal_pose = True
    model.config.enable_stream_attn = enable_stream
    model.config.keyframe_stride = keyframe_stride
    model.config.stream_intra_frame_bidirectional = intra_bidir
    model.config.rec_camera_causal_attn = causal_pose
    print(f"[load] streaming regime: enable_stream_attn={enable_stream} "
          f"keyframe_stride={keyframe_stride} rec_camera_causal_attn={causal_pose} "
          f"intra_frame_bidirectional={intra_bidir} "
          f"(from {'CLI override' if stream_override and any(v is not None for v in stream_override.values()) else 'ckpt config'})")
    print("[load] v10 config: " + " ".join(f"{k}={v}" for k, v in v10.items())
          + f" (ckpt carries {sum(k in ck_cfg for k in V10_DEFAULTS)}/{len(V10_DEFAULTS)} keys; rest legacy defaults)")

    ct, cp, ch = init_camera_head_modules(model.config)
    model.camera_tokens, model.camera_projector, model.camera_head = ct, cp, ch
    # Stage-2 ckpts trained the heads against a LoRA-ADAPTED LLM. Evaluating the
    # heads on the un-adapted base LLM would measure the wrong features, so apply
    # the saved adapter first. Stage-1 (head-only) ckpts have no "lora" key and
    # skip this entirely. The adapter dir defaults to lora_<tag> next to the ckpt
    # (matches save_heads), with the recorded lora_dir as a fallback.
    lora_state = None
    if sd.get("lora"):
        from peft import PeftModel
        tag = "final" if "final" in os.path.basename(ckpt_path) else f"step{sd.get('step')}"
        lora_dir = os.path.join(os.path.dirname(os.path.abspath(ckpt_path)), f"lora_{tag}")
        if not os.path.isdir(lora_dir):
            lora_dir = sd.get("lora_dir", lora_dir)
        model.model.language_model = PeftModel.from_pretrained(
            model.model.language_model, lora_dir)
        if merge_lora:
            # legacy: merge (no overhead). W_bf16 += delta rounds the delta to the bf16
            # grid of W, deleting elements below half an ulp: fine for the bf16-trained
            # legacy adapters (kept for v9 parity), not for fp32 (--master_fp32) ones.
            model.model.language_model = model.model.language_model.merge_and_unload()
            lora_state = "merged"
            print(f"[load] LoRA adapter applied + merged from {lora_dir}")
        else:
            # base(x) + B(A(x)) * scaling, exactly the training forward (the adapter is
            # cast to bf16 with the model below, as bf16 autocast does in training).
            lora_state = "unmerged"
            print(f"[load] LoRA adapter applied UNMERGED from {lora_dir} "
                  f"({'master_fp32 ckpt' if master else 'override'}: base(x) + B(A(x)) as in training)")
    vit_load = None
    if ck_cfg.get("vit_train"):
        from vit_train import attach_for_eval as _vit_attach
        vit_load = _vit_attach(model, ckpt_path, sd)
    model.camera_tokens.data = sd["camera_tokens"].to(torch.bfloat16)
    model.camera_projector.load_state_dict(sd["camera_projector"])
    model.camera_head.load_state_dict(sd["camera_head"])
    if v10["scale_head_type"] is not None:
        # Factory (model/camera_head_wrapper.py): "linear_pool" = the legacy
        # nn.Linear(rec_embed_dim, 1); "mlp_frame" = the per-frame FrameScaleHead.
        model.camera_scale_head = init_camera_scale_head(model.config)
        model.camera_scale_head.load_state_dict(sd["camera_scale_head"])
        model.camera_scale_head.to(device, torch.bfloat16)
        print(f"[load] camera_scale_head ({v10['scale_head_type']}) restored from ckpt (step {sd.get('step')})")
    has_depth = "depth_head" in sd
    if has_depth:
        model.depth_head.load_state_dict(sd["depth_head"])
        print(f"[load] depth_head weights restored from ckpt (step {sd.get('step')})")
    else:
        print("[load] WARNING: ckpt has no depth_head — depth metrics use the BASE "
              "(pretrained, untrained-on-this-data) depth head.")
    model.to(device, torch.bfloat16).eval()
    model.camera_tokens.data = model.camera_tokens.data.to(device, torch.bfloat16)
    if heads_fp32:
        # The pose / scale heads in fp32 like their fp32 training (the forward casts each
        # head's input to its own parameter dtype). Re-load the checkpoint tensors after
        # the cast: model.to(bf16) above already rounded the loaded values.
        for name in head_names:
            mod = getattr(model, name, None)
            if mod is not None and heads_fp32_by[name]:
                mod.float()
                if name in sd:
                    mod.load_state_dict(sd[name])
        print(f"[load] fp32 heads: {[n for n in head_names if heads_fp32_by[n]]} "
              f"({'as saved in the ckpt' if heads_override is None else 'override'}; checkpoint values re-loaded)")
    model.uspace_load = {"master_fp32": master, "heads_fp32": bool(heads_fp32), "lora": lora_state,
                        "heads_dtype": {n: ("fp32" if heads_fp32_by[n] else "bf16") for n in head_names
                                        if getattr(model, n, None) is not None}}
    if vit_load is not None:
        model.uspace_load["vit_train"] = vit_load
    return proc, model, has_depth


def _saved_fp32(sd, name):
    """True iff the checkpoint saved module `name`'s floating tensors in fp32."""
    st = sd.get(name) if isinstance(sd, dict) else None
    if not isinstance(st, dict):
        return False
    for v in st.values():
        if torch.is_tensor(v) and v.is_floating_point():
            return v.dtype == torch.float32
    return False


def add_load_args(ap):
    """--heads_fp32 / --no_heads_fp32 and --merge_lora / --no_merge_lora (default: from
    the checkpoint, see load_model)."""
    ap.add_argument("--heads_fp32", dest="heads_fp32", action="store_true", default=None,
                    help="force camera_projector / camera_head / scale head to fp32 (default: each "
                         "head in the dtype the ckpt saved it in: fp32 for --master_fp32 ckpts, bf16 "
                         "for v9-era ones)")
    ap.add_argument("--no_heads_fp32", dest="heads_fp32", action="store_false",
                    help="force the bf16 heads (legacy eval numerics)")
    ap.add_argument("--merge_lora", dest="merge_lora", action="store_true", default=None,
                    help="force merging the LoRA adapter into the bf16 base (default: unmerged for "
                         "--master_fp32 ckpts, merged for legacy ones)")
    ap.add_argument("--no_merge_lora", dest="merge_lora", action="store_false",
                    help="force the unmerged adapter")


def metric_anchor_of(cfg, source):
    """The (anchor_stat, anchor_max_range_m) pair behind scale_err_f0 / depth_norm (and the
    GT-free normalizer of anchor ckpts), as recorded in every output JSON."""
    return {"anchor_stat": cfg["anchor_stat"], "anchor_max_range_m": float(cfg["anchor_max_range_m"]),
            "from": source}


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def legacy_overlap_table(mdir):
    """<manifest dir>/legacy_overlap.json (diagnostics/build_manifests.py), or {}."""
    try:
        return json.load(open(os.path.join(mdir, "legacy_overlap.json")))
    except (OSError, ValueError):
        return {}


def evo_version():
    """The evo version behind pose_cambrian_aligned (ATE_m / RPE). The paper numbers use evo 1.31.0
    (requirements-eval.txt)."""
    try:
        import evo
    except Exception:  # noqa: BLE001
        return None
    v = getattr(evo, "__version__", None)
    if not v:
        try:
            from importlib import metadata
            v = metadata.version("evo")
        except Exception:  # noqa: BLE001
            v = "unknown"
    return f"{v} ({os.path.dirname(os.path.abspath(evo.__file__))})"


def read_record_list(path, data_root=None):
    """Frozen record list (diagnostics/build_manifests.py): rows with record_key and the
    jsonl path relative to the data root. Returns (rows, {rel: abs path}); warns when a
    jsonl's md5 differs from the one recorded in the list's index.json."""
    data_root = data_root or DATA_ROOT
    rows = [json.loads(l) for l in open(path) if l.strip()]
    rels = []
    for r in rows:
        if r["jsonl"] not in rels:
            rels.append(r["jsonl"])
    abs_paths = {rel: (rel if os.path.isabs(rel) else os.path.join(data_root, rel)) for rel in rels}
    idx_path = os.path.join(os.path.dirname(os.path.abspath(path)), "index.json")
    if os.path.isfile(idx_path):
        inputs = json.load(open(idx_path)).get("inputs", {})
        for rel, p in abs_paths.items():
            want = (inputs.get(rel) or {}).get("md5")
            if want and os.path.isfile(p) and _md5(p) != want:
                print(f"[eval] WARNING: {rel} md5 differs from {idx_path} (the frozen list may not match)")
    return rows, abs_paths


def select_records(scenes, rows):
    """ds.scenes restricted to the record list, in list order (strict: every record must exist)."""
    from dataset_scene_recon import _jsonl_key
    by_key = {f"{_jsonl_key(sc.get('_jsonl_path', ''))}:{sc.get('_line_no')}": sc for sc in scenes}
    missing = [r["record_key"] for r in rows if r["record_key"] not in by_key]
    if missing:
        raise SystemExit(f"[eval] {len(missing)} record_list entries not found in the jsonls "
                         f"(first: {missing[:3]}) — the frozen list does not match the data")
    return [by_key[r["record_key"]] for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="camera_head_*.pt from training")
    ap.add_argument("--jsonl", default=None,
                    help="comma-separated eval jsonl(s); each scene's `source` tags its bucket "
                         "(optional with --record_list: defaults to the list's jsonls)")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--max_pixels", type=int, default=262144)
    ap.add_argument("--limit", type=int, default=0, help=">0: cap scenes PER jsonl")
    ap.add_argument("--no_depth", action="store_true", help="skip depth metrics (faster)")
    ap.add_argument("--num_shards", type=int, default=1,
                    help=">1: split the scene list into this many index-interleaved shards "
                         "(scene i goes to shard i %% num_shards) so N single-GPU processes "
                         "can evaluate in parallel; merge with merge_eval_shards.py")
    ap.add_argument("--shard_idx", type=int, default=0, help="this process's shard index")
    # Streaming attention regime. Default (all None) = restore from the ckpt's
    # saved config so eval matches training exactly. Set these only for explicit
    # A/B (e.g. --no_stream_attn to measure the dense-attention baseline).
    ap.add_argument("--enable_stream_attn", dest="enable_stream_attn",
                    action="store_true", default=None,
                    help="force streaming block-causal mask on (default: from ckpt)")
    ap.add_argument("--no_stream_attn", dest="enable_stream_attn",
                    action="store_false",
                    help="force dense (non-streaming) attention (A/B baseline)")
    ap.add_argument("--keyframe_stride", type=int, default=None,
                    help="override language-visible keyframe stride K (default: from ckpt)")
    ap.add_argument("--intra_frame_bidirectional", dest="intra_frame_bidirectional",
                    action="store_true", default=None,
                    help="force intra-frame bidirectional visual attention on "
                         "(default: from ckpt)")
    ap.add_argument("--no_intra_frame_bidirectional", dest="intra_frame_bidirectional",
                    action="store_false",
                    help="force intra-frame visual attention causal (A/B)")
    ap.add_argument("--out_json", default=None,
                    help="where to dump the per-source metric table (JSON); default "
                         "outputs/metric/<exp>/scene_recon_eval.json where <exp> is the "
                         "checkpoint's parent dir name, so runs don't overwrite each other")
    # ---- Depth and pose ----
    ap.add_argument("--pad_short", type=str2bool, default=True,
                    help="True (legacy): short records are padded to --frames by repeating the "
                         "last frame; False (v10 in-domain protocol): n = min(frames, total)")
    ap.add_argument("--record_list", default=None,
                    help="frozen record list (jsonl with record_key + jsonl relative to "
                         "--data_root); "
                         "evaluates exactly these records, in list order")
    ap.add_argument("--data_root", default=None,
                    help="root of the --record_list jsonl paths (default $USPACE_DATA_ROOT)")
    ap.add_argument("--identity_baseline", action="store_true",
                    help="also score the identity-rotation predictor on the same windows")
    ap.add_argument("--no_cambrian", action="store_true",
                    help="skip the evo (Cambrian-P) aligned pose table (when evo is not installed)")
    ap.add_argument("--exclude_overlap", default="",
                    help="comma list of legacy training sets (<manifest dir>/legacy_overlap.json: "
                         "v9, legacy6): drop the --record_list records that overlap their training "
                         "images (a legacy ckpt is otherwise scored in-sample on them)")
    add_load_args(ap)
    ap.add_argument("--traj_anchor_stat", default=None, choices=["median", "mean", "cell_median"],
                    help="traj ckpts only: the frame-0 anchor statistic of depth_norm / scale_err_f0 "
                         "(default: the ckpt config's: mean for the v10 arms, legacy 'median' for "
                         "pre-v10 ckpts); compared runs must use one pair")
    ap.add_argument("--traj_anchor_cap", type=float, default=None,
                    help="traj ckpts only: metric cap (m) of that statistic (default: ckpt config; "
                         "50 for the v10 arms, legacy 80)")
    args = ap.parse_args()

    # Key the metrics file by experiment (the ckpt's parent dir) so a later run lands in its own subdir
    # instead of clobbering this one.
    if args.out_json is None:
        exp = os.path.basename(os.path.dirname(os.path.abspath(args.ckpt)))
        args.out_json = os.path.join(PROJECT, "outputs", "metric", exp, "scene_recon_eval.json")
    if args.jsonl is None and args.record_list is None:
        ap.error("one of --jsonl / --record_list is required")

    stream_override = {
        "enable_stream_attn": args.enable_stream_attn,   # None = use ckpt
        "keyframe_stride": args.keyframe_stride,          # None = use ckpt
        "stream_intra_frame_bidirectional": args.intra_frame_bidirectional,  # None = ckpt
    }
    proc, model, has_depth = load_model(args.ckpt, stream_override=stream_override,
                                        heads_fp32=args.heads_fp32, merge_lora=args.merge_lora)
    cfg = v10_cfg(model.config)
    geom_norm = cfg["geom_norm"]
    collator = make_collator(proc, model.config, args.max_pixels)
    # Metric-family settings: traj ckpts may score depth_norm / scale_err_f0 with another
    # anchor statistic than their config (pre-v10 ckpts: median / 80), for comparability
    # with the anchor arms.
    mcfg = dict(cfg)
    ma_src = "ckpt"
    if geom_norm != "anchor":
        if args.traj_anchor_stat:
            mcfg["anchor_stat"] = args.traj_anchor_stat
            ma_src = "cli"
        if args.traj_anchor_cap is not None:
            mcfg["anchor_max_range_m"] = float(args.traj_anchor_cap)
            ma_src = "cli"
    print(f"[eval] metric anchor statistic: {mcfg['anchor_stat']} @ {mcfg['anchor_max_range_m']:g} m "
          f"(from {ma_src}); depth normalizer of anchor ckpts: GT-free (oracle-mask rows = diagnostic)")

    # Build a deterministic dataset (interval=1, window from index 0) per the
    # eval protocol: same window every time so numbers are reproducible.
    rl_rows = None
    if args.record_list:
        rl_rows, rl_paths = read_record_list(args.record_list, args.data_root)
        paths = list(rl_paths.values())
    if args.jsonl:
        paths = [p.strip() for p in args.jsonl.split(",") if p.strip()]
    ds_kw = _v10_kwargs(SceneReconDataset, pad_short=args.pad_short, **geom_kwargs(model.config))
    if not args.pad_short and "pad_short" not in ds_kw:
        raise SystemExit("[eval] --pad_short False needs the v10 SceneReconDataset (pad_short kwarg)")
    ds = SceneReconDataset(paths if len(paths) > 1 else paths[0],
                           frames=args.frames, min_interval=1, max_interval=1,
                           deterministic=True, **ds_kw)
    excl = [x for x in args.exclude_overlap.split(",") if x]
    if excl and rl_rows is None:
        raise SystemExit("[eval] --exclude_overlap applies to a --record_list (its legacy_overlap.json)")
    legacy_warn = None
    if rl_rows is not None:
        ov_tab = legacy_overlap_table(os.path.dirname(os.path.abspath(args.record_list)))
        if excl:
            drop = set()
            for name in excl:
                if name not in (ov_tab.get("records") or {}):
                    raise SystemExit(f"[eval] --exclude_overlap {name}: not in legacy_overlap.json")
                drop |= set(ov_tab["records"][name])
            n0 = len(rl_rows)
            rl_rows = [r for r in rl_rows if r["record_key"] not in drop]
            print(f"[eval] --exclude_overlap {','.join(excl)}: dropped {n0 - len(rl_rows)} of {n0} records")
        else:
            hits = {name: sum(r["record_key"] in set((ov_tab.get("records") or {}).get(name) or [])
                              for r in rl_rows)
                    for name, st in (ov_tab.get("sets") or {}).items()
                    if any(pat in os.path.realpath(args.ckpt) + " " + os.path.abspath(args.ckpt)
                           for pat in st.get("ckpt_patterns") or [])}
            hits = {k: v for k, v in hits.items() if v}
            if hits:
                legacy_warn = (f"ckpt matches legacy training set(s) {hits} (records of the list in its "
                               f"training data: scored in-sample); --exclude_overlap to drop them")
                print(f"[eval] WARNING: {legacy_warn}")
        ds.scenes = select_records(ds.scenes, rl_rows)
        print(f"[eval] record_list {args.record_list}: {len(ds.scenes)} records")
    if args.limit > 0:
        # keep up to `limit` scenes per source so a 5100-seq set doesn't dwarf MP3D
        by_src, kept = defaultdict(int), []
        for sc in ds.scenes:
            s = sc.get("source", "unknown")
            if by_src[s] < args.limit:
                kept.append(sc); by_src[s] += 1
        ds.scenes = kept
    if args.num_shards > 1:
        # Index-interleaved sharding: the scene list is a concatenation of
        # per-source jsonls (one big source can dominate the tail, e.g. HM3D),
        # so mod-N assignment spreads every source evenly across shards.
        ds.scenes = [sc for i, sc in enumerate(ds.scenes)
                     if i % args.num_shards == args.shard_idx]
        print(f"[eval] shard {args.shard_idx}/{args.num_shards}: {len(ds.scenes)} scenes")
    print(f"[eval] {len(ds.scenes)} scenes | frames={args.frames} pad_short={args.pad_short} "
          f"geom_norm={geom_norm}")

    pose_acc = defaultdict(list)    # source -> list of per-scene pose dicts
    cambrian_pose_acc = defaultdict(list)  # source -> list of Cambrian/evo metric dicts
    depth_acc = defaultdict(list)   # source -> list of (metric, si) per frame
    v10_acc = defaultdict(list)     # source -> list of per-window v10 dicts
    ident_acc = defaultdict(list)   # source -> list of per-window identity-baseline dicts
    to_metric_labels = {}
    for i in range(len(ds)):
        sc = ds.scenes[i]
        src = sc.get("source", "unknown")
        split = sc.get("_split", "unknown")
        if src in ("argoverse2", "av2") and split in ("val", "test"):
            src = f"{src}_{split}"
        item = ds[i]
        batch = collator([item])
        mi = to_cuda(batch)
        with torch.no_grad():
            out = model(**mi)

        pred9 = out.camera_pred[0].float().cpu().numpy()
        gt9 = mi["camera_pose_labels"][0].float().cpu().numpy()
        pred_scale = None
        if getattr(out, "camera_scale_pred", None) is not None:
            pred_scale = float(out.camera_scale_pred[0].float().cpu())
        gt_scale = float(mi["pose_scales"][0]) if "pose_scales" in mi else None
        n = min(pred9.shape[0], gt9.shape[0])
        pred9n, gt9n = pred9[:n], gt9[:n]
        pose_acc[src].append(pose_metrics(pred9n, gt9n, pred_scale=pred_scale, gt_scale=gt_scale))
        if not args.no_cambrian:
            cambrian_pose_acc[src].append(cambrian_aligned_metrics(pred9n, gt9n, gt_scale=gt_scale))

        # v10 families (unique frames); record_key ties a row to the frozen list.
        key = item.get("sample_key") or f"{sc.get('_jsonl_path')}:{sc.get('_line_no')}"
        row = window_v10(out, mi, mcfg, 0, item=item, with_depth=not args.no_depth)
        row.update(record_key=key, scene=item.get("scene"), source=src)
        v10_acc[src].append(row)
        if args.identity_baseline:
            keep = unique_positions(mi["frame_ids"][0] if "frame_ids" in mi else None, n)
            ident_acc[src].append({"record_key": key, "source": src, **identity_metrics(gt9n, keep)})
        if not to_metric_labels:
            to_metric_labels = {m: to_metric(out, mi, mcfg, m, 0)["label"] for m in ("causal", "offline")}
            if geom_norm == "anchor":
                to_metric_labels["oracle_causal"] = to_metric(out, mi, mcfg, "causal", 0, normalizer="oracle")["label"]

        if not args.no_depth and out.depth_pred is not None:
            gt_depths = mi["pixel_depth_labels"][0]  # (N,H,W)
            legacy_preds, gt_mult = out.depth_pred, 1.0
            if geom_norm == "anchor":
                # Anchor labels are depth / sigma0: the legacy table scores the offline
                # metric depth (GT-free normalizer) against the GT in source units (the
                # traj ckpt's meaning); without a scale head, the self-normalised depth
                # against the labels.
                mo = to_metric(out, mi, mcfg, "offline", 0)
                if mo["depth"] is not None:
                    legacy_preds, gt_mult = mo["depth"], float(mi["pose_scales"][0])
                elif mo["depth_norm"] is not None:
                    legacy_preds = mo["depth_norm"]
            for fi, dp in enumerate(legacy_preds):
                if fi >= gt_depths.shape[0]:
                    break
                gt = gt_depths[fi] if gt_mult == 1.0 else gt_depths[fi] * gt_mult
                pd = dp
                if pd.shape != gt.shape:
                    pd = torch.nn.functional.interpolate(
                        pd[None, None].float(), size=gt.shape,
                        **_depth_interp_kwargs())[0, 0]
                met, si = depth_metrics(pd, gt)
                if met is not None:
                    depth_acc[src].append((met, si))
        if (i + 1) % 25 == 0:
            print(f"  ...{i+1}/{len(ds)}", flush=True)

    # ---------------------------- report -----------------------------------
    import datetime
    import code_stamp  # scene_recon/code_stamp.py: which scoring code produced this report
    inputs = {}
    for pth in paths:
        try:
            inputs[pth] = {"md5": code_stamp.md5_file(pth)}
        except OSError as exc:
            inputs[pth] = {"md5": None, "error": str(exc)}
    report = {
        "ckpt": os.path.abspath(args.ckpt),
        "frames": args.frames,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "jsonl": args.jsonl if args.jsonl else ",".join(paths),
        "geom_norm": geom_norm,
        "v10_config": cfg,
        "pad_short": bool(args.pad_short),
        "record_list": ({"path": os.path.abspath(args.record_list), "md5": _md5(args.record_list),
                         "records": len(rl_rows)} if rl_rows is not None else None),
        "identity_baseline": bool(args.identity_baseline),
        "to_metric": to_metric_labels,
        "legacy_depth_definition": ("raw depth prediction vs GT (meters)" if geom_norm != "anchor" else
                                    "offline metric depth (pred/sig_hat_gtfree x last-frame s) vs GT in "
                                    "source units"),
        "traj_anchor": ({"anchor_stat": mcfg["anchor_stat"], "anchor_max_range_m": mcfg["anchor_max_range_m"]}
                        if geom_norm != "anchor" else None),
        "metric_anchor": metric_anchor_of(mcfg, ma_src),
        "depth_normalizer": ("none (traj: raw metric depth)" if geom_norm != "anchor" else
                             "gtfree (depth_metric_*); oracle GT-mask (depth_metric_*_oraclemask, depth_norm)"),
        "selfnorm_train_mask": (cfg.get("anchor_selfnorm_mask") if geom_norm == "anchor" else None),
        "load": getattr(model, "uspace_load", None),
        "eval_code": code_stamp.eval_code_stamp(PROJECT),
        "inputs": inputs,
        "evo_version": (None if args.no_cambrian else evo_version()),
        "exclude_overlap": excl,
        "legacy_overlap_warning": legacy_warn,
        "turn_frame_deg": TURN_FRAME_DEG,
        "depth_cap_m": DEPTH_CAP_M,
        "pose": {}, "pose_cambrian_aligned": {}, "depth": {},
        "pose_per_scene": {}, "pose_cambrian_aligned_per_scene": {},
    }
    if not args.no_depth:
        for src in sorted(depth_acc):
            rows = depth_acc[src]
            if not rows:
                continue
            mt = [r[0] for r in rows]; si = [r[1] for r in rows]
            report["depth"][src] = {
                "frames": len(rows),
                "AbsRel": float(np.mean([m["AbsRel"] for m in mt])),
                "RMSE": float(np.mean([m["RMSE"] for m in mt])),
                "d1": float(np.mean([m["delta1"] for m in mt])),
                "AbsRel_si": float(np.mean([m["AbsRel"] for m in si])),
                "d1_si": float(np.mean([m["delta1"] for m in si])),
            }
    finish_report(report, pose_acc, cambrian_pose_acc, v10_acc, ident_acc)
    print_report(report)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[eval] metrics -> {args.out_json}")


def print_report(report):
    """The legacy tables (+ ALL / MACRO rows) and the v10 / identity tables."""
    nan = float("nan")

    def per_scene_all(name):
        rows = []
        for src in sorted(report.get(name, {})):
            rows += report[name][src]
        return rows

    pose, macro = report["pose"], report.get("macro", {})
    print("\n" + "=" * 78)
    print("POSE  (per-frame, anchored to frame 0; lower deg / higher % = better)")
    print("=" * 78)
    hdr = f"{'source':>10} | {'scenes':>6} | {'rotMed':>7} {'RRA@5':>6} {'RRA@15':>7} | {'tAng':>6} {'RTA@5':>6} {'RTA@15':>7} | {'ATE':>6} | {'lenR':>5} {'endR':>5} | {'s@10':>5} {'s@20':>5}"
    print(hdr); print("-" * len(hdr))

    def pose_line(name, n, d, s_stats):
        print(f"{name:>10} | {n:>6} | {avg(d,'rot_deg_med'):7.2f} {avg(d,'RRA@5'):6.1f} "
              f"{avg(d,'RRA@15'):7.1f} | {avg(d,'trans_ang_mean'):6.2f} {avg(d,'RTA@5'):6.1f} "
              f"{avg(d,'RTA@15'):7.1f} | {avg(d,'ATE'):6.3f} | "
              f"{avg(d,'metric_len_ratio'):5.2f} {avg(d,'metric_end_ratio'):5.2f} | "
              f"{s_stats.get('scale_ratio_acc_0.9_1.1', nan):5.1f} "
              f"{s_stats.get('scale_ratio_acc_0.8_1.2', nan):5.1f}")

    for src in sorted(pose):
        d = report["pose_per_scene"][src]
        pose_line(src, len(d), d, ratio_stats(d, "scale_ratio"))
    if len(pose) > 1:
        all_pose = per_scene_all("pose_per_scene")
        print("-" * len(hdr))
        pose_line("ALL", len(all_pose), all_pose, ratio_stats(all_pose, "scale_ratio"))
        m = macro.get("pose", {})
        g = lambda k: m.get(k, nan)  # noqa: E731
        print(f"{'MACRO':>10} | {len(pose):>6} | {g('rotMed'):7.2f} {g('RRA@5'):6.1f} {g('RRA@15'):7.1f} | "
              f"{g('tAng'):6.2f} {g('RTA@5'):6.1f} {g('RTA@15'):7.1f} | {g('ATE'):6.3f} | "
              f"{g('metric_len_ratio'):5.2f} {g('metric_end_ratio'):5.2f} | "
              f"{g('scale_ratio_acc_0.9_1.1'):5.1f} {g('scale_ratio_acc_0.8_1.2'):5.1f}")

    camb = report["pose_cambrian_aligned"]
    if camb:
        print("\n" + "=" * 78)
        print("CAMBRIAN-P ALIGNED POSE  (evo Sim(3): ATE / RPE trans / RPE rot)")
        print("=" * 78)
        hdr_c = f"{'source':>10} | {'scenes':>6} | {'ATE_m':>9} {'RPE_T_m':>9} {'RPE_R_deg':>10}"
        print(hdr_c); print("-" * len(hdr_c))
        for src in sorted(camb):
            d = camb[src]
            print(f"{src:>10} | {d['scenes']:>6} | {d['ATE_m']:9.4f} {d['RPE_T_m']:9.4f} {d['RPE_R_deg']:10.3f}")
        if len(camb) > 1:
            all_c = per_scene_all("pose_cambrian_aligned_per_scene")
            m = macro.get("pose_cambrian_aligned", {})
            print("-" * len(hdr_c))
            print(f"{'ALL':>10} | {len(all_c):>6} | {avg(all_c,'ATE_m'):9.4f} "
                  f"{avg(all_c,'RPE_T_m'):9.4f} {avg(all_c,'RPE_R_deg'):10.3f}")
            print(f"{'MACRO':>10} | {len(camb):>6} | {m.get('ATE_m', nan):9.4f} "
                  f"{m.get('RPE_T_m', nan):9.4f} {m.get('RPE_R_deg', nan):10.3f}")

    depth = report["depth"]
    if depth:
        print("\n" + "=" * 78)
        print("DEPTH (metric | *_si = after per-frame median-scale align)")
        print(f"  [{report.get('legacy_depth_definition', '')}]")
        print("=" * 78)
        hdr2 = f"{'source':>10} | {'frames':>6} | {'AbsRel':>7} {'RMSE':>7} {'d1':>6} | {'AbsRel_si':>9} {'d1_si':>6}"
        print(hdr2); print("-" * len(hdr2))
        for src in sorted(depth):
            d = depth[src]
            print(f"{src:>10} | {d['frames']:>6} | {d['AbsRel']:7.3f} {d['RMSE']:7.3f} {d['d1']:6.1f} | "
                  f"{d['AbsRel_si']:9.3f} {d['d1_si']:6.1f}")
        if len(depth) > 1:
            m = macro.get("depth", {})
            print("-" * len(hdr2))
            print(f"{'MACRO':>10} | {len(depth):>6} | {m.get('AbsRel', nan):7.3f} {m.get('RMSE', nan):7.3f} "
                  f"{m.get('d1', nan):6.1f} | {m.get('AbsRel_si', nan):9.3f} {m.get('d1_si', nan):6.1f}")

    v10 = report.get("v10") or {}
    if v10:
        print("\n" + "=" * 120)
        print(f"v10 (unique frames; geom_norm={report.get('geom_norm')}; "
              f"causal: {report.get('to_metric', {}).get('causal', '')})")
        print("=" * 120)
        hdr3 = (f"{'source':>12} | {'win':>4} | {'tRRA@5':>6} {'tRRA@15':>7} | {'ATE_met':>7} {'SE3c_m':>7} {'SE3o_m':>7} | "
                f"{'lenC':>5} {'lenO':>5} | {'sErr0':>5} {'sErrL':>5} | {'mC_AbsR':>7} {'mC_d1':>5} {'mO_AbsR':>7} "
                f"{'mCor_d1':>7} | "
                f"{'nrm_AbsR':>8} {'si_AbsR':>7} {'si_d1':>5}")
        print(hdr3); print("-" * len(hdr3))
        rows = [(src, v10[src]) for src in sorted(v10)]
        if len(v10) > 1:
            rows.append(("MACRO", macro.get("v10", {})))
        for src, d in rows:
            g = lambda k: d.get(k, nan)  # noqa: E731
            print(f"{src:>12} | {int(d.get('n_sources', d.get('windows', 0))):>4} | {g('turn_RRA@5'):6.1f} {g('turn_RRA@15'):7.1f} | "
                  f"{g('ATE_metric'):7.3f} {g('ATE_se3_m_causal'):7.3f} {g('ATE_se3_m_offline'):7.3f} | "
                  f"{g('abs_log_len_ratio_causal'):5.2f} {g('abs_log_len_ratio_offline'):5.2f} | "
                  f"{g('scale_err_f0'):5.2f} {g('scale_err_last'):5.2f} | "
                  f"{g('depth_metric_causal_AbsRel'):7.3f} {g('depth_metric_causal_d1'):5.1f} {g('depth_metric_offline_AbsRel'):7.3f} "
                  f"{g('depth_metric_causal_oraclemask_d1'):7.1f} | "
                  f"{g('depth_norm_AbsRel'):8.3f} {g('depth_si_AbsRel'):7.3f} {g('depth_si_d1'):5.1f}")
    ident = report.get("identity") or {}
    if ident:
        print("\nIDENTITY-ROTATION BASELINE (unique frames) vs the model")
        hdr4 = (f"{'source':>12} | {'win':>4} | {'rotMed_u':>8} {'RRA@15_u':>8} {'tRRA@15':>7} | "
                f"model: {'rotMed_u':>8} {'RRA@15_u':>8} {'tRRA@15':>7}")
        print(hdr4); print("-" * len(hdr4))
        rows = [(src, ident[src], v10.get(src, {})) for src in sorted(ident)]
        if len(ident) > 1:
            rows.append(("MACRO", macro.get("identity", {}), macro.get("v10", {})))
        for src, d, m in rows:
            print(f"{src:>12} | {int(d.get('n_sources', d.get('windows', 0))):>4} | "
                  f"{d.get('rot_deg_med_u', nan):8.2f} {d.get('RRA@15_u', nan):8.1f} {d.get('turn_RRA@15', nan):7.1f} | "
                  f"model: {m.get('rot_deg_med_u', nan):8.2f} {m.get('RRA@15_u', nan):8.1f} {m.get('turn_RRA@15', nan):7.1f}")
    print()


if __name__ == "__main__":
    main()
