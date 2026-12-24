"""
Dataset + collate for the nuScenes scene-reconstruction task (multi-frame
depth + camera pose), feeding DepthVLM's Qwen3VLForConditionalGeneration.

Reads `scene_recon.jsonl` (produced by extract_nuscenes_scene_recon.py), where
each line is ONE scene = one training sample with N consecutive CAM_FRONT frames.

This module is intentionally self-contained (lives under data_process/, not
utils/datasets.py) so the scene-recon experiment stays isolated until it
graduates into the main training path.

A produced batch (from `SceneReconCollator`) carries everything
`Qwen3VLForConditionalGeneration.forward` needs:
    input_ids, attention_mask            (with <camera> tokens inserted)
    pixel_values_videos, video_grid_thw  (the frames, via the video pathway)
    pixel_depth_labels   : list[(N, H, W)]   per-sample stacked sparse depth GT
    camera_pose_labels   : list[(N, 9)]      per-sample 9-DoF pose GT
plus the v10 geometry contract: pose_scales, is_metric,
geom_ok, frame_ids, depth_removed_frac and, with geom_norm="anchor", anchor_mask /
anchor_raynorm. geom_norm="traj" (default) reproduces the v9 labels exactly.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from transformers.image_utils import PILImageResampling
from torch.utils.data import Dataset

# Make `model` importable when this file is run from anywhere.
# uspace layout: repo root (holding `model`) is one level up from scene_recon/.
_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from model.vggt_imports import extri_intri_to_pose_encoding  # noqa: E402
from model.camera_head_wrapper import insert_camera_after_vision_end  # noqa: E402


SOURCE_TO_ID = {
    "unknown": 0,
    "hm3d": 1,
    "nuscenes": 2,
    "waymo": 3,
    "mp3d": 4,
    "scannetpp": 5,
    "argoverse2": 6,
    "av2": 6,
    "rxr": 7,
    "indooruav": 8,
    "tartanair": 9,
    "co3dv2": 10,
    "blendedmvs": 11,
    "ostbench": 12,
    "scannet": 13,
    "ca1m": 14,
    "wildrgbd": 15,
    "dynreplica": 16,
    "scannetpp_dslr": 17,
    "hypersim": 18,
    "megadepth": 19,
    "mvssynth": 20,
    "dl3dv": 21,
    "mapfree": 22,
    "scenenet": 23,
    "tartanair2": 24,
    "tartanair2mc": 25,
    "pointodyssey": 26,
    "tartanground": 27,
    "tartangroundmc": 28,
    "spring": 29,
    "ase": 30,
    "arkitscenes": 31,
    "megadepthx": 32,
    "vkitti2": 33,
    "kitti360": 34,
    "uco3d": 35,
    "infinigentraj": 36,
    "flyingindoors": 37,
    "3rscan": 38,
    "kubric": 39,
    "taskonomy": 40,
    "unreal4k": 41,
    "omniworld": 42,
    "aerialmegadepth": 43,
    "infinigensv": 44,
    "matrixcity": 45,
    "matrixcityaerial": 46,
}

# Is the source's depth / translation in METRIC units (meters)? Co3Dv2 and
# BlendedMVS are per-sequence arbitrary units. TartanAir is metric only with the
# corrected depth decode (_decode_tartanair_depth). rxr / indooruav are not in the
# v9/v10 mix and unverified -> False, like every unknown source. A record can
# override this with a boolean `is_metric` field (see source_is_metric).
SOURCE_IS_METRIC = {
    "hm3d": True,
    "mp3d": True,
    "nuscenes": True,
    "waymo": True,
    "argoverse2": True,
    "av2": True,
    "scannet": True,
    "scannetpp": True,
    "tartanair": True,
    "ca1m": True,        # laser-scan rendered depth + registered poses (v11)
    "wildrgbd": True,    # iPhone depth in mm, poses share its scale (reprojection 0.93-0.96)
    "dynreplica": True,  # Replica meshes, metric (reprojection 0.89-0.995, v11)
    "scannetpp_dslr": True,  # ScanNet++ DSLR fisheye -> pinhole HFoV 75-105, mesh-rendered depth (v12)
    "hypersim": True,  # Hypersim photoreal synthetic indoor, rendered metric depth (v12)
    "megadepth": False,  # MegaDepth v1 landmark MVS depth, D2-Net scene_info poses, non-metric (v13)
    "mvssynth": False,  # MVS-Synth GTA-V urban, rendered depth in game units (~0.1 m), non-metric (v13)
    "dl3dv": False,  # DL3DV-10K 480P, COLMAP poses + DA3 pose-conditioned pseudo-depth, non-metric (v13)
    "mapfree": True,  # Map-free (train), device-scaled SfM poses + DA3 metric pseudo-depth (v13)
    "scenenet": True,  # SceneNet RGB-D synthetic indoor, 320x240 HFoV 60 (fx != fy), rendered metric depth (v13)
    "tartanair2": True,  # TartanAirV2 6 cube cams (front = existing tartanair stream), one record per chunk x camera (v13)
    "tartanair2mc": True,  # TartanAirV2 multi-camera records (all 6 cams of a flight chunk), for covis windows (v13)
    "pointodyssey": True,  # PointOdyssey synthetic dynamic (humans/animals), Blender 960x540, Q0-filtered (v14)
    "tartanground": True,  # TartanGround ground-robot 6 cube cams 640x640 HFoV 90, one record per chunk x camera, Q0-filtered (v14)
    "tartangroundmc": True,  # TartanGround multi-camera records (all 6 cams of a flight chunk), for covis windows (v14)
    "spring": True,  # Spring Blender film 960x540 HFoV ~48, CUT3R-processed metric depth (far bg up to ~700 m) (v14)
    "ase": True,  # Aria Synthetic Environments 512x512 HFoV 81, ray depth converted to z (depth_z/), Q0-filtered (v14)
    "arkitscenes": True,  # ARKitScenes train (CUT3R highres laser depth + lowres LiDAR), minus CA-1M videos + eval blocklist (v14)
    "megadepthx": False,  # MegaDepth-X landmark MVS (COLMAP), non-metric, Q0-filtered (v14)
    "vkitti2": True,  # Virtual KITTI 2 (Scene01/02/06/18; Scene20 = KITTI eval drive excluded), sky depth -> 0 (v14)
    "kitti360": True,  # KITTI-360 perspective cam 00, sparse LiDAR depth, 2013 drives (disjoint from KITTI eval) (v14)
    "uco3d": False,  # uCO3D object videos, VGGT-Omega pseudo depth/pose (non-metric), Q0-filtered (v14)
    "infinigentraj": True,  # Infinigen Trajectory Videos 2K, procedural indoor 1024x1024, official layout split, Q0-filtered (v14)
    "flyingindoors": True,  # Infinigen2 Flying Indoors (left cam, 1280x720, dynamic procedural rooms), Part A (+B as it lands) (v14)
    "3rscan": True,  # 3RScan Tango RGB-D rescans (portrait rotated upright, depth 224x172), TEST refs excluded (ToU) (v14)
    "kubric": False,  # Kubric MOVi-F dynamic objects 512x512 (ray depth -> z), non-metric, Q0-filtered (v14)
    "taskonomy": True,  # Taskonomy tiny (34 Gibson buildings) 512x512 room records, views grouped by fixated point, Q0-filtered (v14)
    "unreal4k": True,  # UnrealStereo4K (CUT3R release, 9 scenes, left cam 682x384, mirrored left-handed world), Q0-filtered (v14)
    "omniworld": True,  # OmniWorld-Game subset (125 scenes, test splits dropped) 1280x720, engine depth x per-game metric scale, Q0-filtered (v14)
    "aerialmegadepth": False,  # AerialMegaDepth aerial+ground co-visibility chains (<=300 frames), MegaDepth-X normalisation, non-metric, Q0-filtered (v14)
    "infinigensv": True,  # Infinigen nature scenes (MatchLab stereo release, left cam 1280x720 HFoV 35.5, z depth), official val split (v14)
    "matrixcity": True,  # MatrixCity street (small+big city, 1000x1000 HFoV 90, |pitch|<=45, chunks <=300), metric, Q0-filtered (v14)
    "matrixcityaerial": False,  # MatrixCity small-city aerial blocks 1920x1080 HFoV 45, AMD normalisation (median->5), non-metric (v14)
    "co3dv2": False,
    "blendedmvs": False,
    "rxr": False,
    "indooruav": False,
    "ostbench": False,
    "unknown": False,
}


def source_is_metric(source: str, rec: dict | None = None) -> bool:
    """Per-record `is_metric` (bool) wins; else the SOURCE_IS_METRIC table; unknown -> False."""
    if rec is not None and isinstance(rec.get("is_metric"), bool):
        return rec["is_metric"]
    return bool(SOURCE_IS_METRIC.get(source, False))


# ----------------------------------------------------------------------------
# Depth-label sanitize (always on). Applied by the collator to EVERY
# sample in every mode, and by the dataset to the first fed frame before its
# anchor statistics. Zero = invalid everywhere downstream.
#   * all samples: zero non-finite, <= 0 and >= DEPTH_SANE_MAX (source units; a
#     1 km ceiling, generous for every metric source, and the Co3D float16
#     overflow garbage of up to ~6.5e4 is far above it);
#   * non-metric samples (arbitrary units): also zero d > 100 x the frame's median
#     valid depth (Co3D f16 outliers far beyond the object).
# ----------------------------------------------------------------------------
DEPTH_SANE_MAX = 1.0e3
NONMETRIC_MEDIAN_FACTOR = 100.0


def sanitize_depth(depth: np.ndarray, is_metric: bool) -> tuple[np.ndarray, int, int]:
    """Returns (clean float32 map, n_removed, n_nonzero_before). n_removed counts
    pixels that were non-zero (incl. NaN/inf/negative) and are zero afterwards. The
    input is never modified; it is returned as is (as float32) when nothing is removed."""
    d = np.asarray(depth, dtype=np.float32)
    with np.errstate(invalid="ignore"):
        ok = (d > 0) & (d < DEPTH_SANE_MAX)        # also False for NaN / +-inf
        if not is_metric and ok.any():
            ok &= d <= NONMETRIC_MEDIAN_FACTOR * np.median(d[ok])
    n_nonzero = int(np.count_nonzero(d))           # NaN counts as non-zero
    n_removed = n_nonzero - int(np.count_nonzero(ok))
    if n_removed == 0:
        return d, 0, n_nonzero
    return np.where(ok, d, np.float32(0.0)), n_removed, n_nonzero


# ----------------------------------------------------------------------------
# Anchor scale sigma0: a statistic of the frame-0 3D point
# distances dist = d * ||K^-1 [u+.5, v+.5, 1]|| over the ANCHOR MASK = sanitized
# depth > 0, on the stride-2 pixel grid (rows/cols 0, 2, 4, ...), and, for METRIC
# samples only, dist < anchor_max_range_m. The model recomputes the same statistic
# on its predicted frame-0 depth from (anchor_mask, anchor_raynorm), so the
# definitions below are the contract:
#   median      = numpy median (mean of the two middle values when n is even;
#                 torch: torch.quantile(x, 0.5), NOT torch.median)
#   mean        = arithmetic mean
#   cell_median = median over the non-empty cells of an 8x8 grid of the per-cell
#                 medians; pixel (v, u) of an (H, W) map is in cell
#                 (v * 8 // H) * 8 + (u * 8 // W)   (full-resolution v, u)
# n_valid = anchor-mask pixel count. Fallback (collator): n_valid < anchor_min_valid
# -> sigma0 = ANCHOR_PLACEHOLDER_SIGMA0[source] (1.0 for unknown), geom_ok=False.
# ----------------------------------------------------------------------------
ANCHOR_STATS = ("median", "mean", "cell_median")
ANCHOR_GRID_STRIDE = 2
ANCHOR_CELLS = 8

# Per-source median sigma0 (source units) from an anchor-statistic sweep
# (statistic "mean", cap 50 m; 300 training windows per source), used ONLY as the fallback
# placeholder when frame 0 has too few valid depth pixels. Such samples get
# geom_ok=False, which masks every loss whose value depends on sigma0 (depth,
# absolute T, scale), so the exact value (and its statistic) hardly matters.
ANCHOR_PLACEHOLDER_SIGMA0 = {
    "nuscenes": 13.418,
    "waymo": 21.069,
    "argoverse2": 25.245,
    "av2": 25.245,
    "mp3d": 4.160,
    "hm3d": 3.155,
    "scannet": 1.939,
    "scannetpp": 1.953,
    "tartanair": 7.880,
    "co3dv2": 15.333,
    "blendedmvs": 1.718,
    "ca1m": 1.596,       # v11 source_stats.py, 160 v10 windows, anchor mean @ 50 m
    "wildrgbd": 1.227,   # v11, 200 windows of derived_v11/wildrgbd_train_capped_4000
    "dynreplica": 2.844,   # v11, v10 windows of dynreplica_split train
    "scannetpp_dslr": 1.966,  # v12 placeholder (anchor mean@50 of train windows)
    "hypersim": 4.993,  # v12 measured: anchor mean@50 of train windows
    "megadepth": 5.833,  # v12-table, v13 measured: anchor mean of train windows (non-metric, no range cap)
    "mvssynth": 323.698,  # v12-table, v13 measured: anchor mean of train windows (non-metric, no range cap)
    "dl3dv": 7.28,  # v12-table, v13 measured: anchor mean of train windows (non-metric, no range cap)
    "mapfree": 5.333,  # v12 measured: anchor mean@50 of train windows
    "scenenet": 3.465,  # v12 measured: anchor mean@50 of train windows
    "tartanair2": 7.236,  # v12 measured: anchor mean@50 of train windows
    "tartanair2mc": 10.378,  # v12 measured: anchor mean@50 of train windows
    "pointodyssey": 5.319,  # v14 measured: anchor mean@50 of train windows
    "tartanground": 4.65,  # v14 measured: anchor mean@50 of train windows
    "tartangroundmc": 6.099,  # v14 measured: anchor mean@50 of train windows
    "spring": 11.917,  # v14 measured: anchor mean@50 of train windows
    "ase": 3.164,  # v14 measured: anchor mean@50 of train windows
    "arkitscenes": 1.548,  # v14 measured: anchor mean@50 of train windows
    "megadepthx": 6.248,  # v12-table, v13 measured: anchor mean of train windows (non-metric, no range cap)
    "vkitti2": 17.884,  # v14 measured: anchor mean@50 of train windows
    "kitti360": 13.263,  # v14 measured: anchor mean@50 of train windows
    "uco3d": 5.052,  # v12-table, v13 measured: anchor mean of train windows (non-metric, no range cap)
    "infinigentraj": 2.365,  # v14 measured: anchor mean@50 of train windows
    "flyingindoors": 2.655,  # v14 measured: anchor mean@50 of train windows
    "3rscan": 1.374,  # v14 measured: anchor mean@50 of train windows
    "kubric": 13.701,  # v12-table, v13 measured: anchor mean of train windows (non-metric, no range cap)
    "taskonomy": 2.965,  # v14 measured: anchor mean@50 of train windows
    "unreal4k": 7.14,  # v14 measured: anchor mean@50 of train windows
    "omniworld": 10.551,  # v14 measured: anchor mean@50 of train windows
    "aerialmegadepth": 5.625,  # v12-table, v13 measured: anchor mean of train windows (non-metric, no range cap)
    "infinigensv": 16.29,  # v14 measured: anchor mean@50 of train windows
    "matrixcity": 14.878,  # v14 measured: anchor mean@50 of train windows
    "matrixcityaerial": 5.242,  # v12-table, v13 measured: anchor mean of train windows (non-metric, no range cap)
}


def anchor_raynorm(K: np.ndarray, H: int, W: int) -> np.ndarray:
    """(H, W) float32 map of ||K^-1 [u+.5, v+.5, 1]|| (pixel-centre rays)."""
    Ki = np.linalg.inv(np.asarray(K, dtype=np.float64))
    u = np.arange(W, dtype=np.float64)[None, :] + 0.5
    v = np.arange(H, dtype=np.float64)[:, None] + 0.5
    x = Ki[0, 0] * u + Ki[0, 1] * v + Ki[0, 2]
    y = Ki[1, 0] * u + Ki[1, 1] * v + Ki[1, 2]
    z = Ki[2, 0] * u + Ki[2, 1] * v + Ki[2, 2]
    return np.sqrt(x * x + y * y + z * z).astype(np.float32)


def _anchor_cell_ids(H: int, W: int, stride: int = ANCHOR_GRID_STRIDE) -> np.ndarray:
    """Cell id (uint8, 0..63) of every stride-grid pixel, shape (ceil(H/stride), ceil(W/stride))."""
    rows = (np.arange(0, H, stride) * ANCHOR_CELLS) // H
    cols = (np.arange(0, W, stride) * ANCHOR_CELLS) // W
    return (rows[:, None] * ANCHOR_CELLS + cols[None, :]).astype(np.uint8)


def _cell_stat(vals: np.ndarray, cell: np.ndarray, reduce) -> float:
    """reduce() over the non-empty cells of the per-cell reduce() values."""
    order = np.argsort(cell, kind="stable")  # uint8 keys -> O(n) radix sort
    cs, vs = cell[order], vals[order]
    groups = np.split(vs, np.flatnonzero(np.diff(cs)) + 1)
    return float(reduce(np.array([reduce(g) for g in groups])))


def anchor_point_dists(depth: np.ndarray, K: np.ndarray, is_metric: bool,
                       max_range_m: float | None, raynorm: np.ndarray | None = None):
    """Anchor-mask selection of a SANITIZED depth map. Returns (dist, cell_ids, mask):
    dist / cell_ids = 1-D float64 / int arrays over the anchor-mask pixels, mask =
    (H, W) bool anchor mask. `raynorm` may pass a precomputed anchor_raynorm map."""
    d = np.asarray(depth, dtype=np.float32)
    H, W = d.shape
    s = ANCHOR_GRID_STRIDE
    if raynorm is None:
        Ki = np.linalg.inv(np.asarray(K, dtype=np.float64))
        u = np.arange(0, W, s, dtype=np.float64)[None, :] + 0.5
        v = np.arange(0, H, s, dtype=np.float64)[:, None] + 0.5
        x = Ki[0, 0] * u + Ki[0, 1] * v + Ki[0, 2]
        y = Ki[1, 0] * u + Ki[1, 1] * v + Ki[1, 2]
        z = Ki[2, 0] * u + Ki[2, 1] * v + Ki[2, 2]
        ray = np.sqrt(x * x + y * y + z * z).astype(np.float32)
    else:
        ray = raynorm[::s, ::s]
    dist = d[::s, ::s].astype(np.float64) * ray.astype(np.float64)
    ok = d[::s, ::s] > 0
    if is_metric and max_range_m is not None and max_range_m > 0:
        ok &= dist < float(max_range_m)
    mask = np.zeros((H, W), dtype=bool)
    mask[::s, ::s] = ok
    return dist[ok], _anchor_cell_ids(H, W, s)[ok], mask


def anchor_stats_from_dists(dist: np.ndarray, cell: np.ndarray,
                            stats=ANCHOR_STATS) -> dict:
    """{stat: value (nan when empty)} for the requested stats + n_valid."""
    out: dict = {"n_valid": int(dist.size)}
    for st in stats:
        if dist.size == 0:
            out[st] = float("nan")
        elif st == "median":
            out[st] = float(np.median(dist))
        elif st == "mean":
            out[st] = float(np.mean(dist))
        elif st == "cell_median":
            out[st] = _cell_stat(dist, cell, np.median)
        elif st == "cell_mean":  # sweep-only variant (not a valid anchor_stat)
            out[st] = _cell_stat(dist, cell, np.mean)
        else:
            raise ValueError(f"unknown anchor statistic {st!r}")
    return out


def compute_anchor_stats(depth: np.ndarray, K: np.ndarray, is_metric: bool,
                         max_range_m: float | None, stats=ANCHOR_STATS) -> dict:
    """Anchor statistics of ONE sanitized depth map (see the block comment above):
    {"median", "mean", "cell_median", "n_valid"} (stats nan when n_valid == 0)."""
    dist, cell, _ = anchor_point_dists(depth, K, is_metric, max_range_m)
    return anchor_stats_from_dists(dist, cell, stats)


# ----------------------------------------------------------------------------
# Window-sampling profiles. Per-source fields:
#   min_interval / max_interval  random temporal stride range
#   p_global             P(window = sorted random subset of ALL frames)
#   p_shuffle            P(shuffle the fed order after selection)
#   static_reweight_deg  record is "static" if max_i angle(R_i R_0^T) < this (0 = off)
#   p_static_keep        P(keep a static record; else resample a record of the source)
#   p_sparse             P(sparse window = K frames drawn from the WHOLE record, K ~ U[sparse_min,
#                        sparse_max], usually fewer than `frames`): the regime of the CO3D benchmark
#                        (10 random frames per orbit, neighbours >= 36 deg apart; EXPERIMENTS.md 4.7).
#                        Drawn before p_global; 0 = off (no RNG draw)
#   sparse_min / sparse_max   K range of a sparse window
#   p_sparse_shuffle     P(random fed order) for a sparse window (else sorted)
#   p_covis              P(co-visibility window, v12; drawn FIRST, 0 = off: no RNG draw). Needs a
#                        per-record precomputed overlap graph (scene_recon/tools/precompute_covis.py):
#                        record field "covis" (npz path, absolute or relative
#                        to the record's data root), else "<covis_dir>/<scene>.covis.npz". A record
#                        without a usable graph falls back to the index sampler below (counted).
#   covis_lo / covis_hi  a frame pair is "linked" if its overlap is in [lo, hi] (hi drops near-duplicates)
#   covis_kmin / covis_kmax   window size range (capped by `frames` and the record length)
#   covis_frac           a new frame must be linked to the anchor AND to >= frac of the picked frames
#   covis_rot_target     rotation-bin mix vs the anchor ("wide" / "flat" / "none" = uniform)
#   p_covis_shuffle      P(random order of the non-anchor frames; else capture order). The anchor
#                        is always fed first (anchor normalisation uses frame 0)
#   covis_dir            sidecar directory of <scene>.covis.npz ("" = record field only)
#   p_unified            P(Cambrian-P "unified + jitter" window, S1 simple; 0 = off: no RNG draw): n frames at
#                        linspace(0, total-1, n) over the WHOLE record, each shifted by U{-J..J}, J =
#                        int(total * unified_jitter), clipped to stay strictly increasing (capture order, no
#                        shuffle). Drawn after covis / sparse and the window size, before p_global
#   unified_jitter       the jitter fraction (Cambrian-P sample_jitter, e.g. 0.005; 0 = plain linspace)
# "legacy" = the v9 sampler for every source (the constructor's interval range, no
# new random draws). Every new draw is short-circuited when its probability is 0, so
# the legacy profile consumes exactly the v9 RNG sequence.
# ----------------------------------------------------------------------------
SAMPLING_FIELDS = ("min_interval", "max_interval", "p_global", "p_shuffle",
                   "static_reweight_deg", "p_static_keep",
                   "p_sparse", "sparse_min", "sparse_max", "p_sparse_shuffle",
                   "p_covis", "covis_lo", "covis_hi", "covis_kmin", "covis_kmax", "covis_frac",
                   "covis_rot_target", "p_covis_shuffle", "covis_dir", "p_unified", "unified_jitter")


def _sampling_entry(mn, mx, p_global, p_shuffle, static_deg, p_keep,
                    p_sparse=0.0, sparse_min=8, sparse_max=16, p_sparse_shuffle=1.0,
                    p_covis=0.0, covis_lo=0.2, covis_hi=0.9, covis_kmin=16, covis_kmax=32,
                    covis_frac=0.8, covis_rot_target="wide", p_covis_shuffle=0.5,
                    covis_dir="", p_unified=0.0, unified_jitter=0.0) -> dict:
    return dict(zip(SAMPLING_FIELDS, (int(mn), int(mx), float(p_global), float(p_shuffle),
                                      float(static_deg), float(p_keep), float(p_sparse),
                                      int(sparse_min), int(sparse_max), float(p_sparse_shuffle),
                                      float(p_covis), float(covis_lo), float(covis_hi),
                                      int(covis_kmin), int(covis_kmax), float(covis_frac),
                                      str(covis_rot_target), float(p_covis_shuffle),
                                      str(covis_dir or ""), float(p_unified), float(unified_jitter))))


SAMPLING_PROFILES = {
    "legacy": {},  # "default" is built from the constructor's min/max_interval
    "v10": {
        "default": _sampling_entry(1, 4, 0.0, 0.0, 0.0, 1.0),
        "nuscenes": _sampling_entry(1, 4, 0.0, 0.0, 3.0, 0.5),
        "waymo": _sampling_entry(1, 4, 0.0, 0.0, 3.0, 0.5),
        "argoverse2": _sampling_entry(1, 4, 0.0, 0.0, 3.0, 0.5),
        "mp3d": _sampling_entry(1, 4, 0.0, 0.0, 3.0, 0.5),
        "hm3d": _sampling_entry(1, 4, 0.0, 0.0, 3.0, 0.5),
        "scannet": _sampling_entry(1, 4, 0.2, 0.0, 0.0, 1.0),
        "scannetpp": _sampling_entry(1, 4, 0.2, 0.0, 0.0, 1.0),
        "tartanair": _sampling_entry(1, 12, 0.1, 0.0, 0.0, 1.0),
        "co3dv2": _sampling_entry(1, 6, 0.5, 0.25, 0.0, 1.0),
        "blendedmvs": _sampling_entry(1, 4, 1.0, 0.5, 0.0, 1.0),
        "ca1m": _sampling_entry(1, 4, 0.2, 0.0, 0.0, 1.0),        # like scannet (v11)
        "wildrgbd": _sampling_entry(1, 6, 0.5, 0.25, 0.0, 1.0),   # like co3dv2: orbit + random-order frames
        "dynreplica": _sampling_entry(1, 12, 0.1, 0.0, 0.0, 1.0), # like tartanair; slow cameras (stride-3 frames)
        "scannetpp_dslr": _sampling_entry(1, 8, 0.5, 0.0, 0.0, 1.0, 0.3, 6, 16, 0.5),  # v12
        "hypersim": _sampling_entry(1, 4, 0.5, 0.0, 0.0, 1.0, 0.2, 6, 16, 0.5),  # v12
        "megadepth": _sampling_entry(1, 8, 0.0, 0.0, 0.0, 1.0, 0.3, 6, 16, 0.5),  # v12
        "mvssynth": _sampling_entry(1, 8, 0.0, 0.0, 0.0, 1.0, 0.3, 6, 16, 0.5),  # v12
        "dl3dv": _sampling_entry(1, 8, 0.5, 0.0, 0.0, 1.0, 0.3, 6, 16, 0.5),  # v12
        "mapfree": _sampling_entry(1, 8, 0.5, 0.0, 0.0, 1.0, 0.3, 6, 16, 0.5),  # v12
        "scenenet": _sampling_entry(1, 8, 0.5, 0.0, 0.0, 1.0, 0.3, 6, 16, 0.5),  # v12
        "tartanair2": _sampling_entry(1, 12, 0.1, 0.0, 0.0, 1.0),  # v12
        "tartanair2mc": _sampling_entry(1, 12, 0.1, 0.0, 0.0, 1.0),  # v12
        "pointodyssey": _sampling_entry(1, 12, 0.1, 0.0, 0.0, 1.0),  # v14
        "tartanground": _sampling_entry(1, 12, 0.1, 0.0, 0.0, 1.0),  # v14
        "tartangroundmc": _sampling_entry(1, 12, 0.1, 0.0, 0.0, 1.0),  # v14
        "spring": _sampling_entry(1, 8, 0.1, 0.0, 0.0, 1.0),  # v14
        "ase": _sampling_entry(1, 8, 0.5, 0.0, 0.0, 1.0, 0.3, 6, 16, 0.5),  # v14
        "arkitscenes": _sampling_entry(1, 4, 0.2, 0.0, 0.0, 1.0),  # v14
        "megadepthx": _sampling_entry(1, 8, 0.0, 0.0, 0.0, 1.0, 0.3, 6, 16, 0.5),  # v14
        "vkitti2": _sampling_entry(1, 4, 0.0, 0.0, 3.0, 0.5),  # v14
        "kitti360": _sampling_entry(1, 4, 0.0, 0.0, 3.0, 0.5),  # v14
        "uco3d": _sampling_entry(1, 6, 0.5, 0.25, 0.0, 1.0, 0.35, 6, 16, 0.75),  # v14
        "infinigentraj": _sampling_entry(1, 8, 0.2, 0.0, 0.0, 1.0),  # v14
        "flyingindoors": _sampling_entry(1, 3, 0.2, 0.0, 0.0, 1.0),  # v14
        "3rscan": _sampling_entry(1, 2, 0.1, 0.0, 0.0, 1.0),  # v14
        "kubric": _sampling_entry(1, 3, 0.5, 0.0, 0.0, 1.0),  # v14
        "taskonomy": _sampling_entry(1, 4, 0.3, 0.0, 0.0, 1.0, 0.3, 6, 16, 0.5),  # v14
        "unreal4k": _sampling_entry(1, 8, 0.2, 0.0, 0.0, 1.0),  # v14
        "omniworld": _sampling_entry(1, 8, 0.2, 0.0, 3.0, 0.5),  # v14
        "aerialmegadepth": _sampling_entry(1, 8, 0.0, 0.0, 0.0, 1.0, 0.3, 6, 16, 0.5),  # v14
        "infinigensv": _sampling_entry(1, 12, 0.1, 0.0, 0.0, 1.0),  # v14
        "matrixcity": _sampling_entry(1, 2, 0.0, 0.0, 0.0, 1.0),  # v14
        "matrixcityaerial": _sampling_entry(1, 3, 0.0, 0.0, 0.0, 1.0),  # v14
    },
}
# v11 = v10 + sparse wide-baseline windows on the orbit sources: 35% of their windows are 6-16
# frames drawn over the whole record (3/4 of them in random order); the remaining 65% keep the
# v10 rule (p_global 0.5 of them, p_shuffle 0.25).
SAMPLING_PROFILES["v11"] = {
    **SAMPLING_PROFILES["v10"],
    "co3dv2": _sampling_entry(1, 6, 0.5, 0.25, 0.0, 1.0, 0.35, 6, 16, 0.75),
    "wildrgbd": _sampling_entry(1, 6, 0.5, 0.25, 0.0, 1.0, 0.35, 6, 16, 0.75),
}
_SOURCE_ALIASES = {"av2": "argoverse2"}

# ---------------------------------------------------------------------------
# v12 co-visibility windows. A covis npz holds, for one record
# (usually one scene), `ov` (N,N) float16 symmetric overlap, `rot` (N,N) uint8 relative
# rotation in degrees, `keys` (N,) frame keys (record frame "frame" field, else "image").
# Loaded lazily per worker (bounded LRU, missing files cached as None).
# ---------------------------------------------------------------------------
COVIS_ROT_EDGES = np.array([15.0, 30.0, 60.0, 90.0])   # bins 0-15/15-30/30-60/60-90/90+ deg
COVIS_ROT_TARGETS = {
    "wide": np.array([0.05, 0.10, 0.25, 0.30, 0.30]),
    "flat": np.array([0.20, 0.20, 0.20, 0.20, 0.20]),
    "none": None,
}
_COVIS_CACHE: "dict[Any, Any]" = {}
_COVIS_ORDER: list = []
_COVIS_MAX = 16


def _covis_cache_put(key, val):
    _COVIS_CACHE[key] = val
    _COVIS_ORDER.append(key)
    if len(_COVIS_ORDER) > _COVIS_MAX:
        _COVIS_CACHE.pop(_COVIS_ORDER.pop(0), None)
    return val


def unified_jitter_indices(total: int, n: int, jitter: float, rng) -> list[int]:
    """Cambrian-P "unified + jitter" window (cambrianp/datasets/rec_dataloading_utils.py, unified mode): n indices at
    linspace(0, total-1, n) (int) over the whole record; with J = int(total * jitter) > 0 each index moves by
    rng.randint(-J, J), clipped to [previous + 1, next linspace index - 1] (last: total - 1). Cambrian-P clips to
    >= previous (repeats allowed); here strictly increasing, so for total > n there are no repeated frames. J = 0:
    plain linspace, no RNG draw. rng: random.Random-like (the module `random` in the sampler)."""
    base = [int(x) for x in np.linspace(0, total - 1, n, dtype=int)]
    mj = int(total * float(jitter))
    if mj <= 0:
        return base
    out: list[int] = []
    for i, b in enumerate(base):
        hi = base[i + 1] - 1 if i < len(base) - 1 else total - 1
        lo = out[-1] + 1 if out else 0
        out.append(min(max(b + rng.randint(-mj, mj), lo), max(lo, hi)))
    return out


def covis_frame_key(fr: dict) -> str:
    """Key that aligns a record frame with a covis npz row."""
    return str(fr.get("frame") or fr.get("image") or "")


def _load_covis(path: str):
    """-> dict(ov, rot, keys) or None (missing / unreadable). Network-filesystem reads retried."""
    if path in _COVIS_CACHE:
        return _COVIS_CACHE[path]
    if not os.path.exists(path):
        return _covis_cache_put(path, None)
    import time
    out = None
    for t in range(4):
        try:
            with np.load(path, allow_pickle=False) as z:
                out = dict(ov=np.asarray(z["ov"]), rot=np.asarray(z["rot"]),
                           keys=[str(k) for k in z["keys"]])
            break
        except Exception:
            time.sleep(0.5 * (t + 1))
    if out is not None and not (out["ov"].shape == out["rot"].shape == (len(out["keys"]),) * 2):
        out = None
    return _covis_cache_put(path, out)


def covis_pick(O: np.ndarray, Rot: np.ndarray, a: int, k: int, lo: float, hi: float,
               frac: float, tgt, rng) -> list[int]:
    """anchor `a` + up to k-1 frames (v12_dslr_sim.covis_sampler rule "frac"). A candidate must be
    linked (overlap in [lo, hi]) to the anchor and to >= ceil(frac * #picked) picked frames (the
    anchor included); it is drawn rotation-stratified vs the anchor: weight = tgt[bin] / #candidates
    in the bin (tgt None = uniform). rng: random.Random-like. Returns picked indices, anchor first."""
    import math
    N = O.shape[0]
    anc = (O[a] >= lo) & (O[a] <= hi)
    anc[a] = False
    cnt = anc.astype(np.int32)        # #picked frames each frame is linked to (anchor included)
    free = anc.copy()                 # candidates must be linked to the anchor anyway
    rb = np.digitize(Rot[a].astype(np.float32), COVIS_ROT_EDGES) if tgt is not None else None
    pick = [int(a)]
    while len(pick) < k:
        need = math.ceil(frac * len(pick) - 1e-9)
        pool = np.flatnonzero(free & (cnt >= need))
        if pool.size == 0:
            break
        if tgt is None:
            j = int(pool[int(rng.random() * pool.size) % pool.size])
        else:
            b = rb[pool]
            w = tgt[b] / np.bincount(b, minlength=len(tgt))[b]
            c = np.cumsum(w)
            pos = int(np.searchsorted(c, rng.random() * c[-1], side="right"))
            j = int(pool[min(pos, pool.size - 1)])
        pick.append(j)
        free[j] = False
        oj = O[j]
        cnt += (oj >= lo) & (oj <= hi)
    return pick


def _record_max_rot_deg(rec: dict) -> float:
    """max_i angle(R_i R_0^T) in degrees over ALL frames of a record (w2c rotations)."""
    fr = rec.get("frames") or []
    if len(fr) < 2:
        return 0.0
    R = np.asarray([f["extrinsics_w2c"] for f in fr], dtype=np.float64)[:, :3, :3]
    tr = np.einsum("nij,ij->n", R, R[0])            # trace(R_i R_0^T)
    c = np.clip((tr - 1.0) / 2.0, -1.0, 1.0)
    c = np.where(np.isfinite(c), c, 1.0)
    return float(np.degrees(np.arccos(c)).max())


def _iter_jsonl_records(path: str, lazy: bool):
    """Records of one jsonl in file order (non-empty lines): parsed dicts, or record_store.LazyRecords (lazy_records)."""
    if lazy:
        from record_store import lazy_records
        yield from lazy_records(path)
        return
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _image_resample_from_env():
    mode = os.environ.get("SCENE_RECON_IMAGE_RESAMPLE", "").strip().lower()
    if mode in ("nearest", "nearest_neighbor"):
        return PILImageResampling.NEAREST
    if mode in ("bicubic", ""):
        return PILImageResampling.BICUBIC
    if mode == "bilinear":
        return PILImageResampling.BILINEAR
    raise ValueError(f"Unsupported SCENE_RECON_IMAGE_RESAMPLE={mode!r}")


DEFAULT_PROMPT = (
    "These are consecutive frames from a driving video. Estimate the metric "
    "depth of every pixel and the camera pose of each frame."
)
DEFAULT_SOLUTION = "OK, I will reconstruct the scene from these frames."


# ScanNet++ packs a whole scene into ONE .npz (rgb JPEG bytes + depth stack) to
# dodge the small-file penalty of network filesystems. Its jsonl frames reference members as
# "<npz_path>::<array_key>::<index>". Loading a ~200MB npz per __getitem__ frame
# would be crippling, so cache the opened NpzFile per worker (bounded LRU).
_NPZ_REF = "::"
_NPZ_CACHE: "dict[str, Any]" = {}
_NPZ_CACHE_ORDER: list[str] = []
_NPZ_CACHE_MAX = int(os.environ.get("USPACE_NPZ_CACHE_MAX", "4"))  # keep a few scenes hot; each sampled window hits one scene

# CRITICAL: cache the DECOMPRESSED array, not just the NpzFile handle. `npz[key]`
# re-decompresses + unpickles the ENTIRE object array (all frames' JPEGs) on EVERY
# access; _load_npz_rgb/_depth call it once per frame, so a 32-frame window
# decompresses the same ~130MB array 32 times (~21s). Caching npz[key] cuts a
# ScanNet++ scene read from ~28s to ~0.7s (30x). Keyed by (path, key).
_NPZ_ARR_CACHE: "dict[tuple[str, str], Any]" = {}
_NPZ_ARR_ORDER: list[tuple[str, str]] = []
_NPZ_ARR_MAX = int(os.environ.get("USPACE_NPZ_ARR_MAX", "8"))  # a hot scene needs its rgb_jpeg + depth_mm arrays


def _is_npz_ref(s: str) -> bool:
    return isinstance(s, str) and _NPZ_REF in s and s.split(_NPZ_REF)[0].endswith(".npz")


def _get_npz(path: str):
    """Return a cached NpzFile handle (bounded LRU, per-process)."""
    cached = _NPZ_CACHE.get(path)
    if cached is not None:
        return cached
    npz = np.load(path, allow_pickle=True, mmap_mode=None)
    _NPZ_CACHE[path] = npz
    _NPZ_CACHE_ORDER.append(path)
    if len(_NPZ_CACHE_ORDER) > _NPZ_CACHE_MAX:
        old = _NPZ_CACHE_ORDER.pop(0)
        try:
            _NPZ_CACHE.pop(old).close()
        except Exception:
            _NPZ_CACHE.pop(old, None)
    return npz


def _get_npz_array(path: str, key: str):
    """Return the DECOMPRESSED array npz[key], cached per (path, key). Avoids
    re-decompressing the whole object array on every per-frame access."""
    ck = (path, key)
    cached = _NPZ_ARR_CACHE.get(ck)
    if cached is not None:
        return cached
    arr = _get_npz(path)[key]  # decompress + unpickle ONCE
    _NPZ_ARR_CACHE[ck] = arr
    _NPZ_ARR_ORDER.append(ck)
    if len(_NPZ_ARR_ORDER) > _NPZ_ARR_MAX:
        _NPZ_ARR_CACHE.pop(_NPZ_ARR_ORDER.pop(0), None)
    return arr


def _load_npz_rgb(ref: str) -> Image.Image:
    """ref = '<npz>::rgb_jpeg::<i>' -> PIL RGB image (decoded from JPEG bytes)."""
    path, key, i = ref.split(_NPZ_REF)
    buf = _get_npz_array(path, key)[int(i)]
    arr = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def _load_npz_depth(ref: str, depth_scale: float) -> np.ndarray:
    """ref = '<npz>::depth_mm::<i>' -> float32 metric-meter depth (H,W)."""
    path, key, i = ref.split(_NPZ_REF)
    d = _get_npz_array(path, key)[int(i)].astype(np.float32)
    return d / depth_scale


def _decode_tartanair_depth(path: str, depth_clip: float = 65.0) -> np.ndarray:
    """TartanAir V2 depth: float32 meters packed into the 4 uint8 channels of the
    original *.png, read straight from the file. Decode exactly like the official
    TartanAir reader: cv2.imread(IMREAD_UNCHANGED).view("<f4") with NO channel
    reorder. (The old BGRA->RGBA reorder scrambled the float bytes: reprojection
    consistency 0.27 vs 0.94, median depth 2.0 m vs 5.6 m, and a fake "sky =
    32992.5 m" sentinel; v9 trained on those corrupted labels.) With the correct
    decode sky / far field reads ~6.55e4 m. Invalidate (set 0) anything non-finite,
    <= 0 or > depth_clip so the far field / sky doesn't poison the depth loss."""
    arr = _imread_retry(path, cv2.IMREAD_UNCHANGED)          # (H,W,4) uint8
    if arr.ndim != 3 or arr.shape[2] != 4 or arr.dtype != np.uint8:
        raise ValueError(f"TartanAir depth must be (H,W,4) uint8, got {arr.shape} "
                         f"{arr.dtype}: {path}")
    depth = np.ascontiguousarray(arr).view("<f4").squeeze(-1)  # (H,W) float32 m
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(depth) & (depth > 0) & (depth <= depth_clip)
    depth = np.where(ok, depth, 0.0)
    return depth.astype(np.float32)


def _decode_pfm_depth(path: str) -> np.ndarray:
    """BlendedMVS depth: PFM float32 (Pf = single channel), read straight from
    the original *.pfm. Header: 'Pf' / '<W> <H>' / '<scale>' (scale<0 = little-
    endian). PFM rows are bottom-to-top so we flipud. 0 = invalid. Metric meters."""
    with open(path, "rb") as f:
        header = f.readline().decode("latin-1").rstrip()
        if header not in ("Pf", "PF"):
            raise ValueError(f"not a PFM depth file: {path} (header={header!r})")
        dims = f.readline().decode("latin-1").split()
        w, h = int(dims[0]), int(dims[1])
        scale = float(f.readline().decode("latin-1").rstrip())
        dtype = "<f4" if scale < 0 else ">f4"
        data = np.frombuffer(f.read(w * h * 4), dtype=dtype).reshape(h, w)
    depth = np.flipud(data).astype(np.float32)          # PFM is bottom-up
    return np.where(depth > 0, depth, 0.0)


def _decode_co3d_depth(path: str) -> np.ndarray:
    """CO3Dv2 depth: float16 payload packed into a uint16 *.geometric.png, read
    straight from the original file. Reinterpret the 16-bit payload as float16.
    0 = invalid; the raw decode is already metric meters.

    NOTE: we intentionally do NOT apply depth_masks/*.png. CO3D's depth_masks are
    an ultra-conservative high-confidence mask covering only ~2-6% of pixels,
    whereas the geometric depth itself is valid over ~80-99% of pixels. Gating on
    the mask would throw away almost all depth supervision (and zero it out
    entirely on some low-res sequences whose mask is empty). We keep all depth>0."""
    raw = np.array(_pil_open_retry_raw(path)).astype(np.uint16)
    depth = np.frombuffer(raw.tobytes(), dtype=np.float16).astype(np.float32).reshape(raw.shape)
    # The float16 payload can hold +inf / NaN / overflow (float16 max 65504) for a
    # few corrupt pixels. `depth > 0` keeps +inf (inf>0 is True), which later NaNs
    # the SILog depth loss. Zero out anything non-finite or <=0 so only clean,
    # positive, finite metric depth survives. (SceneReconDataset treats 0 as
    # invalid everywhere downstream.)
    depth = np.where(np.isfinite(depth) & (depth > 0), depth, 0.0)
    return depth.astype(np.float32)


def _pil_open_retry_raw(path: str, retries: int = 4, sleep_s: float = 0.5):
    """Image.open WITHOUT convert('RGB') — for single-channel depth PNGs whose
    uint16 payload must survive intact. Same transient-retry logic as _pil_open_retry."""
    import time
    last = None
    for attempt in range(retries):
        try:
            im = Image.open(path)
            im.load()
            return im
        except Exception as exc:
            last = exc
            if attempt < retries - 1:
                time.sleep(sleep_s)
    raise RuntimeError(f"Image.open(depth) failed after {retries} attempts: {path} ({last})")


def _jsonl_key(jsonl_path: str) -> str:
    """Stable, collision-free jsonl identity for the sample_manifest / npz naming.
    Uses the last TWO path segments (parent dir + filename) because basenames are
    NOT unique — nuScenes/MP3D/Waymo/ScanNet++ all ship a 'scene_recon_train.jsonl'
    in different subdirs. e.g. 'nuscenes_scene_recon_6cam/scene_recon_train.jsonl'."""
    jsonl_path = str(jsonl_path)
    parent = os.path.basename(os.path.dirname(jsonl_path))
    return f"{parent}/{os.path.basename(jsonl_path)}"


def _imread_retry(path: str, flags=cv2.IMREAD_UNCHANGED, retries: int = 4, sleep_s: float = 0.5):
    """cv2.imread with retry. On network filesystems under high concurrency, imread
    occasionally returns None for a file that IS present and readable (transient
    I/O hiccup, not corruption). Retry a few times before giving up. Normal-path
    behaviour is unchanged (first read succeeds -> returns immediately)."""
    import time
    for attempt in range(retries):
        im = cv2.imread(path, flags)
        if im is not None:
            return im
        if attempt < retries - 1:
            time.sleep(sleep_s)
    raise RuntimeError(
        f"cv2.imread returned None after {retries} attempts (file exists="
        f"{os.path.exists(path)}): {path}"
    )


def _pil_open_retry(path: str, retries: int = 4, sleep_s: float = 0.5) -> Image.Image:
    """Image.open+convert with retry, for the same transient network-fs hiccups."""
    import time
    last = None
    for attempt in range(retries):
        try:
            return Image.open(path).convert("RGB")
        except Exception as exc:  # OSError/UnidentifiedImageError from a partial read
            last = exc
            if attempt < retries - 1:
                time.sleep(sleep_s)
    raise RuntimeError(f"Image.open failed after {retries} attempts: {path} ({last})")


# Unreadable-record redraw for training windows (SceneReconDataset.__getitem__).
_BAD_RECORD_TRIES = int(os.environ.get("USPACE_BAD_RECORD_TRIES", "8"))
_BAD_RECORD_MAX = int(os.environ.get("USPACE_BAD_RECORD_MAX", "500"))


class SceneReconDataset(Dataset):
    """One sample == one ONLINE-SAMPLED window from a scene.

    Each stored record is a full scene (all ~40 keyframes). On every
    __getitem__ we draw a window of `frames` frames with a RANDOM start and a
    RANDOM temporal interval (stride) — Cambrian-P's "temporal" sampling mode.
    This gives unlimited online augmentation: the same scene yields different
    windows / motion scales every epoch.

    v10: per-source sampling profiles
    (`sampling_profile` + `source_sampling` overrides), `pad_short`, record-level
    static reweighting, and per-item `is_metric` / `frame_ids` (fed order) /
    `anchor_stats` (frame-0 sigma0 statistics) / `record_index`. With all defaults
    the sampled windows consume exactly the v9 RNG sequence.
    """

    def __init__(
        self,
        jsonl_path: str | list[str],
        data_root: str | list[str | None] | None = None,
        frames: int | list[int] = 16,
        min_interval: int = 1,
        max_interval: int = 3,
        deterministic: bool = False,
        sample_manifest: str | None = None,
        sampling_profile: str = "legacy",
        source_sampling: dict | str | None = None,
        pad_short: bool = True,
        geom_norm: str = "traj",
        anchor_stat: str = "median",
        anchor_max_range_m: float = 80.0,
        anchor_min_valid: int = 256,
        require_anchor_depth: bool = False,
        aug_degrade: float = 0.0,
        lazy_records: bool = False,
    ):
        """
        Args:
            jsonl_path: path to scene_recon.jsonl (store-all-frames format), OR a
                list of such paths to MIX multiple datasets (e.g. nuScenes + MP3D).
                Each scene record carries its own `depth_path` semantics; a scene's
                data_root is the one matched by position (see `data_root`).
            data_root: root that a scene's RELATIVE `depth_path` is resolved
                against. May be a single value (applied to all jsonls) or a list
                aligned with `jsonl_path`. Defaults per-jsonl to the directory
                containing that jsonl. Records whose `depth_path`/`image` are
                already absolute ignore this (MP3D extractor emits absolute paths).
            frames: number of frames per sampled window, OR a list of candidate
                window sizes to sample from randomly each __getitem__ (e.g.
                [8, 16, 24, 32]). Variable-frame mode is disabled when a
                sample_manifest is active (the manifest pre-fixes frame indices for
                teacher-label alignment; mixing variable frames with a manifest
                would break that alignment). In that case the smallest value in the
                list is used as the fixed window size.
            min_interval / max_interval: random temporal stride range. For
                nuScenes @2Hz, interval=1 -> 2Hz (small motion), interval=3 ->
                ~0.67Hz (larger motion). Picked per __getitem__.
            deterministic: if True (eval), always take the first `frames`
                frames at interval=1 from index 0.
            sampling_profile: "legacy" (v9 sampler for every source, using
                min/max_interval) or "v10" (per-source table SAMPLING_PROFILES["v10"];
                its interval ranges replace min/max_interval).
            source_sampling: {source: {field: value}} merged onto the profile (a
                "default" entry applies to sources without their own entry); a JSON
                string or a path to a JSON file is also accepted.
            pad_short: True (v9) pads windows of short scenes by repeating the last
                index; False returns n = min(n, total) unique frames (also in
                deterministic mode).
            geom_norm / anchor_*: anchor settings. `anchor_stats` of the first fed
                frame are computed on the sanitized depth with this cap (metric
                samples only); the collator takes the same values.
            require_anchor_depth: re-draw a random window (<= 3 tries) whose first
                fed frame has n_valid < anchor_min_valid.
            lazy_records: False (default): every record is parsed into memory. True (training,
                scene_recon/record_store.py): records keep their top-level fields and read `frames` from the
                jsonl when accessed (index cached under record_store.INDEX_DIR); same items for the same RNG.
            A jsonl entry "path@w" weights that file: floor(w) copies of its records + a fixed subset of
                round(frac(w) * n) (record_store.apply_weight); plain paths are unchanged.
        """
        super().__init__()
        paths = [jsonl_path] if isinstance(jsonl_path, str) else list(jsonl_path)
        if isinstance(data_root, (list, tuple)):
            roots = list(data_root)
            assert len(roots) == len(paths), "data_root list must align with jsonl_path list"
        else:
            roots = [data_root] * len(paths)

        self.jsonl_paths = paths
        # `frames` may be a single int or a list of candidate window sizes.
        # When a sample_manifest is active the manifest pre-fixes exact frame
        # indices, so variable-frame mode would break teacher-label alignment;
        # in that case we fall back to the smallest candidate size.
        if isinstance(frames, (list, tuple)):
            _choices = sorted(set(int(f) for f in frames))
            # A single distinct value is just fixed-frame mode.
            self._frames_choices = _choices if len(_choices) > 1 else None
            self.frames = _choices[0]  # smallest; also the manifest-path window
        else:
            self._frames_choices = None
            self.frames = int(frames)
        self.min_interval = min_interval
        self.max_interval = max_interval
        self.deterministic = deterministic
        # Fixed-sampling manifest: {jsonl_basename: {line_no(str): [frame_idx,...]}}.
        # When set, __getitem__ uses these exact frame indices (overrides random
        # sampling) so training frames match the teacher pseudo-labels dumped
        # against the SAME manifest. See make_sample_manifest.py.
        self.sample_manifest = None
        if sample_manifest is not None:
            with open(sample_manifest) as mf:
                self.sample_manifest = json.load(mf)
            print(f"[SceneReconDataset] using sample_manifest: {sample_manifest} "
                  f"({sum(len(v) for v in self.sample_manifest.values())} entries)")

        # Each scene gets a `_data_root` attached so __getitem__ resolves relative
        # depth paths against the right dataset root even when jsonls are mixed.
        self.scenes: list[dict] = []
        per_src_counts: dict[str, int] = {}
        # A jsonl listed k times (list repeats, e.g. DSLR x5) is parsed ONCE and the same record dicts
        # are appended k times: self.scenes has the same order / length / content as k separate
        # parses (so sampling is bit-identical), with 1/k of the parsed memory. Safe because no code
        # mutates a record per entry (the only later write is the per-record `_max_rot_deg` cache).
        parsed: dict[tuple[str, str], list[dict]] = {}
        from record_store import apply_weight, split_weight
        for p, r in zip(paths, roots):
            p, weight = split_weight(p)
            root = r or os.path.dirname(os.path.abspath(p))
            recs = parsed.get((p, root))
            if recs is None:
                recs = parsed[(p, root)] = []
                line_no = 0  # per-jsonl index over NON-EMPTY records (stable manifest key)
                for rec in _iter_jsonl_records(p, lazy_records):
                    rec["_data_root"] = root
                    rec["_jsonl_path"] = p
                    rec["_line_no"] = line_no
                    line_no += 1
                    base = os.path.basename(p)
                    if "train" in base:
                        rec["_split"] = "train"
                    elif "val" in base or "validation" in base:
                        rec["_split"] = "val"
                    elif "test" in base:
                        rec["_split"] = "test"
                    else:
                        rec["_split"] = "unknown"
                    recs.append(rec)
            recs = apply_weight(recs, weight, p)
            self.scenes.extend(recs)
            for rec in recs:
                src = rec.get("source", "unknown")
                per_src_counts[src] = per_src_counts.get(src, 0) + 1
        # back-compat single-path attributes
        self.jsonl_path = paths[0]
        self.data_root = roots[0] or os.path.dirname(os.path.abspath(paths[0]))
        print(f"[SceneReconDataset] {len(self.scenes)} scenes from {len(paths)} jsonl(s)")
        print(f"  by source: {per_src_counts}")
        print(f"  frames={frames}, interval=[{min_interval},{max_interval}], "
              f"deterministic={deterministic}")

        # ---- v10 sampling / anchor settings ----
        if geom_norm not in ("traj", "anchor"):
            raise ValueError(f"geom_norm must be 'traj' or 'anchor', got {geom_norm!r}")
        if anchor_stat not in ANCHOR_STATS:
            raise ValueError(f"anchor_stat must be one of {ANCHOR_STATS}, got {anchor_stat!r}")
        self.pad_short = bool(pad_short)
        self.geom_norm = geom_norm
        self.anchor_stat = anchor_stat
        self.anchor_max_range_m = float(anchor_max_range_m)
        self.anchor_min_valid = int(anchor_min_valid)
        self.require_anchor_depth = bool(require_anchor_depth)
        # geo2 AUG: RGB-only degradation of training windows (0 = off: no RNG draw, identity)
        self.aug_degrade = float(aug_degrade)
        if not 0.0 <= self.aug_degrade <= 1.0:
            raise ValueError(f"aug_degrade must be in [0, 1], got {aug_degrade}")
        self.sampling_profile = sampling_profile
        self.sampling = self._build_sampling(sampling_profile, source_sampling)
        self._pool_key = None
        self._pools: dict[str, list[int]] = {}
        # Record-level static reweighting: per-record max rotation (degrees) from
        # frame 0 over ALL frames, stored on the record (`_max_rot_deg`) so it
        # survives callers that filter/shard `self.scenes` (eval does). In-memory
        # only; random windows only (never in deterministic / manifest mode).
        self._static_reweight = (not deterministic) and any(
            c["static_reweight_deg"] > 0 and c["p_static_keep"] < 1.0
            for c in self.sampling.values())
        print(f"  sampling_profile={sampling_profile}, pad_short={self.pad_short}, "
              f"geom_norm={geom_norm}, anchor_stat={anchor_stat}, "
              f"anchor_max_range_m={self.anchor_max_range_m:g}, "
              f"anchor_min_valid={self.anchor_min_valid}, "
              f"require_anchor_depth={self.require_anchor_depth}")
        if sampling_profile != "legacy" or source_sampling:
            for src in sorted(set(self.sampling) | set(per_src_counts)):
                print(f"    {src:12s} {self._source_cfg_by_name(src)}")
        if self._static_reweight:
            stat_n: dict[str, list[int]] = {}
            for rec in self.scenes:
                cfg = self._source_cfg(rec)
                if cfg["static_reweight_deg"] > 0 and cfg["p_static_keep"] < 1.0:
                    st = self._is_static(rec, cfg)
                    c = stat_n.setdefault(rec.get("source", "unknown"), [0, 0])
                    c[0] += int(st)
                    c[1] += 1
            print("  static records (max rot from frame 0 < static_reweight_deg): " + ", ".join(
                f"{s} {a}/{b} ({a / max(b, 1):.2f})" for s, (a, b) in sorted(stat_n.items())))

    def _build_sampling(self, profile: str, overrides) -> dict[str, dict]:
        """Effective per-source sampling table: profile, then `overrides` merged on top."""
        if profile not in SAMPLING_PROFILES:
            raise ValueError(f"sampling_profile must be one of {sorted(SAMPLING_PROFILES)}, "
                             f"got {profile!r}")
        if isinstance(overrides, str):
            text = overrides
            if os.path.exists(overrides):
                with open(overrides) as f:
                    text = f.read()
            overrides = json.loads(text)
        table = {"default": _sampling_entry(self.min_interval, self.max_interval, 0.0, 0.0, 0.0, 1.0)}
        for src, ent in SAMPLING_PROFILES[profile].items():
            table[src] = {**table["default"], **ent}
        overrides = dict(overrides or {})
        for key in sorted(overrides, key=lambda s: s != "default"):  # "default" first
            ov = overrides[key]
            bad = set(ov) - set(SAMPLING_FIELDS)
            if bad:
                raise ValueError(f"source_sampling[{key!r}]: unknown fields {sorted(bad)}")
            src = _SOURCE_ALIASES.get(key, key)  # "av2" configures "argoverse2"
            table[src] = {**table.get(src, table["default"]), **ov}
        for src, c in table.items():
            c["min_interval"], c["max_interval"] = int(c["min_interval"]), int(c["max_interval"])
            for k in ("p_global", "p_shuffle", "static_reweight_deg", "p_static_keep", "p_sparse",
                      "p_sparse_shuffle"):
                c[k] = float(c[k])
            c["sparse_min"], c["sparse_max"] = int(c["sparse_min"]), int(c["sparse_max"])
            for k in ("p_covis", "covis_lo", "covis_hi", "covis_frac", "p_covis_shuffle"):
                c[k] = float(c[k])
            c["covis_kmin"], c["covis_kmax"] = int(c["covis_kmin"]), int(c["covis_kmax"])
            c["covis_rot_target"], c["covis_dir"] = str(c["covis_rot_target"]), str(c["covis_dir"] or "")
            # (the constructor's own range is used exactly as the v9 sampler did)
            own = (c["min_interval"], c["max_interval"]) == (self.min_interval, self.max_interval)
            if not own and not (1 <= c["min_interval"] <= c["max_interval"]):
                raise ValueError(f"sampling[{src!r}]: need 1 <= min_interval <= max_interval: {c}")
            for k in ("p_global", "p_shuffle", "p_static_keep", "p_sparse", "p_sparse_shuffle"):
                if not 0.0 <= c[k] <= 1.0:
                    raise ValueError(f"sampling[{src!r}]: {k} must be in [0, 1]: {c}")
            if c["p_sparse"] > 0 and not 2 <= c["sparse_min"] <= c["sparse_max"]:
                raise ValueError(f"sampling[{src!r}]: need 2 <= sparse_min <= sparse_max: {c}")
            if c["static_reweight_deg"] < 0:
                raise ValueError(f"sampling[{src!r}]: static_reweight_deg must be >= 0: {c}")
            for k in ("p_covis", "covis_frac", "p_covis_shuffle"):
                if not 0.0 <= c[k] <= 1.0:
                    raise ValueError(f"sampling[{src!r}]: {k} must be in [0, 1]: {c}")
            c["p_unified"], c["unified_jitter"] = float(c["p_unified"]), float(c["unified_jitter"])
            if not 0.0 <= c["p_unified"] <= 1.0 or not 0.0 <= c["unified_jitter"] <= 0.5:
                raise ValueError(f"sampling[{src!r}]: need p_unified in [0, 1], unified_jitter in [0, 0.5]: {c}")
            if c["p_covis"] > 0:
                if not 0.0 <= c["covis_lo"] <= c["covis_hi"]:
                    raise ValueError(f"sampling[{src!r}]: need 0 <= covis_lo <= covis_hi: {c}")
                if not 2 <= c["covis_kmin"] <= c["covis_kmax"]:
                    raise ValueError(f"sampling[{src!r}]: need 2 <= covis_kmin <= covis_kmax: {c}")
                if c["covis_rot_target"] not in COVIS_ROT_TARGETS:
                    raise ValueError(f"sampling[{src!r}]: covis_rot_target must be one of "
                                     f"{sorted(COVIS_ROT_TARGETS)}: {c}")
        return table

    def _source_cfg_by_name(self, source: str | None) -> dict:
        src = _SOURCE_ALIASES.get(source, source)
        return self.sampling.get(src, self.sampling["default"])

    def _source_cfg(self, scene: dict | None) -> dict:
        return self._source_cfg_by_name(None if scene is None else scene.get("source", "unknown"))

    @staticmethod
    def _is_static(rec: dict, cfg: dict) -> bool:
        mr = rec.get("_max_rot_deg")
        if mr is None:
            mr = rec["_max_rot_deg"] = _record_max_rot_deg(rec)
        return mr < cfg["static_reweight_deg"]

    def _source_pool(self, source: str) -> list[int]:
        """Indices of `self.scenes` with this source (rebuilt if scenes was replaced)."""
        key = (id(self.scenes), len(self.scenes))
        if self._pool_key != key:
            pools: dict[str, list[int]] = {}
            for i, rec in enumerate(self.scenes):
                pools.setdefault(rec.get("source", "unknown"), []).append(i)
            self._pools, self._pool_key = pools, key
        return self._pools.get(source, [])

    def _reweight_static(self, index: int) -> int:
        """Record-level static reweighting: a static record is kept with
        probability p_static_keep, else replaced by a uniformly random NON-static
        record of the same source (<= 3 tries; then the original is kept)."""
        if not self._static_reweight or self.sample_manifest is not None:
            return index
        import random
        rec = self.scenes[index]
        cfg = self._source_cfg(rec)
        p_keep = cfg["p_static_keep"]
        if cfg["static_reweight_deg"] <= 0 or p_keep >= 1.0 or not self._is_static(rec, cfg):
            return index
        if random.random() < p_keep:
            return index
        pool = self._source_pool(rec.get("source", "unknown"))
        for _ in range(3):
            j = random.choice(pool)
            if not self._is_static(self.scenes[j], cfg):
                return j
        return index

    def __len__(self) -> int:
        return len(self.scenes)

    def _manifest_indices(self, scene: dict, total: int) -> list[int] | None:
        """Return the fixed frame indices for this scene from sample_manifest,
        or None if no manifest / no entry (caller falls back to random sampling).
        Keyed by (jsonl basename, per-jsonl record line_no)."""
        if self.sample_manifest is None:
            return None
        per = self.sample_manifest.get(_jsonl_key(scene.get("_jsonl_path", "")))
        if per is None:
            return None
        idxs = per.get(str(scene.get("_line_no")))
        if idxs is None:
            return None
        # Clamp defensively to valid range (in case frames changed).
        return [min(int(i), total - 1) for i in idxs]

    def _sample_indices(self, total: int, scene: dict | None = None, n_step: int | None = None) -> list[int]:
        """Cambrian-P 'temporal' sampling: random start + random interval.
        Shrinks interval to fit; if the scene is too short, pads by repeating
        the last index (so we always return exactly `n` indices) unless
        pad_short=False (then n = min(n, total), no repeated frames).

        Window size `n`: when `frames` was a list of candidates (variable-frame
        training) and we are NOT in deterministic (eval) mode, draw one per call
        so different windows use 8/16/24/32 frames — more temporal-context
        diversity per epoch. Otherwise `n` is the fixed `self.frames`.

        v10: the interval range, p_global (sorted random subset of all frames) and
        p_shuffle (shuffled fed order) come from the per-source sampling table of
        `scene["source"]`. Each new draw is skipped when its probability is 0, so
        the legacy profile consumes exactly the v9 RNG sequence.

        n_step (--frames_sync_step, StepSyncFramesSampler): this optimizer step's window size, the same on every
        rank. It replaces the per-sample draw from the candidates (no RNG draw) and caps the sparse K and the
        covis window size (a covis / sparse window may still be shorter, as without it). None = unchanged."""
        import random
        if self.deterministic:
            n_step = None
        cfg = self._source_cfg(scene)
        p_covis = cfg.get("p_covis", 0.0)
        if (p_covis > 0 and not self.deterministic and scene is not None
                and random.random() < p_covis):
            idxs = self._covis_window(total, scene, cfg, cap=n_step)
            if idxs is not None:
                return idxs           # else: fall through to the index sampler (counted)
        p_sparse = cfg.get("p_sparse", 0.0)
        if p_sparse > 0 and not self.deterministic and random.random() < p_sparse:
            # sparse wide-baseline window (v11): K distinct frames anywhere in the record; K is
            # usually below `frames` (variable-length windows, as pad_short=False already gives)
            cap = total if n_step is None else min(total, int(n_step))
            k = random.randint(min(cfg["sparse_min"], cap), min(cfg["sparse_max"], cap))
            idxs = sorted(random.sample(range(total), k))
            if cfg["p_sparse_shuffle"] > 0 and random.random() < cfg["p_sparse_shuffle"]:
                random.shuffle(idxs)
            return idxs
        if n_step is not None:
            n = int(n_step)
        elif self._frames_choices is not None and not self.deterministic:
            n = random.choice(self._frames_choices)
        else:
            n = self.frames
        if not self.pad_short:
            n = min(n, total)
        if total <= n:
            idxs = list(range(total))
            while len(idxs) < n:
                idxs.append(idxs[-1])
            return idxs if self.deterministic else self._maybe_shuffle(idxs, cfg)
        if self.deterministic:
            return list(range(n))
        p_unified = cfg.get("p_unified", 0.0)
        if p_unified > 0 and random.random() < p_unified:     # S1 simple: Cambrian-P unified + jitter
            return unified_jitter_indices(total, n, cfg.get("unified_jitter", 0.0), random)
        p_global = cfg["p_global"]
        if p_global > 0 and random.random() < p_global:
            idxs = sorted(random.sample(range(total), n))
        else:
            idxs = self._stride_window(total, n, cfg["min_interval"], cfg["max_interval"])
        return self._maybe_shuffle(idxs, cfg)

    @staticmethod
    def _stride_window(total: int, n: int, min_interval: int, max_interval: int) -> list[int]:
        """The v9 random-start + random-interval window (requires total > n)."""
        import random
        # max interval feasible from a random start
        max_start = total - n  # worst case interval=1
        start = random.randint(0, max(0, max_start))
        if n <= 1:
            return [start]
        remaining = total - 1 - start
        max_feasible = remaining // (n - 1)
        actual_max = min(max_interval, max_feasible)
        actual_min = min(min_interval, actual_max)
        if actual_max < 1:
            return list(range(start, start + n))
        interval = random.randint(actual_min, actual_max)
        return [start + i * interval for i in range(n)]

    @staticmethod
    def _maybe_shuffle(idxs: list[int], cfg: dict) -> list[int]:
        """p_shuffle: permute the fed order (frame 0 = first fed frame afterwards)."""
        import random
        p_shuffle = cfg["p_shuffle"]
        if p_shuffle > 0 and random.random() < p_shuffle:
            idxs = list(idxs)
            random.shuffle(idxs)
        return idxs

    def _covis_count(self, what: str, scene: dict | None = None, detail: str = "") -> None:
        st = self.__dict__.setdefault("_covis_stats", {})
        st[what] = st.get(what, 0) + 1
        if what != "ok" and st[what] == 1:   # log each fallback reason once per worker
            print(f"[SceneReconDataset] covis fallback ({what}) e.g. "
                  f"{(scene or {}).get('scene')!r} {detail} -> index sampler", flush=True)

    def _covis_path(self, scene: dict, cfg: dict) -> str | None:
        p = scene.get("covis")
        if p:
            return p if os.path.isabs(p) else os.path.join(scene.get("_data_root", self.data_root), p)
        if cfg["covis_dir"]:
            return os.path.join(cfg["covis_dir"], str(scene.get("scene", "")).replace("/", "_")
                                + ".covis.npz")
        return None

    def _covis_mats(self, scene: dict, cfg: dict, total: int):
        """-> (O, Rot, sel) over the record frames that have a covis row (sel = record frame
        index per row), or a fallback reason string."""
        path = self._covis_path(scene, cfg)
        if path is None:
            return "no_path"
        cv = _load_covis(path)
        if cv is None:
            return "missing"
        fr = scene["frames"]
        mk = (path, id(fr), total)
        hit = _COVIS_CACHE.get(mk)
        if hit is not None:
            return hit
        keys = cv["keys"]
        if len(fr) == len(keys) and all(covis_frame_key(f) == k for f, k in zip(fr, keys)):
            out = (cv["ov"], cv["rot"], None)            # identity alignment (the usual case)
        else:
            row = {k: i for i, k in enumerate(keys)}
            m = np.array([row.get(covis_frame_key(f), -1) for f in fr], dtype=np.int64)
            sel = np.flatnonzero(m >= 0)
            if sel.size < 2:
                return "keys_mismatch"
            r = m[sel]
            out = (cv["ov"][np.ix_(r, r)], cv["rot"][np.ix_(r, r)], sel)
        return _covis_cache_put(mk, out)

    def _covis_window(self, total: int, scene: dict, cfg: dict, cap: int | None = None) -> list[int] | None:
        """v12 co-visibility window (anchor first) or None -> caller falls back. cap: the step's window size
        (--frames_sync_step), else the largest window-size candidate."""
        import random
        mats = self._covis_mats(scene, cfg, total)
        if isinstance(mats, str):
            self._covis_count(mats, scene, str(self._covis_path(scene, cfg)))
            return None
        O, Rot, sel = mats
        n_rows = O.shape[0]
        if cap is None:
            cap = max(self._frames_choices) if self._frames_choices is not None else self.frames
        kmax = min(cfg["covis_kmax"], cap, n_rows)
        kmin = min(cfg["covis_kmin"], kmax)
        need = max(2, kmin // 2)
        tgt = COVIS_ROT_TARGETS[cfg["covis_rot_target"]]
        pick = []
        for _ in range(3):                # anchors without enough linked frames: re-draw
            k = random.randint(kmin, kmax)
            a = random.randrange(n_rows)
            pick = covis_pick(O, Rot, a, k, cfg["covis_lo"], cfg["covis_hi"], cfg["covis_frac"],
                              tgt, random)
            if len(pick) >= need:
                break
        if len(pick) < need:
            self._covis_count("short", scene, f"(< {need} linked frames)")
            return None
        rest = sorted(pick[1:])
        if cfg["p_covis_shuffle"] > 0 and random.random() < cfg["p_covis_shuffle"]:
            random.shuffle(rest)
        idxs = [pick[0]] + rest
        if sel is not None:
            idxs = [int(sel[i]) for i in idxs]
        self._covis_count("ok")
        return idxs

    def __getitem__(self, index) -> dict[str, Any]:
        """Training windows only: a record whose files stay unreadable after the per-file retries
        (0-byte / truncated image or depth, missing file, bad npz) is replaced by a random other
        record with the same step window size n, with a WARN line, instead of killing the rank
        (e.g. one depth PNG of the CO3D release, book/150_16669_31827 frame 10, is 0 bytes). Eval / manifest datasets
        (deterministic=True) still raise. USPACE_BAD_RECORD_TRIES (default 8, 0 = off) redraws per
        item; more than USPACE_BAD_RECORD_MAX (default 500) bad records in one worker raises, so a
        code bug cannot silently drop a whole source."""
        if self.deterministic or _BAD_RECORD_TRIES <= 0:
            return self._getitem_once(index)
        import random
        n_step = int(index[1]) if isinstance(index, tuple) else None
        cur = index
        for attempt in range(_BAD_RECORD_TRIES + 1):
            try:
                return self._getitem_once(cur)
            except Exception as exc:  # noqa: BLE001  (re-raised below once the budget is spent)
                nbad = self.__dict__.get("_n_bad_records", 0) + 1
                self._n_bad_records = nbad
                rec = int(cur[0]) if isinstance(cur, tuple) else int(cur)
                print(f"[SceneReconDataset] WARN unreadable record {rec}: {type(exc).__name__}: {exc} "
                      f"-> redraw {attempt + 1}/{_BAD_RECORD_TRIES} (worker total {nbad})", flush=True)
                if attempt >= _BAD_RECORD_TRIES or nbad > _BAD_RECORD_MAX:
                    raise
                j = random.randrange(len(self.scenes))
                cur = (j, n_step) if n_step is not None else j

    def _getitem_once(self, index) -> dict[str, Any]:
        n_step = None
        if isinstance(index, tuple):          # (index, n): --frames_sync_step (StepSyncFramesSampler)
            index, n_step = int(index[0]), int(index[1])
        index = self._reweight_static(index)  # v10 profile only (no RNG draw otherwise)
        scene = self.scenes[index]
        data_root = scene.get("_data_root", self.data_root)
        all_frames = scene["frames"]
        source = scene.get("source", "unknown")
        is_metric = source_is_metric(source, scene)
        idxs = self._manifest_indices(scene, len(all_frames))
        random_window = idxs is None and not self.deterministic
        if idxs is None:
            idxs = self._sample_indices(len(all_frames), scene, n_step=n_step)

        # Frame 0 (first FED frame) first: its sanitized depth gives the anchor
        # statistics, and require_anchor_depth re-draws a random window whose first
        # frame has too few valid anchor pixels (<= 3 tries).
        depth0, K0 = _load_frame_depth(all_frames[idxs[0]], data_root)
        stats0 = compute_anchor_stats(sanitize_depth(depth0, is_metric)[0], K0, is_metric,
                                      self.anchor_max_range_m)
        if self.require_anchor_depth and random_window:
            tries = 0
            while stats0["n_valid"] < self.anchor_min_valid and tries < 3:
                tries += 1
                idxs = self._sample_indices(len(all_frames), scene, n_step=n_step)
                depth0, K0 = _load_frame_depth(all_frames[idxs[0]], data_root)
                stats0 = compute_anchor_stats(sanitize_depth(depth0, is_metric)[0], K0,
                                              is_metric, self.anchor_max_range_m)
        frames = [all_frames[i] for i in idxs]

        images: list[Image.Image] = []
        depth_maps: list[np.ndarray] = []
        extrinsics: list[np.ndarray] = []   # each (3, 4) world->cam
        intrinsics: list[np.ndarray] = []   # each (3, 3)

        for k, fr in enumerate(frames):
            images.append(_load_frame_image(fr, data_root))
            if k == 0:
                depth_m, K = depth0, K0     # already decoded above
            else:
                depth_m, K = _load_frame_depth(fr, data_root)
            depth_maps.append(depth_m)
            intrinsics.append(K)
            extrinsics.append(np.array(fr["extrinsics_w2c"], dtype=np.float64))  # (3,4)

        if self.aug_degrade > 0 and not self.deterministic:   # geo2 AUG (training windows only)
            images = degrade_window(images, self.aug_degrade)

        return {
            "scene": scene["scene"],
            # Globally-unique key for teacher-label lookup/dump. scene names are NOT
            # unique (nuScenes 6-cam repeats names) and basenames collide across
            # datasets, so use parent/base + line_no. dumper replaces '/' -> '_'.
            "sample_key": f"{_jsonl_key(scene.get('_jsonl_path',''))}:{scene.get('_line_no')}",
            "images": images,                  # list[PIL] length N
            "depth_maps": depth_maps,          # list[np.float32 (H,W)] length N (raw, unsanitized)
            "extrinsics": extrinsics,          # list[(3,4)] world->cam
            "intrinsics": intrinsics,          # list[(3,3)]
            "source": source,
            "source_id": SOURCE_TO_ID.get(source, 0),
            # MP3D records carry an indoor prompt; nuScenes records may not, so
            # fall back to the driving default.
            "prompt": scene.get("prompt", DEFAULT_PROMPT),
            "solution": scene.get("solution", DEFAULT_SOLUTION),
            # Frame sampling
            "is_metric": is_metric,
            "frame_ids": [int(i) for i in idxs],   # record frame index per fed frame
            "anchor_stats": stats0,                # first fed frame, sanitized, dataset cap
            "record_index": int(index),            # after static reweighting
        }


# ---------------------------------------------------------------------------
# AUG: RGB-only degradation (option --aug_degrade, off in the released recipe)
# ---------------------------------------------------------------------------
# Motivation: the ViT-tap Qwen3.5 arms lose Sintel accuracy on blurred / hazy frames
# (lowest-sharpness quartile +0.069 AbsRel vs the LLM-tap model) and the training mix has no such
# images. Scheme = a window-level "shot condition" + per-frame motion blur, matching how
# Sintel's final pass degrades: defocus / haze / exposure persist over a shot, motion blur
# changes frame to frame with the moving content. Every operation is photometric or a
# CENTRED symmetric kernel (no pixel shift), so depth / poses / intrinsics stay exact; only
# `images` are touched. Strengths are relative to the image size (the processor resizes to
# max_pixels ~512^2 afterwards: motion 0.8-2.5 % of the long side ~ 4-13 px there, defocus
# sigma 0.1-0.4 % ~ 0.5-2 px).


def _motion_kernel(length: int, angle_deg: float) -> np.ndarray:
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D(((length - 1) / 2.0, (length - 1) / 2.0), angle_deg, 1.0)
    k = cv2.warpAffine(k, rot, (length, length))
    s = float(k.sum())
    return k / s if s > 0 else np.full((1, 1), 1.0, np.float32)


def degrade_window(images: list, p: float, rng=None) -> list:
    """With probability p, degrade the RGB frames of one window (returns NEW PIL images;
    the inputs are not modified). Otherwise returns `images` itself. rng: random.Random-like
    (default: the module-level `random`, i.e. the worker's seeded stream)."""
    import random as _random
    rng = rng or _random
    if p <= 0 or rng.random() >= p:
        return images
    # window-level condition
    use_motion = rng.random() < 0.7
    use_defocus = rng.random() < 0.5
    gamma = float(np.exp(rng.uniform(np.log(0.7), np.log(1.4))))
    gain = rng.uniform(0.75, 1.25)
    haze = rng.uniform(0.0, 0.25) if rng.random() < 0.3 else 0.0
    haze_col = rng.uniform(0.5, 0.9)
    m_frac = rng.uniform(0.008, 0.025)
    d_frac = rng.uniform(0.001, 0.004)
    base_angle = rng.uniform(0.0, 180.0)
    out = []
    for im in images:
        a = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        H, W = a.shape[:2]
        L = max(H, W)
        if use_defocus:
            sig = d_frac * L * rng.uniform(0.8, 1.2)
            if sig >= 0.3:
                a = cv2.GaussianBlur(a, (0, 0), sigmaX=sig, sigmaY=sig, borderType=cv2.BORDER_REFLECT)
        if use_motion and rng.random() < 0.7:          # per-frame: moving content / camera shake
            ln = int(round(m_frac * L * rng.uniform(0.5, 1.5)))
            ln = ln + 1 if ln % 2 == 0 else ln          # odd length -> centred kernel
            if ln >= 3:
                ang = base_angle + rng.uniform(-30.0, 30.0)
                a = cv2.filter2D(a, -1, _motion_kernel(ln, ang), borderType=cv2.BORDER_REFLECT)
        a = np.clip(a, 0.0, 1.0) ** gamma * gain
        if haze > 0:
            a = a * (1.0 - haze) + haze * haze_col
        out.append(Image.fromarray((np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), "RGB"))
    return out


def _load_frame_image(fr: dict, data_root: str) -> Image.Image:
    # RGB. Three sources:
    #   - "<npz>::rgb_jpeg::<i>" (ScanNet++ packed scene): decode JPEG bytes.
    #   - a plain image path (nuScenes/HM3D/MP3D render): Image.open.
    if _is_npz_ref(fr["image"]):
        return _load_npz_rgb(fr["image"])
    ipath = fr["image"]
    if not os.path.isabs(ipath):
        ipath = os.path.join(data_root, ipath)
        if not os.path.exists(ipath):
            # Legacy jsonls can store paths relative to the common
            # nuscenes_scene_recon parent, e.g. ./waymo_scene_recon/rgb/...
            ipath = os.path.join(os.path.dirname(data_root), fr["image"])
    return _pil_open_retry(ipath)


def _load_frame_depth(fr: dict, data_root: str) -> tuple[np.ndarray, np.ndarray]:
    """Decode one frame's depth (source units, 0 = invalid, NOT sanitized) and its
    intrinsics K (3x3 float64) scaled to the depth-map resolution."""
    # Depth -> meters. Relative paths resolve against this scene's own
    # data_root (set per-jsonl so mixed datasets coexist).
    #   - "<npz>::depth_mm::<i>" (ScanNet++): uint16 mm / depth_scale.
    #   - uint16 PNG (nuScenes/Waymo/AV2/old-MP3D): raw / depth_scale.
    #   - float32 .npy (habitat-sim HM3D/MP3D render): already metric
    #     meters, no scale division.
    #   - "tartanair_rgba": float32 packed in 4 uint8 channels (read raw .png).
    #   - "co3d_f16": float16-in-uint16 *.geometric.png (read raw .png).
    # depth_format lets a jsonl declare its decode explicitly; absence
    # falls back to the legacy npz-ref / .npy / uint16-PNG dispatch so the
    # existing 6 sources are byte-for-byte unchanged.
    dpath = fr["depth_path"]
    dfmt = fr.get("depth_format")
    if dfmt == "tartanair_rgba":
        if not os.path.isabs(dpath):
            dpath = os.path.join(data_root, dpath)
        depth_m = _decode_tartanair_depth(dpath, fr.get("depth_clip", 65.0))
    elif dfmt == "pfm":
        if not os.path.isabs(dpath):
            dpath = os.path.join(data_root, dpath)
        depth_m = _decode_pfm_depth(dpath)
    elif dfmt == "co3d_f16":
        if not os.path.isabs(dpath):
            dpath = os.path.join(data_root, dpath)
        depth_m = _decode_co3d_depth(dpath)
        ds = fr.get("depth_scale", 1.0)
        if ds != 1.0:
            depth_m = depth_m * ds
    elif _is_npz_ref(dpath):
        depth_m = _load_npz_depth(dpath, fr.get("depth_scale", 1000.0))
    else:
        if not os.path.isabs(dpath):
            dpath = os.path.join(data_root, dpath)
        if dpath.endswith(".npy"):
            depth_m = np.load(dpath).astype(np.float32)
        else:
            depth_raw = _imread_retry(dpath, cv2.IMREAD_UNCHANGED)
            depth_m = depth_raw.astype(np.float32) / fr.get("depth_scale", 256.0)

    # Intrinsics are stored at the NATIVE (width, height) resolution, but the
    # loaded depth map may be downsampled (e.g. ScanNet++ 1920x1440 -> 256x192).
    # Scale K to the actual depth-map resolution, otherwise the FoV label
    # computed downstream from (depth_H/2)/fy with a native-res fy is wrong
    # (ScanNet++ -> ~10 deg instead of ~67 deg). For datasets whose native
    # resolution already equals the depth resolution (MP3D/HM3D/Waymo) this is
    # a no-op (sx=sy=1). Falls back to depth res when width/height are absent.
    fx, fy, cx, cy = fr["intrinsics"]
    dh, dw = depth_m.shape
    w_native = float(fr.get("width", dw))
    h_native = float(fr.get("height", dh))
    sx, sy = dw / w_native, dh / h_native
    K = np.array([[fx * sx, 0, cx * sx], [0, fy * sy, cy * sy], [0, 0, 1]],
                 dtype=np.float64)
    return depth_m, K


def _poses_to_9dof(extrinsics: list[np.ndarray], intrinsics: list[np.ndarray], image_hw,
                   normalize_scale: bool = True, norm: str | None = None,
                   anchor_scale: float | None = None):
    """Convert N frames of (extrinsics 3x4, intrinsics 3x3) to a (N, 9) pose encoding.

    Uses the VGGT canonical absT_quaR_FoV encoding. Two normalizations (both
    mirror Cambrian-P / VGGT camera-trajectory handling):

      1. Anchor: re-express every camera in frame-0's coordinate system so frame
         0 is identity (relative-to-first-frame trajectory).
      2. Scale, selected by `norm` (default: "traj" if normalize_scale else "none"):
         - "traj" (v9, legacy-exact): divide all translations by the mean
           camera-displacement magnitude of the sequence, so trajectories of every
           scene live at ~unit scale. WITHOUT this, nuScenes sequences span 16m..80m
           within one batch — the L1 pose loss is dominated by large-translation
           scenes and the head can't learn direction. NOTE: non-causal (future
           frames and padded duplicates set the unit).
         - "anchor" (v10): divide by `anchor_scale` = sigma0, the frame-0 depth
           statistic, the same unit as the anchor-normalized depth labels.
         - "none": no scaling.
         Returns the scale so the reconstruction can multiply translations back
         to metric.

    Returns:
        pose9: (N, 9) tensor.
        scale: float — the divisor applied to translations (1.0 if not normalized).
    """
    if norm is None:
        norm = "traj" if normalize_scale else "none"
    if norm not in ("traj", "anchor", "none"):
        raise ValueError(f"norm must be 'traj', 'anchor' or 'none', got {norm!r}")
    if norm == "anchor" and not (anchor_scale is not None and np.isfinite(anchor_scale)
                                 and anchor_scale > 0):
        raise ValueError(f"norm='anchor' needs a finite anchor_scale > 0, got {anchor_scale!r}")
    N = len(extrinsics)
    H, W = image_hw

    # --- Defense against degenerate source poses (e.g. Co3D's NDC->OpenCV blow-ups
    # where a near-singular calibration yields |t| ~ 1e13). Such a value survives
    # anchoring and scale-normalization as a finite-but-enormous number, then
    # overflows to inf in the fp32/bf16 pose-encoding diff -> inf-inf = NaN in
    # loss_T, which trips check_and_fix_inf_nan and ABORTS the whole job. Data
    # cleaning removes the known bad sequences, but this guard makes ANY future
    # degenerate camera (any source) non-fatal: sanitize non-finite entries and
    # clamp physically-impossible translations before they enter the math.
    # TRANS_SANE_MAX is generous (object-centric Co3D maxes ~3e3 m; driving scenes
    # ~1e2 m), so it only ever fires on corrupt labels, never on real trajectories.
    TRANS_SANE_MAX = 1.0e4
    extrinsics = [np.nan_to_num(np.asarray(e, dtype=np.float64),
                                nan=0.0, posinf=TRANS_SANE_MAX, neginf=-TRANS_SANE_MAX)
                  for e in extrinsics]
    # Valid records stored in GLOBAL coordinates (Waymo / Argoverse2 / MVS-Synth: |t| up to ~5e4 m) also exceed the
    # bound; clipping their raw translation before the frame-0 anchoring below produced a fake relative trajectory
    # (~0.5% of the geometry-mix entries). Move the world origin to the frame-0 camera centre first (x_w = x_w' + c0, so
    # t' = t + R c0; relative poses unchanged), so the clamp only hits corrupt labels. Records within the bound skip
    # this and keep exactly the old labels.
    if any(np.abs(e[:3, 3]).max() > TRANS_SANE_MAX for e in extrinsics):
        c0 = -extrinsics[0][:3, :3].T @ extrinsics[0][:3, 3]
        if np.all(np.isfinite(c0)):
            for e in extrinsics:
                e[:3, 3] = e[:3, 3] + e[:3, :3] @ c0
    for e in extrinsics:
        np.clip(e[:3, 3], -TRANS_SANE_MAX, TRANS_SANE_MAX, out=e[:3, 3])

    # Build 4x4 world->cam for each frame, then re-anchor to frame 0.
    w2c_list = []
    for e in extrinsics:
        T = np.eye(4)
        T[:3, :] = e
        w2c_list.append(T)
    cam0_from_world = w2c_list[0]
    world_from_cam0 = np.linalg.inv(cam0_from_world)
    anchored = [w2c @ world_from_cam0 for w2c in w2c_list]  # cami_from_cam0

    scale = 1.0
    if norm == "traj":
        # camera center of frame i in cam0 frame = -R_i^T t_i  (from cami_from_cam0)
        centers = []
        for a in anchored:
            R, t = a[:3, :3], a[:3, 3]
            centers.append(-R.T @ t)
        centers = np.stack(centers)  # (N,3); centers[0] == 0
        dists = np.linalg.norm(centers, axis=1)
        scale = float(dists.mean())
        scale = max(scale, 1e-3)
        # scale the translation part of each cami_from_cam0 extrinsic
        for a in anchored:
            a[:3, 3] = a[:3, 3] / scale
    elif norm == "anchor":
        scale = float(anchor_scale)
        for a in anchored:
            a[:3, 3] = a[:3, 3] / scale

    extr = torch.tensor(np.stack([a[:3] for a in anchored]), dtype=torch.float32)  # (N,3,4)
    intr = torch.tensor(np.stack(intrinsics), dtype=torch.float32)                 # (N,3,3)
    pose9 = extri_intri_to_pose_encoding(
        extr.unsqueeze(0), intr.unsqueeze(0), image_size_hw=(H, W)
    )[0]  # (N, 9)
    # Belt-and-suspenders: never emit a non-finite pose label. If anything slipped
    # past the source clamp above (e.g. a NaN introduced by the rotation->quat path
    # on a degenerate R), replace it rather than letting it reach loss_T and abort
    # the run. torch.nan_to_num maps nan->0, +/-inf->large-but-finite.
    pose9 = torch.nan_to_num(pose9, nan=0.0, posinf=1.0e4, neginf=-1.0e4)
    return pose9, scale


def build_geometry_labels(it: dict, geom_norm: str = "traj", anchor_stat: str = "median",
                          anchor_max_range_m: float = 80.0, anchor_min_valid: int = 256) -> dict:
    """Per-sample geometry labels of one SceneReconDataset-style item (the
    collator's label path, usable without a processor). Returns a dict with
      depth (N,H,W) float32 tensor  sanitized depth; / sigma0 in anchor mode
      pose9 (N,9), scale (float)    pose labels and the divisor applied to t
      geom_ok (bool), is_metric (bool), frame_ids (LongTensor (N,))
      n_removed / n_nonzero (int)   sanitize counts (depth_removed_frac)
    and in anchor mode also anchor_mask (H,W) bool, anchor_raynorm (H,W) float32,
    n_valid (int). Items without is_metric / frame_ids (ad-hoc bench items) use
    source_is_metric(source) / range(N)."""
    source = it.get("source", "unknown")
    is_metric = bool(it["is_metric"]) if "is_metric" in it else source_is_metric(source)
    clean, n_removed, n_nonzero = [], 0, 0
    for d in it["depth_maps"]:
        c, r, nz = sanitize_depth(d, is_metric)
        clean.append(c)
        n_removed += r
        n_nonzero += nz
    H, W = clean[0].shape
    depth_stack = torch.from_numpy(np.stack(clean)).float()  # (N,H,W)
    fids = it.get("frame_ids")
    if fids is None:
        fids = list(range(len(clean)))
    out = {"is_metric": is_metric, "n_removed": n_removed, "n_nonzero": n_nonzero,
           "frame_ids": torch.tensor([int(i) for i in fids], dtype=torch.long)}
    if geom_norm == "traj":
        pose9, scale = _poses_to_9dof(it["extrinsics"], it["intrinsics"], (H, W),
                                      normalize_scale=True)  # (N,9), float
        out.update(depth=depth_stack, pose9=pose9, scale=scale, geom_ok=True)
        return out
    if geom_norm != "anchor":
        raise ValueError(f"geom_norm must be 'traj' or 'anchor', got {geom_norm!r}")
    # Anchor (causal) unit: sigma0 = statistic of the frame-0 point distances over
    # the anchor mask. Depth labels and translations are both divided by it.
    K0 = np.asarray(it["intrinsics"][0], dtype=np.float64)
    ray = anchor_raynorm(K0, H, W)
    dist, cell, mask = anchor_point_dists(clean[0], K0, is_metric, anchor_max_range_m, raynorm=ray)
    st = anchor_stats_from_dists(dist, cell, (anchor_stat,))
    sigma0 = st[anchor_stat]
    geom_ok = bool(st["n_valid"] >= anchor_min_valid and np.isfinite(sigma0) and sigma0 > 0)
    if not geom_ok:  # placeholder unit; geom_ok=False masks depth / abs-T / scale losses
        sigma0 = float(ANCHOR_PLACEHOLDER_SIGMA0.get(source, 1.0))
    pose9, scale = _poses_to_9dof(it["extrinsics"], it["intrinsics"], (H, W),
                                  norm="anchor", anchor_scale=sigma0)
    out.update(depth=depth_stack.div_(float(sigma0)), pose9=pose9, scale=float(sigma0),
               geom_ok=geom_ok, n_valid=int(st["n_valid"]),
               anchor_mask=torch.from_numpy(mask), anchor_raynorm=torch.from_numpy(ray))
    return out


class SceneReconCollator:
    """Turns a list of SceneReconDataset items into a model-ready batch.

    Each scene becomes a single 'video' for the Qwen3-VL processor (frames are
    passed as a list of PIL images via the video pathway). Camera tokens are
    inserted after every <|vision_end|>.
    """

    def __init__(self, processor, camera_token_id: int, with_text_reply: bool = False,
                 max_pixels: int | None = 260000, teacher_provider=None,
                 geom_norm: str = "traj", anchor_stat: str = "median",
                 anchor_max_range_m: float = 80.0, anchor_min_valid: int = 256, video_rep2: bool = False):
        """
        max_pixels: cap on per-frame pixel count fed to the ViT (Qwen3-VL resizes
            down to satisfy it). Multi-frame scene-recon is token-bound by frame
            count, so we downscale each frame the way Cambrian-P pools its
            384-res frames to 64 tokens. ~260k px -> ~512x288 -> ~256 tokens/frame
            (16 frames ~= 4k visual tokens, fits one 80G GPU). depth GT stays at
            native resolution; the DPT head + loss's F.interpolate realign it.
            Set None to disable (full resolution).
        geom_norm: "traj" (v9 labels: metric depth, traj-normalized t) or "anchor"
            (depth and t divided by the frame-0 anchor statistic sigma0; also emits
            anchor_mask / anchor_raynorm). anchor_*: see build_geometry_labels.
        """
        if geom_norm not in ("traj", "anchor"):
            raise ValueError(f"geom_norm must be 'traj' or 'anchor', got {geom_norm!r}")
        if anchor_stat not in ANCHOR_STATS:
            raise ValueError(f"anchor_stat must be one of {ANCHOR_STATS}, got {anchor_stat!r}")
        self.processor = processor
        self.camera_token_id = camera_token_id
        self.with_text_reply = with_text_reply
        # rep2 (GeoVR video format; --geom_video_rep2 / ckpt config "geom_video_rep2"): the window as ONE video,
        # every frame x2 = one frame per temporal patch, its own "<t seconds>" (t = frame position), one vision block +
        # one <camera> per frame; frames sized by the qwen_vl_utils video path (semantic.offline_format.prep_messages,
        # = the semantic "video_rep2" items) at max_pixels per frame. Off (default): N separate images, unchanged.
        self.video_rep2 = bool(video_rep2)
        self.max_pixels = max_pixels
        self.geom_norm = geom_norm
        self.anchor_stat = anchor_stat
        self.anchor_max_range_m = float(anchor_max_range_m)
        self.anchor_min_valid = int(anchor_min_valid)
        # Supply-agnostic distillation hook. If set, called as
        #   teacher_provider(items) -> dict with any of:
        #     "teacher_depth_labels":  per-sample list of (N,H,W) tensors (or None)
        #     "teacher_camera_labels": per-sample list of (N,9) 9-DoF tensors (or None)
        #     "teacher_depth_conf":    per-sample list of (N,H,W) conf tensors (or None)
        # Implementations: a pre-dumped-npz loader OR an online VGGT-Omega teacher.
        # Left None => no distillation labels added (non-distill training unchanged).
        self.teacher_provider = teacher_provider
        self.vision_end_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
        self.pad_id = processor.tokenizer.pad_token_id
        # Qwen2VLImageProcessorFast resizes to satisfy [min_pixels, max_pixels]
        # (NOT via images_kwargs — those are ignored; the attributes are read at
        # preprocess time). 262144 px (~512^2) -> ~252 tokens/frame.
        if max_pixels is not None:
            ip = processor.image_processor
            ip.max_pixels = max_pixels
            ip.min_pixels = min(getattr(ip, "min_pixels", None) or 56 * 56, max_pixels)
            # `size` dict also gates the fast processor; keep it consistent.
            ip.size = {"longest_edge": max_pixels, "shortest_edge": ip.min_pixels}
            ip.resample = _image_resample_from_env()

    def __call__(self, items: list[dict]) -> dict:
        proc = self.processor

        # Build per-sample chat messages — N independent <image> placeholders
        # (one per frame), NOT a single <video>.
        #
        # Why multi-image instead of the video pathway: Qwen3-VL's video
        # processor merges every `temporal_patch_size` (=2) frames into ONE
        # token block (video_grid_thw t-dim halves). That destroys per-frame
        # granularity — for N frames we'd get N/2 camera tokens / depth maps.
        # The scene-recon task needs ONE pose + ONE depth map per frame, so we
        # feed frames as separate images (each its own <vision_start>..<vision_end>
        # block, 1:1 with frames). The model's _iter_visual_frames already
        # handles kind="image" per frame.
        texts = []
        all_images: list = []
        for it in items:
            content = []
            for _img in it["images"]:
                content.append({"type": "image", "image": _img})
            content.append({"type": "text", "text": it["prompt"]})
            messages = [{"role": "user", "content": content}]
            if self.with_text_reply:
                messages.append({"role": "assistant", "content": it["solution"]})
            text = proc.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=not self.with_text_reply
            )
            texts.append(text)
            all_images.extend(it["images"])  # flatten: processor counts <image> placeholders

        # Resize is controlled by image_processor.{max,min}_pixels set in __init__.
        if self.video_rep2:
            batch = self._rep2_batch(items)
        else:
            batch = proc(
                text=texts,
                images=all_images,
                return_tensors="pt",
                padding=True,
            )

        # Insert <camera> after each <|vision_end|>.
        new_ids, new_am = insert_camera_after_vision_end(
            batch["input_ids"], batch["attention_mask"],
            vision_end_id=self.vision_end_id,
            camera_token_id=self.camera_token_id,
            pad_token_id=self.pad_id or 0,
        )
        batch["input_ids"] = new_ids
        batch["attention_mask"] = new_am

        # Per-sample GT lists (build_geometry_labels: sanitize + traj / anchor units).
        labels = [build_geometry_labels(it, self.geom_norm, self.anchor_stat,
                                        self.anchor_max_range_m, self.anchor_min_valid)
                  for it in items]
        batch["pixel_depth_labels"] = [lb["depth"] for lb in labels]      # list[(N,H,W)]
        batch["camera_pose_labels"] = [lb["pose9"] for lb in labels]      # list[(N,9)]
        # divisor applied to translations (and, in anchor mode, to depth): traj scale
        # / sigma0 / fallback placeholder. Consumed by scale supervision / eval.
        batch["pose_scales"] = [lb["scale"] for lb in labels]
        batch["source_ids"] = torch.tensor([int(it.get("source_id", 0)) for it in items],
                                           dtype=torch.long)
        batch["sources"] = [it.get("source", "unknown") for it in items]
        batch["is_metric"] = torch.tensor([lb["is_metric"] for lb in labels], dtype=torch.bool)
        batch["geom_ok"] = torch.tensor([lb["geom_ok"] for lb in labels], dtype=torch.bool)
        batch["frame_ids"] = [lb["frame_ids"] for lb in labels]           # fed order
        if self.geom_norm == "anchor":
            batch["anchor_mask"] = [lb["anchor_mask"] for lb in labels]   # frame 0, (H0,W0)
            batch["anchor_raynorm"] = [lb["anchor_raynorm"] for lb in labels]
        n_nonzero = sum(lb["n_nonzero"] for lb in labels)
        batch["depth_removed_frac"] = float(sum(lb["n_removed"] for lb in labels)
                                            / max(n_nonzero, 1))         # logging only

        # Optional distillation pseudo-labels (feed-forward geometry teacher).
        # Supply-agnostic: whatever teacher_provider returns is merged verbatim,
        # so it flows straight into the model forward's teacher_* kwargs.
        if self.teacher_provider is not None:
            teacher_fields = self.teacher_provider(items)
            for k in ("teacher_depth_labels", "teacher_camera_labels", "teacher_depth_conf"):
                if k in teacher_fields:
                    batch[k] = teacher_fields[k]
        return batch


def _scene_recon_rep2_batch(self, items):
    """SceneReconCollator(video_rep2=True): processor batch of the windows as rep2 videos (see __init__)."""
    from semantic.offline_format import prep_messages
    proc = self.processor
    texts, videos, metas = [], [], []
    for it in items:
        frames = list(it["images"])
        ts = [float(i) for i in range(len(frames))]
        content = [{"type": "video", "video": [f for f in frames for _ in (0, 1)],
                    "timestamps": [t for t in ts for _ in (0, 1)], "max_pixels": int(self.max_pixels or 262144)},
                   {"type": "text", "text": it["prompt"]}]
        messages = [{"role": "user", "content": content}]
        if self.with_text_reply:
            messages.append({"role": "assistant", "content": it["solution"]})
        msgs, _imgs, vids, mts = prep_messages(messages)
        texts.append(proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=not self.with_text_reply))
        videos += list(vids or [])
        metas += list(mts or [])
    return proc(text=texts, videos=videos, video_metadata=metas, do_resize=False, do_sample_frames=False,
                return_tensors="pt", padding=True)


SceneReconCollator._rep2_batch = _scene_recon_rep2_batch


# ============================================================================
# OST-Bench: pure-semantic multi-turn streaming (answer while watching), NO geometry.
# ----------------------------------------------------------------------------
# A scan is a multi-turn dialogue: each turn hands the model 4 images taken in
# chronological order plus a question, and expects a short textual answer. We
# train ONLY a language-CE loss on the assistant answer tokens (labels), leaving
# the geometry heads untouched (no depth/pose GT is produced). This is the outer
# StreamVLM-style interleaved layout (see STREAMING_DESIGN.md); the inner
# dual-stream geometry regime is out of scope for this run.
# ============================================================================
class OSTBenchDataset(Dataset):
    """OST-Bench multi-turn spatial-reasoning dialogues (semantic-only).

    Each __getitem__ returns ONE scan as an ordered list of turns; every turn
    carries its 4 PIL images (chronological), the self-contained `prompt` text
    (question + options + answer-format instruction), and the ground-truth
    `answer` string. No depth/pose fields — the OSTBenchCollator emits language
    labels only.
    """

    def __init__(self, json_path: str, img_root: str, max_turns: int | None = None):
        with open(json_path) as f:
            self.records = json.load(f)
        # img_root is the extraction root that CONTAINS `img_train/`; JSON image
        # paths are `<scan_id>/<frame>.png` -> os.path.join(img_root,"img_train",rel).
        self.img_dir = os.path.join(img_root, "img_train")
        self.max_turns = max_turns

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> dict:
        rec = self.records[i]
        scan_id = rec["scan_id"]
        turns_src = rec["user_message"]
        if self.max_turns is not None:
            turns_src = turns_src[: self.max_turns]
        turns = []
        for t in turns_src:
            images = [
                _pil_open_retry(os.path.join(self.img_dir, rel))
                for rel in t["image_paths"]
            ]
            turns.append({
                "images": images,
                "prompt": t["prompt"],   # self-contained: question + options + fmt
                "answer": str(t["answer"]),
            })
        return {
            "scene": scan_id,
            "sample_key": f"ostbench:{scan_id}",
            "system_prompt": rec.get("system_prompt", ""),
            "turns": turns,
            "source": "ostbench",
            "source_id": SOURCE_TO_ID["ostbench"],
            "is_semantic_only": True,
        }


class OSTBenchCollator:
    """Multi-turn interleaved chat -> batch with language-CE labels only.

    Builds a Qwen3-VL chat sequence [system, (user:4img+Q, assistant:A) x turns],
    supervises ONLY the assistant answer tokens (everything else -100), and emits
    NO geometry keys so the depth/camera heads and their losses stay inert.

    The `{% generation %}` keyword is absent from this checkpoint's chat template
    (return_assistant_tokens_mask yields all-zeros), so answer spans are located
    deterministically on the token ids: each assistant answer is the run after
    the marker [<|im_start|>, "assistant", "\\n"] = [151644, 77091, 198] up to and
    INCLUDING the next <|im_end|> (151645). This mirrors the exact template
    structure verified against the processor.
    """

    IM_START = 151644
    IM_END = 151645
    ASSISTANT_ROLE = 77091   # "assistant"
    NEWLINE = 198            # "\n"

    def __init__(self, processor, max_pixels: int | None = 260000):
        self.processor = processor
        self.max_pixels = max_pixels
        self.pad_id = processor.tokenizer.pad_token_id
        # Same image-processor pixel budget wiring as SceneReconCollator.__init__.
        if max_pixels is not None:
            ip = processor.image_processor
            ip.max_pixels = max_pixels
            ip.min_pixels = min(getattr(ip, "min_pixels", None) or 56 * 56, max_pixels)
            ip.size = {"longest_edge": max_pixels, "shortest_edge": ip.min_pixels}
            ip.resample = _image_resample_from_env()

    def _build_messages(self, it: dict) -> list:
        messages = []
        sp = it.get("system_prompt")
        if sp:
            messages.append({"role": "system", "content": sp})
        for t in it["turns"]:
            content = [{"type": "image", "image": im} for im in t["images"]]
            content.append({"type": "text", "text": t["prompt"]})
            messages.append({"role": "user", "content": content})
            messages.append({"role": "assistant", "content": t["answer"]})
        return messages

    def _mask_labels(self, ids_row: torch.Tensor) -> torch.Tensor:
        """Return labels for one sequence: assistant-answer tokens kept, rest -100."""
        labels = torch.full_like(ids_row, -100)
        ids = ids_row.tolist()
        n = len(ids)
        j = 0
        while j < n - 2:
            if (ids[j] == self.IM_START and ids[j + 1] == self.ASSISTANT_ROLE
                    and ids[j + 2] == self.NEWLINE):
                k = j + 3
                while k < n and ids[k] != self.IM_END:
                    k += 1
                # supervise answer tokens + the closing <|im_end|> (teaches stop).
                end = min(k, n - 1)
                for p in range(j + 3, end + 1):
                    labels[p] = ids_row[p]
                j = end + 1
            else:
                j += 1
        return labels

    def __call__(self, items: list[dict]) -> dict:
        proc = self.processor
        texts = []
        all_images: list = []
        for it in items:
            messages = self._build_messages(it)
            text = proc.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            texts.append(text)
            for t in it["turns"]:
                all_images.extend(t["images"])  # flatten: processor counts <image>

        batch = proc(text=texts, images=all_images, return_tensors="pt", padding=True)

        labels = torch.stack([self._mask_labels(row) for row in batch["input_ids"]])
        # Padding positions must not be supervised.
        if self.pad_id is not None:
            labels[batch["input_ids"] == self.pad_id] = -100
        batch["labels"] = labels

        batch["sources"] = [it["source"] for it in items]
        batch["source_ids"] = torch.tensor(
            [it["source_id"] for it in items], dtype=torch.long
        )
        # NO geometry keys (pixel_depth_labels / camera_pose_labels / pose_scales)
        # -> depth & camera heads stay inert, only lm_loss fires.
        return batch
