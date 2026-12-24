"""
Vendored subset of cambrian-p-main/vggt for Uspace's camera-pose head.

Source: cambrian-p-main/vggt/vggt/{heads,layers,utils,loss,train_utils}/
License: CC BY-NC 4.0 (see LICENSE.txt in this directory).

Only the modules required for CameraHead + camera-only loss + extrinsics
normalization are vendored. Drops:
  - VGGT vision aggregator / DPT / point heads / track head
  - xformers-dependent code (MemEffAttention, NestedTensorBlock,
    fmha BlockDiagonalMask path)
  - sim3 alignment, trajectory balance, accuracy-metric collection from loss.py
"""

# Camera head
from .camera_head import CameraHead, modulate

# Loss + helpers
from .loss import compute_camera_loss, camera_loss_single

# Pose encoding utilities (extrinsics+intrinsics <-> 9-DoF)
from .pose_enc import extri_intri_to_pose_encoding, pose_encoding_to_extri_intri

# Extrinsics normalization (anchor at first frame, optional scale-by-points)
from .normalization import normalize_camera_extrinsics_and_points_batch

# Lower-level pieces (only re-exported so external users can build alternative heads)
from .block import Block
from .attention import Attention
from .mlp import Mlp
from .layer_scale import LayerScale
from .drop_path import DropPath, drop_path
from .head_act import activate_pose, base_pose_act, inverse_log_transform
from .geometry import closed_form_inverse_se3
from .rotation import quat_to_mat, mat_to_quat, standardize_quaternion

__all__ = [
    "CameraHead",
    "modulate",
    "compute_camera_loss",
    "camera_loss_single",
    "extri_intri_to_pose_encoding",
    "pose_encoding_to_extri_intri",
    "normalize_camera_extrinsics_and_points_batch",
    "Block",
    "Attention",
    "Mlp",
    "LayerScale",
    "DropPath",
    "drop_path",
    "activate_pose",
    "base_pose_act",
    "inverse_log_transform",
    "closed_form_inverse_se3",
    "quat_to_mat",
    "mat_to_quat",
    "standardize_quaternion",
]
