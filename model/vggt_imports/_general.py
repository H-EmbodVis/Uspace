# Vendored helpers extracted from cambrian-p-main/vggt/vggt/train_utils/general.py
# (only check_and_fix_inf_nan; rest of general.py was a grab-bag with iopath/dist deps).
# Copyright (c) Meta Platforms, Inc. and affiliates.
# Adapted for Uspace under CC BY-NC 4.0. See LICENSE.txt in this directory.

import torch


def check_and_fix_inf_nan(input_tensor, loss_name="default", hard_max=100):
    """
    Checks if 'input_tensor' contains inf or nan values and clamps extreme values.

    Args:
        input_tensor (torch.Tensor): The loss tensor to check and fix.
        loss_name (str): Name of the loss (for diagnostic prints).
        hard_max (float, optional): Maximum absolute value allowed. Values outside
                                  [-hard_max, hard_max] will be clamped. If None,
                                  no clamping is performed. Defaults to 100.
    """
    if input_tensor is None:
        return input_tensor

    has_inf_nan = torch.isnan(input_tensor).any() or torch.isinf(input_tensor).any()
    if has_inf_nan:
        nan_count = torch.isnan(input_tensor).sum().item()
        inf_count = torch.isinf(input_tensor).sum().item()
        raise RuntimeError(
            f"{loss_name} contains {nan_count} NaN and {inf_count} Inf values!\n"
            f"Shape: {input_tensor.shape}\n"
            f"Stopping training to prevent weight corruption.\n"
            f"Resume from last checkpoint with lower learning rate."
        )

    if hard_max is not None:
        input_tensor = torch.clamp(input_tensor, min=-hard_max, max=hard_max)

    return input_tensor
