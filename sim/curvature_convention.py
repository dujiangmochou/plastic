from __future__ import annotations

import torch

from .dlo_strain import PLASTIC_BENDING_DIM

Tensor = torch.Tensor

PLASTIC_BEND_COMPONENT_FOR_PLANAR = 0
PLASTIC_BEND_TO_PLANAR_SIGN = -1.0


def target_signed_curvature_to_plastic_bend(target_signed_curvature: Tensor) -> Tensor:
    """Convert planar signed curvature [1/m] to internal bending plastic state.

    Positive planar signed curvature maps to negative internal bend1 under the
    Newton-compatible material-frame convention used by the wrapper.
    """

    plastic = torch.zeros((*target_signed_curvature.shape, PLASTIC_BENDING_DIM), device=target_signed_curvature.device, dtype=target_signed_curvature.dtype)
    plastic[..., PLASTIC_BEND_COMPONENT_FOR_PLANAR] = target_signed_curvature / PLASTIC_BEND_TO_PLANAR_SIGN
    return plastic


def plastic_bend_to_planar_signed_curvature(plastic_bending_strain: Tensor) -> Tensor:
    """Convert internal bending plastic state to planar signed curvature proxy."""

    if plastic_bending_strain.shape[-1] != PLASTIC_BENDING_DIM:
        raise ValueError(
            f"plastic_bending_strain must have last dimension {PLASTIC_BENDING_DIM}, "
            f"got {tuple(plastic_bending_strain.shape)}"
        )
    return PLASTIC_BEND_TO_PLANAR_SIGN * plastic_bending_strain[..., PLASTIC_BEND_COMPONENT_FOR_PLANAR]
