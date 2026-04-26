from __future__ import annotations

import torch
import torch.nn.functional as functional

from .dlo_energy import DLOMaterialParams
from .dlo_strain import PLASTIC_BENDING_DIM, STRAIN_DIM

Tensor = torch.Tensor


_BENDING_PLASTIC_MODES = {"full", "bending_plastic", "bending_only", "no_release_objective"}
_REMOVED_MODES = {
    "bending_twisting",
    "bending_twisting_plastic",
    "twist_only",
    "twist_plastic_only",
    "stretch_only",
    "stretch_plastic_only",
    "no_twist",
    "no_twist_plasticity",
    "no_stretch_plasticity",
    "stretch_shear_plastic_only",
    "no_shear_stretch_plasticity",
    "shear_plastic_only",
}


def compute_plastic_update_terms(
    strain: Tensor,
    plastic_strain: Tensor,
    params: DLOMaterialParams,
    dt: float = 1.0,
    mode: str = "full",
    active_plastic_mask: Tensor | None = None,
) -> dict[str, Tensor]:
    """Return differentiable bending-plastic update terms.

    The plastic state stores only bending rest curvature. Twist and stretch stay
    elastic, so diagnostics are reported only for the bending residual.
    """

    if strain.ndim != 2 or strain.shape[-1] != STRAIN_DIM:
        raise ValueError(f"shear-free strain must have shape [segment_count, {STRAIN_DIM}], got {tuple(strain.shape)}")
    if plastic_strain.ndim != 2 or plastic_strain.shape != (strain.shape[0], PLASTIC_BENDING_DIM):
        raise ValueError(
            "plastic_strain stores only bending plastic curvature and must have shape "
            f"[segment_count, {PLASTIC_BENDING_DIM}], got {tuple(plastic_strain.shape)}"
        )
    if mode in _REMOVED_MODES:
        raise ValueError(f"This model only supports bending plasticity. Method '{mode}' is no longer valid.")
    if mode != "elastic_only" and mode not in _BENDING_PLASTIC_MODES:
        raise ValueError(f"Unsupported plastic update mode: {mode}")

    num_segments = strain.shape[0]
    bend_residual = strain[:, :PLASTIC_BENDING_DIM] - plastic_strain
    residual_norm_before = torch.linalg.norm(bend_residual, dim=-1, keepdim=True)
    if active_plastic_mask is None:
        mask = torch.ones((num_segments, 1), device=strain.device, dtype=strain.dtype)
    else:
        mask = active_plastic_mask.to(device=strain.device, dtype=strain.dtype)
        if mask.ndim == 1:
            mask = mask.unsqueeze(-1)
        if mask.shape != (num_segments, 1):
            raise ValueError(
                "active_plastic_mask must have shape [segment_count] or [segment_count, 1], "
                f"got {tuple(active_plastic_mask.shape)}"
            )
        mask = mask.clamp(0.0, 1.0)
    active_mask_sum = torch.sum(mask)
    active_mask_mean = torch.mean(mask)
    active_mask_max = torch.max(mask) if mask.numel() else strain.new_tensor(0.0)
    masked_fraction = torch.mean((mask <= 1.0e-6).to(dtype=strain.dtype)) if mask.numel() else strain.new_tensor(0.0)
    if mode == "elastic_only":
        zeros = torch.zeros_like(residual_norm_before)
        increment = torch.zeros_like(plastic_strain)
        return {
            "new_plastic_strain": plastic_strain,
            "bend_residual": bend_residual,
            "residual_norm_before": residual_norm_before,
            "residual_norm_after": residual_norm_before,
            "activation": zeros,
            "plastic_increment_unmasked": increment,
            "active_plastic_mask": mask,
            "increment": increment,
            "plastic_increment": increment,
            "plastic_increment_norm": torch.linalg.norm(increment),
            "plastic_increment_unmasked_norm": torch.linalg.norm(increment),
            "masked_fraction": masked_fraction,
            "active_mask_sum": active_mask_sum,
            "active_mask_mean": active_mask_mean,
            "active_mask_max": active_mask_max,
        }

    yields = params.bending_yield_vector(num_segments, strain.device, strain.dtype).clamp_min(params.eps).unsqueeze(-1)
    rates = params.bending_plastic_rate_vector(num_segments, strain.device, strain.dtype).unsqueeze(-1)
    weighted_residual = bend_residual / yields
    radius = torch.linalg.norm(weighted_residual, dim=-1, keepdim=True)
    activation = params.smooth_beta * functional.softplus((radius - 1.0) / params.smooth_beta)
    direction = bend_residual / residual_norm_before.clamp_min(params.eps)
    unmasked_increment = dt * rates * activation * direction
    increment = mask * unmasked_increment
    new_plastic = plastic_strain + increment
    residual_norm_after = torch.linalg.norm(strain[:, :PLASTIC_BENDING_DIM] - new_plastic, dim=-1, keepdim=True)
    return {
        "new_plastic_strain": new_plastic,
        "bend_residual": bend_residual,
        "residual_norm_before": residual_norm_before,
        "residual_norm_after": residual_norm_after,
        "activation": activation,
        "plastic_increment_unmasked": unmasked_increment,
        "active_plastic_mask": mask,
        "increment": increment,
        "plastic_increment": increment,
        "plastic_increment_norm": torch.linalg.norm(increment),
        "plastic_increment_unmasked_norm": torch.linalg.norm(unmasked_increment),
        "masked_fraction": masked_fraction,
        "active_mask_sum": active_mask_sum,
        "active_mask_mean": active_mask_mean,
        "active_mask_max": active_mask_max,
    }


def update_plastic_strain(
    strain: Tensor,
    plastic_strain: Tensor,
    params: DLOMaterialParams,
    dt: float = 1.0,
    mode: str = "full",
    active_plastic_mask: Tensor | None = None,
) -> Tensor:
    """Smooth differentiable update for bending plastic rest curvature."""
    return compute_plastic_update_terms(
        strain,
        plastic_strain,
        params,
        dt=dt,
        mode=mode,
        active_plastic_mask=active_plastic_mask,
    )["new_plastic_strain"]
