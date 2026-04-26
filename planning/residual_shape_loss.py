from __future__ import annotations

from dataclasses import dataclass

import torch

from analysis.metrics import (
    centerline_rmse,
    chamfer_distance,
    bend_region_curvature_loss,
    curvature_error,
    endpoint_error,
    orientation_error as compute_orientation_error,
    pseudo_twist_error as compute_pseudo_twist_error,
    region_bend_angle_loss,
    signed_curvature_error,
)
from sim.dlo_state import DLOState
from targets.target_shapes import TargetShape

Tensor = torch.Tensor


@dataclass(slots=True)
class ResidualShapeLossConfig:
    centerline_weight: float = 1.0
    chamfer_weight: float = 0.0
    endpoint_weight: float = 0.1
    curvature_weight: float = 0.1
    signed_curvature_weight: float = 0.0
    bend_region_curvature_weight: float = 0.0
    region_bend_angle_weight: float = 0.0
    normalized_region_bend_angle_weight: float = 0.0
    orientation_weight: float = 0.0
    strain_limit_weight: float = 0.01
    action_smoothness_weight: float = 0.01
    strain_limit: float = 1.5


def _generic_action_smoothness(action_params: Tensor) -> Tensor:
    if action_params.numel() < 2:
        return action_params.new_tensor(0.0)
    return torch.mean((action_params[1:] - action_params[:-1]).square())


def compute_residual_shape_loss(
    release_state: DLOState,
    target_shape: TargetShape,
    action_params: Tensor | None,
    rollout_info: dict,
    config: ResidualShapeLossConfig,
) -> tuple[Tensor, dict]:
    """Return total loss and component terms."""

    prediction = release_state.positions
    target = target_shape.centerline
    centerline_term = centerline_rmse(prediction, target)
    chamfer_term = chamfer_distance(prediction, target) if config.chamfer_weight > 0.0 else prediction.new_tensor(0.0)
    endpoint_term = endpoint_error(prediction, target)
    curvature_term = curvature_error(prediction, target)
    signed_curvature_term = (
        signed_curvature_error(prediction, target)
        if config.signed_curvature_weight > 0.0
        else prediction.new_tensor(0.0)
    )
    bend_region_curvature_term = (
        bend_region_curvature_loss(prediction, target_shape)
        if config.bend_region_curvature_weight > 0.0
        else prediction.new_tensor(0.0)
    )
    region_bend_angle_term = (
        region_bend_angle_loss(prediction, target_shape, normalized=False)
        if config.region_bend_angle_weight > 0.0
        else prediction.new_tensor(0.0)
    )
    normalized_region_bend_angle_term = (
        region_bend_angle_loss(prediction, target_shape, normalized=True)
        if config.normalized_region_bend_angle_weight > 0.0
        else prediction.new_tensor(0.0)
    )

    orientation_term = prediction.new_tensor(0.0)
    if (
        config.orientation_weight > 0.0
        and release_state.orientations is not None
        and target_shape.orientations is not None
    ):
        orientation_term = compute_orientation_error(release_state.orientations, target_shape.orientations)
        if orientation_term is None:
            orientation_term = prediction.new_tensor(0.0)
        pseudo_twist_term = compute_pseudo_twist_error(
            release_state.orientations,
            target_shape.orientations,
            target_shape.tangents,
        )
        if pseudo_twist_term is not None:
            orientation_term = 0.5 * (orientation_term + pseudo_twist_term)

    strain_limit_term = prediction.new_tensor(0.0)
    strain_history = rollout_info.get("strain_history")
    if strain_history is not None:
        strain_limit_term = torch.relu(torch.abs(strain_history) - config.strain_limit).square().mean()

    action_smoothness_term = rollout_info.get("action_smoothness_loss")
    if action_smoothness_term is None:
        action_smoothness_term = prediction.new_tensor(0.0) if action_params is None else _generic_action_smoothness(action_params)

    total_loss = (
        config.centerline_weight * centerline_term
        + config.chamfer_weight * chamfer_term
        + config.endpoint_weight * endpoint_term
        + config.curvature_weight * curvature_term
        + config.signed_curvature_weight * signed_curvature_term
        + config.bend_region_curvature_weight * bend_region_curvature_term
        + config.region_bend_angle_weight * region_bend_angle_term
        + config.normalized_region_bend_angle_weight * normalized_region_bend_angle_term
        + config.orientation_weight * orientation_term
        + config.strain_limit_weight * strain_limit_term
        + config.action_smoothness_weight * action_smoothness_term
    )
    return total_loss, {
        "total_loss": total_loss,
        "centerline_loss": centerline_term,
        "chamfer_loss": chamfer_term,
        "endpoint_loss": endpoint_term,
        "curvature_loss": curvature_term,
        "signed_curvature_loss": signed_curvature_term,
        "bend_region_curvature_loss": bend_region_curvature_term,
        "region_bend_angle_loss": region_bend_angle_term,
        "normalized_region_bend_angle_loss": normalized_region_bend_angle_term,
        "orientation_loss": orientation_term,
        "strain_penalty": strain_limit_term,
        "action_smoothness_loss": action_smoothness_term,
    }
