from __future__ import annotations

import torch

from .curvature_convention import plastic_bend_to_planar_signed_curvature
from .dlo_state import DLOState
from .rotation import make_node_frames_from_tangents

Tensor = torch.Tensor


def smooth_curvature_profile(curvature: Tensor, sigma: float) -> Tensor:
    if sigma <= 0.0 or curvature.numel() < 3:
        return curvature
    radius = max(1, int(round(3.0 * sigma)))
    offsets = torch.arange(-radius, radius + 1, device=curvature.device, dtype=curvature.dtype)
    kernel = torch.exp(-0.5 * (offsets / max(float(sigma), 1.0e-6)).square())
    kernel = kernel / kernel.sum().clamp_min(1.0e-8)
    padded = torch.nn.functional.pad(curvature.view(1, 1, -1), (radius, radius), mode="replicate")
    return torch.nn.functional.conv1d(padded, kernel.view(1, 1, -1)).view(-1)


def integrate_planar_curvature_release(
    state: DLOState,
    rest_lengths: Tensor,
    *,
    alignment_mode: str = "initial_start_tangent",
    smoothing_sigma: float = 0.0,
) -> DLOState:
    """Build a differentiable planar released shape from plastic rest curvature."""

    if state.plastic_strain is None:
        raise ValueError("curvature integration release requires plastic_strain")
    curvature = plastic_bend_to_planar_signed_curvature(state.plastic_strain)
    curvature = smooth_curvature_profile(curvature, smoothing_sigma)
    rest_lengths = rest_lengths.to(device=state.positions.device, dtype=state.positions.dtype)

    start = state.positions[0]
    if alignment_mode in {"initial_start_tangent", "state_start_tangent"} and state.positions.shape[0] > 1:
        tangent = state.positions[1] - state.positions[0]
        heading = torch.atan2(tangent[1], tangent[0])
    elif alignment_mode in {"x_axis", "none"}:
        heading = state.positions.new_tensor(0.0)
    else:
        raise ValueError(f"Unsupported curvature integration alignment mode: {alignment_mode}")

    positions = [start]
    theta = heading
    for segment_index in range(rest_lengths.shape[0]):
        ds = rest_lengths[segment_index]
        theta_mid = theta + 0.5 * curvature[segment_index] * ds
        delta = torch.stack(
            (
                ds * torch.cos(theta_mid),
                ds * torch.sin(theta_mid),
                state.positions.new_tensor(0.0),
            )
        )
        positions.append(positions[-1] + delta)
        theta = theta + curvature[segment_index] * ds
    position_tensor = torch.stack(positions, dim=0)
    tangents = position_tensor[1:] - position_tensor[:-1]
    tangents = tangents / torch.linalg.norm(tangents, dim=-1, keepdim=True).clamp_min(1.0e-8)
    segment_frames = make_node_frames_from_tangents(tangents)
    orientations = torch.cat((segment_frames, segment_frames[-1:]), dim=0)
    velocities = torch.zeros_like(position_tensor)
    angular_velocities = torch.zeros((rest_lengths.shape[0], 3), device=state.device, dtype=state.dtype)
    return DLOState(
        positions=position_tensor,
        orientations=orientations,
        velocities=velocities,
        angular_velocities=angular_velocities,
        plastic_strain=state.plastic_strain,
    )
