from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .dlo_state import DLOState
from .dlo_strain import PLASTIC_BENDING_DIM
from .rotation import make_node_frames_from_tangents, quaternion_xyzw_to_rotation_matrix, rotation_matrix_to_quaternion_xyzw

Tensor = torch.Tensor


@dataclass(slots=True)
class NewtonVBDAdapterResult:
    """Small data container for direct Newton/VBD adapter calls."""

    state: DLOState
    info: dict[str, Any]


def wrapper_state_to_newton_state(
    state: DLOState,
    material_params,
    plastic_state: Tensor | None,
    adapter_config: dict | None = None,
) -> dict[str, Tensor | dict | None]:
    """Convert a wrapper DLO state into Newton-style rod body coordinates.

    This function intentionally returns plain tensors/dicts rather than a live
    Newton ``State`` object so tests can validate the shape mapping without
    constructing a full Newton model.
    """

    del material_params
    adapter_config = {} if adapter_config is None else dict(adapter_config)
    segment_vectors = state.positions[1:] - state.positions[:-1]
    centers = 0.5 * (state.positions[1:] + state.positions[:-1])
    if state.orientations is not None and state.orientations.shape[0] >= state.num_segments:
        frames = state.orientations[: state.num_segments]
    else:
        tangents = segment_vectors / torch.linalg.norm(segment_vectors, dim=-1, keepdim=True).clamp_min(1.0e-8)
        frames = make_node_frames_from_tangents(tangents)
    quaternions_xyzw = rotation_matrix_to_quaternion_xyzw(frames)
    plastic = state.plastic_strain if plastic_state is None else plastic_state
    if plastic is None:
        plastic = torch.zeros((state.num_segments, PLASTIC_BENDING_DIM), device=state.device, dtype=state.dtype)
    if plastic.shape != (state.num_segments, PLASTIC_BENDING_DIM):
        raise ValueError(
            f"plastic_state must have shape {(state.num_segments, PLASTIC_BENDING_DIM)}, got {tuple(plastic.shape)}"
        )
    return {
        "body_q": torch.cat((centers, quaternions_xyzw), dim=-1),
        "segment_centers": centers,
        "segment_quaternions_xyzw": quaternions_xyzw,
        "plastic_state": plastic,
        "adapter_config": adapter_config,
        "plastic_state_units": "curvature [1/m] in wrapper; converted to Newton joint bend angle [rad] by multiplying by segment length",
    }


def newton_state_to_wrapper_state(newton_state, reference_state: DLOState) -> DLOState:
    """Convert Newton-style body coordinates back to a wrapper ``DLOState``."""

    body_q = newton_state["body_q"] if isinstance(newton_state, dict) else torch.as_tensor(newton_state)
    body_q = body_q.to(device=reference_state.device, dtype=reference_state.dtype)
    centers = body_q[:, :3]
    frames = quaternion_xyzw_to_rotation_matrix(body_q[:, 3:7])
    segment_lengths = torch.linalg.norm(reference_state.positions[1:] - reference_state.positions[:-1], dim=-1)
    local_axis = torch.tensor([0.0, 0.0, 1.0], device=reference_state.device, dtype=reference_state.dtype)
    segment_axes = torch.matmul(frames, local_axis) * segment_lengths[:, None]
    positions = [centers[:1] - 0.5 * segment_axes[:1]]
    for index in range(centers.shape[0]):
        positions.append(centers[index : index + 1] + 0.5 * segment_axes[index : index + 1])
    plastic = None
    if isinstance(newton_state, dict):
        plastic = newton_state.get("plastic_state")
    if plastic is None:
        plastic = reference_state.plastic_strain
    return reference_state.replace(
        positions=torch.cat(positions, dim=0),
        orientations=torch.cat((frames, frames[-1:]), dim=0),
        velocities=torch.zeros_like(reference_state.positions),
        plastic_strain=plastic,
    )


def material_params_to_newton_params(material_params, adapter_config: dict | None = None) -> dict[str, float]:
    """Map wrapper material parameters to Newton rod constructor parameters."""

    adapter_config = {} if adapter_config is None else dict(adapter_config)

    def scalar(value, default: float) -> float:
        if hasattr(value, "detach"):
            tensor = value.detach().reshape(-1)
            if tensor.numel():
                return float(tensor[0].cpu())
        try:
            return float(value)
        except Exception:
            return default

    return {
        "bend_stiffness": scalar(material_params.bending_stiffness, 1.0),
        "twist_stiffness": scalar(material_params.twisting_stiffness, 0.5),
        "stretch_stiffness": scalar(material_params.stretching_stiffness, 10.0),
        "shear_stiffness_bridge": float(adapter_config.get("shear_stiffness_bridge", 1.0e6)),
        "notes": "shear_stiffness_bridge is required by Newton add_rod but is not part of the planner material model.",
    }


def run_newton_vbd_forward_release(
    state: DLOState,
    material_params,
    plastic_state: Tensor | None,
    adapter_config: dict,
) -> NewtonVBDAdapterResult:
    """Run the existing direct Newton/VBD forward release adapter."""

    solver = adapter_config.get("solver")
    release_config = adapter_config.get("release_config")
    if solver is None or release_config is None:
        raise ValueError("adapter_config must contain 'solver' and 'release_config'")
    state_to_release = state.replace(plastic_strain=state.plastic_strain if plastic_state is None else plastic_state)
    released, info = solver.simulate_newton_vbd_release_forward(state_to_release, material_params, release_config)
    info = dict(info)
    info.setdefault("release_solver_backend", "newton_vbd")
    info.setdefault("newton_vbd_interface_used", True)
    info.setdefault("newton_vbd_forward_available", True)
    info.setdefault("newton_vbd_differentiable_available", False)
    info.setdefault("plastic_state_used_by_newton_backend", plastic_state is not None or state_to_release.plastic_strain is not None)
    return NewtonVBDAdapterResult(released, info)


def run_newton_vbd_differentiable_release(
    state: DLOState,
    material_params,
    plastic_state: Tensor | None,
    adapter_config: dict,
) -> NewtonVBDAdapterResult:
    """Raise a clear error because differentiable Newton/VBD release is unverified."""

    del state, material_params, plastic_state, adapter_config
    raise RuntimeError("newton_vbd_differentiable is not verified in this repo; use newton_vbd_forward for evaluation.")
