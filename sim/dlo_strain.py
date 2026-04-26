from __future__ import annotations

import torch

from .dlo_state import DLOState
from .rotation import make_node_frames_from_tangents, orthonormalize_frame, rotation_matrix_log

Tensor = torch.Tensor

STRAIN_DIM = 4
PLASTIC_BENDING_DIM = 2
BEND1_IDX = 0
BEND2_IDX = 1
TWIST_IDX = 2
STRETCH_IDX = 3
PLASTIC_BEND1_IDX = 0
PLASTIC_BEND2_IDX = 1


def initialize_plastic_strain(num_segments: int, device, dtype) -> Tensor:
    """Return zero bending plastic strain tensor with shape [num_segments, 2]."""

    return torch.zeros((num_segments, PLASTIC_BENDING_DIM), device=device, dtype=dtype)


def _safe_norm(v: Tensor, eps: float = 1.0e-8) -> Tensor:
    return torch.linalg.norm(v, dim=-1, keepdim=True).clamp_min(eps)


def _node_frames_from_state(state: DLOState, rest_lengths: Tensor) -> Tensor:
    point_count = state.positions.shape[0]
    if state.orientations is None:
        segment_vectors = state.positions[1:] - state.positions[:-1]
        tangents = segment_vectors / _safe_norm(segment_vectors)
        segment_frames = make_node_frames_from_tangents(tangents)
        return torch.cat((segment_frames, segment_frames[-1:]), dim=0)

    if state.orientations.shape[0] == point_count:
        return orthonormalize_frame(state.orientations)

    if state.orientations.shape[0] == point_count - 1:
        segment_frames = orthonormalize_frame(state.orientations)
        return torch.cat((segment_frames, segment_frames[-1:]), dim=0)

    raise ValueError(
        "orientations must have shape [point_count, 3, 3] or [point_count - 1, 3, 3], "
        f"got {tuple(state.orientations.shape)}"
    )


def compute_dlo_strain(state: DLOState, rest_lengths: Tensor) -> Tensor:
    """Return per-segment shear-free strain tensor with shape [N-1, 4].

    Components:
      0: bending curvature around material axis 1
      1: bending curvature around material axis 2
      2: twist
      3: axial stretch
    """

    if state.positions.ndim != 2 or state.positions.shape[-1] != 3:
        raise ValueError(f"positions must have shape [N, 3], got {tuple(state.positions.shape)}")

    num_segments = state.positions.shape[0] - 1
    if rest_lengths.shape != (num_segments,):
        raise ValueError(
            f"rest_lengths must have shape [{num_segments}], got {tuple(rest_lengths.shape)}"
        )

    segment_vectors = state.positions[1:] - state.positions[:-1]
    node_frames = _node_frames_from_state(state, rest_lengths)
    segment_frames = node_frames[:-1]

    local_segment_vectors = torch.matmul(segment_frames.transpose(-1, -2), segment_vectors.unsqueeze(-1)).squeeze(-1)
    rest_lengths_safe = rest_lengths.clamp_min(1.0e-8)
    stretch = local_segment_vectors[:, 2] / rest_lengths_safe - 1.0

    relative_rotations = torch.matmul(segment_frames.transpose(-1, -2), node_frames[1:])
    rotvec = rotation_matrix_log(relative_rotations)
    angular_strain = rotvec / rest_lengths_safe.unsqueeze(-1)

    return torch.stack(
        (
            angular_strain[:, 0],
            angular_strain[:, 1],
            angular_strain[:, 2],
            stretch,
        ),
        dim=-1,
    )
