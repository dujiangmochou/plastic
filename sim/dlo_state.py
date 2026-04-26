from __future__ import annotations

from dataclasses import dataclass, replace

import torch

Tensor = torch.Tensor


@dataclass(slots=True)
class DLOState:
    """Planner-facing DLO state.

    Attributes:
        positions: Node positions [m], shape [point_count, 3].
        orientations: Optional node or segment frames. The code accepts either
            shape [point_count, 3, 3] or [segment_count, 3, 3].
        velocities: Node velocities [m/s], shape [point_count, 3].
        angular_velocities: Optional angular velocities [rad/s], shape
            [segment_count, 3].
        plastic_strain: Per-segment bending plastic rest curvature, shape [segment_count, 2].
            This stores only bending plasticity, not full 4D strain.
    """

    positions: Tensor
    orientations: Tensor | None = None
    velocities: Tensor | None = None
    angular_velocities: Tensor | None = None
    plastic_strain: Tensor | None = None

    @property
    def num_points(self) -> int:
        return int(self.positions.shape[0])

    @property
    def num_segments(self) -> int:
        return max(self.num_points - 1, 0)

    @property
    def device(self) -> torch.device:
        return self.positions.device

    @property
    def dtype(self) -> torch.dtype:
        return self.positions.dtype

    def clone(self) -> "DLOState":
        """Clone all tensor fields while preserving autograd connectivity."""

        return DLOState(
            positions=self.positions.clone(),
            orientations=None if self.orientations is None else self.orientations.clone(),
            velocities=None if self.velocities is None else self.velocities.clone(),
            angular_velocities=None if self.angular_velocities is None else self.angular_velocities.clone(),
            plastic_strain=None if self.plastic_strain is None else self.plastic_strain.clone(),
        )

    def detach_clone(self) -> "DLOState":
        """Clone all tensor fields detached from the current graph."""

        return DLOState(
            positions=self.positions.detach().clone(),
            orientations=None if self.orientations is None else self.orientations.detach().clone(),
            velocities=None if self.velocities is None else self.velocities.detach().clone(),
            angular_velocities=None
            if self.angular_velocities is None
            else self.angular_velocities.detach().clone(),
            plastic_strain=None if self.plastic_strain is None else self.plastic_strain.detach().clone(),
        )

    def replace(self, **kwargs) -> "DLOState":
        """Return a copy of the state with selected fields replaced."""

        return replace(self, **kwargs)
