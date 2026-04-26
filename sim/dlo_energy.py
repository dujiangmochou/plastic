from __future__ import annotations

from dataclasses import dataclass

import torch

from .dlo_strain import PLASTIC_BENDING_DIM, STRAIN_DIM, STRETCH_IDX, TWIST_IDX

Tensor = torch.Tensor


@dataclass(slots=True)
class DLOMaterialParams:
    """Material parameters for shear-free DLOs with bending-only plasticity."""

    bending_stiffness: Tensor | float
    twisting_stiffness: Tensor | float
    stretching_stiffness: Tensor | float
    bending_yield: Tensor | float
    bending_plastic_rate: Tensor | float
    smooth_beta: float = 1.0e-2
    eps: float = 1.0e-8

    @staticmethod
    def _expand_scalar(value: Tensor | float, count: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        if isinstance(value, Tensor):
            tensor = value.to(device=device, dtype=dtype)
            if tensor.ndim == 0:
                return tensor.expand(count)
            if tensor.shape == (count,):
                return tensor
            raise ValueError(f"Expected scalar or shape [{count}], got {tuple(tensor.shape)}")
        return torch.full((count,), float(value), device=device, dtype=dtype)

    @staticmethod
    def _expand_bending(value: Tensor | float, count: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        if isinstance(value, Tensor):
            tensor = value.to(device=device, dtype=dtype)
            if tensor.ndim == 0:
                return tensor.expand(count, PLASTIC_BENDING_DIM)
            if tensor.shape == (PLASTIC_BENDING_DIM,):
                return tensor.unsqueeze(0).expand(count, PLASTIC_BENDING_DIM)
            if tensor.shape == (count,):
                return tensor.unsqueeze(-1).expand(count, PLASTIC_BENDING_DIM)
            if tensor.shape == (count, PLASTIC_BENDING_DIM):
                return tensor
            raise ValueError(
                f"Expected scalar, shape [2], [{count}], or [{count}, 2], got {tuple(tensor.shape)}"
            )
        return torch.full((count, PLASTIC_BENDING_DIM), float(value), device=device, dtype=dtype)

    def bending_stiffness_diagonal(self, count: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        return self._expand_bending(self.bending_stiffness, count, device, dtype)

    def twisting_stiffness_vector(self, count: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        return self._expand_scalar(self.twisting_stiffness, count, device, dtype)

    def stretching_stiffness_vector(self, count: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        return self._expand_scalar(self.stretching_stiffness, count, device, dtype)

    def bending_yield_vector(self, count: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        return self._expand_scalar(self.bending_yield, count, device, dtype)

    def bending_plastic_rate_vector(self, count: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        return self._expand_scalar(self.bending_plastic_rate, count, device, dtype)


def compute_elastoplastic_energy(
    strain: Tensor,
    plastic_strain: Tensor,
    params: DLOMaterialParams,
) -> Tensor:
    """Return scalar total elastoplastic strain energy."""

    if strain.ndim != 2 or strain.shape[-1] != STRAIN_DIM:
        raise ValueError(f"shear-free strain must have shape [segment_count, {STRAIN_DIM}], got {tuple(strain.shape)}")
    if plastic_strain.ndim != 2 or plastic_strain.shape != (strain.shape[0], PLASTIC_BENDING_DIM):
        raise ValueError(
            "plastic_strain stores only bending plastic curvature and must have shape "
            f"[segment_count, {PLASTIC_BENDING_DIM}], got {tuple(plastic_strain.shape)}"
        )

    count = strain.shape[0]
    bend_delta = strain[:, :PLASTIC_BENDING_DIM] - plastic_strain
    bend_energy = 0.5 * torch.sum(
        params.bending_stiffness_diagonal(count, strain.device, strain.dtype) * bend_delta.square()
    )
    twist_energy = 0.5 * torch.sum(
        params.twisting_stiffness_vector(count, strain.device, strain.dtype) * strain[:, TWIST_IDX].square()
    )
    stretch_energy = 0.5 * torch.sum(
        params.stretching_stiffness_vector(count, strain.device, strain.dtype) * strain[:, STRETCH_IDX].square()
    )
    return bend_energy + twist_energy + stretch_energy
