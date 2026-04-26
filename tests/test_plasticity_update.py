from __future__ import annotations

import torch

from sim.dlo_energy import DLOMaterialParams
from sim.plasticity import update_plastic_strain


def _params() -> DLOMaterialParams:
    return DLOMaterialParams(
        bending_stiffness=1.0,
        twisting_stiffness=1.0,
        stretching_stiffness=1.0,
        bending_yield=0.2,
        bending_plastic_rate=0.5,
        smooth_beta=0.02,
    )


def test_small_strain_updates_plastic_only_weakly() -> None:
    strain = torch.full((4, 4), 0.01, dtype=torch.float32)
    plastic = torch.zeros((4, 2), dtype=torch.float32)
    updated = update_plastic_strain(strain, plastic, _params(), mode="full")
    assert torch.max(torch.abs(updated - plastic)) < 1.0e-2


def test_large_strain_updates_plastic_clearly() -> None:
    strain = torch.full((4, 4), 0.8, dtype=torch.float32)
    plastic = torch.zeros((4, 2), dtype=torch.float32)
    updated = update_plastic_strain(strain, plastic, _params(), mode="full")
    assert torch.mean(torch.abs(updated - plastic)) > 1.0e-2


def test_update_direction_matches_strain_delta() -> None:
    strain = torch.tensor([[0.5, -0.4, 0.2, 0.1]], dtype=torch.float32)
    plastic = torch.tensor([[0.1, -0.1]], dtype=torch.float32)
    updated = update_plastic_strain(strain, plastic, _params(), mode="full")
    delta = strain[:, :2] - plastic
    increment = updated - plastic
    cosine = torch.sum(delta * increment) / (
        torch.linalg.norm(delta) * torch.linalg.norm(increment) + 1.0e-8
    )
    assert float(cosine) > 0.99


def test_backward_no_nan_or_inf() -> None:
    strain = torch.randn((5, 4), dtype=torch.float32, requires_grad=True)
    plastic = torch.zeros((5, 2), dtype=torch.float32)
    updated = update_plastic_strain(strain, plastic, _params(), mode="full")
    loss = updated.square().mean()
    loss.backward()
    assert strain.grad is not None
    assert torch.isfinite(updated).all()
    assert torch.isfinite(strain.grad).all()


def test_elastic_only_mode_does_not_update() -> None:
    strain = torch.randn((3, 4), dtype=torch.float32)
    plastic = torch.randn((3, 2), dtype=torch.float32)
    updated = update_plastic_strain(strain, plastic, _params(), mode="elastic_only")
    assert torch.allclose(updated, plastic)


def test_bending_only_updates_only_first_two_components() -> None:
    strain = torch.full((2, 4), 0.6, dtype=torch.float32)
    plastic = torch.zeros((2, 2), dtype=torch.float32)
    updated = update_plastic_strain(strain, plastic, _params(), mode="bending_plastic")
    assert torch.any(torch.abs(updated) > 0.0)
    assert tuple(updated.shape) == (2, 2)


def test_full_alias_matches_bending_plastic() -> None:
    strain = torch.full((2, 4), 0.6, dtype=torch.float32)
    plastic = torch.zeros((2, 2), dtype=torch.float32)
    assert torch.allclose(
        update_plastic_strain(strain, plastic, _params(), mode="full"),
        update_plastic_strain(strain, plastic, _params(), mode="bending_plastic"),
    )


def test_twist_and_stretch_do_not_create_plastic_state() -> None:
    strain = torch.full((2, 4), 0.6, dtype=torch.float32)
    plastic = torch.zeros((2, 2), dtype=torch.float32)
    updated = update_plastic_strain(strain, plastic, _params(), mode="bending_plastic")
    assert tuple(updated.shape) == (2, 2)


def test_removed_twist_stretch_modes_raise() -> None:
    strain = torch.full((2, 4), 0.6, dtype=torch.float32)
    plastic = torch.zeros((2, 2), dtype=torch.float32)
    for mode in ["twist_only", "stretch_only", "no_twist_plasticity", "no_stretch_plasticity"]:
        try:
            update_plastic_strain(strain, plastic, _params(), mode=mode)
        except ValueError as exc:
            assert "only supports bending plasticity" in str(exc)
        else:  # pragma: no cover
            raise AssertionError(f"mode {mode} should be invalid")
