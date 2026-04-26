from __future__ import annotations

import torch

from sim.curvature_convention import (
    plastic_bend_to_planar_signed_curvature,
    target_signed_curvature_to_plastic_bend,
)
from sim.curvature_release_proxy import integrate_planar_curvature_release
from sim.dlo_strain import initialize_plastic_strain
from sim.vbd_dlo_wrapper import DifferentiableVBDDLOConfig, DifferentiableVBDDLOWrapper
from analysis.metrics import signed_curvature_profile


def _state_with_uniform_plastic(scale: float):
    sim = DifferentiableVBDDLOWrapper(DifferentiableVBDDLOConfig(num_segments=10, dlo_length=0.35, device="cpu"))
    state = sim.make_initial_state()
    target_signed = torch.full((sim.config.num_segments,), scale, dtype=state.dtype)
    plastic = target_signed_curvature_to_plastic_bend(target_signed)
    state = state.replace(plastic_strain=plastic)
    return sim, state


def test_curvature_convention_round_trip_sign() -> None:
    signed = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float32)
    plastic = target_signed_curvature_to_plastic_bend(signed)
    recovered = plastic_bend_to_planar_signed_curvature(plastic)
    assert torch.allclose(recovered, signed)
    assert torch.isfinite(plastic).all()
    assert tuple(plastic.shape) == (3, 2)


def test_positive_target_curvature_releases_positive_signed_curvature() -> None:
    sim, state = _state_with_uniform_plastic(2.0)
    released = integrate_planar_curvature_release(state, sim.rest_lengths)
    curvature = signed_curvature_profile(released.positions)
    assert float(torch.mean(curvature)) > 0.0


def test_negative_target_curvature_releases_negative_signed_curvature() -> None:
    sim, state = _state_with_uniform_plastic(-2.0)
    released = integrate_planar_curvature_release(state, sim.rest_lengths)
    curvature = signed_curvature_profile(released.positions)
    assert float(torch.mean(curvature)) < 0.0


def test_zero_plastic_state_shape_remains_bending_only() -> None:
    plastic = initialize_plastic_strain(4, "cpu", torch.float32)
    assert tuple(plastic.shape) == (4, 2)
