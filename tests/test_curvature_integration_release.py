from __future__ import annotations

import torch

from analysis.metrics import polyline_length, signed_curvature_profile
from sim.curvature_convention import target_signed_curvature_to_plastic_bend
from sim.curvature_release_proxy import integrate_planar_curvature_release
from sim.vbd_dlo_wrapper import DifferentiableVBDDLOConfig, DifferentiableVBDDLOWrapper


def _released_for_scale(scale: float):
    sim = DifferentiableVBDDLOWrapper(DifferentiableVBDDLOConfig(num_segments=12, dlo_length=0.35, device="cpu"))
    state = sim.make_initial_state()
    signed = torch.full((sim.config.num_segments,), scale, dtype=state.dtype)
    state = state.replace(plastic_strain=target_signed_curvature_to_plastic_bend(signed))
    return sim, integrate_planar_curvature_release(state, sim.rest_lengths)


def test_curvature_integration_proxy_preserves_length() -> None:
    sim, released = _released_for_scale(3.0)
    length_error = torch.abs(polyline_length(released.positions) - torch.sum(sim.rest_lengths))
    assert float(length_error) < 1.0e-5
    assert tuple(released.plastic_strain.shape) == (sim.config.num_segments, 2)


def test_curvature_integration_bend_angle_monotonic_with_plastic_scale() -> None:
    _, low = _released_for_scale(1.0)
    _, high = _released_for_scale(4.0)
    low_integral = torch.sum(torch.abs(signed_curvature_profile(low.positions)))
    high_integral = torch.sum(torch.abs(signed_curvature_profile(high.positions)))
    assert float(high_integral) > float(low_integral)
