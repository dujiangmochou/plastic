from __future__ import annotations

import torch

from experiments.common import build_pipeline, load_yaml_config
from planning.baselines import configure_method
from sim.dlo_energy import DLOMaterialParams
from sim.plasticity import compute_plastic_update_terms, update_plastic_strain
from targets.target_shapes import make_target_shape


def _params() -> DLOMaterialParams:
    return DLOMaterialParams(
        bending_stiffness=1.0,
        twisting_stiffness=0.5,
        stretching_stiffness=10.0,
        bending_yield=0.05,
        bending_plastic_rate=1.0,
    )


def test_zero_active_mask_prevents_plastic_update() -> None:
    strain = torch.full((4, 4), 1.0)
    plastic = torch.zeros((4, 2))
    mask = torch.zeros(4)
    updated = update_plastic_strain(strain, plastic, _params(), active_plastic_mask=mask)
    assert torch.allclose(updated, plastic)


def test_one_active_mask_matches_unmasked_update() -> None:
    strain = torch.full((4, 4), 1.0)
    plastic = torch.zeros((4, 2))
    masked = update_plastic_strain(strain, plastic, _params(), active_plastic_mask=torch.ones(4))
    unmasked = update_plastic_strain(strain, plastic, _params())
    assert torch.allclose(masked, unmasked)


def test_local_mask_updates_only_local_segments() -> None:
    strain = torch.full((5, 4), 1.0)
    plastic = torch.zeros((5, 2))
    mask = torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0])
    terms = compute_plastic_update_terms(strain, plastic, _params(), active_plastic_mask=mask)
    updated = terms["new_plastic_strain"]
    assert torch.allclose(updated[:2], torch.zeros_like(updated[:2]))
    assert torch.any(torch.abs(updated[2:4]) > 0.0)
    assert torch.allclose(updated[4:], torch.zeros_like(updated[4:]))
    assert tuple(updated.shape) == (5, 2)
    assert tuple(strain.shape) == (5, 4)
    assert float(terms["active_mask_sum"]) == 2.0


def test_elastic_only_ignores_nonzero_active_mask() -> None:
    strain = torch.full((4, 4), 1.0)
    plastic = torch.zeros((4, 2))
    updated = update_plastic_strain(strain, plastic, _params(), mode="elastic_only", active_plastic_mask=torch.ones(4))
    assert torch.allclose(updated, plastic)


def test_localized_sequential_stage_does_not_erase_previous_region() -> None:
    config = configure_method("bending_plastic", load_yaml_config("experiments/configs/residual_shape_bending_plastic_localized_update_v6.yaml"))
    config["simulation"]["num_segments"] = 8
    config["action"]["sequential_bend"]["num_steps_per_stage"] = 5
    pipeline = build_pipeline(config)
    target = make_target_shape(
        "s_shape_piecewise_bend",
        pipeline["sim"].num_points,
        pipeline["sim"].config.dlo_length,
        pipeline["device"],
        pipeline["dtype"],
    )
    action = pipeline["action_parameterization"]
    params = action.initialize(target, pipeline["initial_state"], mode="heuristic")
    decoded = action.decode(params)
    loaded, rollout = pipeline["sim"].simulate_manipulation_rollout(
        pipeline["initial_state"],
        decoded,
        pipeline["material_params"],
        plastic_mode="full",
    )
    traces = rollout["stage_region_traces"]
    stage0_positive = traces[0]["region_plastic_bend_angle_all_regions_after_stage"]["positive_bend"]
    final_positive = traces[-1]["region_plastic_bend_angle_all_regions_after_stage"]["positive_bend"]
    assert torch.abs(final_positive) / torch.abs(stage0_positive).clamp_min(1.0e-8) > 0.95
    assert tuple(loaded.plastic_strain.shape) == (pipeline["sim"].config.num_segments, 2)
    assert tuple(rollout["strain_history"].shape[-1:]) == (4,)
    assert rollout["plastic_update_mask_profiles"] is not None
