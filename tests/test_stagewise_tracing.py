from __future__ import annotations

import torch

from experiments.common import build_pipeline, load_yaml_config
from planning.baselines import configure_method
from targets.target_shapes import make_target_shape


def test_stagewise_tracing_records_region_angles_and_leakage() -> None:
    config = configure_method("bending_plastic", load_yaml_config("experiments/configs/residual_shape_bending_plastic_release_proxy_v5.yaml"))
    config["simulation"]["num_segments"] = 8
    config["action"]["sequential_bend"]["num_steps_per_stage"] = 3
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
    _, rollout = pipeline["sim"].simulate_manipulation_rollout(
        pipeline["initial_state"],
        decoded,
        pipeline["material_params"],
        plastic_mode="full",
    )
    traces = rollout["stage_region_traces"]
    assert len(traces) == 2
    assert "region_plastic_bend_angle_all_regions_after_stage" in traces[0]
    assert torch.isfinite(traces[0]["stage_cross_region_write_leakage"])
    assert torch.isfinite(rollout["stage_cross_region_write_leakage_mean"])
    assert "region_retention_diagnostics" in rollout
    assert torch.isfinite(rollout["stage_overwrite_score"])
    assert tuple(rollout["plastic_history"].shape[-1:]) == (2,)
