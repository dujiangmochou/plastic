from __future__ import annotations

import torch

from experiments.common import build_pipeline, load_yaml_config
from planning.baselines import configure_method
from targets.target_shapes import make_target_shape


def test_sequential_two_bend_decode_and_gradient() -> None:
    config = configure_method("bending_plastic", load_yaml_config("experiments/configs/residual_shape_bending_plastic_sequential.yaml"))
    config["simulation"]["num_segments"] = 8
    config["simulation"]["manipulation_steps"] = 12
    config["release"]["num_steps"] = 8
    config["action"]["sequential_bend"]["num_steps_per_stage"] = 4
    config["optimization"]["num_iterations"] = 1
    config["optimization"]["num_random_restarts"] = 1
    pipeline = build_pipeline(config)
    target = make_target_shape(
        "s_shape_piecewise_bend",
        pipeline["sim"].num_points,
        pipeline["sim"].config.dlo_length,
        pipeline["device"],
        pipeline["dtype"],
    )
    action = pipeline["action_parameterization"]
    params = action.initialize(target, pipeline["initial_state"], mode="heuristic").detach().clone().requires_grad_(True)
    decoded = action.decode(params)
    assert decoded["action_mode"] == "sequential_two_bend"
    assert decoded["sequential_num_stages"] == 2
    loss = decoded["bend_amplitudes"].square().sum() + action.smoothness_loss(params)
    loss.backward()
    assert params.grad is not None
    assert torch.isfinite(params.grad).all()


def test_sequential_two_bend_center_width_bounds() -> None:
    config = configure_method("bending_plastic", load_yaml_config("experiments/configs/residual_shape_bending_plastic_sequential_v2.yaml"))
    config["simulation"]["num_segments"] = 8
    pipeline = build_pipeline(config)
    target = make_target_shape(
        "s_shape_piecewise_bend",
        pipeline["sim"].num_points,
        pipeline["sim"].config.dlo_length,
        pipeline["device"],
        pipeline["dtype"],
    )
    action = pipeline["action_parameterization"]
    params = action.initialize(target, pipeline["initial_state"], mode="heuristic").detach().clone().requires_grad_(True)
    decoded = action.decode(params)
    assert decoded["sequential_parameterization_mode"] == "sequential_two_bend_amp_center_width"
    centers = decoded["bend_centers_s"]
    widths = decoded["bend_widths_s"]
    assert torch.all(centers[1:] > centers[:-1])
    assert 0.20 <= float(centers[0].detach()) <= 0.45
    assert 0.55 <= float(centers[1].detach()) <= 0.80
    assert torch.all(widths >= 0.06)
    assert torch.all(widths <= 0.25)
    assert decoded["kernel_type"] == "raised_cosine"
    profiles = pipeline["sim"]._sequential_kernel_profiles(decoded)  # noqa: SLF001
    assert torch.isfinite(profiles).all()
    loss = decoded["bend_amplitudes"].square().sum() + widths.sum() + centers.sum()
    loss.backward()
    assert params.grad is not None
    assert torch.isfinite(params.grad).all()


def test_elastic_only_sequential_does_not_update_plastic_state() -> None:
    config = configure_method("elastic_only", load_yaml_config("experiments/configs/residual_shape_bending_plastic_sequential.yaml"))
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
    loaded, rollout = pipeline["sim"].simulate_manipulation_rollout(
        pipeline["initial_state"],
        decoded,
        pipeline["material_params"],
        plastic_mode="elastic_only",
    )
    assert tuple(loaded.plastic_strain.shape) == (pipeline["sim"].config.num_segments, 2)
    assert torch.allclose(loaded.plastic_strain, torch.zeros_like(loaded.plastic_strain))
    assert torch.allclose(rollout["plastic_history"], torch.zeros_like(rollout["plastic_history"]))
