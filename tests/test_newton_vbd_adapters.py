from __future__ import annotations

import pytest

from experiments.common import build_pipeline, load_yaml_config
from sim.dlo_strain import compute_dlo_strain
from sim.newton_vbd_adapters import (
    material_params_to_newton_params,
    newton_state_to_wrapper_state,
    run_newton_vbd_differentiable_release,
    wrapper_state_to_newton_state,
)


def test_adapter_preserves_wrapper_shapes() -> None:
    pipeline = build_pipeline(load_yaml_config("experiments/configs/residual_shape_bending_plastic_wrapper_v7.yaml"))
    state = pipeline["initial_state"]
    payload = wrapper_state_to_newton_state(state, pipeline["material_params"], state.plastic_strain, {})
    assert payload["body_q"].shape == (state.num_segments, 7)
    assert payload["plastic_state"].shape == (state.num_segments, 2)
    restored = newton_state_to_wrapper_state(payload, state)
    assert restored.positions.shape == state.positions.shape
    assert restored.plastic_strain.shape == state.plastic_strain.shape
    assert compute_dlo_strain(restored, pipeline["sim"].rest_lengths).shape == (state.num_segments, 4)


def test_material_mapping_keeps_shear_as_bridge_only() -> None:
    pipeline = build_pipeline(load_yaml_config("experiments/configs/residual_shape_bending_plastic_wrapper_v7.yaml"))
    mapped = material_params_to_newton_params(pipeline["material_params"], {})
    assert "bend_stiffness" in mapped
    assert "twist_stiffness" in mapped
    assert "stretch_stiffness" in mapped
    assert "shear_stiffness_bridge" in mapped
    assert "shearing_stiffness" not in mapped


def test_newton_vbd_differentiable_release_raises_clear_error() -> None:
    pipeline = build_pipeline(load_yaml_config("experiments/configs/residual_shape_bending_plastic_wrapper_v7.yaml"))
    with pytest.raises(RuntimeError, match="newton_vbd_differentiable is not verified"):
        run_newton_vbd_differentiable_release(
            pipeline["initial_state"],
            pipeline["material_params"],
            pipeline["initial_state"].plastic_strain,
            {},
        )
