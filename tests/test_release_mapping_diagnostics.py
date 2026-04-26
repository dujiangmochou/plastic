from __future__ import annotations

import csv
import json

import torch

from experiments.compare_release_solvers_bending_plastic import main as compare_main
from experiments.diagnose_direct_plastic_release import construct_plastic_strain, main as direct_main
from sim.dlo_strain import compute_dlo_strain
from sim.release_relaxation import ReleaseRelaxationConfig, simulate_release_relaxation
from sim.vbd_dlo_wrapper import DifferentiableVBDDLOConfig, DifferentiableVBDDLOWrapper
from sim.dlo_energy import DLOMaterialParams
from targets.target_shapes import make_target_shape


def _sim() -> DifferentiableVBDDLOWrapper:
    return DifferentiableVBDDLOWrapper(
        DifferentiableVBDDLOConfig(num_segments=8, dlo_length=0.35, device="cpu", release_steps=8)
    )


def _params() -> DLOMaterialParams:
    return DLOMaterialParams(
        bending_stiffness=1.0,
        twisting_stiffness=0.5,
        stretching_stiffness=10.0,
        bending_yield=0.05,
        bending_plastic_rate=1.0,
    )


def test_direct_plastic_constructs_bending_state_shape() -> None:
    sim = _sim()
    target = make_target_shape("s_shape_piecewise_bend", sim.num_points, sim.config.dlo_length, "cpu", torch.float32)
    plastic = construct_plastic_strain(sim, target, pattern="two_bend_signed", plastic_scale=0.5, component="convention")
    assert tuple(plastic.shape) == (sim.config.num_segments, 2)
    state = sim.make_initial_state().replace(plastic_strain=plastic)
    assert tuple(compute_dlo_strain(state, sim.rest_lengths).shape) == (sim.config.num_segments, 4)


def test_direct_release_does_not_update_plastic_state() -> None:
    sim = _sim()
    params = _params()
    target = make_target_shape("c_shape", sim.num_points, sim.config.dlo_length, "cpu", torch.float32)
    plastic = construct_plastic_strain(sim, target, pattern="target_like_plastic_curvature", plastic_scale=0.4, component="bend1")
    state = sim.make_initial_state().replace(plastic_strain=plastic)
    released, info = simulate_release_relaxation(
        state,
        params,
        sim,
        ReleaseRelaxationConfig(num_steps=8, update_plastic_during_release=False),
        return_info=True,
    )
    assert torch.allclose(released.plastic_strain, plastic)
    assert info["gripper_constraints_removed"] is True


def test_plastic_curvature_integral_increases_with_scale() -> None:
    sim = _sim()
    target = make_target_shape("s_shape_piecewise_bend", sim.num_points, sim.config.dlo_length, "cpu", torch.float32)
    small = construct_plastic_strain(sim, target, pattern="two_bend_signed", plastic_scale=0.1, component="bend1")
    large = construct_plastic_strain(sim, target, pattern="two_bend_signed", plastic_scale=1.0, component="bend1")
    assert float(sim._plastic_curvature_integral(large)) > float(sim._plastic_curvature_integral(small))


def test_diagnostic_scripts_emit_required_fields(tmp_path, monkeypatch) -> None:
    output = tmp_path / "direct"
    monkeypatch.setattr(
        "sys.argv",
        [
            "diagnose_direct_plastic_release.py",
            "--targets",
            "s_shape_piecewise_bend",
            "--config",
            "experiments/configs/residual_shape_bending_plastic_sequential_v3.yaml",
            "--output-dir",
            str(output),
        ],
    )
    direct_main()
    rows = list(csv.DictReader((output / "direct_release_results.csv").open()))
    assert rows
    required = {
        "target",
        "pattern",
        "plastic_scale",
        "plastic_component",
        "release_efficiency",
        "thresholded_curvature_sign_accuracy",
    }
    assert required.issubset(rows[0])
    assert not {"twist_plastic_norm", "stretch_plastic_norm", "shear_plastic_norm"} & set(rows[0])


def test_release_solver_comparison_handles_newton_availability(tmp_path, monkeypatch) -> None:
    output = tmp_path / "compare"
    monkeypatch.setattr(
        "sys.argv",
        [
            "compare_release_solvers_bending_plastic.py",
            "--targets",
            "c_shape",
            "--config",
            "experiments/configs/residual_shape_bending_plastic_sequential_v3.yaml",
            "--output-dir",
            str(output),
        ],
    )
    compare_main()
    payload = json.loads((output / "comparison.json").read_text())
    assert payload
    solvers = {row["solver_name"] for row in payload}
    assert "fallback_gradient_relaxation" in solvers
    assert "newton_vbd_forward" in solvers
    assert not {"twist_plastic_norm", "stretch_plastic_norm", "shear_plastic_norm"} & set(payload[0])
