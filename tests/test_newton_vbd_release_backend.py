from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from experiments.common import build_pipeline, load_yaml_config
from sim.release_relaxation import simulate_release_relaxation


def test_newton_vbd_forward_backend_reports_availability_or_clean_error() -> None:
    pipeline = build_pipeline(load_yaml_config("experiments/configs/residual_shape_bending_plastic_wrapper_v7.yaml"))
    config = pipeline["release_config"]
    config.solver_name = "newton_vbd_forward"
    try:
        _state, info = simulate_release_relaxation(
            pipeline["initial_state"],
            pipeline["material_params"],
            pipeline["sim"],
            config,
            return_info=True,
        )
        assert info["solver_name"] == "newton_vbd_forward"
        assert info["differentiable"] is False
        assert info["newton_vbd_interface_used"] is True
        assert "plastic_state_used_by_newton_backend" in info
    except Exception as exc:
        assert "Newton" in str(exc) or "newton" in str(exc) or "Warp" in str(exc)


def test_differentiability_script_runs_forward_only(tmp_path: Path) -> None:
    output_dir = tmp_path / "diff"
    subprocess.run(
        [
            sys.executable,
            "experiments/test_newton_vbd_differentiability.py",
            "--target",
            "c_shape",
            "--release-solver",
            "newton_vbd_forward",
            "--config",
            "experiments/configs/residual_shape_bending_plastic_wrapper_v7.yaml",
            "--output-dir",
            str(output_dir),
        ],
        check=True,
    )
    assert (output_dir / "results.json").exists()
