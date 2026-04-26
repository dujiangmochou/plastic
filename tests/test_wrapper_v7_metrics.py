from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from experiments.common import build_pipeline, load_yaml_config
from sim.dlo_strain import compute_dlo_strain


def test_wrapper_v7_config_loads_with_bending_plastic_state() -> None:
    config = load_yaml_config("experiments/configs/residual_shape_bending_plastic_wrapper_v7.yaml")
    pipeline = build_pipeline(config)
    state = pipeline["initial_state"]
    strain = compute_dlo_strain(state, pipeline["sim"].rest_lengths)
    assert strain.shape[-1] == 4
    assert state.plastic_strain is not None
    assert state.plastic_strain.shape[-1] == 2
    assert config["model"]["implementation_level"] == "newton_vbd_compatible_wrapper"
    assert config["release"]["solver_name"] == "curvature_integration_proxy"


def test_metrics_field_check_passes_and_rejects_forbidden(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    payload = {
        "target": "s_shape_piecewise_bend",
        "method": "bending_plastic",
        "action_mode": "sequential_two_bend_amp_center_width",
        "release_solver": "curvature_integration_proxy",
        "localize_plastic_update": True,
        "final_centerline_rmse": 0.1,
        "normalized_signed_curvature_rmse": 0.4,
        "curvature_magnitude_ratio": 0.5,
        "mean_region_bend_angle_ratio": 0.5,
        "thresholded_curvature_sign_accuracy": 1.0,
        "mean_region_retention": 1.0,
        "stage_overwrite_score": 0.0,
        "stage_cross_region_write_leakage_mean": 0.1,
        "plastic_update_during_manipulation": True,
        "plastic_update_during_release": False,
        "model_definition": "shear_free_bending_plastic_elastic_twist_stretch",
    }
    (run_dir / "metrics.json").write_text(json.dumps(payload), encoding="utf-8")
    output = tmp_path / "check.json"
    subprocess.run(
        [
            sys.executable,
            "experiments/check_metrics_fields.py",
            "--input-dir",
            str(tmp_path),
            "--required-fields",
            "target",
            "method",
            "model_definition",
            "--forbidden-fields",
            "twist_plastic_norm",
            "stretch_plastic_norm",
            "shear_plastic_norm",
            "--output",
            str(output),
        ],
        check=True,
    )
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["passed"] is True
