from __future__ import annotations

from experiments.common import load_yaml_config
from experiments.run_gradient_check import run_gradient_check_report
from planning.baselines import configure_method


def test_gradient_check_report_is_reasonable() -> None:
    config = configure_method("full", load_yaml_config())
    config["simulation"]["num_segments"] = 8
    config["simulation"]["manipulation_steps"] = 16
    config["simulation"]["release_steps"] = 16
    config["simulation"]["device"] = "cpu"
    config["action"]["num_waypoints"] = 4
    config["optimization"]["seed"] = 0
    report = run_gradient_check_report(
        config=config,
        target_name="c_shape",
        num_checks=6,
        epsilon=1.0e-5,
        dtype="float64",
    )
    assert report["num_checked"] == 6
    assert report["num_pass"] + report["num_near_zero_ok"] + report["num_mismatch"] == 6
    assert report["block_summary"]
    report_text = str(report).lower()
    assert "shear" not in report_text
    assert "twist_plastic" not in report_text
    assert "stretch_plastic" not in report_text
    assert report["median_abs_error"] < 1.0e-2
    assert report["max_relative_error_excluding_near_zero_ok"] < 2.0
