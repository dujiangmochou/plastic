from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.logging_utils import ensure_dir, save_json, set_global_seed
from analysis.metrics import compute_shape_metrics
from experiments.common import build_pipeline, get_target_kwargs, load_yaml_config
from planning.baselines import configure_method
from planning.residual_shape_optimizer import ResidualShapeOptimizer
from sim.release_relaxation import simulate_release_relaxation
from targets.target_shapes import make_target_shape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare fallback and Newton/VBD forward release solvers.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--target", type=str, default="c_shape")
    parser.add_argument("--method", type=str, default="full")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-iterations", type=int, default=40)
    parser.add_argument("--release-steps", type=int, default=12)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/release_solver_comparison_phase3"))
    return parser.parse_args()


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _plot_overlay(target_points, loaded_points, releases: dict[str, np.ndarray], output_path: Path) -> None:
    figure = plt.figure(figsize=(7, 6))
    axis = figure.add_subplot(111, projection="3d")
    axis.plot(target_points[:, 0], target_points[:, 1], target_points[:, 2], label="target", color="#1f77b4")
    axis.plot(loaded_points[:, 0], loaded_points[:, 1], loaded_points[:, 2], label="loaded", color="#ff7f0e", linestyle=":")
    colors = {"fallback_gradient_relaxation": "#2ca02c", "newton_vbd_forward": "#d62728"}
    for name, points in releases.items():
        axis.plot(points[:, 0], points[:, 1], points[:, 2], label=name, color=colors.get(name, "#9467bd"))
    axis.legend(loc="upper left")
    axis.set_title("Release Solver Comparison")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _plot_energy_curves(curves: dict[str, list[float]], output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7, 4.5))
    colors = {"fallback_gradient_relaxation": "#2ca02c", "newton_vbd_forward": "#d62728"}
    for name, curve in curves.items():
        axis.plot(np.arange(len(curve)), curve, label=name, color=colors.get(name, "#9467bd"))
    axis.set_xlabel("Release Step")
    axis.set_ylabel("Energy proxy")
    axis.set_title("Release Energy Curve Comparison")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    config = configure_method(args.method, load_yaml_config(args.config))
    config["optimization"]["seed"] = int(args.seed)
    config["optimization"]["num_iterations"] = int(args.num_iterations)
    config["release"]["num_steps"] = int(args.release_steps)
    config.setdefault("release", {})["solver_name"] = "fallback_gradient_relaxation"
    set_global_seed(int(args.seed))

    pipeline = build_pipeline(config)
    sim = pipeline["sim"]
    initial_state = pipeline["initial_state"]
    target_shape = make_target_shape(
        args.target,
        sim.num_points,
        sim.config.dlo_length,
        pipeline["device"],
        pipeline["dtype"],
        shape_kwargs=get_target_kwargs(config, args.target),
    )
    optimizer = ResidualShapeOptimizer(
        sim=sim,
        material_params=pipeline["material_params"],
        action_parameterization=pipeline["action_parameterization"],
        loss_config=pipeline["loss_config"],
        release_config=pipeline["release_config"],
        opt_config=pipeline["optimizer_config"],
    )
    result = optimizer.optimize(initial_state, target_shape)

    rows = []
    releases = {}
    curves = {}
    for solver_name in ["fallback_gradient_relaxation", "newton_vbd_forward"]:
        try:
            release_config = pipeline["release_config"]
            release_config.solver_name = solver_name
            release_state, release_info = simulate_release_relaxation(
                result["best_loaded_state"],
                pipeline["material_params"],
                sim,
                release_config,
                return_info=True,
            )
        except Exception as exc:
            rows.append({"solver_name": solver_name, "status": f"failed: {exc}"})
            continue

        metrics = compute_shape_metrics(
            release_state,
            target_shape,
            loaded_state=result["best_loaded_state"],
            material_params=pipeline["material_params"],
            rest_lengths=sim.rest_lengths,
        )
        rows.append(
            {
                "solver_name": solver_name,
                "status": "ok",
                "centerline_rmse": metrics["centerline_rmse"],
                "orientation_error": metrics.get("orientation_error"),
                "pseudo_twist_error": metrics.get("pseudo_twist_error"),
                "energy_after_release": metrics.get("energy_after_release"),
                "release_energy_drop": metrics.get("release_energy_drop"),
                "differentiable": bool(release_info.get("differentiable", False)),
                "notes": str(release_info.get("notes", "")),
            }
        )
        releases[solver_name] = release_state.positions.detach().cpu().numpy()
        curves[solver_name] = list(release_info.get("energy_curve", []))

    output_dir = ensure_dir(args.output_dir)
    _write_csv(output_dir / "comparison.csv", rows)
    save_json(output_dir / "comparison.json", rows)
    if releases:
        _plot_overlay(
            target_shape.centerline.detach().cpu().numpy(),
            result["best_loaded_state"].positions.detach().cpu().numpy(),
            releases,
            output_dir / "release_shape_overlay.png",
        )
    if curves:
        _plot_energy_curves(curves, output_dir / "release_energy_curve.png")


if __name__ == "__main__":
    main()
