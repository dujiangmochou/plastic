from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.logging_utils import ensure_dir, save_json, set_global_seed
from analysis.metrics import centerline_rmse, compute_shape_metrics
from analysis.visualization import plot_objective_gap_comparison
from experiments.common import build_pipeline, get_target_kwargs, load_yaml_config
from planning.baselines import configure_method
from planning.residual_shape_optimizer import ResidualShapeOptimizer
from targets.target_shapes import make_target_shape


def _apply_overrides(config: dict, args: argparse.Namespace, method_name: str) -> dict:
    config = configure_method(method_name, config)
    config["optimization"]["seed"] = int(args.seed)
    if args.num_iterations is not None:
        config["optimization"]["num_iterations"] = int(args.num_iterations)
    if args.num_random_restarts is not None:
        config["optimization"]["num_random_restarts"] = int(args.num_random_restarts)
    if args.learning_rate is not None:
        config["optimization"]["learning_rate"] = float(args.learning_rate)
    if args.num_segments is not None:
        config["simulation"]["num_segments"] = int(args.num_segments)
    if args.device is not None:
        config["simulation"]["device"] = args.device
    return config


def _plastic_components(plastic_strain: torch.Tensor) -> dict[str, float]:
    curvature_norm = torch.linalg.norm(plastic_strain, dim=-1)
    return {
        "mean_plastic_bending_strain": float(torch.mean(torch.abs(plastic_strain)).detach().cpu()),
        "bending_plastic_norm": float(torch.linalg.norm(plastic_strain).detach().cpu()),
        "mean_plastic_curvature": float(torch.mean(curvature_norm).detach().cpu()),
        "max_plastic_curvature": float(torch.max(curvature_norm).detach().cpu()),
    }


def _history_stats(history: list[dict], key: str) -> dict[str, float]:
    values = [float(row.get(key, 0.0)) for row in history]
    if not values:
        return {f"{key}_mean": 0.0, f"{key}_max": 0.0, f"{key}_min": 0.0}
    return {
        f"{key}_mean": float(np.mean(values)),
        f"{key}_max": float(np.max(values)),
        f"{key}_min": float(np.min(values)),
    }


def _save_overlay_grid(method_results: list[dict], target_name: str, output_path: Path) -> None:
    figure = plt.figure(figsize=(6.0 * len(method_results), 5.5))
    for plot_index, item in enumerate(method_results, start=1):
        axis = figure.add_subplot(1, len(method_results), plot_index, projection="3d")
        target = item["target"]
        loaded = item["loaded"]
        released = item["released"]
        axis.plot(target[:, 0], target[:, 1], target[:, 2], color="#1f77b4", linewidth=2.0, label="Target")
        axis.plot(loaded[:, 0], loaded[:, 1], loaded[:, 2], color="#ff7f0e", linestyle=":", linewidth=2.0, label="Grasped")
        axis.plot(released[:, 0], released[:, 1], released[:, 2], color="#2ca02c", linewidth=2.0, label="Released")
        stacked = np.concatenate([target, loaded, released], axis=0)
        center = stacked.mean(axis=0)
        radius = max(float(np.max(np.ptp(stacked, axis=0))) * 0.6, 1.0e-3)
        axis.set_xlim(center[0] - radius, center[0] + radius)
        axis.set_ylim(center[1] - radius, center[1] + radius)
        axis.set_zlim(center[2] - radius, center[2] + radius)
        axis.view_init(elev=24.0, azim=-60.0)
        axis.set_title(item["method"])
        axis.set_xlabel("x [m]")
        axis.set_ylabel("y [m]")
        axis.set_zlabel("z [m]")
        if plot_index == 1:
            axis.legend(loc="upper left")
    figure.suptitle(f"Loaded vs Released Overlays: {target_name}")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _save_plastic_component_plot(records: list[dict], output_path: Path) -> None:
    methods = [row["method"] for row in records]
    x = np.arange(len(methods))
    figure, axis = plt.subplots(figsize=(max(7.0, 1.6 * len(methods)), 4.5))
    axis.bar(x, [row["bending_plastic_norm"] for row in records], 0.55, label="bending plastic curvature")
    axis.set_xticks(x)
    axis.set_xticklabels(methods, rotation=20, ha="right")
    axis.set_ylabel("Plastic Curvature Norm")
    axis.set_title("Bending Plastic Curvature by Method")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _save_convergence_plot(records: list[dict], output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.0, 4.5))
    for row in records:
        iterations = [item["iteration"] for item in row["history"]]
        objective = [item["objective_total_loss"] for item in row["history"]]
        released = [item["total_loss"] for item in row["history"]]
        axis.plot(iterations, objective, linewidth=2.0, label=f"{row['method']} objective")
        axis.plot(iterations, released, linewidth=1.5, linestyle="--", label=f"{row['method']} released_eval")
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Loss")
    axis.set_title("Objective vs Evaluation Convergence")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose released-shape planning behavior across methods.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--target", type=str, default="c_shape", choices=["c_shape", "s_shape", "u_shape", "twist_3d"])
    parser.add_argument("--methods", nargs="+", default=["full", "elastic_only", "no_release_objective"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-iterations", type=int, default=100)
    parser.add_argument("--num-random-restarts", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--num-segments", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/diagnostics_phase2"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_config = load_yaml_config(args.config)
    set_global_seed(args.seed)

    output_dir = ensure_dir(Path(args.output_dir) / args.target)
    records = []
    overlay_records = []
    for method_name in args.methods:
        config = _apply_overrides(base_config, args, method_name)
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
        released_metrics = compute_shape_metrics(result["best_release_state"], target_shape)
        grasped_rmse = float(centerline_rmse(result["best_loaded_state"].positions, target_shape.centerline).detach().cpu())
        loaded_to_released_gap = float(
            torch.linalg.norm(
                result["best_loaded_state"].positions - result["best_release_state"].positions,
                dim=-1,
            ).mean().detach().cpu()
        )
        plastic_strain = result["best_release_state"].plastic_strain
        action_params = result["best_action_params"]
        loss_terms = result["best_terms"]
        objective_terms = result.get("best_objective_terms", loss_terms)
        record = {
            "target": args.target,
            "method": method_name,
            "released_rmse": released_metrics["centerline_rmse"],
            "grasped_rmse": grasped_rmse,
            "loaded_to_released_gap": loaded_to_released_gap,
            "mean_plastic_bending_strain": float(result["rollout_info"]["mean_plastic_bending_strain"]),
            "max_plastic_strain": float(torch.max(torch.abs(plastic_strain)).detach().cpu()),
            "max_strain": float(result["rollout_info"]["max_strain"]),
            "action_norm": float(torch.linalg.norm(action_params).detach().cpu()),
            "action_smoothness_loss": float(result["rollout_info"]["action_smoothness_loss"].detach().cpu()),
            "release_solver": "fallback_gradient_relaxation",
            "objective_state": result["objective_state"],
            "evaluation_state": result["evaluation_state"],
            "selection_metric": result["selection_metric"],
            "plastic_update_during_manipulation": config.get("planning", {}).get("plastic_mode", "full") != "elastic_only",
            "plastic_update_during_release": bool(config["release"].get("update_plastic_during_release", False)),
            "objective_total_loss": float(objective_terms["total_loss"]),
            "objective_centerline_loss": float(objective_terms["centerline_loss"]),
            "objective_curvature_loss": float(objective_terms["curvature_loss"]),
            "objective_endpoint_loss": float(objective_terms["endpoint_loss"]),
            "released_total_loss": float(loss_terms["total_loss"]),
            "released_centerline_loss": float(loss_terms["centerline_loss"]),
            "released_curvature_loss": float(loss_terms["curvature_loss"]),
            "released_endpoint_loss": float(loss_terms["endpoint_loss"]),
        }
        record.update(_plastic_components(plastic_strain))
        record.update(_history_stats(result["history"], "gradient_norm"))
        records.append(record | {"history": result["history"]})
        overlay_records.append(
            {
                "method": method_name,
                "target": target_shape.centerline.detach().cpu().numpy(),
                "loaded": result["best_loaded_state"].positions.detach().cpu().numpy(),
                "released": result["best_release_state"].positions.detach().cpu().numpy(),
            }
        )

    save_json(output_dir / "diagnosis.json", records)
    with (output_dir / "diagnosis.csv").open("w", encoding="utf-8", newline="") as handle:
        csv_rows = [{key: value for key, value in row.items() if key != "history"} for row in records]
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    _save_overlay_grid(overlay_records, args.target, output_dir / "loaded_vs_released_overlay.png")
    _save_plastic_component_plot(records, output_dir / "plastic_strain_components.png")
    _save_convergence_plot(records, output_dir / "optimizer_convergence.png")
    plot_objective_gap_comparison(
        [row["method"] for row in records],
        [row["grasped_rmse"] for row in records],
        [row["released_rmse"] for row in records],
        output_dir / "loaded_vs_released_objective_gap.png",
    )


if __name__ == "__main__":
    main()
