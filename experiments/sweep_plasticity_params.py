from __future__ import annotations

import argparse
import copy
import csv
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.logging_utils import ensure_dir, save_json, save_yaml, set_global_seed
from analysis.metrics import centerline_rmse
from experiments.common import build_pipeline, deep_update, get_target_kwargs, load_yaml_config
from planning.baselines import configure_method
from planning.residual_shape_optimizer import ResidualShapeOptimizer
from targets.target_shapes import make_target_shape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep plasticity and action parameters for residual-shape planning.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--target", type=str, default="c_shape", choices=["c_shape"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-iterations", type=int, default=30)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/sweeps_bending_plastic"))
    return parser.parse_args()


def _evaluate_method(config: dict, target_name: str, method_name: str) -> dict:
    config = configure_method(method_name, config)
    pipeline = build_pipeline(config)
    sim = pipeline["sim"]
    initial_state = pipeline["initial_state"]
    target_shape = make_target_shape(
        target_name,
        sim.num_points,
        sim.config.dlo_length,
        pipeline["device"],
        pipeline["dtype"],
        shape_kwargs=get_target_kwargs(config, target_name),
    )
    optimizer = ResidualShapeOptimizer(
        sim=sim,
        material_params=pipeline["material_params"],
        action_parameterization=pipeline["action_parameterization"],
        loss_config=pipeline["loss_config"],
        release_config=pipeline["release_config"],
        opt_config=pipeline["optimizer_config"],
    )
    start_time = time.perf_counter()
    result = optimizer.optimize(initial_state, target_shape)
    elapsed = time.perf_counter() - start_time
    release_rmse = float(centerline_rmse(result["best_release_state"].positions, target_shape.centerline).detach().cpu())
    return {
        "rmse": release_rmse,
        "time_sec": elapsed,
        "mean_plastic_bending_strain": float(result["rollout_info"]["mean_plastic_bending_strain"]),
        "max_strain": float(result["rollout_info"]["max_strain"]),
        "action_norm": float(torch.linalg.norm(result["best_action_params"]).detach().cpu()),
    }


def _evaluate_candidate(config: dict, target_name: str) -> dict:
    full = _evaluate_method(config, target_name, "bending_plastic")
    elastic = _evaluate_method(config, target_name, "elastic_only")
    no_nan = all(np.isfinite(value) for value in [full["rmse"], elastic["rmse"], full["max_strain"], full["action_norm"]])
    improvement_percent = 100.0 * (elastic["rmse"] - full["rmse"]) / max(elastic["rmse"], 1.0e-8)
    return {
        "config": config,
        "full_rmse": full["rmse"],
        "elastic_rmse": elastic["rmse"],
        "improvement_percent": improvement_percent,
        "mean_plastic_bending_strain": full["mean_plastic_bending_strain"],
        "max_strain": full["max_strain"],
        "action_norm": full["action_norm"],
        "full_time_sec": full["time_sec"],
        "elastic_time_sec": elastic["time_sec"],
        "is_valid": bool(
            no_nan
            and full["rmse"] < elastic["rmse"]
            and full["mean_plastic_bending_strain"] > 0.0
        ),
    }


def _select_best(candidates: list[dict]) -> dict:
    valid = [item for item in candidates if item["is_valid"]]
    pool = valid if valid else candidates
    return min(
        pool,
        key=lambda item: (
            0 if item["is_valid"] else 1,
            -item["improvement_percent"],
            item["full_rmse"],
            item["max_strain"],
            item["action_norm"],
        ),
    )


def _plot_improvements(rows: list[dict], output_path: Path) -> None:
    labels = [row["candidate_name"] for row in rows]
    values = [row["improvement_percent"] for row in rows]
    figure, axis = plt.subplots(figsize=(max(8.0, 0.55 * len(labels)), 4.5))
    x = np.arange(len(labels))
    axis.bar(x, values, color="#1f77b4")
    axis.axhline(20.0, color="#2ca02c", linestyle="--", linewidth=1.5, label="20% target")
    axis.axhline(30.0, color="#d62728", linestyle=":", linewidth=1.5, label="30% target")
    axis.set_xticks(x)
    axis.set_xticklabels(labels, rotation=35, ha="right")
    axis.set_ylabel("Improvement vs Elastic [%]")
    axis.set_title("Bending-Plastic vs Elastic Improvement Sweep")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    output_dir = ensure_dir(args.output_dir)

    base_config = load_yaml_config(args.config)
    base_config = deep_update(
        base_config,
        {
            "simulation": {
                "num_segments": 12,
                "manipulation_steps": 20,
                "release_steps": 20,
                "device": args.device,
                "transient_loaded_blend": 0.8,
            },
            "release": {"num_steps": 20},
            "optimization": {
                "num_iterations": args.num_iterations,
                "num_random_restarts": 1,
                "learning_rate": 0.025,
                "seed": args.seed,
            },
            "action": {
                "num_waypoints": 10,
                "max_translation_per_waypoint": 0.08,
                "max_rotation_per_waypoint": 0.45,
                "heuristic_scale": 0.3,
            },
            "loss": {"action_smoothness_weight": 0.001},
            "target_settings": {args.target: {"difficulty": "medium"}},
        },
    )

    stages: list[tuple[str, list[dict]]] = [
        (
            "target_difficulty",
            [
                {"candidate_name": "difficulty_mild", "overrides": {"target_settings": {args.target: {"difficulty": "mild"}}}},
                {"candidate_name": "difficulty_medium", "overrides": {"target_settings": {args.target: {"difficulty": "medium"}}}},
                {"candidate_name": "difficulty_strong", "overrides": {"target_settings": {args.target: {"difficulty": "strong"}}}},
            ],
        ),
        (
            "bending_pair",
            [
                {
                    "candidate_name": f"bend_y{yield_value}_r{rate_value}",
                    "overrides": {"material": {"bending_yield": yield_value, "bending_plastic_rate": rate_value}},
                }
                for yield_value in [0.05, 0.1, 0.15, 0.2]
                for rate_value in [0.2, 0.4, 0.6, 0.8]
            ],
        ),
        (
            "elastic_stiffness",
            [
                {
                    "candidate_name": f"bendK{bend_k}_twistK{twist_k}_stretchK{stretch_k}",
                    "overrides": {
                        "material": {
                            "bending_stiffness": bend_k,
                            "twisting_stiffness": twist_k,
                            "stretching_stiffness": stretch_k,
                        }
                    },
                }
                for bend_k in [0.8, 1.0, 1.2]
                for twist_k in [0.3, 0.5]
                for stretch_k in [8.0, 10.0]
            ],
        ),
        (
            "action_pair",
            [
                {
                    "candidate_name": f"action_t{translation}_w{waypoints}",
                    "overrides": {"action": {"max_translation_per_waypoint": translation, "num_waypoints": waypoints}},
                }
                for translation in [0.05, 0.08, 0.12]
                for waypoints in [8, 10, 12]
            ],
        ),
        (
            "smoothness_weight",
            [
                {
                    "candidate_name": f"smooth_{weight}",
                    "overrides": {"loss": {"action_smoothness_weight": weight}},
                }
                for weight in [0.001, 0.005, 0.01]
            ],
        ),
    ]

    all_rows: list[dict] = []
    top_configs: list[dict] = []
    current_config = copy.deepcopy(base_config)
    for stage_name, stage_candidates in stages:
        evaluated = []
        for candidate in stage_candidates:
            merged = deep_update(current_config, candidate["overrides"])
            result = _evaluate_candidate(merged, args.target)
            row = {
                "stage": stage_name,
                "candidate_name": candidate["candidate_name"],
                "full_rmse": result["full_rmse"],
                "elastic_rmse": result["elastic_rmse"],
                "improvement_percent": result["improvement_percent"],
                "mean_plastic_bending_strain": result["mean_plastic_bending_strain"],
                "max_strain": result["max_strain"],
                "action_norm": result["action_norm"],
                "full_time_sec": result["full_time_sec"],
                "elastic_time_sec": result["elastic_time_sec"],
                "is_valid": result["is_valid"],
                "overrides": candidate["overrides"],
            }
            evaluated.append(result | row)
            all_rows.append(row)
        best = _select_best(evaluated)
        current_config = best["config"]
        top_configs.append(
            {
                "stage": stage_name,
                "candidate_name": best["candidate_name"],
                "improvement_percent": best["improvement_percent"],
                "full_rmse": best["full_rmse"],
                "elastic_rmse": best["elastic_rmse"],
                "selected_config_fragment": best["overrides"],
            }
        )

    final_config = current_config
    final_full = _evaluate_method(final_config, args.target, "bending_plastic")
    final_elastic = _evaluate_method(final_config, args.target, "elastic_only")
    final_no_release = _evaluate_method(final_config, args.target, "no_release_objective")

    final_summary = {
        "target": args.target,
        "seed": args.seed,
        "num_iterations": args.num_iterations,
        "best_config": final_config,
        "final_full_rmse": final_full["rmse"],
        "final_elastic_rmse": final_elastic["rmse"],
        "final_no_release_rmse": final_no_release["rmse"],
        "final_improvement_vs_elastic_percent": 100.0 * (final_elastic["rmse"] - final_full["rmse"]) / max(final_elastic["rmse"], 1.0e-8),
        "final_improvement_vs_no_release_percent": 100.0 * (final_no_release["rmse"] - final_full["rmse"]) / max(final_no_release["rmse"], 1.0e-8),
        "top_configs": top_configs,
    }

    with (output_dir / "plasticity_sweep_results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "stage",
                "candidate_name",
                "full_rmse",
                "elastic_rmse",
                "improvement_percent",
                "mean_plastic_bending_strain",
                "max_strain",
                "action_norm",
                "full_time_sec",
                "elastic_time_sec",
                "is_valid",
                "overrides",
            ],
        )
        writer.writeheader()
        for row in all_rows:
            writer.writerow(row)

    save_json(output_dir / "plasticity_sweep_summary.json", final_summary)
    save_yaml(
        output_dir / "best_configs.yaml",
        {
            "selected_bending_plastic_config": final_config,
            "stage_winners": top_configs,
        },
    )
    _plot_improvements(all_rows, output_dir / "bending_plastic_vs_elastic_improvement_barplot.png")


if __name__ == "__main__":
    main()
