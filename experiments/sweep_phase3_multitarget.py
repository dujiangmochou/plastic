from __future__ import annotations

import argparse
import copy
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

from analysis.logging_utils import ensure_dir, save_json, save_yaml
from experiments.common import deep_update, load_yaml_config
from experiments.run_residual_shape_planning import run_experiment
from planning.baselines import configure_method


TARGETS = ["c_shape", "s_shape", "s_shape_hard", "u_shape", "multi_bend_shape"]
METHODS = ["bending_plastic", "elastic_only"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Small multi-target sweep for bending-plastic config selection.")
    parser.add_argument("--base-config", type=Path, default=Path("experiments/configs/residual_shape_bending_plastic.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/sweeps_bending_plastic_multitarget"))
    parser.add_argument("--iterations", type=int, default=60)
    return parser.parse_args()


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _heatmap(matrix: np.ndarray, row_labels: list[str], col_labels: list[str], output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(1.6 * len(col_labels) + 2.0, 0.8 * len(row_labels) + 2.0))
    image = axis.imshow(matrix, cmap="viridis")
    axis.set_xticks(np.arange(len(col_labels)))
    axis.set_xticklabels(col_labels, rotation=25, ha="right")
    axis.set_yticks(np.arange(len(row_labels)))
    axis.set_yticklabels(row_labels)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            axis.text(j, i, f"{matrix[i, j]:.1f}", ha="center", va="center", color="white", fontsize=8)
    axis.set_title("Bending-Plastic vs Elastic Improvement [%]")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    base = load_yaml_config(args.base_config)
    candidates = [
        ("bending_plastic_base", {}),
        (
            "expressive_action",
            {
                "action": {"num_waypoints": 12, "max_translation_per_waypoint": 0.12},
                "material": {"bending_yield": 0.08, "bending_plastic_rate": 0.8},
                "loss": {"curvature_weight": 0.2, "action_smoothness_weight": 0.001},
            },
        ),
        (
            "stiffer_elastic_modes",
            {
                "material": {"bending_stiffness": 1.2, "twisting_stiffness": 0.7, "stretching_stiffness": 12.0},
                "loss": {"endpoint_weight": 0.15, "curvature_weight": 0.2},
            },
        ),
    ]
    seeds = [0]
    rows = []
    for candidate_name, overrides in candidates:
        candidate_config = deep_update(base, overrides)
        candidate_config["optimization"]["num_iterations"] = int(args.iterations)
        for target in TARGETS:
            for method in METHODS:
                method_config = configure_method(method, candidate_config)
                for seed in seeds:
                    method_config = copy.deepcopy(method_config)
                    method_config["optimization"]["seed"] = seed
                    run_output_dir = Path(args.output_dir) / "runs" / candidate_name / target / method / f"seed_{seed}"
                    metrics_path = run_output_dir / "metrics.json"
                    if metrics_path.exists():
                        import json

                        metrics = json.loads(metrics_path.read_text())
                    else:
                        run = run_experiment(
                            method_config,
                            target_name=target,
                            method_name=method,
                            output_dir=run_output_dir,
                        )
                        metrics = run["metrics"]
                    rows.append(
                        {
                            "candidate": candidate_name,
                            "target": target,
                            "method": method,
                            "seed": seed,
                            "final_centerline_rmse": metrics["final_centerline_rmse"],
                        }
                    )

    output_dir = ensure_dir(args.output_dir)
    _write_csv(output_dir / "results.csv", rows)

    per_target_best = {}
    global_scores = {}
    heatmap_rows = []
    for candidate_name, _ in candidates:
        candidate_values = []
        heatmap_row = []
        for target in TARGETS:
            subset = [row for row in rows if row["candidate"] == candidate_name and row["target"] == target]
            full_mean = np.mean([row["final_centerline_rmse"] for row in subset if row["method"] == "bending_plastic"])
            elastic_mean = np.mean([row["final_centerline_rmse"] for row in subset if row["method"] == "elastic_only"])
            improvement = 100.0 * (elastic_mean - full_mean) / elastic_mean
            heatmap_row.append(improvement)
            candidate_values.append(improvement)
            prev = per_target_best.get(target)
            if prev is None or improvement > prev["improvement_vs_elastic"]:
                per_target_best[target] = {"candidate": candidate_name, "improvement_vs_elastic": improvement}
        global_scores[candidate_name] = float(np.mean(candidate_values))
        heatmap_rows.append(heatmap_row)

    best_global_name = max(global_scores, key=global_scores.get)
    best_global_config = deep_update(base, dict(candidates)[best_global_name])
    best_per_target_configs = {
        target: deep_update(base, dict(candidates)[info["candidate"]]) for target, info in per_target_best.items()
    }
    summary = {
        "global_scores": global_scores,
        "best_global_candidate": best_global_name,
        "best_per_target_candidates": per_target_best,
    }
    save_json(output_dir / "summary.json", summary)
    save_yaml(output_dir / "best_global_config.yaml", best_global_config)
    save_yaml(output_dir / "best_per_target_configs.yaml", best_per_target_configs)
    _heatmap(np.asarray(heatmap_rows, dtype=float), [name for name, _ in candidates], TARGETS, output_dir / "improvement_heatmap.png")


if __name__ == "__main__":
    main()
