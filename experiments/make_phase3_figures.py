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

from analysis.logging_utils import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create paper-style aggregate figures for phase 3.")
    parser.add_argument("--summary-dir", type=Path, default=Path("outputs/summary_phase3"))
    parser.add_argument("--benchmark-dir", type=Path, default=Path("outputs/residual_shape_planning_phase3"))
    parser.add_argument("--release-comparison-dir", type=Path, default=Path("outputs/release_solver_comparison_phase3"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/figures_phase3"))
    return parser.parse_args()


def _load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_image(path: Path):
    return plt.imread(path) if path.exists() else None


def _float(row: dict, key: str, default: float = 0.0) -> float:
    value = row.get(key, default)
    if value in ("", "None", None):
        return default
    return float(value)


def make_main_result_grid(rows: list[dict], output_path: Path) -> None:
    targets = sorted({row["target"] for row in rows})
    methods = ["bending_plastic", "elastic_only", "no_release_objective", "random_shooting"]
    figure, axes = plt.subplots(1, len(targets), figsize=(4.2 * len(targets), 4.5), squeeze=False)
    for axis, target in zip(axes[0], targets, strict=False):
        subset = {row["method"]: float(row["mean_final_centerline_rmse"]) for row in rows if row["target"] == target}
        values = [subset.get(method, np.nan) for method in methods]
        axis.bar(np.arange(len(methods)), values, color=["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"])
        axis.set_xticks(np.arange(len(methods)))
        axis.set_xticklabels(methods, rotation=20, ha="right")
        axis.set_title(target)
        axis.set_ylabel("RMSE [m]")
        axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def make_ablation_barplots(rows: list[dict], output_path: Path) -> None:
    labels = [f"{row['target']}/{row['method']}" for row in rows]
    imp_elastic = [_float(row, "improvement_vs_elastic_percent") for row in rows]
    imp_no_release = [_float(row, "improvement_vs_no_release_percent") for row in rows]
    figure, axes = plt.subplots(2, 1, figsize=(max(8.0, 0.6 * len(labels)), 8.0))
    axes[0].bar(np.arange(len(labels)), imp_elastic, color="#1f77b4")
    axes[0].set_title("Improvement vs Elastic")
    axes[0].set_ylabel("[%]")
    axes[0].set_xticks(np.arange(len(labels)))
    axes[0].set_xticklabels(labels, rotation=35, ha="right")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(np.arange(len(labels)), imp_no_release, color="#ff7f0e")
    axes[1].set_title("Improvement vs No-Release Objective")
    axes[1].set_ylabel("[%]")
    axes[1].set_xticks(np.arange(len(labels)))
    axes[1].set_xticklabels(labels, rotation=35, ha="right")
    axes[1].grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def make_plastic_component_analysis(rows: list[dict], output_path: Path) -> None:
    labels = [f"{row['target']}/{row['method']}" for row in rows]
    bend = [_float(row, "mean_bending_plastic_norm") for row in rows]
    mean_curvature = [_float(row, "mean_plastic_curvature") for row in rows]
    x = np.arange(len(labels))
    width = 0.35
    figure, axis = plt.subplots(figsize=(max(8.0, 0.7 * len(labels)), 4.8))
    axis.bar(x - 0.5 * width, bend, width, label="bending norm")
    axis.bar(x + 0.5 * width, mean_curvature, width, label="mean plastic curvature")
    axis.set_xticks(x)
    axis.set_xticklabels(labels, rotation=35, ha="right")
    axis.set_ylabel("Plastic curvature")
    axis.set_title("Bending Plastic Curvature Analysis")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def make_image_montage(paths: list[Path], output_path: Path, *, title: str) -> None:
    images = [_read_image(path) for path in paths if path.exists()]
    if not images:
        return
    figure, axes = plt.subplots(1, len(images), figsize=(6.0 * len(images), 4.8))
    if len(images) == 1:
        axes = [axes]
    for axis, image, path in zip(axes, images, [path for path in paths if path.exists()], strict=False):
        axis.imshow(image)
        axis.set_title(path.stem)
        axis.axis("off")
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    rows = _load_csv(args.summary_dir / "summary_table.csv")
    output_dir = ensure_dir(args.output_dir)
    make_main_result_grid(rows, output_dir / "main_result_grid.png")
    make_ablation_barplots(rows, output_dir / "ablation_barplots.png")
    make_plastic_component_analysis(rows, output_dir / "plastic_component_analysis.png")
    make_image_montage(
        [
            args.benchmark_dir / "c_shape" / "bending_plastic" / "seed_0" / "loaded_vs_released_overlay.png",
            args.benchmark_dir / "u_shape" / "bending_plastic" / "seed_0" / "loaded_vs_released_overlay.png",
        ],
        output_dir / "loaded_vs_released_demo.png",
        title="Loaded vs Released Demo",
    )
    make_image_montage(
        [
            args.release_comparison_dir / "release_shape_overlay.png",
            args.release_comparison_dir / "release_energy_curve.png",
        ],
        output_dir / "release_solver_comparison.png",
        title="Release Solver Comparison",
    )


if __name__ == "__main__":
    main()
