from __future__ import annotations

import argparse
import csv
import shutil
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
    parser = argparse.ArgumentParser(description="Create wrapper-v7 paper-style aggregate figures.")
    parser.add_argument("--summary-dir", type=Path, default=Path("outputs/summary_wrapper_v7"))
    parser.add_argument("--benchmark-dir", type=Path, default=Path("outputs/wrapper_v7_benchmark"))
    parser.add_argument("--localized-summary-dir", type=Path, default=Path("outputs/summary_localized_vs_unlocalized_v7"))
    parser.add_argument("--mask-summary-dir", type=Path, default=Path("outputs/summary_mask_width_ablation_v7"))
    parser.add_argument("--stage-order-summary-dir", type=Path, default=Path("outputs/summary_stage_order_ablation_v7"))
    parser.add_argument("--solver-comparison-dir", type=Path, default=Path("outputs/final_state_release_solver_comparison_v7"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/figures_wrapper_v7"))
    return parser.parse_args()


def _load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(row: dict, key: str, default: float = 0.0) -> float:
    value = row.get(key)
    if value in (None, "", "None"):
        return default
    return float(value)


def _save_bar(rows: list[dict], output_path: Path, key: str, title: str, ylabel: str) -> None:
    labels = [f"{row.get('target')}\n{row.get('action_mode', '')}\n{row.get('method')}" for row in rows]
    values = [_float(row, key) for row in rows]
    fig, ax = plt.subplots(figsize=(max(7.0, 0.55 * len(labels)), 4.8))
    ax.bar(range(len(labels)), values, color="#2ca02c")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _copy_or_placeholder(source: Path, output_path: Path, title: str) -> None:
    if source.exists():
        shutil.copyfile(source, output_path)
        return
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.text(0.5, 0.5, f"{title}\nsource missing", ha="center", va="center")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _find_images(root: Path, name: str, limit: int = 6) -> list[Path]:
    if not root.exists():
        return []
    return sorted(root.rglob(name))[:limit]


def _montage(images: list[Path], output_path: Path, title: str) -> None:
    if not images:
        _copy_or_placeholder(Path("__missing__"), output_path, title)
        return
    loaded = [(path, plt.imread(path)) for path in images if path.exists()]
    if not loaded:
        return
    fig, axes = plt.subplots(1, len(loaded), figsize=(4.5 * len(loaded), 4.2), squeeze=False)
    for axis, (path, image) in zip(axes[0], loaded, strict=False):
        axis.imshow(image)
        axis.set_title(path.parent.name, fontsize=8)
        axis.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)
    wrapper_rows = _load_csv(args.summary_dir / "summary_table.csv")
    localized_rows = _load_csv(args.localized_summary_dir / "summary_table.csv")
    mask_rows = _load_csv(args.mask_summary_dir / "summary_table.csv")
    stage_rows = _load_csv(args.stage_order_summary_dir / "summary_table.csv")

    _save_bar(wrapper_rows, output_dir / "main_result_grid.png", "mean_final_centerline_rmse", "Wrapper v7 Main Result RMSE", "RMSE [m]")
    _save_bar(
        localized_rows,
        output_dir / "localized_update_ablation.png",
        "mean_stage_overwrite_score",
        "Localized Update Reduces Stage Overwrite",
        "Overwrite score",
    )
    _montage(
        _find_images(args.benchmark_dir, "stagewise_region_angle_trace.png", limit=4),
        output_dir / "stagewise_tracing_demo.png",
        "Stagewise Plastic Curvature Tracing",
    )
    _save_bar(mask_rows, output_dir / "mask_width_ablation.png", "mean_region_retention", "Mask Width vs Retention", "Retention")
    _save_bar(stage_rows, output_dir / "stage_order_ablation.png", "mean_final_centerline_rmse", "Stage Order Ablation", "RMSE [m]")
    _copy_or_placeholder(
        args.solver_comparison_dir / "solver_region_metric_comparison.png",
        output_dir / "release_solver_sanity_check.png",
        "Release Solver Sanity Check",
    )
    _montage(
        _find_images(args.benchmark_dir, "plastic_curvature_distribution.png", limit=4),
        output_dir / "plastic_curvature_distribution_examples.png",
        "Plastic Curvature Distribution Examples",
    )
    _montage(
        _find_images(args.benchmark_dir, "released_curvature_profile.png", limit=4),
        output_dir / "qualitative_s_shape_and_multibend.png",
        "Qualitative Released Curvature Profiles",
    )


if __name__ == "__main__":
    main()
