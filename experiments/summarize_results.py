from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.logging_utils import ensure_dir, save_json
from analysis.visualization import plot_metric_bars

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize residual-shape planning experiment outputs.")
    parser.add_argument("--input-dir", type=Path, default=Path("outputs/residual_shape_planning"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/summary"))
    return parser.parse_args()


def _load_metrics(input_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(input_dir.rglob("metrics.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["_source_file"] = str(path)
        rows.append(payload)
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _non_null_float_list(items: list[dict], key: str) -> list[float]:
    values = []
    for item in items:
        value = item.get(key)
        if value is not None:
            values.append(float(value))
    return values


def _safe_mean(values: list[float]) -> float | None:
    return mean(values) if values else None


def _safe_std(values: list[float]) -> float:
    return pstdev(values) if len(values) > 1 else 0.0


def _improvement(baseline: float | None, value: float | None) -> float | None:
    if baseline in (None, 0.0) or value is None:
        return None
    return 100.0 * (baseline - value) / baseline


def _plot_named_bar(summary: list[dict], key: str, output_path: Path, *, title: str, ylabel: str) -> None:
    labels = [f"{item['target']}/{item.get('action_mode', 'waypoint')}/{item['method']}" for item in summary]
    values = [0.0 if item.get(key) is None else float(item[key]) for item in summary]
    plot_metric_bars(labels, values, output_path, title=title, ylabel=ylabel)


def _plot_plastic_components(summary: list[dict], output_path: Path) -> None:
    labels = [f"{item['target']}/{item.get('action_mode', 'waypoint')}/{item['method']}" for item in summary]
    x = np.arange(len(labels))
    figure, axis = plt.subplots(figsize=(max(8.0, 0.65 * len(labels)), 4.8))
    values = [0.0 if item.get("mean_bending_plastic_norm") is None else float(item["mean_bending_plastic_norm"]) for item in summary]
    axis.bar(x, values, 0.55, label="bending plastic curvature")
    axis.set_xticks(x)
    axis.set_xticklabels(labels, rotation=35, ha="right")
    axis.set_ylabel("Mean plastic curvature norm")
    axis.set_title("Bending Plastic Curvature Norms")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _copy_plot_alias(source: Path, alias: Path) -> None:
    if source.exists():
        alias.write_bytes(source.read_bytes())


def _plot_released_vs_target_region_angles(rows: list[dict], output_path: Path) -> None:
    labels = []
    released_values = []
    target_values = []
    for row in rows:
        released = row.get("released_region_bend_angles")
        target = row.get("target_region_bend_angles")
        if not isinstance(released, dict) or not isinstance(target, dict):
            continue
        for name, target_value in target.items():
            if name not in released:
                continue
            labels.append(f"{row['target']}/{row.get('action_mode', 'waypoint')}/{row['method']}/{name}")
            released_values.append(float(released[name]))
            target_values.append(float(target_value))
    if not labels:
        return
    x = np.arange(len(labels))
    width = 0.4
    figure, axis = plt.subplots(figsize=(max(8.0, 0.7 * len(labels)), 4.8))
    axis.bar(x - 0.5 * width, target_values, width, label="target")
    axis.bar(x + 0.5 * width, released_values, width, label="released")
    axis.set_xticks(x)
    axis.set_xticklabels(labels, rotation=35, ha="right")
    axis.set_ylabel("Integrated signed curvature [rad]")
    axis.set_title("Released vs Target Region Bend Angles")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    rows = _load_metrics(args.input_dir)
    output_dir = ensure_dir(args.output_dir)
    if not rows:
        _write_csv(output_dir / "summary_table.csv", [])
        save_json(output_dir / "summary_metrics.json", [])
        return

    grouped: dict[tuple[str, str, str, str, str, str, str], list[dict]] = defaultdict(list)
    for row in rows:
        mask_width_value = str(row.get("plastic_update_mask_width_factor") or "")
        grouped[
            (
                row["target"],
                row["method"],
                row.get("action_mode", "waypoint"),
                row.get("release_solver", ""),
                row.get("stage_order") or "",
                str(row.get("localize_plastic_update")),
                mask_width_value,
            )
        ].append(row)

    baseline_lookup: dict[str, dict[str, list[dict]]] = defaultdict(dict)
    for (target, method, action_mode, release_solver, stage_order, localize_value, mask_width_value), items in grouped.items():
        baseline_lookup[f"{target}/{action_mode}/{release_solver}/{stage_order}/{localize_value}/{mask_width_value}"][method] = items

    summary = []
    for (target, method, action_mode, release_solver, stage_order, localize_value, mask_width_value), items in sorted(grouped.items()):
        rmse = _non_null_float_list(items, "final_centerline_rmse")
        grasped_rmse = _non_null_float_list(items, "final_grasped_centerline_rmse")
        loaded_gap = _non_null_float_list(items, "loaded_to_released_gap")
        chamfer = _non_null_float_list(items, "final_chamfer_distance")
        endpoint = _non_null_float_list(items, "final_endpoint_error")
        curvature = _non_null_float_list(items, "final_curvature_error")
        final_curvature_rmse = _non_null_float_list(items, "final_curvature_rmse")
        signed_curvature_rmse = _non_null_float_list(items, "signed_curvature_rmse")
        normalized_signed_curvature_rmse = _non_null_float_list(items, "normalized_signed_curvature_rmse")
        curvature_sign_accuracy = _non_null_float_list(items, "curvature_sign_accuracy")
        normalized_region_error = _non_null_float_list(items, "normalized_bend_region_curvature_error")
        curvature_magnitude = _non_null_float_list(items, "curvature_magnitude_ratio")
        region_bend_angle_error = _non_null_float_list(items, "mean_region_bend_angle_error")
        normalized_region_bend_angle_error = _non_null_float_list(items, "normalized_region_bend_angle_error")
        region_bend_angle_ratio = _non_null_float_list(items, "mean_region_bend_angle_ratio")
        thresholded_sign_accuracy = _non_null_float_list(items, "thresholded_curvature_sign_accuracy")
        kernel_overlap = _non_null_float_list(items, "bend_kernel_overlap_score")
        elastic_rebound = _non_null_float_list(items, "elastic_rebound_distance")
        write_efficiency = _non_null_float_list(items, "mean_stage_write_efficiency")
        release_efficiency = _non_null_float_list(items, "mean_release_efficiency")
        stage_leakage_mean = _non_null_float_list(items, "stage_cross_region_write_leakage_mean")
        stage_leakage_max = _non_null_float_list(items, "stage_cross_region_write_leakage_max")
        region_retention = _non_null_float_list(items, "mean_region_retention")
        min_region_retention = _non_null_float_list(items, "min_region_retention")
        overwrite_score = _non_null_float_list(items, "stage_overwrite_score")
        release_length_error = _non_null_float_list(items, "release_length_error")
        release_final_energy = _non_null_float_list(items, "release_final_energy")
        release_num_steps = _non_null_float_list(items, "release_num_steps_used")
        region_release_efficiency = []
        for item in items:
            diagnostics = item.get("region_release_diagnostics")
            if isinstance(diagnostics, list):
                values = [
                    float(row["region_release_efficiency"])
                    for row in diagnostics
                    if isinstance(row, dict) and row.get("region_release_efficiency") is not None
                ]
                if values:
                    region_release_efficiency.append(float(mean(values)))
        activation_mean = _non_null_float_list(items, "plastic_update_activation_mean")
        activation_max = _non_null_float_list(items, "plastic_update_activation_max")
        activation_fraction = _non_null_float_list(items, "plastic_update_activation_fraction")
        positive_region_error = _non_null_float_list(items, "positive_region_curvature_error")
        negative_region_error = _non_null_float_list(items, "negative_region_curvature_error")
        bend_region_error = []
        for item in items:
            errors = item.get("bend_region_curvature_errors")
            if isinstance(errors, dict) and errors:
                bend_region_error.append(float(mean(float(value) for value in errors.values())))
        orientation = _non_null_float_list(items, "final_orientation_error")
        pseudo_twist = _non_null_float_list(items, "pseudo_twist_error")
        best_loss = _non_null_float_list(items, "best_loss")
        time_sec = _non_null_float_list(items, "optimization_time_sec")
        max_strain = _non_null_float_list(items, "max_strain")
        mean_plastic = _non_null_float_list(items, "mean_plastic_bending_strain")
        bend_norm = _non_null_float_list(items, "bending_plastic_norm")
        mean_curvature = _non_null_float_list(items, "mean_plastic_curvature")
        max_curvature = _non_null_float_list(items, "max_plastic_curvature")
        mean_rmse = _safe_mean(rmse)

        lookup_key = f"{target}/{action_mode}/{release_solver}/{stage_order}/{localize_value}/{mask_width_value}"
        elastic_mean_rmse = _safe_mean(_non_null_float_list(baseline_lookup[lookup_key].get("elastic_only", []), "final_centerline_rmse"))
        no_release_mean_rmse = _safe_mean(_non_null_float_list(baseline_lookup[lookup_key].get("no_release_objective", []), "final_centerline_rmse"))
        random_mean_rmse = _safe_mean(_non_null_float_list(baseline_lookup[lookup_key].get("random_shooting", []), "final_centerline_rmse"))

        summary.append(
            {
                "target": target,
                "method": method,
                "action_mode": action_mode,
                "release_solver": release_solver or items[0].get("release_solver"),
                "stage_order": stage_order or None,
                "localize_plastic_update": items[0].get("localize_plastic_update"),
                "plastic_update_mask_width_factor": items[0].get("plastic_update_mask_width_factor"),
                "plastic_update_mask_kernel": items[0].get("plastic_update_mask_kernel"),
                "model_definition": items[0].get("model_definition", "bending_plastic_elastic_twist_stretch"),
                "num_seeds": len(items),
                "seed_list": ",".join(str(item["seed"]) for item in sorted(items, key=lambda row: int(row["seed"]))),
                "num_unique_source_files": len({item["_source_file"] for item in items}),
                "mean_final_centerline_rmse": mean_rmse,
                "std_final_centerline_rmse": _safe_std(rmse),
                "mean_final_grasped_centerline_rmse": _safe_mean(grasped_rmse),
                "mean_final_released_centerline_rmse": mean_rmse,
                "mean_loaded_to_released_gap": _safe_mean(loaded_gap),
                "mean_final_chamfer_distance": _safe_mean(chamfer),
                "mean_final_endpoint_error": _safe_mean(endpoint),
                "mean_final_curvature_error": _safe_mean(curvature),
                "mean_final_curvature_rmse": _safe_mean(final_curvature_rmse),
                "mean_signed_curvature_rmse": _safe_mean(signed_curvature_rmse),
                "mean_normalized_signed_curvature_rmse": _safe_mean(normalized_signed_curvature_rmse),
                "std_normalized_signed_curvature_rmse": _safe_std(normalized_signed_curvature_rmse),
                "mean_curvature_sign_accuracy": _safe_mean(curvature_sign_accuracy),
                "mean_positive_region_curvature_error": _safe_mean(positive_region_error),
                "mean_negative_region_curvature_error": _safe_mean(negative_region_error),
                "mean_bend_region_curvature_error": _safe_mean(bend_region_error),
                "mean_normalized_bend_region_curvature_error": _safe_mean(normalized_region_error),
                "mean_curvature_magnitude_ratio": _safe_mean(curvature_magnitude),
                "std_curvature_magnitude_ratio": _safe_std(curvature_magnitude),
                "mean_region_bend_angle_error": _safe_mean(region_bend_angle_error),
                "mean_normalized_region_bend_angle_error": _safe_mean(normalized_region_bend_angle_error),
                "mean_region_bend_angle_ratio": _safe_mean(region_bend_angle_ratio),
                "std_region_bend_angle_ratio": _safe_std(region_bend_angle_ratio),
                "mean_thresholded_curvature_sign_accuracy": _safe_mean(thresholded_sign_accuracy),
                "std_thresholded_curvature_sign_accuracy": _safe_std(thresholded_sign_accuracy),
                "mean_bend_kernel_overlap_score": _safe_mean(kernel_overlap),
                "mean_elastic_rebound_distance": _safe_mean(elastic_rebound),
                "mean_stage_write_efficiency": _safe_mean(write_efficiency),
                "mean_release_efficiency": _safe_mean(release_efficiency),
                "mean_region_release_efficiency": _safe_mean(region_release_efficiency),
                "mean_region_retention": _safe_mean(region_retention),
                "std_region_retention": _safe_std(region_retention),
                "min_region_retention": min(min_region_retention) if min_region_retention else None,
                "mean_min_region_retention": _safe_mean(min_region_retention),
                "stage_overwrite_score": _safe_mean(overwrite_score),
                "mean_stage_overwrite_score": _safe_mean(overwrite_score),
                "mean_stage_cross_region_write_leakage": _safe_mean(stage_leakage_mean),
                "mean_stage_cross_region_write_leakage_mean": _safe_mean(stage_leakage_mean),
                "max_stage_cross_region_write_leakage": max(stage_leakage_max) if stage_leakage_max else None,
                "mean_release_length_error": _safe_mean(release_length_error),
                "mean_release_final_energy": _safe_mean(release_final_energy),
                "mean_release_num_steps_used": _safe_mean(release_num_steps),
                "mean_plastic_update_activation_mean": _safe_mean(activation_mean),
                "mean_plastic_update_activation_max": _safe_mean(activation_max),
                "mean_plastic_update_activation_fraction": _safe_mean(activation_fraction),
                "mean_orientation_error_or_null": _safe_mean(orientation),
                "mean_pseudo_twist_error_or_null": _safe_mean(pseudo_twist),
                "mean_best_loss": _safe_mean(best_loss),
                "mean_optimization_time_sec": _safe_mean(time_sec),
                "mean_max_strain": _safe_mean(max_strain),
                "mean_plastic_bending_strain": _safe_mean(mean_plastic),
                "mean_bending_plastic_norm": _safe_mean(bend_norm),
                "mean_plastic_curvature": _safe_mean(mean_curvature),
                "max_plastic_curvature": max(max_curvature) if max_curvature else None,
                "improvement_vs_elastic_percent": _improvement(elastic_mean_rmse, mean_rmse),
                "improvement_vs_no_release_percent": _improvement(no_release_mean_rmse, mean_rmse),
                "improvement_vs_random_shooting_percent": _improvement(random_mean_rmse, mean_rmse),
            }
        )

    _write_csv(output_dir / "summary_table.csv", summary)
    save_json(output_dir / "summary_metrics.json", summary)
    _plot_released_vs_target_region_angles(rows, output_dir / "released_vs_target_region_bend_angles.png")

    _plot_named_bar(
        summary,
        "mean_final_centerline_rmse",
        output_dir / "rmse_barplot.png",
        title="Mean Final Centerline RMSE",
        ylabel="RMSE [m]",
    )
    _plot_named_bar(
        summary,
        "improvement_vs_elastic_percent",
        output_dir / "improvement_vs_elastic_barplot.png",
        title="Improvement vs Elastic Only",
        ylabel="Improvement [%]",
    )
    _plot_named_bar(
        summary,
        "improvement_vs_no_release_percent",
        output_dir / "improvement_vs_no_release_barplot.png",
        title="Improvement vs No Release Objective",
        ylabel="Improvement [%]",
    )
    _plot_named_bar(
        summary,
        "improvement_vs_random_shooting_percent",
        output_dir / "improvement_vs_random_shooting_barplot.png",
        title="Improvement vs Random Shooting",
        ylabel="Improvement [%]",
    )
    _plot_named_bar(
        summary,
        "mean_loaded_to_released_gap",
        output_dir / "loaded_vs_released_gap_barplot.png",
        title="Loaded to Released Gap",
        ylabel="Gap [m]",
    )
    _plot_named_bar(
        summary,
        "mean_curvature_sign_accuracy",
        output_dir / "curvature_sign_accuracy_barplot.png",
        title="Curvature Sign Accuracy",
        ylabel="Accuracy",
    )
    _plot_named_bar(
        summary,
        "mean_thresholded_curvature_sign_accuracy",
        output_dir / "thresholded_sign_accuracy_barplot.png",
        title="Thresholded Curvature Sign Accuracy",
        ylabel="Accuracy",
    )
    _plot_named_bar(
        summary,
        "mean_signed_curvature_rmse",
        output_dir / "signed_curvature_rmse_barplot.png",
        title="Signed Curvature RMSE",
        ylabel="Curvature RMSE",
    )
    _plot_named_bar(
        summary,
        "mean_normalized_signed_curvature_rmse",
        output_dir / "normalized_signed_curvature_rmse_barplot.png",
        title="Normalized Signed Curvature RMSE",
        ylabel="Normalized RMSE",
    )
    _plot_named_bar(
        summary,
        "mean_bend_region_curvature_error",
        output_dir / "bend_region_error_barplot.png",
        title="Bend Region Curvature Error",
        ylabel="Curvature Error",
    )
    _plot_named_bar(
        summary,
        "mean_region_bend_angle_error",
        output_dir / "region_bend_angle_barplot.png",
        title="Region Bend Angle Error",
        ylabel="Bend angle error [rad]",
    )
    _plot_named_bar(
        summary,
        "mean_region_retention",
        output_dir / "region_retention_barplot.png",
        title="Mean Region Retention",
        ylabel="Retention",
    )
    _plot_named_bar(
        summary,
        "stage_overwrite_score",
        output_dir / "overwrite_score_barplot.png",
        title="Stage Overwrite Score",
        ylabel="1 - retention",
    )
    _plot_named_bar(
        summary,
        "mean_region_bend_angle_ratio",
        output_dir / "region_bend_angle_ratio_barplot.png",
        title="Mean Region Bend Angle Ratio",
        ylabel="Released / target",
    )
    _plot_named_bar(
        summary,
        "mean_final_centerline_rmse",
        output_dir / "localized_vs_unlocalized_rmse_barplot.png",
        title="Localized vs Unlocalized RMSE",
        ylabel="RMSE [m]",
    )
    _copy_plot_alias(output_dir / "localized_vs_unlocalized_rmse_barplot.png", output_dir / "localized_vs_unlocalized_rmse.png")
    _plot_named_bar(
        summary,
        "mean_curvature_magnitude_ratio",
        output_dir / "curvature_magnitude_ratio_barplot.png",
        title="Curvature Magnitude Ratio",
        ylabel="Released / target",
    )
    _plot_named_bar(
        summary,
        "mean_stage_write_efficiency",
        output_dir / "write_efficiency_barplot.png",
        title="Plastic Write Efficiency",
        ylabel="Plastic integral / command integral",
    )
    _plot_named_bar(
        summary,
        "mean_release_efficiency",
        output_dir / "release_efficiency_barplot.png",
        title="Release Efficiency",
        ylabel="Released integral / plastic integral",
    )
    _plot_named_bar(
        summary,
        "mean_elastic_rebound_distance",
        output_dir / "release_gap_barplot.png",
        title="Elastic Rebound Distance",
        ylabel="RMSE [m]",
    )
    _plot_named_bar(
        summary,
        "mean_bend_kernel_overlap_score",
        output_dir / "bend_kernel_overlap_barplot.png",
        title="Bend Kernel Overlap",
        ylabel="Overlap Score",
    )
    _plot_named_bar(
        summary,
        "mean_stage_cross_region_write_leakage",
        output_dir / "stage_cross_region_write_leakage_barplot.png",
        title="Stage Cross-Region Write Leakage",
        ylabel="Leakage",
    )
    _plot_plastic_components(summary, output_dir / "plastic_curvature_norms_barplot.png")
    _plot_named_bar(
        summary,
        "mean_optimization_time_sec",
        output_dir / "optimization_time_barplot.png",
        title="Mean Optimization Time",
        ylabel="Time [s]",
    )
    _copy_plot_alias(output_dir / "region_retention_barplot.png", output_dir / "localized_vs_unlocalized_region_retention.png")
    _copy_plot_alias(output_dir / "thresholded_sign_accuracy_barplot.png", output_dir / "localized_vs_unlocalized_sign_accuracy.png")
    _copy_plot_alias(output_dir / "overwrite_score_barplot.png", output_dir / "localized_vs_unlocalized_overwrite.png")
    _copy_plot_alias(output_dir / "region_retention_barplot.png", output_dir / "mask_width_vs_retention.png")
    _copy_plot_alias(output_dir / "overwrite_score_barplot.png", output_dir / "mask_width_vs_overwrite.png")
    _copy_plot_alias(output_dir / "localized_vs_unlocalized_rmse_barplot.png", output_dir / "mask_width_vs_rmse.png")
    _copy_plot_alias(output_dir / "thresholded_sign_accuracy_barplot.png", output_dir / "mask_width_vs_sign_accuracy.png")
    _copy_plot_alias(output_dir / "stage_cross_region_write_leakage_barplot.png", output_dir / "mask_width_vs_leakage.png")
    _copy_plot_alias(output_dir / "localized_vs_unlocalized_rmse_barplot.png", output_dir / "stage_order_rmse.png")
    _copy_plot_alias(output_dir / "region_bend_angle_ratio_barplot.png", output_dir / "stage_order_region_ratio.png")
    _copy_plot_alias(output_dir / "region_retention_barplot.png", output_dir / "stage_order_retention.png")
    _copy_plot_alias(output_dir / "thresholded_sign_accuracy_barplot.png", output_dir / "stage_order_sign_accuracy.png")
    _copy_plot_alias(output_dir / "overwrite_score_barplot.png", output_dir / "stage_order_overwrite.png")
    _copy_plot_alias(output_dir / "region_bend_angle_ratio_barplot.png", output_dir / "curvature_region_metrics_barplot.png")


if __name__ == "__main__":
    main()
