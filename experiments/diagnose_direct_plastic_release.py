from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.logging_utils import ensure_dir
from analysis.metrics import centerline_rmse, compute_shape_metrics
from analysis.visualization import plot_final_shape_overlay, plot_released_curvature_profile
from experiments.common import build_pipeline, get_target_kwargs, load_yaml_config
from sim.curvature_convention import target_signed_curvature_to_plastic_bend
from sim.dlo_strain import initialize_plastic_strain
from sim.release_relaxation import simulate_release_relaxation
from targets.target_shapes import make_target_shape


SCALES = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
COMPONENTS = ["convention", "bend1_raw", "bend2", "both"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnostic-only direct plastic curvature release mapping.")
    parser.add_argument("--targets", nargs="+", default=["c_shape", "s_shape_piecewise_bend", "multi_bend_shape"])
    parser.add_argument("--config", type=Path, default=Path("experiments/configs/residual_shape_bending_plastic_sequential_v3.yaml"))
    parser.add_argument("--release-solver", type=str, default="fallback_gradient_relaxation")
    parser.add_argument("--release-solvers", nargs="+", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/direct_plastic_release_diagnostic"))
    return parser.parse_args()


def _kernel(segment_s: torch.Tensor, center: float, width: float) -> torch.Tensor:
    r = torch.abs(segment_s - center) / max(width, 1.0e-6)
    inside = r < 1.0
    values = 0.5 * (1.0 + torch.cos(segment_s.new_tensor(torch.pi) * r))
    return torch.where(inside, values, torch.zeros_like(values))


def _regions_for_target(target_shape) -> list[dict]:
    regions = target_shape.metadata.get("bend_regions")
    if isinstance(regions, list) and regions:
        return regions
    return [{"name": "full_arc", "center_s": 0.5, "width_s": 0.9, "target_sign": 1}]


def ensure_diagnostic_regions(target_shape) -> None:
    """Attach diagnostic-only bend regions when a target has no region metadata."""

    regions = target_shape.metadata.get("bend_regions")
    if not isinstance(regions, list) or not regions:
        target_shape.metadata["bend_regions"] = _regions_for_target(target_shape)


def _patterns(target_name: str) -> list[str]:
    patterns = ["single_positive_bend", "target_like_plastic_curvature"]
    if target_name == "s_shape_piecewise_bend":
        patterns.append("two_bend_signed")
    if target_name == "multi_bend_shape":
        patterns.append("multi_bend_signed")
    return patterns


def construct_plastic_strain(sim, target_shape, *, pattern: str, plastic_scale: float, component: str) -> torch.Tensor:
    plastic = initialize_plastic_strain(sim.config.num_segments, sim.device, sim.dtype)
    segment_s = (torch.arange(sim.config.num_segments, device=sim.device, dtype=sim.dtype) + 0.5) / max(sim.config.num_segments, 1)
    regions = _regions_for_target(target_shape)
    if pattern == "single_positive_bend":
        regions = [regions[0]]
    elif pattern == "two_bend_signed":
        regions = regions[:2]
    elif pattern == "multi_bend_signed":
        regions = regions
    elif pattern == "target_like_plastic_curvature":
        regions = regions
    else:
        raise ValueError(f"Unsupported pattern: {pattern}")

    profile = torch.zeros(sim.config.num_segments, device=sim.device, dtype=sim.dtype)
    for region in regions:
        sign = 1.0 if float(region.get("target_sign", 1.0)) >= 0.0 else -1.0
        profile = profile + float(plastic_scale) * sign * _kernel(
            segment_s,
            float(region.get("center_s", 0.5)),
            float(region.get("width_s", 0.12)),
        )
    if component in {"convention", "bend1_flipped"}:
        plastic = plastic + target_signed_curvature_to_plastic_bend(profile)
    elif component in {"bend1", "bend1_raw"}:
        plastic[:, 0] = profile
    elif component == "bend2":
        plastic[:, 1] = profile
    elif component == "both":
        plastic[:, 0] = profile / 2.0**0.5
        plastic[:, 1] = profile / 2.0**0.5
    else:
        raise ValueError(f"Unsupported plastic component: {component}")
    return plastic


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_scale(rows: list[dict], output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    for target in sorted({row["target"] for row in rows}):
        subset = [
            row for row in rows
            if row["target"] == target
            and row["plastic_component"] == "convention"
            and row["pattern"] in {"target_like_plastic_curvature", "two_bend_signed", "multi_bend_signed", "single_positive_bend"}
        ]
        if not subset:
            continue
        subset = sorted(subset, key=lambda row: float(row["plastic_scale"]))
        axis.plot([float(row["plastic_scale"]) for row in subset], [float(row["released_curvature_integral"]) for row in subset], marker="o", label=target)
    axis.set_xlabel("Plastic scale")
    axis.set_ylabel("Released curvature integral")
    axis.set_title("Plastic Scale vs Released Curvature")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _plot_efficiency(rows: list[dict], output_path: Path) -> None:
    labels = []
    values = []
    for target in sorted({row["target"] for row in rows}):
        subset = [row for row in rows if row["target"] == target and bool(row["no_nan"])]
        if not subset:
            continue
        best = max(subset, key=lambda row: float(row["released_to_target_ratio"]))
        labels.append(target)
        values.append(float(best["release_efficiency"]))
    figure, axis = plt.subplots(figsize=(6.5, 4.2))
    axis.bar(labels, values)
    axis.set_ylabel("Released / plastic integral")
    axis.set_title("Best Direct Release Efficiency by Target")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _plot_region_angles(rows: list[dict], output_path: Path) -> None:
    selected = []
    for target in sorted({row["target"] for row in rows}):
        subset = [row for row in rows if row["target"] == target and bool(row["no_nan"])]
        if subset:
            selected.append(max(subset, key=lambda row: float(row["released_to_target_ratio"])))
    labels = [row["target"] for row in selected]
    plastic = [float(row["plastic_curvature_integral"]) for row in selected]
    released = [float(row["released_curvature_integral"]) for row in selected]
    x = range(len(labels))
    figure, axis = plt.subplots(figsize=(6.5, 4.2))
    axis.bar([i - 0.2 for i in x], plastic, 0.4, label="plastic")
    axis.bar([i + 0.2 for i in x], released, 0.4, label="released")
    axis.set_xticks(list(x))
    axis.set_xticklabels(labels, rotation=20, ha="right")
    axis.set_ylabel("Curvature integral")
    axis.set_title("Plastic vs Released Region Angles")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _plot_efficiency_by_solver(rows: list[dict], output_path: Path) -> None:
    labels = []
    values = []
    for target in sorted({row["target"] for row in rows}):
        for solver_name in sorted({row.get("release_solver", "") for row in rows}):
            subset = [row for row in rows if row["target"] == target and row.get("release_solver") == solver_name and bool(row["no_nan"])]
            if not subset:
                continue
            best = max(subset, key=lambda row: float(row["released_to_target_ratio"]))
            labels.append(f"{target}\n{solver_name}")
            values.append(float(best["release_efficiency"]))
    figure, axis = plt.subplots(figsize=(max(7.0, 0.8 * len(labels)), 4.2))
    axis.bar(range(len(labels)), values)
    axis.set_xticks(range(len(labels)))
    axis.set_xticklabels(labels, rotation=35, ha="right")
    axis.set_ylabel("Released / plastic integral")
    axis.set_title("Best Direct Release Efficiency by Solver")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _plot_region_ratio_by_solver(rows: list[dict], output_path: Path) -> None:
    labels = []
    values = []
    for target in sorted({row["target"] for row in rows}):
        for solver_name in sorted({row.get("release_solver", "") for row in rows}):
            subset = [row for row in rows if row["target"] == target and row.get("release_solver") == solver_name and bool(row["no_nan"])]
            if not subset:
                continue
            best = max(subset, key=lambda row: float(row["released_to_target_ratio"]))
            ratios = json.loads(best.get("region_release_efficiencies") or "{}")
            if isinstance(ratios, dict) and ratios:
                value = sum(float(item) for item in ratios.values()) / len(ratios)
            else:
                value = float(best["released_to_target_ratio"])
            labels.append(f"{target}\n{solver_name}")
            values.append(value)
    figure, axis = plt.subplots(figsize=(max(7.0, 0.8 * len(labels)), 4.2))
    axis.bar(range(len(labels)), values, color="#2ca02c")
    axis.set_xticks(range(len(labels)))
    axis.set_xticklabels(labels, rotation=35, ha="right")
    axis.set_ylabel("Mean region bend angle ratio")
    axis.set_title("Region Bend Angle Ratio by Solver")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)
    overlay_dir = ensure_dir(output_dir / "direct_release_overlays")
    release_solvers = args.release_solvers if args.release_solvers is not None else [args.release_solver]
    config = load_yaml_config(args.config)
    pipeline = build_pipeline(config)
    sim = pipeline["sim"]
    release_config = pipeline["release_config"]
    rows = []
    best_by_target = {}

    for target_name in args.targets:
        target = make_target_shape(
            target_name,
            sim.num_points,
            sim.config.dlo_length,
            pipeline["device"],
            pipeline["dtype"],
            shape_kwargs=get_target_kwargs(config, target_name),
        )
        ensure_diagnostic_regions(target)
        for release_solver in release_solvers:
            release_config = copy.deepcopy(pipeline["release_config"])
            release_config.solver_name = str(release_solver)
            for pattern in _patterns(target_name):
                for component in COMPONENTS:
                    for scale in SCALES:
                        plastic = construct_plastic_strain(sim, target, pattern=pattern, plastic_scale=scale, component=component)
                        state = sim.make_initial_state().replace(plastic_strain=plastic)
                        start = time.perf_counter()
                        try:
                            released, info = simulate_release_relaxation(
                                state,
                                pipeline["material_params"],
                                sim,
                                release_config,
                                return_info=True,
                            )
                            runtime = time.perf_counter() - start
                            metrics = compute_shape_metrics(
                                released,
                                target,
                                loaded_state=state,
                                material_params=pipeline["material_params"],
                                rest_lengths=sim.rest_lengths,
                            )
                            plastic_integral = float(sim._plastic_curvature_integral(plastic).detach().cpu())
                            released_angles = metrics.get("released_region_bend_angles") or {}
                            target_angles = metrics.get("target_region_bend_angles") or {}
                            plastic_angles = metrics.get("plastic_region_bend_angles") or {}
                            released_integral = sum(abs(float(value)) for value in released_angles.values()) if released_angles else 0.0
                            target_integral = sum(abs(float(value)) for value in target_angles.values()) if target_angles else 1.0
                            target_integral = max(target_integral, 1.0e-8)
                            row = {
                                "release_solver": release_solver,
                                "target": target_name,
                                "pattern": pattern,
                                "plastic_scale": scale,
                                "plastic_component": component,
                                "plastic_curvature_norm": float(torch.linalg.norm(plastic).detach().cpu()),
                                "plastic_curvature_integral": plastic_integral,
                                "plastic_region_bend_angles": json.dumps(plastic_angles),
                                "released_curvature_norm": metrics.get("mean_abs_released_curvature"),
                                "released_curvature_integral": released_integral,
                                "released_region_bend_angles": json.dumps(released_angles),
                                "target_region_bend_angles": json.dumps(target_angles),
                                "released_to_plastic_ratio": released_integral / max(plastic_integral, 1.0e-8),
                                "released_to_target_ratio": released_integral / target_integral,
                                "release_efficiency": released_integral / max(plastic_integral, 1.0e-8),
                                "region_release_efficiencies": json.dumps(metrics.get("region_bend_angle_ratio")),
                                "thresholded_curvature_sign_accuracy": metrics.get("thresholded_curvature_sign_accuracy"),
                                "final_centerline_rmse_to_target": float(centerline_rmse(released.positions, target.centerline).detach().cpu()),
                                "length_error": metrics.get("length_error"),
                                "energy_before_release": metrics.get("energy_before_release"),
                                "energy_after_release": metrics.get("energy_after_release"),
                                "release_energy_drop": metrics.get("release_energy_drop"),
                                "release_converged": info.get("release_converged"),
                                "release_num_steps_used": info.get("release_num_steps_used"),
                                "runtime_sec": runtime,
                                "no_nan": bool(torch.isfinite(released.positions).all().detach().cpu())
                                and bool(torch.isfinite(plastic).all().detach().cpu()),
                            }
                        except Exception as exc:
                            row = {
                                "release_solver": release_solver,
                                "target": target_name,
                                "pattern": pattern,
                                "plastic_scale": scale,
                                "plastic_component": component,
                                "plastic_curvature_norm": float(torch.linalg.norm(plastic).detach().cpu()),
                                "plastic_curvature_integral": float(sim._plastic_curvature_integral(plastic).detach().cpu()),
                                "plastic_region_bend_angles": "{}",
                                "released_curvature_norm": None,
                                "released_curvature_integral": 0.0,
                                "released_region_bend_angles": "{}",
                                "target_region_bend_angles": "{}",
                                "released_to_plastic_ratio": 0.0,
                                "released_to_target_ratio": 0.0,
                                "release_efficiency": 0.0,
                                "region_release_efficiencies": "{}",
                                "thresholded_curvature_sign_accuracy": None,
                                "final_centerline_rmse_to_target": None,
                                "length_error": None,
                                "energy_before_release": None,
                                "energy_after_release": None,
                                "release_energy_drop": None,
                                "release_converged": False,
                                "release_num_steps_used": None,
                                "runtime_sec": 0.0,
                                "no_nan": False,
                                "error": str(exc),
                            }
                        rows.append(row)
                        if row.get("no_nan") and (
                            target_name not in best_by_target
                            or float(row["released_to_target_ratio"]) > float(best_by_target[target_name]["released_to_target_ratio"])
                        ):
                            best_by_target[target_name] = row

        if target_name in best_by_target:
            best = best_by_target[target_name]
            plastic = construct_plastic_strain(
                sim,
                target,
                pattern=best["pattern"],
                plastic_scale=float(best["plastic_scale"]),
                component=best["plastic_component"],
            )
            state = sim.make_initial_state().replace(plastic_strain=plastic)
            overlay_release_config = copy.deepcopy(pipeline["release_config"])
            overlay_release_config.solver_name = str(best.get("release_solver", release_solvers[0]))
            released, _ = simulate_release_relaxation(state, pipeline["material_params"], sim, overlay_release_config, return_info=True)
            plot_final_shape_overlay(state, target, released, overlay_dir / f"{target_name}_best_overlay.png")
            plot_released_curvature_profile(target, released, overlay_dir / f"{target_name}_best_curvature.png")

    _write_csv(output_dir / "direct_release_results.csv", rows)
    summary = {
        "diagnostic_only": True,
        "notes": "This script directly sets plastic_strain only to audit release mapping; it is not a planning method.",
        "best_by_target": best_by_target,
        "num_rows": len(rows),
    }
    (output_dir / "direct_release_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _plot_scale(rows, output_dir / "plastic_scale_vs_released_curvature.png")
    _plot_region_angles(rows, output_dir / "plastic_vs_released_region_angles.png")
    _plot_efficiency(rows, output_dir / "release_efficiency_by_target.png")
    _plot_efficiency_by_solver(rows, output_dir / "release_efficiency_by_solver.png")
    _plot_region_ratio_by_solver(rows, output_dir / "region_bend_angle_ratio_by_solver.png")
    _plot_region_angles(rows, output_dir / "plastic_vs_released_region_angles_by_solver.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
