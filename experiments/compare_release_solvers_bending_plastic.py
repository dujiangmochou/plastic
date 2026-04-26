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
from analysis.metrics import centerline_rmse, compute_shape_metrics, signed_curvature_profile
from experiments.common import build_pipeline, get_target_kwargs, load_yaml_config
from experiments.diagnose_direct_plastic_release import construct_plastic_strain, ensure_diagnostic_regions
from sim.release_relaxation import simulate_release_relaxation
from targets.target_shapes import make_target_shape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare fallback and Newton/VBD forward release for bending-plastic states.")
    parser.add_argument("--targets", nargs="+", default=["c_shape", "s_shape_piecewise_bend", "multi_bend_shape"])
    parser.add_argument("--config", type=Path, default=Path("experiments/configs/residual_shape_bending_plastic_sequential_v3.yaml"))
    parser.add_argument(
        "--release-solvers",
        nargs="+",
        default=["fallback_gradient_relaxation", "curvature_integration_proxy", "newton_vbd_forward"],
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/release_solver_comparison_bending_plastic"))
    return parser.parse_args()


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


def _pattern_for_target(target: str) -> str:
    if target == "s_shape_piecewise_bend":
        return "two_bend_signed"
    if target == "multi_bend_shape":
        return "multi_bend_signed"
    return "target_like_plastic_curvature"


def _plot_overlay(results: dict, path: Path) -> None:
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    for label, points in results.items():
        arr = points.detach().cpu().numpy()
        ax.plot(arr[:, 0], arr[:, 1], arr[:, 2], label=label)
    ax.set_title("Release Solver Overlay")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_curvature(results: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, points in results.items():
        curve = signed_curvature_profile(points)
        if curve.numel() == 0:
            continue
        s = torch.linspace(0.0, 1.0, curve.numel())
        ax.plot(s, curve.detach().cpu(), label=label)
    ax.axhline(0.0, color="#808080", linewidth=1.0)
    ax.set_xlabel("normalized arc")
    ax.set_ylabel("signed curvature [1/m]")
    ax.set_title("Release Solver Curvature Profiles")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_region_ratio(rows: list[dict], path: Path) -> None:
    labels = []
    values = []
    for row in rows:
        if not row.get("solver_available"):
            continue
        ratios = json.loads(row.get("region_bend_angle_ratios") or "{}")
        if isinstance(ratios, dict) and ratios:
            value = sum(float(item) for item in ratios.values()) / len(ratios)
        else:
            value = row.get("release_efficiency")
        if value is None:
            continue
        labels.append(f"{row['target']}\n{row['solver_name']}")
        values.append(float(value))
    fig, ax = plt.subplots(figsize=(max(7.0, 0.8 * len(labels)), 4.2))
    ax.bar(range(len(labels)), values, color="#2ca02c")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("Region bend angle ratio")
    ax.set_title("Region Ratio by Release Solver")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)
    config = load_yaml_config(args.config)
    pipeline = build_pipeline(config)
    sim = pipeline["sim"]
    rows = []
    json_rows = []
    overlay_results = {}
    fallback_states = {}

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
        plastic = construct_plastic_strain(
            sim,
            target,
            pattern=_pattern_for_target(target_name),
            plastic_scale=1.0,
            component="convention",
        )
        state = sim.make_initial_state().replace(plastic_strain=plastic)
        solver_states = {}
        solver_curvatures = {}
        for solver_name in args.release_solvers:
            release_config = copy.deepcopy(pipeline["release_config"])
            release_config.solver_name = solver_name
            release_config.update_plastic_during_release = False
            start = time.perf_counter()
            try:
                released, info = simulate_release_relaxation(state, pipeline["material_params"], sim, release_config, return_info=True)
                runtime = time.perf_counter() - start
                metrics = compute_shape_metrics(
                    released,
                    target,
                    loaded_state=state,
                    material_params=pipeline["material_params"],
                    rest_lengths=sim.rest_lengths,
                )
                released_curve = signed_curvature_profile(released.positions)
                released_integral = sum(abs(float(value)) for value in (metrics.get("released_region_bend_angles") or {}).values())
                plastic_integral = float(sim._plastic_curvature_integral(plastic).detach().cpu())
                shape_diff_fallback = None
                curvature_diff_fallback = None
                if "fallback_gradient_relaxation" in solver_states:
                    fallback_state = solver_states["fallback_gradient_relaxation"]
                    fallback_curvature = solver_curvatures["fallback_gradient_relaxation"]
                    shape_diff_fallback = float(centerline_rmse(released.positions, fallback_state.positions).detach().cpu())
                    count = min(released_curve.numel(), fallback_curvature.numel())
                    if count:
                        curvature_diff_fallback = float(torch.sqrt(torch.mean((released_curve[:count] - fallback_curvature[:count]).square())).detach().cpu())
                shape_diff_proxy = None
                curvature_diff_proxy = None
                if "curvature_integration_proxy" in solver_states:
                    proxy_state = solver_states["curvature_integration_proxy"]
                    proxy_curvature = solver_curvatures["curvature_integration_proxy"]
                    shape_diff_proxy = float(centerline_rmse(released.positions, proxy_state.positions).detach().cpu())
                    count = min(released_curve.numel(), proxy_curvature.numel())
                    if count:
                        curvature_diff_proxy = float(torch.sqrt(torch.mean((released_curve[:count] - proxy_curvature[:count]).square())).detach().cpu())
                row = {
                    "target": target_name,
                    "solver_name": solver_name,
                    "solver_available": True,
                    "differentiable": info.get("differentiable"),
                    "released_centerline_rmse_to_target": metrics.get("centerline_rmse"),
                    "released_curvature_integral": released_integral,
                    "region_bend_angle_ratios": json.dumps(metrics.get("region_bend_angle_ratio")),
                    "thresholded_sign_accuracy": metrics.get("thresholded_curvature_sign_accuracy"),
                    "release_efficiency": released_integral / max(plastic_integral, 1.0e-8),
                    "length_error": metrics.get("length_error"),
                    "runtime_sec": runtime,
                    "shape_difference_vs_fallback": shape_diff_fallback,
                    "curvature_difference_vs_fallback": curvature_diff_fallback,
                    "shape_difference_vs_curvature_integration": shape_diff_proxy,
                    "curvature_difference_vs_curvature_integration": curvature_diff_proxy,
                    "unavailable_reason": None,
                }
                solver_states[solver_name] = released
                solver_curvatures[solver_name] = released_curve
                if solver_name == "fallback_gradient_relaxation":
                    fallback_states[target_name] = released
                if len(overlay_results) < 6:
                    overlay_results[f"{target_name}/{solver_name}"] = released.positions
            except Exception as exc:
                row = {
                    "target": target_name,
                    "solver_name": solver_name,
                    "solver_available": False,
                    "differentiable": False,
                    "released_centerline_rmse_to_target": None,
                    "released_curvature_integral": None,
                    "region_bend_angle_ratios": None,
                    "thresholded_sign_accuracy": None,
                    "release_efficiency": None,
                    "length_error": None,
                    "runtime_sec": time.perf_counter() - start,
                    "shape_difference_vs_fallback": None,
                    "curvature_difference_vs_fallback": None,
                    "shape_difference_vs_curvature_integration": None,
                    "curvature_difference_vs_curvature_integration": None,
                    "unavailable_reason": str(exc),
                }
            rows.append(row)
            json_rows.append(dict(row))

    _write_csv(output_dir / "comparison.csv", rows)
    (output_dir / "comparison.json").write_text(json.dumps(json_rows, indent=2), encoding="utf-8")
    _plot_overlay(overlay_results, output_dir / "release_solver_overlay.png")
    _plot_curvature(overlay_results, output_dir / "release_solver_curvature_profiles.png")
    _plot_region_ratio(rows, output_dir / "region_ratio_by_solver.png")
    print(json.dumps({"num_rows": len(rows), "output_dir": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()
