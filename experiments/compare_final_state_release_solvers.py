from __future__ import annotations

import argparse
import csv
import json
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

from analysis.logging_utils import ensure_dir
from analysis.metrics import centerline_rmse, compute_shape_metrics, signed_curvature_profile
from experiments.common import build_pipeline, get_target_kwargs, load_yaml_config
from sim.dlo_state import DLOState
from sim.release_relaxation import simulate_release_relaxation
from targets.target_shapes import make_target_shape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare release solvers on optimized final plastic states.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--targets", nargs="+", required=True)
    parser.add_argument("--methods", nargs="+", default=["bending_plastic"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--solvers", nargs="+", default=["curvature_integration_proxy", "newton_vbd_forward"])
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _find_runs(input_dir: Path, targets: set[str], methods: set[str], seeds: set[int]) -> list[Path]:
    matches = []
    for metrics_path in sorted(input_dir.rglob("metrics.json")):
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        if payload.get("target") in targets and payload.get("method") in methods and int(payload.get("seed", -1)) in seeds:
            matches.append(metrics_path)
    return matches


def _load_state(run_dir: Path, pipeline: dict) -> DLOState:
    payload = np.load(run_dir / "trajectory.npz")
    positions = torch.as_tensor(payload["loaded_positions"], device=pipeline["device"], dtype=pipeline["dtype"])
    plastic_history = payload["plastic_history"]
    plastic = torch.as_tensor(plastic_history[-1], device=pipeline["device"], dtype=pipeline["dtype"])
    velocities = torch.zeros_like(positions)
    return DLOState(positions=positions, velocities=velocities, plastic_strain=plastic)


def _plot_overlay_grid(positions_by_label: dict[str, torch.Tensor], output_path: Path) -> None:
    if not positions_by_label:
        return
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    for label, positions in list(positions_by_label.items())[:16]:
        arr = positions.detach().cpu().numpy()
        ax.plot(arr[:, 0], arr[:, 1], arr[:, 2], label=label)
    ax.set_title("Final-State Release Solver Overlay")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_curvature_grid(positions_by_label: dict[str, torch.Tensor], output_path: Path) -> None:
    if not positions_by_label:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, positions in list(positions_by_label.items())[:16]:
        curve = signed_curvature_profile(positions)
        if curve.numel() == 0:
            continue
        s = torch.linspace(0.0, 1.0, curve.numel())
        ax.plot(s.detach().cpu(), curve.detach().cpu(), label=label)
    ax.axhline(0.0, color="#808080", linewidth=1.0)
    ax.set_title("Final-State Release Solver Curvature Profiles")
    ax.set_xlabel("normalized arc")
    ax.set_ylabel("signed curvature [1/m]")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_region_metric(rows: list[dict], output_path: Path) -> None:
    labels = []
    values = []
    for row in rows:
        if not row.get("solver_available"):
            continue
        value = row.get("mean_region_bend_angle_ratio")
        if value is None:
            value = row.get("curvature_magnitude_ratio")
        if value is None:
            continue
        labels.append(f"{row['target']}/s{row['seed']}/{row['solver_name']}")
        values.append(float(value))
    if not labels:
        return
    fig, ax = plt.subplots(figsize=(max(8.0, 0.55 * len(labels)), 4.5))
    ax.bar(range(len(labels)), values)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("Region ratio or curvature magnitude ratio")
    ax.set_title("Release Solver Region Metric Comparison")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)
    metrics_paths = _find_runs(args.input_dir, set(args.targets), set(args.methods), set(args.seeds))
    rows: list[dict] = []
    overlays: dict[str, torch.Tensor] = {}

    for metrics_path in metrics_paths:
        run_dir = metrics_path.parent
        metrics_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        config = load_yaml_config(run_dir / "config.yaml")
        pipeline = build_pipeline(config)
        sim = pipeline["sim"]
        target_name = str(metrics_payload["target"])
        target = make_target_shape(
            target_name,
            sim.num_points,
            sim.config.dlo_length,
            pipeline["device"],
            pipeline["dtype"],
            shape_kwargs=get_target_kwargs(config, target_name),
        )
        loaded_state = _load_state(run_dir, pipeline)
        solver_states: dict[str, DLOState] = {}
        solver_curvatures: dict[str, torch.Tensor] = {}
        for solver_name in args.solvers:
            release_config = pipeline["release_config"]
            release_config.solver_name = solver_name
            start = time.perf_counter()
            try:
                released, info = simulate_release_relaxation(
                    loaded_state,
                    pipeline["material_params"],
                    sim,
                    release_config,
                    return_info=True,
                )
                runtime = time.perf_counter() - start
                shape_metrics = compute_shape_metrics(
                    released,
                    target,
                    loaded_state=loaded_state,
                    material_params=pipeline["material_params"],
                    rest_lengths=sim.rest_lengths,
                )
                curve = signed_curvature_profile(released.positions)
                proxy_shape_diff = None
                proxy_curve_diff = None
                if "curvature_integration_proxy" in solver_states:
                    proxy_state = solver_states["curvature_integration_proxy"]
                    proxy_curve = solver_curvatures["curvature_integration_proxy"]
                    proxy_shape_diff = float(centerline_rmse(released.positions, proxy_state.positions).detach().cpu())
                    count = min(curve.numel(), proxy_curve.numel())
                    if count:
                        proxy_curve_diff = float(torch.sqrt(torch.mean((curve[:count] - proxy_curve[:count]).square())).detach().cpu())
                row = {
                    "solver_name": solver_name,
                    "solver_available": True,
                    "solver_differentiable": bool(info.get("differentiable", False)),
                    "target": target_name,
                    "method": metrics_payload.get("method"),
                    "seed": int(metrics_payload.get("seed", -1)),
                    "centerline_rmse_to_target": shape_metrics.get("centerline_rmse"),
                    "normalized_signed_curvature_rmse": shape_metrics.get("normalized_signed_curvature_rmse"),
                    "curvature_magnitude_ratio": shape_metrics.get("curvature_magnitude_ratio"),
                    "mean_region_bend_angle_ratio": shape_metrics.get("mean_region_bend_angle_ratio"),
                    "thresholded_curvature_sign_accuracy": shape_metrics.get("thresholded_curvature_sign_accuracy"),
                    "length_error": shape_metrics.get("length_error"),
                    "shape_difference_vs_proxy": proxy_shape_diff,
                    "curvature_difference_vs_proxy": proxy_curve_diff,
                    "plastic_state_used_by_solver": bool(
                        info.get("plastic_state_used_by_newton_backend", solver_name == "curvature_integration_proxy")
                    ),
                    "notes": info.get("notes"),
                    "runtime_sec": runtime,
                    "unavailable_reason": None,
                    "source_metrics": str(metrics_path),
                }
                solver_states[solver_name] = released
                solver_curvatures[solver_name] = curve
                if len(overlays) < 16:
                    overlays[f"{target_name}/s{row['seed']}/{solver_name}"] = released.positions
            except Exception as exc:
                row = {
                    "solver_name": solver_name,
                    "solver_available": False,
                    "solver_differentiable": False,
                    "target": target_name,
                    "method": metrics_payload.get("method"),
                    "seed": int(metrics_payload.get("seed", -1)),
                    "centerline_rmse_to_target": None,
                    "normalized_signed_curvature_rmse": None,
                    "curvature_magnitude_ratio": None,
                    "mean_region_bend_angle_ratio": None,
                    "thresholded_curvature_sign_accuracy": None,
                    "length_error": None,
                    "shape_difference_vs_proxy": None,
                    "curvature_difference_vs_proxy": None,
                    "plastic_state_used_by_solver": False,
                    "notes": None,
                    "runtime_sec": time.perf_counter() - start,
                    "unavailable_reason": str(exc),
                    "source_metrics": str(metrics_path),
                }
            rows.append(row)

    _write_csv(output_dir / "comparison.csv", rows)
    (output_dir / "comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    _plot_overlay_grid(overlays, output_dir / "solver_overlay_grid.png")
    _plot_curvature_grid(overlays, output_dir / "solver_curvature_profile_grid.png")
    (output_dir / "solver_curvature_profiles.png").write_bytes((output_dir / "solver_curvature_profile_grid.png").read_bytes())
    _plot_region_metric(rows, output_dir / "solver_region_metric_comparison.png")
    (output_dir / "solver_metric_barplots.png").write_bytes((output_dir / "solver_region_metric_comparison.png").read_bytes())
    print(json.dumps({"num_runs": len(metrics_paths), "num_rows": len(rows), "output_dir": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()
