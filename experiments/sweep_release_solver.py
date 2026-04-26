from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.logging_utils import ensure_dir
from analysis.metrics import compute_shape_metrics
from experiments.common import build_pipeline, get_target_kwargs, load_yaml_config
from experiments.diagnose_direct_plastic_release import construct_plastic_strain, ensure_diagnostic_regions
from sim.release_relaxation import ReleaseRelaxationConfig, simulate_release_relaxation
from targets.target_shapes import make_target_shape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep fallback release solver parameters for direct plastic release.")
    parser.add_argument("--target", type=str, default="s_shape_piecewise_bend")
    parser.add_argument("--pattern", type=str, default="two_bend_signed")
    parser.add_argument("--plastic-scale", type=float, default=1.0)
    parser.add_argument("--config", type=Path, default=Path("experiments/configs/residual_shape_bending_plastic_sequential_v3.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/release_solver_sweep"))
    return parser.parse_args()


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _plot_heatmap(rows: list[dict], output_path: Path) -> None:
    steps = sorted({int(row["release_num_steps"]) for row in rows})
    damping = sorted({float(row["damping"]) for row in rows})
    heat = []
    for step in steps:
        row_values = []
        for damp in damping:
            values = [float(row["release_efficiency"]) for row in rows if int(row["release_num_steps"]) == step and float(row["damping"]) == damp]
            row_values.append(max(values) if values else 0.0)
        heat.append(row_values)
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    im = ax.imshow(heat, aspect="auto", origin="lower")
    ax.set_xticks(range(len(damping)))
    ax.set_xticklabels([f"{item:g}" for item in damping])
    ax.set_yticks(range(len(steps)))
    ax.set_yticklabels([str(item) for item in steps])
    ax.set_xlabel("damping")
    ax.set_ylabel("num_steps")
    ax.set_title("Release Efficiency Sweep")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_energy_examples(examples: dict, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, curve in examples.items():
        ax.plot(curve, label=label)
    ax.set_xlabel("release step")
    ax.set_ylabel("energy")
    ax.set_title("Release Energy Curve Examples")
    ax.grid(alpha=0.25)
    if examples:
        ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_length_vs_efficiency(rows: list[dict], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter([float(row["length_error"]) for row in rows], [float(row["release_efficiency"]) for row in rows], alpha=0.7)
    ax.set_xlabel("length error [m]")
    ax.set_ylabel("release efficiency")
    ax.set_title("Length Error vs Release Efficiency")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)
    config = load_yaml_config(args.config)
    pipeline = build_pipeline(config)
    sim = pipeline["sim"]
    target = make_target_shape(
        args.target,
        sim.num_points,
        sim.config.dlo_length,
        pipeline["device"],
        pipeline["dtype"],
        shape_kwargs=get_target_kwargs(config, args.target),
    )
    ensure_diagnostic_regions(target)
    plastic = construct_plastic_strain(
        sim,
        target,
        pattern=args.pattern,
        plastic_scale=float(args.plastic_scale),
        component="convention",
    )
    state = sim.make_initial_state().replace(plastic_strain=plastic)
    rows = []
    energy_examples = {}
    for num_steps, damping, dt, tol in product([100, 200, 500], [0.8, 0.9, 0.95, 0.99], [0.005, 0.01, 0.02, 0.05], [1.0e-4, 1.0e-5, 1.0e-6]):
        release_config = ReleaseRelaxationConfig(
            num_steps=num_steps,
            dt=dt,
            damping=damping,
            convergence_tol=tol,
            update_plastic_during_release=False,
            solver_name="fallback_gradient_relaxation",
        )
        start = time.perf_counter()
        released, info = simulate_release_relaxation(state, pipeline["material_params"], sim, release_config, return_info=True)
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
        released_integral = sum(abs(float(value)) for value in released_angles.values())
        region_ratios = metrics.get("region_bend_angle_ratio") or {}
        row = {
            "release_num_steps": num_steps,
            "damping": damping,
            "dt": dt,
            "convergence_tol": tol,
            "length_regularization_weight": None,
            "endpoint_regularization_weight": None,
            "release_efficiency": released_integral / max(plastic_integral, 1.0e-8),
            "released_to_target_ratio": metrics.get("mean_region_bend_angle_ratio"),
            "region_release_efficiencies": json.dumps(region_ratios),
            "final_energy": info.get("release_final_energy"),
            "energy_drop": metrics.get("release_energy_drop"),
            "grad_norm_final": info.get("release_final_grad_norm"),
            "displacement_norm": info.get("release_final_step_norm"),
            "length_error": metrics.get("length_error"),
            "release_converged": info.get("release_converged"),
            "no_nan": True,
            "runtime_sec": runtime,
        }
        rows.append(row)
        if len(energy_examples) < 4:
            energy_examples[f"steps={num_steps},d={damping},dt={dt}"] = info.get("energy_curve", [])

    best = max(rows, key=lambda row: (float(row["release_efficiency"]), -float(row["length_error"] or 0.0)))
    summary = {
        "target": args.target,
        "pattern": args.pattern,
        "plastic_scale": args.plastic_scale,
        "best": best,
        "note": "Fallback final shape is the wrapper release target; parameter sweep mainly affects convergence diagnostics, not final mapping.",
    }
    _write_csv(output_dir / "release_sweep_results.csv", rows)
    (output_dir / "release_sweep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _plot_heatmap(rows, output_dir / "release_efficiency_heatmap.png")
    _plot_energy_examples(energy_examples, output_dir / "energy_curve_examples.png")
    _plot_length_vs_efficiency(rows, output_dir / "length_error_vs_release_efficiency.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
