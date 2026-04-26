from __future__ import annotations

import argparse
import csv
import copy
import json
import sys
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.logging_utils import ensure_dir, save_json
from analysis.metrics import compute_shape_metrics
from experiments.common import build_pipeline, get_target_kwargs, load_yaml_config
from sim.dlo_energy import DLOMaterialParams
from sim.release_relaxation import simulate_release_relaxation
from targets.target_shapes import make_target_shape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate sequential local-bend plastic write strength.")
    parser.add_argument("--target", type=str, default="s_shape_piecewise_bend")
    parser.add_argument("--config", type=Path, default=Path("experiments/configs/residual_shape_bending_plastic_sequential_v2.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/plastic_write_calibration"))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-trials", type=int, default=0, help="Optional cap for quick debugging. 0 runs the staged sweep.")
    return parser.parse_args()


def _make_material(base: DLOMaterialParams, *, bending_yield: float, bending_plastic_rate: float) -> DLOMaterialParams:
    return DLOMaterialParams(
        bending_stiffness=base.bending_stiffness,
        twisting_stiffness=base.twisting_stiffness,
        stretching_stiffness=base.stretching_stiffness,
        bending_yield=float(bending_yield),
        bending_plastic_rate=float(bending_plastic_rate),
        smooth_beta=base.smooth_beta,
        eps=base.eps,
    )


def _first_region(target_shape) -> dict:
    regions = target_shape.metadata.get("bend_regions")
    if isinstance(regions, list) and regions:
        return regions[0]
    return {"name": "calibration_bend", "center_s": 0.32, "width_s": 0.14, "target_sign": 1}


def _decoded_action(sim, *, center_s: float, width_s: float, amplitude: float, steps: int, kernel: str, gain: float) -> dict:
    device = sim.device
    dtype = sim.dtype
    signed_amplitude = torch.tensor([float(amplitude)], device=device, dtype=dtype)
    return {
        "action_mode": "sequential_calibration",
        "sequential_parameterization_mode": "single_region_calibration",
        "bend_regions": [{"name": "calibration_bend", "center_s": center_s, "width_s": width_s, "target_sign": 1}],
        "bend_centers_s": torch.tensor([center_s], device=device, dtype=dtype),
        "bend_widths_s": torch.tensor([width_s], device=device, dtype=dtype),
        "bend_signs": torch.tensor([1.0], device=device, dtype=dtype),
        "bend_amplitudes": signed_amplitude,
        # Wrapper sign convention: positive target planar curvature uses negative bend1 command.
        "bend_command_amplitudes": -signed_amplitude,
        "bend_amplitude_magnitudes": torch.abs(signed_amplitude),
        "bend_plane_angles": torch.zeros(1, device=device, dtype=dtype),
        "num_steps_per_stage": int(steps),
        "sequential_num_stages": 1,
        "kernel_type": kernel,
        "manipulation_bend_gain": float(gain),
    }


def _trial_grid() -> list[dict]:
    trials = []
    for width_s, amplitude, bending_yield, bending_plastic_rate, gain in product(
        [0.10, 0.18],
        [1.0, 2.0, 4.0, 6.0],
        [0.03, 0.05, 0.10],
        [0.6, 1.0],
        [1.0, 4.0, 8.0],
    ):
        trials.append(
            {
                "width_s": width_s,
                "amplitude": amplitude,
                "num_steps_per_stage": 50,
                "bending_yield": bending_yield,
                "bending_plastic_rate": bending_plastic_rate,
                "manipulation_bend_gain": gain,
            }
        )
    for width_s, amplitude, steps, bending_yield, bending_plastic_rate, gain in product(
        [0.14],
        [4.0, 6.0],
        [25, 100],
        [0.03, 0.05],
        [0.8, 1.0],
        [4.0, 8.0],
    ):
        trials.append(
            {
                "width_s": width_s,
                "amplitude": amplitude,
                "num_steps_per_stage": steps,
                "bending_yield": bending_yield,
                "bending_plastic_rate": bending_plastic_rate,
                "manipulation_bend_gain": gain,
            }
        )
    return trials


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _plot_scatter(rows: list[dict], x_key: str, y_key: str, path: Path, *, title: str, ylabel: str) -> None:
    figure, axis = plt.subplots(figsize=(6.6, 4.6))
    gains = sorted({float(row["manipulation_bend_gain"]) for row in rows})
    for gain in gains:
        subset = [row for row in rows if float(row["manipulation_bend_gain"]) == gain]
        axis.scatter(
            [float(row[x_key]) for row in subset],
            [float(row[y_key]) for row in subset],
            s=22,
            alpha=0.75,
            label=f"gain={gain:g}",
        )
    axis.set_xlabel(x_key)
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _plot_yield_rate_heatmap(rows: list[dict], path: Path, *, value_key: str = "released_to_target_ratio", title: str = "Best Released / Target Ratio") -> None:
    yields = sorted({float(row["bending_yield"]) for row in rows})
    rates = sorted({float(row["bending_plastic_rate"]) for row in rows})
    heatmap = []
    for yld in yields:
        row_values = []
        for rate in rates:
            values = [
                float(row[value_key])
                for row in rows
                if float(row["bending_yield"]) == yld and float(row["bending_plastic_rate"]) == rate
            ]
            row_values.append(max(values) if values else 0.0)
        heatmap.append(row_values)
    figure, axis = plt.subplots(figsize=(5.8, 4.6))
    image = axis.imshow(heatmap, aspect="auto", origin="lower")
    axis.set_xticks(range(len(rates)))
    axis.set_xticklabels([f"{item:g}" for item in rates])
    axis.set_yticks(range(len(yields)))
    axis.set_yticklabels([f"{item:g}" for item in yields])
    axis.set_xlabel("bending_plastic_rate")
    axis.set_ylabel("bending_yield")
    axis.set_title(title)
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _select_best(rows: list[dict]) -> dict:
    safe_rows = [
        row
        for row in rows
        if bool(row["no_nan"]) and float(row["max_strain"]) <= 60.0 and float(row["released_to_target_ratio"]) > 0.0
    ]
    candidates = safe_rows if safe_rows else rows
    return max(candidates, key=lambda row: (float(row["released_to_target_ratio"]), -float(row["max_strain"])))


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    if args.device is not None:
        config.setdefault("simulation", {})["device"] = args.device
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
    region = _first_region(target_shape)
    center_s = float(region.get("center_s", 0.32))
    kernel = str(config.get("action", {}).get("sequential_bend", {}).get("kernel", "raised_cosine"))
    output_dir = ensure_dir(args.output_dir)
    trials = _trial_grid()
    if args.max_trials > 0:
        trials = trials[: args.max_trials]

    rows = []
    for trial_index, trial in enumerate(trials):
        material = _make_material(
            pipeline["material_params"],
            bending_yield=float(trial["bending_yield"]),
            bending_plastic_rate=float(trial["bending_plastic_rate"]),
        )
        decoded_action = _decoded_action(
            sim,
            center_s=center_s,
            width_s=float(trial["width_s"]),
            amplitude=float(trial["amplitude"]),
            steps=int(trial["num_steps_per_stage"]),
            kernel=kernel,
            gain=float(trial["manipulation_bend_gain"]),
        )
        loaded_state, rollout_info = sim.simulate_manipulation_rollout(
            initial_state,
            decoded_action,
            material,
            plastic_mode="bending_plastic",
        )
        release_state, _ = simulate_release_relaxation(
            loaded_state,
            material,
            sim,
            pipeline["release_config"],
            return_info=True,
        )
        metrics = compute_shape_metrics(
            release_state,
            target_shape,
            loaded_state=loaded_state,
            material_params=material,
            rest_lengths=sim.rest_lengths,
        )
        region_name = str(region.get("name", "positive_bend"))
        target_angle = abs(float((metrics.get("target_region_bend_angles") or {}).get(region_name, 0.0)))
        released_angle = abs(float((metrics.get("released_region_bend_angles") or {}).get(region_name, 0.0)))
        plastic_integral = 0.0
        if loaded_state.plastic_strain is not None:
            plastic_integral = float(sim._plastic_curvature_integral(loaded_state.plastic_strain).detach().cpu())
        stage_diag = rollout_info.get("stage_write_diagnostics", [{}])[0]
        target_angle = max(target_angle, 1.0e-8)
        row = {
            "trial_index": trial_index,
            "center_s": center_s,
            "width_s": float(trial["width_s"]),
            "amplitude": float(trial["amplitude"]),
            "num_steps_per_stage": int(trial["num_steps_per_stage"]),
            "bending_yield": float(trial["bending_yield"]),
            "bending_plastic_rate": float(trial["bending_plastic_rate"]),
            "manipulation_bend_gain": float(trial["manipulation_bend_gain"]),
            "kernel": kernel,
            "commanded_bend_profile_integral": float(stage_diag.get("commanded_bend_profile_integral", torch.tensor(0.0)).detach().cpu()),
            "plastic_update_activation_mean": float(rollout_info.get("plastic_update_activation_mean", torch.tensor(0.0)).detach().cpu()),
            "plastic_update_activation_max": float(rollout_info.get("plastic_update_activation_max", torch.tensor(0.0)).detach().cpu()),
            "plastic_increment_norm": float(stage_diag.get("plastic_increment_norm", torch.tensor(0.0)).detach().cpu()),
            "plastic_curvature_integral": plastic_integral,
            "released_curvature_integral": released_angle,
            "target_curvature_integral": target_angle,
            "plastic_to_target_ratio": plastic_integral / target_angle,
            "released_to_target_ratio": released_angle / target_angle,
            "release_efficiency": released_angle / max(plastic_integral, 1.0e-8),
            "max_strain": float(rollout_info["max_strain"].detach().cpu()),
            "no_nan": bool(torch.isfinite(rollout_info["strain_history"]).all().detach().cpu())
            and bool(torch.isfinite(loaded_state.plastic_strain).all().detach().cpu()),
        }
        rows.append(row)

    best = _select_best(rows)
    summary = {
        "target": args.target,
        "num_trials": len(rows),
        "kernel": kernel,
        "best_by_released_to_target_ratio": best,
        "max_released_to_target_ratio": max(float(row["released_to_target_ratio"]) for row in rows),
        "max_plastic_to_target_ratio": max(float(row["plastic_to_target_ratio"]) for row in rows),
        "notes": "Calibration uses staged local-bend rollout and plastic update; it does not overwrite plastic state.",
    }
    _write_csv(output_dir / "write_strength_results.csv", rows)
    save_json(output_dir / "write_strength_summary.json", summary)
    _plot_scatter(
        rows,
        "amplitude",
        "plastic_to_target_ratio",
        output_dir / "amplitude_vs_plastic_curvature.png",
        title="Amplitude vs Plastic Curvature",
        ylabel="Plastic / target bend angle",
    )
    _plot_scatter(
        rows,
        "amplitude",
        "released_to_target_ratio",
        output_dir / "amplitude_vs_released_curvature.png",
        title="Amplitude vs Released Curvature",
        ylabel="Released / target bend angle",
    )
    _plot_yield_rate_heatmap(rows, output_dir / "yield_rate_heatmap.png")
    _plot_yield_rate_heatmap(
        rows,
        output_dir / "activation_heatmap.png",
        value_key="plastic_update_activation_mean",
        title="Best Plastic Activation Mean",
    )
    _plot_scatter(
        rows,
        "plastic_to_target_ratio",
        "release_efficiency",
        output_dir / "release_efficiency_plot.png",
        title="Release Efficiency",
        ylabel="Released / plastic",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
