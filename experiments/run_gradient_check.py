from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.logging_utils import ensure_dir, save_json, set_global_seed
from experiments.common import build_pipeline, get_target_kwargs, load_yaml_config
from planning.baselines import configure_method
from planning.residual_shape_optimizer import ResidualShapeOptimizer
from targets.target_shapes import make_target_shape


def _evaluate_objective(optimizer: ResidualShapeOptimizer, initial_state, target_shape, action_params: torch.Tensor) -> torch.Tensor:
    result = optimizer._evaluate(initial_state, target_shape, action_params)  # noqa: SLF001
    return result["objective_loss"]


def _sensitivity_category(g_ad: float, g_fd: float) -> str:
    magnitude = max(abs(g_ad), abs(g_fd))
    if magnitude < 1.0e-7:
        return "near_zero"
    if magnitude < 1.0e-4:
        return "low"
    if magnitude < 1.0e-2:
        return "medium"
    return "high"


def _suspected_source(block: str, *, disable_rotation: bool, disable_release: bool) -> str:
    if block == "orientation_waypoint" and not disable_rotation:
        return "rotation_log_or_frame_projection"
    if not disable_release:
        return "release_relaxation_or_projection"
    return "translation_projection_or_tanh_saturation"


def _write_block_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _plot_block_errors(rows: list[dict], output_path: Path) -> None:
    labels = [row["block"] for row in rows]
    values = [row["mean_abs_error"] for row in rows]
    figure, axis = plt.subplots(figsize=(max(6.0, 1.7 * len(labels)), 4.5))
    axis.bar(np.arange(len(labels)), values, color="#1f77b4")
    axis.set_xticks(np.arange(len(labels)))
    axis.set_xticklabels(labels, rotation=20, ha="right")
    axis.set_ylabel("Mean absolute error")
    axis.set_title("Gradient Error by Action Block")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def run_gradient_check_report(
    *,
    config: dict,
    target_name: str,
    num_checks: int,
    epsilon: float,
    dtype: str = "float64",
    disable_rotation: bool = False,
    disable_release: bool = False,
    action_mode: str | None = None,
) -> dict:
    local_config = deepcopy(config)
    local_config.setdefault("simulation", {})["dtype"] = dtype
    local_config.setdefault("action", {})["initialization"] = "heuristic"
    local_config["action"]["random_init_std"] = 0.0
    if disable_rotation:
        local_config["action"]["use_orientation"] = False
    if action_mode is not None:
        local_config["action"]["action_mode"] = action_mode
    local_config.setdefault("release", {})["fixed_num_steps"] = True
    local_config["release"]["solver_name"] = "fallback_gradient_relaxation"
    local_config.setdefault("planning", {})["action_init_mode"] = "heuristic"
    if disable_release:
        local_config["planning"]["objective_state"] = "grasped_final"
    local_config["optimization"]["num_random_restarts"] = 1

    set_global_seed(int(local_config["optimization"]["seed"]))
    pipeline = build_pipeline(local_config)
    sim = pipeline["sim"]
    initial_state = pipeline["initial_state"]
    target_shape = make_target_shape(
        target_name,
        sim.num_points,
        sim.config.dlo_length,
        pipeline["device"],
        pipeline["dtype"],
        shape_kwargs=get_target_kwargs(local_config, target_name),
    )
    optimizer = ResidualShapeOptimizer(
        sim=sim,
        material_params=pipeline["material_params"],
        action_parameterization=pipeline["action_parameterization"],
        loss_config=pipeline["loss_config"],
        release_config=pipeline["release_config"],
        opt_config=pipeline["optimizer_config"],
    )

    action_params = pipeline["action_parameterization"].initialize(target_shape, initial_state, mode="heuristic")
    action_params = action_params.detach().clone().requires_grad_(True)
    objective_loss = _evaluate_objective(optimizer, initial_state, target_shape, action_params)
    objective_loss.backward()
    autograd_grad = action_params.grad.detach().clone()

    generator = np.random.default_rng(int(local_config["optimization"]["seed"]))
    indices = generator.choice(action_params.numel(), size=min(num_checks, action_params.numel()), replace=False)

    checks = []
    near_zero_threshold = 1.0e-7
    for index in indices.tolist():
        plus = action_params.detach().clone()
        minus = action_params.detach().clone()
        plus[index] += epsilon
        minus[index] -= epsilon
        loss_plus = float(_evaluate_objective(optimizer, initial_state, target_shape, plus).detach().cpu())
        loss_minus = float(_evaluate_objective(optimizer, initial_state, target_shape, minus).detach().cpu())
        grad_fd = (loss_plus - loss_minus) / (2.0 * epsilon)
        grad_ad = float(autograd_grad[index].detach().cpu())
        abs_error = abs(grad_ad - grad_fd)
        denom = max(abs(grad_fd), abs(grad_ad), 1.0e-8)
        rel_error = abs_error / denom
        metadata = pipeline["action_parameterization"].parameter_block_info(index)
        sensitivity = _sensitivity_category(grad_ad, grad_fd)
        if abs(grad_fd) < near_zero_threshold and abs(grad_ad) < near_zero_threshold:
            status = "near_zero_ok"
        elif rel_error > 1.0e-1 and abs_error > 1.0e-6:
            status = "mismatch"
        else:
            status = "pass"
        checks.append(
            {
                "index": index,
                "parameter_index": index,
                "parameter_name": metadata["parameter_name"],
                "action_block": metadata["block"],
                "component_name": metadata["component_name"],
                "g_ad": grad_ad,
                "g_fd": grad_fd,
                "autograd_gradient": grad_ad,
                "finite_difference_gradient": grad_fd,
                "abs_error": abs_error,
                "absolute_error": abs_error,
                "relative_error": rel_error,
                "sensitivity_category": sensitivity,
                "status": status,
                "suspected_source": _suspected_source(
                    str(metadata["block"]),
                    disable_rotation=disable_rotation,
                    disable_release=disable_release,
                ),
            }
        )

    per_block = defaultdict(list)
    for row in checks:
        per_block[row["action_block"]].append(row)
    block_rows = []
    for block, items in sorted(per_block.items()):
        rel_errors = [item["relative_error"] for item in items if item["status"] != "near_zero_ok"]
        block_rows.append(
            {
                "block": block,
                "num_checked": len(items),
                "num_pass": sum(item["status"] == "pass" for item in items),
                "num_near_zero_ok": sum(item["status"] == "near_zero_ok" for item in items),
                "num_mismatch": sum(item["status"] == "mismatch" for item in items),
                "mean_abs_error": float(np.mean([item["abs_error"] for item in items])) if items else 0.0,
                "max_abs_error": float(np.max([item["abs_error"] for item in items])) if items else 0.0,
                "median_relative_error": float(np.median(rel_errors)) if rel_errors else 0.0,
                "suspected_source": items[0]["suspected_source"],
            }
        )

    abs_errors = [row["abs_error"] for row in checks]
    relative_errors = [row["relative_error"] for row in checks if row["status"] != "near_zero_ok"]
    num_pass = sum(1 for row in checks if row["status"] == "pass")
    num_near_zero_ok = sum(1 for row in checks if row["status"] == "near_zero_ok")
    num_mismatch = sum(1 for row in checks if row["status"] == "mismatch")
    return {
        "target": target_name,
        "num_checks": len(checks),
        "num_checked": len(checks),
        "num_pass": num_pass,
        "num_near_zero_ok": num_near_zero_ok,
        "num_mismatch": num_mismatch,
        "epsilon": epsilon,
        "dtype": dtype,
        "disable_rotation": disable_rotation,
        "disable_release": disable_release,
        "action_mode": local_config.get("action", {}).get("action_mode", "waypoint"),
        "near_zero_threshold": near_zero_threshold,
        "checks": checks,
        "block_summary": block_rows,
        "mean_relative_error": float(np.mean(relative_errors)) if relative_errors else 0.0,
        "max_relative_error": float(np.max(relative_errors)) if relative_errors else 0.0,
        "max_abs_error": float(np.max(abs_errors)) if abs_errors else 0.0,
        "median_abs_error": float(np.median(abs_errors)) if abs_errors else 0.0,
        "max_relative_error_excluding_near_zero_ok": float(np.max(relative_errors)) if relative_errors else 0.0,
        "median_relative_error_excluding_near_zero_ok": float(np.median(relative_errors)) if relative_errors else 0.0,
        "warning_parameter_indices": [row["parameter_index"] for row in checks if row["status"] == "mismatch"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Finite-difference gradient checks for residual shape planning.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--target",
        type=str,
        default="c_shape",
        choices=[
            "c_shape",
            "s_shape",
            "s_shape_piecewise_bend",
            "s_shape_hard",
            "u_shape",
            "u_shape_contactless_hard",
            "multi_bend_shape",
            "twist_3d",
            "twist_3d_oriented",
            "offset_3d_shape",
        ],
    )
    parser.add_argument("--num-checks", type=int, default=20)
    parser.add_argument("--epsilon", type=float, default=1.0e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dtype", type=str, default="float64", choices=["float32", "float64"])
    parser.add_argument("--disable-rotation", action="store_true")
    parser.add_argument("--disable-release", action="store_true")
    parser.add_argument("--method", type=str, default="full", choices=["full", "bending_plastic", "elastic_only", "no_release_objective"])
    parser.add_argument(
        "--action-mode",
        type=str,
        default=None,
        choices=[
            "waypoint",
            "sequential_two_bend",
            "sequential_two_bend_amp_only",
            "sequential_two_bend_amp_width",
            "sequential_two_bend_amp_center",
            "sequential_two_bend_amp_center_width",
            "sequential_multi_bend",
        ],
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/gradient_check"))
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = configure_method(args.method, load_yaml_config(args.config))
    config["optimization"]["seed"] = int(args.seed)
    if args.device is not None:
        config["simulation"]["device"] = args.device

    report = run_gradient_check_report(
        config=config,
        target_name=args.target,
        num_checks=args.num_checks,
        epsilon=args.epsilon,
        dtype=args.dtype,
        disable_rotation=args.disable_rotation,
        disable_release=args.disable_release,
        action_mode=args.action_mode,
    )
    output_dir = ensure_dir(Path(args.output_dir) / args.target)
    save_json(output_dir / "report.json", report)
    _write_block_csv(output_dir / "gradient_error_by_block.csv", report["block_summary"])
    _plot_block_errors(report["block_summary"], output_dir / "gradient_error_by_block.png")

    lines = [
        f"Target: {report['target']}",
        f"Num checks: {report['num_checks']}",
        f"Epsilon: {report['epsilon']}",
        f"Dtype: {report['dtype']}",
        f"Disable rotation: {report['disable_rotation']}",
        f"Disable release: {report['disable_release']}",
        f"Action mode: {report['action_mode']}",
        f"Num pass: {report['num_pass']}",
        f"Num near_zero_ok: {report['num_near_zero_ok']}",
        f"Num mismatch: {report['num_mismatch']}",
        f"Max abs error: {report['max_abs_error']:.6e}",
        f"Median abs error: {report['median_abs_error']:.6e}",
        f"Median relative error (excluding near_zero_ok): {report['median_relative_error_excluding_near_zero_ok']:.6e}",
        (
            "Near-zero gradients are classified as near_zero_ok when both autograd and finite-difference "
            f"magnitudes are below {report['near_zero_threshold']:.1e}."
        ),
    ]
    if report["warning_parameter_indices"]:
        lines.append("Warnings: mismatch indices " + ", ".join(map(str, report["warning_parameter_indices"])))
    lines.append("")
    lines.append("Per-block summary:")
    for item in report["block_summary"]:
        lines.append(
            "block={block} checked={num_checked} mismatch={num_mismatch} mean_abs={mean_abs_error:.6e} source={suspected_source}".format(
                **item
            )
        )
    lines.append("")
    for item in report["checks"]:
        lines.append(
            "idx={parameter_index} name={parameter_name} block={action_block} status={status} sens={sensitivity_category} "
            "ad={g_ad:.6e} fd={g_fd:.6e} abs={abs_error:.6e} rel={relative_error:.6e} src={suspected_source}".format(
                **item
            )
        )
    (output_dir / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
