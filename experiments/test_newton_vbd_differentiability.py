from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.metrics import centerline_rmse
from experiments.common import build_pipeline, get_target_kwargs, load_yaml_config
from sim.release_relaxation import simulate_release_relaxation
from targets.target_shapes import make_target_shape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test direct Newton/VBD release differentiability status.")
    parser.add_argument("--target", default="c_shape")
    parser.add_argument("--release-solver", default="newton_vbd_forward")
    parser.add_argument("--config", type=Path, default=Path("experiments/configs/residual_shape_bending_plastic_wrapper_v7.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/newton_vbd_differentiability_test"))
    return parser.parse_args()


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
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
    state = sim.make_initial_state()
    plastic = torch.zeros_like(state.plastic_strain).requires_grad_(True)
    state = state.replace(plastic_strain=plastic)
    release_config = pipeline["release_config"]
    release_config.solver_name = args.release_solver
    start = time.perf_counter()
    row = {
        "solver": args.release_solver,
        "can_forward": False,
        "can_backward": False,
        "grad_exists": False,
        "grad_finite": False,
        "finite_difference_checked": False,
        "finite_difference_relative_error": None,
        "differentiability_status": "failed",
        "failure_reason": None,
        "runtime_sec": None,
    }
    try:
        released, info = simulate_release_relaxation(
            state,
            pipeline["material_params"],
            sim,
            release_config,
            return_info=True,
        )
        row["can_forward"] = True
        loss = centerline_rmse(released.positions, target.centerline)
        try:
            loss.backward()
            row["can_backward"] = True
            row["grad_exists"] = plastic.grad is not None
            row["grad_finite"] = bool(plastic.grad is not None and torch.isfinite(plastic.grad).all())
            row["differentiability_status"] = "differentiable_verified" if row["grad_finite"] else "failed"
        except Exception as exc:
            row["can_backward"] = False
            row["differentiability_status"] = "forward_only"
            row["failure_reason"] = str(exc)
        if not bool(info.get("differentiable", False)):
            row["differentiability_status"] = "forward_only"
            row["can_backward"] = False
            row["grad_exists"] = False
            row["grad_finite"] = False
    except Exception as exc:
        row["failure_reason"] = str(exc)
        if args.release_solver == "newton_vbd_differentiable":
            row["differentiability_status"] = "failed"
    row["runtime_sec"] = time.perf_counter() - start
    rows = [row]
    (args.output_dir / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    _write_csv(args.output_dir / "results.csv", rows)
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
