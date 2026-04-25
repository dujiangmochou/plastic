from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.sim2sim.dlo_sim2sim import (
    DLOSim2SimConfig,
    DLOSystem,
    MotionSpec,
    PhysicalParameters,
    _build_ground_truth_dataset,
    _parameter_error_metrics,
    evaluate_loss,
    run_single_restart,
)


PLASTIC_PARAM_NAMES = (
    "yield_bend",
    "plastic_flow_rate",
    "yield_bend_hardening",
)


def _ensure_output_dir(path: str | Path) -> Path:
    output_dir = Path(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _base_gt() -> PhysicalParameters:
    return PhysicalParameters(
        bend_stiffness=1.35,
        stretch_stiffness=55.0,
        twist_stiffness=1.6,
        body_mass=0.055,
        yield_bend=0.14,
        plastic_flow_rate=0.22,
        yield_bend_hardening=1.6,
    )


def _base_init() -> PhysicalParameters:
    return PhysicalParameters(
        bend_stiffness=1.35,
        stretch_stiffness=55.0,
        twist_stiffness=1.6,
        body_mass=0.055,
        yield_bend=0.30,
        plastic_flow_rate=0.82,
        yield_bend_hardening=0.15,
    )


def _apply_common_plastic_drive_overrides(config: DLOSim2SimConfig) -> None:
    config.drive.plastic_bend_y = 0.090
    config.drive.plastic_bend_rot_z = 1.65
    config.drive.plastic_bend_load_ratio = 0.32
    config.drive.plastic_cycle_y = 0.075
    config.drive.plastic_cycle_rot_z = 1.35
    config.drive.plastic_cycle_active_ratio = 0.62
    config.drive.hardening_cycle_y = 0.100
    config.drive.hardening_cycle_rot_z = 1.75
    config.drive.hardening_cycle_active_ratio = 0.92
    config.drive.hardening_cycle_cycles = 8


def _yield_flow_scene_config(
    device: str,
    gt: PhysicalParameters,
    init: PhysicalParameters,
    num_iters: int,
) -> DLOSim2SimConfig:
    config = DLOSim2SimConfig(
        device=device,
        num_iters=num_iters,
        num_frames=12,
        rollout_mode="sequential",
        optimization_schedule="joint",
        save_plots=False,
        save_rollouts=False,
        params_to_optimize=("yield_bend", "plastic_flow_rate"),
        gt=gt.copy(),
        init=init.copy(),
        train_motions=(
            MotionSpec(name="bend_large_unload", drive_type="bend_large_unload", residual_start_ratio=0.65),
            MotionSpec(name="bend_cycle", drive_type="bend_cycle", residual_start_ratio=0.75),
        ),
        validation_motions=(
            MotionSpec(name="bend_large_unload_val", drive_type="bend_large_unload", residual_start_ratio=0.65),
            MotionSpec(name="bend_cycle_val", drive_type="bend_cycle", residual_start_ratio=0.75),
        ),
        endpoint_loss_weight=0.05,
        velocity_loss_weight=0.0,
        residual_loss_weight=25.0,
        bend_loss_weight=0.0,
        effective_bend_loss_weight=25.0,
        stretch_loss_weight=0.0,
        twist_loss_weight=0.0,
        plastic_loss_weight=60.0,
        plastic_measure_loss_weight=30.0,
    )
    _apply_common_plastic_drive_overrides(config)
    return config


def _hardening_scene_config(
    device: str,
    gt: PhysicalParameters,
    init: PhysicalParameters,
    num_iters: int,
) -> DLOSim2SimConfig:
    config = DLOSim2SimConfig(
        device=device,
        num_iters=num_iters,
        num_frames=12,
        rollout_mode="sequential",
        optimization_schedule="joint",
        save_plots=False,
        save_rollouts=False,
        params_to_optimize=("yield_bend_hardening",),
        gt=gt.copy(),
        init=init.copy(),
        train_motions=(
            MotionSpec(name="hardening_cycle", drive_type="hardening_cycle", residual_start_ratio=0.80),
        ),
        validation_motions=(
            MotionSpec(name="hardening_cycle_val", drive_type="hardening_cycle", residual_start_ratio=0.80),
            MotionSpec(name="bend_cycle_val", drive_type="bend_cycle", residual_start_ratio=0.75),
        ),
        endpoint_loss_weight=0.05,
        velocity_loss_weight=0.0,
        residual_loss_weight=20.0,
        bend_loss_weight=0.0,
        effective_bend_loss_weight=35.0,
        stretch_loss_weight=0.0,
        twist_loss_weight=0.0,
        plastic_loss_weight=25.0,
        plastic_measure_loss_weight=80.0,
    )
    _apply_common_plastic_drive_overrides(config)
    return config


def _plastic_refine_scene_config(
    device: str,
    gt: PhysicalParameters,
    init: PhysicalParameters,
    num_iters: int,
) -> DLOSim2SimConfig:
    config = DLOSim2SimConfig(
        device=device,
        num_iters=num_iters,
        num_frames=12,
        rollout_mode="sequential",
        optimization_schedule="joint",
        save_plots=False,
        save_rollouts=False,
        params_to_optimize=PLASTIC_PARAM_NAMES,
        gt=gt.copy(),
        init=init.copy(),
        train_motions=(
            MotionSpec(name="bend_large_unload", drive_type="bend_large_unload", residual_start_ratio=0.65),
            MotionSpec(name="bend_cycle", drive_type="bend_cycle", residual_start_ratio=0.75),
            MotionSpec(name="hardening_cycle", drive_type="hardening_cycle", residual_start_ratio=0.80),
        ),
        validation_motions=(
            MotionSpec(name="bend_large_unload_val", drive_type="bend_large_unload", residual_start_ratio=0.65),
            MotionSpec(name="bend_cycle_val", drive_type="bend_cycle", residual_start_ratio=0.75),
            MotionSpec(name="hardening_cycle_val", drive_type="hardening_cycle", residual_start_ratio=0.80),
        ),
        endpoint_loss_weight=0.05,
        velocity_loss_weight=0.0,
        residual_loss_weight=25.0,
        bend_loss_weight=0.0,
        effective_bend_loss_weight=30.0,
        stretch_loss_weight=0.0,
        twist_loss_weight=0.0,
        plastic_loss_weight=60.0,
        plastic_measure_loss_weight=60.0,
    )
    _apply_common_plastic_drive_overrides(config)
    return config


def _final_eval_config(device: str, gt: PhysicalParameters, init: PhysicalParameters) -> DLOSim2SimConfig:
    return _plastic_refine_scene_config(device, gt, init, num_iters=1)


def _gt_datasets(config: DLOSim2SimConfig) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    gt_system = DLOSystem(config, requires_grad=False)
    train_gt = _build_ground_truth_dataset(gt_system, config.gt, config.train_motions)
    val_gt = _build_ground_truth_dataset(gt_system, config.gt, config.validation_motions)
    return train_gt, val_gt


def _run_scene(
    name: str,
    config: DLOSim2SimConfig,
    output_root: Path,
    learning_rates: dict[str, float],
) -> dict[str, Any]:
    train_gt, val_gt = _gt_datasets(config)
    return run_single_restart(
        config,
        train_gt,
        val_gt,
        restart_index=0,
        output_dir=output_root / name,
        learning_rates=learning_rates,
    )


def _evaluate_combined_parameters(config: DLOSim2SimConfig, params: PhysicalParameters) -> dict[str, Any]:
    system = DLOSystem(config, requires_grad=False)
    train_gt, val_gt = _gt_datasets(config)
    train_eval = evaluate_loss(system, train_gt, params, None)
    val_eval = evaluate_loss(system, val_gt, params, None)
    return {
        "final_parameters": asdict(params),
        "parameter_errors": _parameter_error_metrics(config.gt, params),
        "final_loss": train_eval["aggregate_loss"],
        "final_validation_loss": val_eval["aggregate_loss"],
        "trajectory_metrics": train_eval["aggregate_trajectory_metrics"],
        "validation_trajectory_metrics": val_eval["aggregate_trajectory_metrics"],
        "train_motion_metrics": train_eval["motion_metrics"],
        "validation_motion_metrics": val_eval["motion_metrics"],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plasticity-focused DLO sim-to-sim identification.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-iters-per-stage", type=int, default=50)
    parser.add_argument("--output-dir", default="artifacts/sim2sim_dlo_plasticity")
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    output_dir = _ensure_output_dir(args.output_dir)

    gt = _base_gt()
    current = _base_init()

    stage1_cfg = _yield_flow_scene_config(args.device, gt, current, args.num_iters_per_stage)
    stage1_lrs = {
        "yield_bend": 5.0e-3,
        "plastic_flow_rate": 5.0e-3,
    }
    stage1 = _run_scene("stage1_yield_flow", stage1_cfg, output_dir, stage1_lrs)
    current = PhysicalParameters(**stage1["final_parameters"])

    stage2_cfg = _hardening_scene_config(args.device, gt, current, args.num_iters_per_stage)
    stage2_lrs = {
        "yield_bend_hardening": 1.0e-2,
    }
    stage2 = _run_scene("stage2_hardening", stage2_cfg, output_dir, stage2_lrs)
    current = PhysicalParameters(**stage2["final_parameters"])

    stage3_cfg = _plastic_refine_scene_config(args.device, gt, current, args.num_iters_per_stage)
    stage3_lrs = {
        "yield_bend": 2.0e-3,
        "plastic_flow_rate": 2.0e-3,
        "yield_bend_hardening": 5.0e-3,
    }
    stage3 = _run_scene("stage3_plastic_refine", stage3_cfg, output_dir, stage3_lrs)
    current = PhysicalParameters(**stage3["final_parameters"])

    final_eval_cfg = _final_eval_config(args.device, gt, current)
    final_eval = _evaluate_combined_parameters(final_eval_cfg, current)

    summary = {
        "device": args.device,
        "num_iters_per_stage": int(args.num_iters_per_stage),
        "gt_parameters": asdict(gt),
        "initial_parameters": asdict(_base_init()),
        "stage_results": {
            "stage1_yield_flow": stage1,
            "stage2_hardening": stage2,
            "stage3_plastic_refine": stage3,
        },
        "final_combined_result": final_eval,
    }
    _save_json(output_dir / "summary.json", summary)

    print("Plasticity-focused DLO sim-to-sim run complete.")
    print(f"  stage1 final: {stage1['final_parameters']}")
    print(f"  stage2 final: {stage2['final_parameters']}")
    print(f"  stage3 final: {stage3['final_parameters']}")
    print(f"  final combined: {final_eval['final_parameters']}")
    print(f"  final train total loss: {final_eval['final_loss']['total_loss']:.6e}")
    print(f"  final val total loss: {final_eval['final_validation_loss']['total_loss']:.6e}")
    return summary


if __name__ == "__main__":
    main()
