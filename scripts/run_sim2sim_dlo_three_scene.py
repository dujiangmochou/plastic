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
        bend_stiffness=0.32,
        stretch_stiffness=16.0,
        twist_stiffness=0.35,
        body_mass=0.14,
        yield_bend=0.30,
        plastic_flow_rate=0.82,
        yield_bend_hardening=0.15,
    )


def _scene1_config(device: str, gt: PhysicalParameters, init: PhysicalParameters, num_iters: int) -> DLOSim2SimConfig:
    cfg = DLOSim2SimConfig(
        device=device,
        num_iters=num_iters,
        num_frames=10,
        rollout_mode="sequential",
        optimization_schedule="joint",
        save_plots=False,
        save_rollouts=False,
        params_to_optimize=("bend_stiffness", "stretch_stiffness", "twist_stiffness", "body_mass"),
        gt=gt.copy(),
        init=init.copy(),
        train_motions=(
            MotionSpec(name="bend_small", drive_type="bend_small"),
            MotionSpec(name="stretch_pulse", drive_type="stretch_pulse"),
            MotionSpec(name="twist_small", drive_type="twist_small"),
        ),
        validation_motions=(
            MotionSpec(name="bend_small_val", drive_type="bend_small"),
            MotionSpec(name="stretch_pulse_val", drive_type="stretch_pulse"),
            MotionSpec(name="twist_small_val", drive_type="twist_small"),
            MotionSpec(name="mixed_bend_stretch_val", drive_type="mixed_bend_stretch", residual_start_ratio=0.75),
        ),
        endpoint_loss_weight=0.15,
        velocity_loss_weight=0.6,
        residual_loss_weight=0.0,
        bend_loss_weight=20.0,
        effective_bend_loss_weight=0.0,
        stretch_loss_weight=20.0,
        twist_loss_weight=20.0,
        plastic_loss_weight=0.0,
        plastic_measure_loss_weight=0.0,
    )
    return cfg


def _scene2_config(device: str, gt: PhysicalParameters, init: PhysicalParameters, num_iters: int) -> DLOSim2SimConfig:
    cfg = DLOSim2SimConfig(
        device=device,
        num_iters=num_iters,
        num_frames=10,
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
        endpoint_loss_weight=0.1,
        velocity_loss_weight=0.0,
        residual_loss_weight=25.0,
        bend_loss_weight=0.0,
        effective_bend_loss_weight=20.0,
        stretch_loss_weight=0.0,
        twist_loss_weight=0.0,
        plastic_loss_weight=50.0,
        plastic_measure_loss_weight=25.0,
    )
    cfg.drive.plastic_bend_y = 0.085
    cfg.drive.plastic_bend_rot_z = 1.55
    cfg.drive.plastic_bend_load_ratio = 0.35
    cfg.drive.plastic_cycle_y = 0.068
    cfg.drive.plastic_cycle_rot_z = 1.28
    cfg.drive.plastic_cycle_active_ratio = 0.55
    return cfg


def _scene3_config(device: str, gt: PhysicalParameters, init: PhysicalParameters, num_iters: int) -> DLOSim2SimConfig:
    cfg = DLOSim2SimConfig(
        device=device,
        num_iters=num_iters,
        num_frames=10,
        rollout_mode="sequential",
        optimization_schedule="joint",
        save_plots=False,
        save_rollouts=False,
        params_to_optimize=("yield_bend_hardening",),
        gt=gt.copy(),
        init=init.copy(),
        train_motions=(
            MotionSpec(name="hardening_cycle", drive_type="hardening_cycle", residual_start_ratio=0.78),
        ),
        validation_motions=(
            MotionSpec(name="hardening_cycle_val", drive_type="hardening_cycle", residual_start_ratio=0.78),
            MotionSpec(name="bend_cycle_val", drive_type="bend_cycle", residual_start_ratio=0.75),
        ),
        endpoint_loss_weight=0.1,
        velocity_loss_weight=0.0,
        residual_loss_weight=20.0,
        bend_loss_weight=0.0,
        effective_bend_loss_weight=30.0,
        stretch_loss_weight=0.0,
        twist_loss_weight=0.0,
        plastic_loss_weight=10.0,
        plastic_measure_loss_weight=60.0,
    )
    cfg.drive.hardening_cycle_y = 0.085
    cfg.drive.hardening_cycle_rot_z = 1.60
    cfg.drive.hardening_cycle_active_ratio = 0.90
    cfg.drive.hardening_cycle_cycles = 6
    return cfg


def _final_eval_config(device: str, gt: PhysicalParameters, init: PhysicalParameters) -> DLOSim2SimConfig:
    return DLOSim2SimConfig(
        device=device,
        num_iters=1,
        num_frames=10,
        rollout_mode="sequential",
        optimization_schedule="joint",
        save_plots=False,
        save_rollouts=False,
        params_to_optimize=(),
        gt=gt.copy(),
        init=init.copy(),
        train_motions=(
            MotionSpec(name="bend_small", drive_type="bend_small"),
            MotionSpec(name="stretch_pulse", drive_type="stretch_pulse"),
            MotionSpec(name="twist_small", drive_type="twist_small"),
            MotionSpec(name="bend_large_unload", drive_type="bend_large_unload", residual_start_ratio=0.65),
            MotionSpec(name="bend_cycle", drive_type="bend_cycle", residual_start_ratio=0.75),
            MotionSpec(name="hardening_cycle", drive_type="hardening_cycle", residual_start_ratio=0.78),
        ),
        validation_motions=(
            MotionSpec(name="mixed_bend_stretch", drive_type="mixed_bend_stretch", residual_start_ratio=0.75),
            MotionSpec(name="long_cycle_validation", drive_type="long_cycle_validation", residual_start_ratio=0.80),
            MotionSpec(name="twist_small_val", drive_type="twist_small"),
            MotionSpec(name="hardening_cycle_val", drive_type="hardening_cycle", residual_start_ratio=0.78),
        ),
        endpoint_loss_weight=0.25,
        velocity_loss_weight=0.10,
        residual_loss_weight=25.0,
        bend_loss_weight=20.0,
        effective_bend_loss_weight=20.0,
        stretch_loss_weight=20.0,
        twist_loss_weight=20.0,
        plastic_loss_weight=50.0,
        plastic_measure_loss_weight=40.0,
    )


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
    parser = argparse.ArgumentParser(description="Three-scene DLO sim-to-sim identification.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-iters-per-scene", type=int, default=50)
    parser.add_argument("--output-dir", default="artifacts/sim2sim_dlo_three_scene")
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    output_dir = _ensure_output_dir(args.output_dir)

    gt = _base_gt()
    current = _base_init()

    scene1_cfg = _scene1_config(args.device, gt, current, args.num_iters_per_scene)
    scene1_lrs = {
        "bend_stiffness": 5.0e-2,
        "stretch_stiffness": 2.5e-1,
        "twist_stiffness": 5.0e-2,
        "body_mass": 5.0e-3,
    }
    scene1 = _run_scene("scene1_elastic_inertial", scene1_cfg, output_dir, scene1_lrs)
    current = PhysicalParameters(**scene1["final_parameters"])

    scene2_cfg = _scene2_config(args.device, gt, current, args.num_iters_per_scene)
    scene2_lrs = {
        "yield_bend": 5.0e-3,
        "plastic_flow_rate": 5.0e-3,
    }
    scene2 = _run_scene("scene2_yield_flow", scene2_cfg, output_dir, scene2_lrs)
    current = PhysicalParameters(**scene2["final_parameters"])

    scene3_cfg = _scene3_config(args.device, gt, current, args.num_iters_per_scene)
    scene3_lrs = {
        "yield_bend_hardening": 1.0e-2,
    }
    scene3 = _run_scene("scene3_hardening", scene3_cfg, output_dir, scene3_lrs)
    current = PhysicalParameters(**scene3["final_parameters"])

    final_eval_cfg = _final_eval_config(args.device, gt, current)
    final_eval = _evaluate_combined_parameters(final_eval_cfg, current)

    summary = {
        "device": args.device,
        "num_iters_per_scene": int(args.num_iters_per_scene),
        "gt_parameters": asdict(gt),
        "initial_parameters": asdict(_base_init()),
        "scene_results": {
            "scene1_elastic_inertial": scene1,
            "scene2_yield_flow": scene2,
            "scene3_hardening": scene3,
        },
        "final_combined_result": final_eval,
    }
    _save_json(output_dir / "summary.json", summary)

    print("Three-scene DLO sim-to-sim run complete.")
    print(f"  scene1 final: {scene1['final_parameters']}")
    print(f"  scene2 final: {scene2['final_parameters']}")
    print(f"  scene3 final: {scene3['final_parameters']}")
    print(f"  final combined: {final_eval['final_parameters']}")
    print(f"  final train total loss: {final_eval['final_loss']['total_loss']:.6e}")
    print(f"  final val total loss: {final_eval['final_validation_loss']['total_loss']:.6e}")
    return summary


if __name__ == "__main__":
    main()
