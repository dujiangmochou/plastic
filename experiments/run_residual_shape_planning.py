from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.logging_utils import ensure_dir, save_history_csv, save_json, save_yaml, set_global_seed
from analysis.metrics import centerline_rmse, compute_shape_metrics
from sim.release_relaxation import simulate_release_relaxation
from analysis.video import save_rollout_video
from analysis.visualization import (
    plot_final_shape_overlay,
    plot_loaded_vs_released_overlay,
    plot_loss_curve,
    plot_plastic_strain_distribution,
    plot_release_energy_curve,
)
from experiments.common import build_pipeline, get_target_kwargs, load_yaml_config
from planning.baselines import configure_method
from planning.residual_shape_optimizer import ResidualShapeOptimizer
from targets.target_shapes import make_target_shape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run bending-plastic residual shape planning for shear-free DLOs.")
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
    parser.add_argument(
        "--method",
        type=str,
        default="full",
        choices=[
            "full",
            "bending_plastic",
            "elastic_only",
            "bending_plastic_only",
            "no_release_objective",
            "random_shooting",
            "cem",
        ],
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-iterations", type=int, default=None)
    parser.add_argument("--num-random-restarts", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--num-segments", type=int, default=None)
    parser.add_argument("--dlo-length", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--release-solver",
        type=str,
        default=None,
        choices=[
            "fallback_gradient_relaxation",
            "curvature_integration_proxy",
            "newton_vbd_forward",
            "newton_vbd_differentiable",
            "auto",
        ],
    )
    parser.add_argument("--dtype", type=str, default=None, choices=["float32", "float64"])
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
    parser.add_argument(
        "--set",
        dest="set_overrides",
        action="append",
        default=[],
        help="Nested config override in key=value form, e.g. action.sequential_bend.stage_order=reverse.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/residual_shape_planning"))
    return parser.parse_args()


def _parse_override_value(raw: str) -> Any:
    lowered = raw.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"none", "null"}:
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def _apply_dot_override(config: dict, assignment: str) -> None:
    if "=" not in assignment:
        raise ValueError(f"--set override must use key=value syntax, got: {assignment}")
    key, raw_value = assignment.split("=", 1)
    parts = [part for part in key.split(".") if part]
    if not parts:
        raise ValueError(f"--set override has empty key: {assignment}")
    cursor = config
    for part in parts[:-1]:
        child = cursor.setdefault(part, {})
        if not isinstance(child, dict):
            raise ValueError(f"Cannot apply nested override through non-dict key '{part}' in {assignment}")
        cursor = child
    cursor[parts[-1]] = _parse_override_value(raw_value)


def apply_cli_overrides(config: dict, args: argparse.Namespace) -> dict:
    config = configure_method(args.method, config)
    config["optimization"]["seed"] = int(args.seed)
    if args.num_iterations is not None:
        config["optimization"]["num_iterations"] = int(args.num_iterations)
    if args.num_random_restarts is not None:
        config["optimization"]["num_random_restarts"] = int(args.num_random_restarts)
    if args.learning_rate is not None:
        config["optimization"]["learning_rate"] = float(args.learning_rate)
    if args.num_segments is not None:
        config["simulation"]["num_segments"] = int(args.num_segments)
    if args.dlo_length is not None:
        config["simulation"]["dlo_length"] = float(args.dlo_length)
    if args.device is not None:
        config["simulation"]["device"] = str(args.device)
    if args.release_solver is not None:
        config.setdefault("release", {})["solver_name"] = str(args.release_solver)
    if args.dtype is not None:
        config["simulation"]["dtype"] = str(args.dtype)
    if args.action_mode is not None:
        config.setdefault("action", {})["action_mode"] = str(args.action_mode)
    for assignment in getattr(args, "set_overrides", []) or []:
        _apply_dot_override(config, assignment)
    return config


def _resolve_release_solver_name(requested: str, sim) -> str:
    if requested == "auto":
        if hasattr(sim, "simulate_newton_vbd_release_forward"):
            return "newton_vbd_forward"
        return "fallback_gradient_relaxation"
    return requested


def _tensor_or_list_to_list(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        return [float(item) for item in value.detach().cpu().reshape(-1).tolist()]
    if isinstance(value, (list, tuple)):
        return [float(item) for item in value]
    return value


def _json_safe(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        tensor = value.detach().cpu()
        if tensor.numel() == 1:
            return float(tensor.reshape(-1)[0])
        return tensor.tolist()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _to_float_or_none(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        return float(value.detach().cpu())
    return float(value)


def _serialize_stage_write_diagnostics(stage_diagnostics, target_regions, metrics: dict) -> tuple[list[dict] | None, float | None]:
    if not stage_diagnostics:
        return None, None
    released_angles = metrics.get("released_region_bend_angles")
    target_angles = metrics.get("target_region_bend_angles")
    release_efficiencies = []
    serialized = []
    for item in stage_diagnostics:
        stage_index = int(_to_float_or_none(item.get("stage_index")) or 0)
        region_name = None
        if isinstance(target_regions, list) and stage_index < len(target_regions):
            region_name = str(target_regions[stage_index].get("name", f"region_{stage_index}"))
        released_integral = None
        target_integral = None
        if isinstance(released_angles, dict) and region_name in released_angles:
            released_integral = abs(float(released_angles[region_name]))
        elif isinstance(released_angles, dict) and released_angles:
            released_integral = sum(abs(float(value)) for value in released_angles.values())
        if isinstance(target_angles, dict) and region_name in target_angles:
            target_integral = abs(float(target_angles[region_name]))
        elif isinstance(target_angles, dict) and target_angles:
            target_integral = sum(abs(float(value)) for value in target_angles.values())

        plastic_integral = _to_float_or_none(item.get("plastic_curvature_integral_after_stage"))
        release_efficiency = None
        if released_integral is not None and plastic_integral not in (None, 0.0):
            release_efficiency = released_integral / max(abs(plastic_integral), 1.0e-8)
            release_efficiencies.append(release_efficiency)

        payload = {
            "stage_index": stage_index,
            "region_name": region_name,
            "commanded_bend_profile_norm": _to_float_or_none(item.get("commanded_bend_profile_norm")),
            "commanded_bend_profile_max": _to_float_or_none(item.get("commanded_bend_profile_max")),
            "commanded_bend_profile_integral": _to_float_or_none(item.get("commanded_bend_profile_integral")),
            "bending_residual_norm_before_update": _to_float_or_none(item.get("bending_residual_norm_before_update")),
            "bending_residual_norm_after_update": _to_float_or_none(item.get("bending_residual_norm_after_update")),
            "plastic_increment_norm": _to_float_or_none(item.get("plastic_increment_norm")),
            "plastic_increment_max": _to_float_or_none(item.get("plastic_increment_max")),
            "plastic_update_activation_mean": _to_float_or_none(item.get("plastic_update_activation_mean")),
            "plastic_update_activation_max": _to_float_or_none(item.get("plastic_update_activation_max")),
            "plastic_update_activation_fraction_above_small_threshold": _to_float_or_none(
                item.get("plastic_update_activation_fraction_above_small_threshold")
            ),
            "plastic_curvature_norm_after_stage": _to_float_or_none(item.get("plastic_curvature_norm_after_stage")),
            "plastic_curvature_integral_after_stage": plastic_integral,
            "released_curvature_integral_after_release": released_integral,
            "target_curvature_integral_in_regions": target_integral,
            "write_efficiency": _to_float_or_none(item.get("write_efficiency")),
            "release_efficiency": release_efficiency,
        }
        serialized.append(payload)
    mean_release_efficiency = None
    if release_efficiencies:
        mean_release_efficiency = float(sum(release_efficiencies) / len(release_efficiencies))
    return serialized, mean_release_efficiency


def _region_release_diagnostics(target_regions, metrics: dict, decoded_action: dict) -> list[dict] | None:
    if not isinstance(target_regions, list) or not target_regions:
        return None
    target_angles = metrics.get("target_region_bend_angles")
    plastic_angles = metrics.get("plastic_region_bend_angles")
    released_angles = metrics.get("released_region_bend_angles")
    ratios = metrics.get("region_bend_angle_ratio")
    if not isinstance(target_angles, dict) or not isinstance(released_angles, dict):
        return None
    optimized_amplitudes = _tensor_or_list_to_list(decoded_action.get("bend_amplitudes")) or []
    optimized_centers = _tensor_or_list_to_list(decoded_action.get("bend_centers_s")) or []
    optimized_widths = _tensor_or_list_to_list(decoded_action.get("bend_widths_s")) or []
    rows = []
    for index, region in enumerate(target_regions):
        name = str(region.get("name", f"region_{index}"))
        target_angle = None if name not in target_angles else float(target_angles[name])
        released_angle = None if name not in released_angles else float(released_angles[name])
        plastic_angle = None
        if isinstance(plastic_angles, dict) and name in plastic_angles:
            plastic_angle = float(plastic_angles[name])
        region_release_efficiency = None
        if plastic_angle not in (None, 0.0) and released_angle is not None:
            region_release_efficiency = abs(released_angle) / max(abs(plastic_angle), 1.0e-8)
        region_write_efficiency = None
        if target_angle not in (None, 0.0) and plastic_angle is not None:
            region_write_efficiency = abs(plastic_angle) / max(abs(target_angle), 1.0e-8)
        target_sign = 1.0 if float(region.get("target_sign", 1.0)) >= 0.0 else -1.0
        thresholded_correct = None
        if target_angle not in (None, 0.0) and released_angle is not None:
            thresholded_correct = (
                float(np.sign(released_angle)) == target_sign
                and abs(released_angle) > 0.1 * max(abs(target_angle), 1.0e-8)
            )
        rows.append(
            {
                "region_id": index,
                "region_name": name,
                "target_sign": target_sign,
                "target_region_bend_angle": target_angle,
                "plastic_region_bend_angle_before_release": plastic_angle,
                "released_region_bend_angle": released_angle,
                "region_write_efficiency": region_write_efficiency,
                "region_release_efficiency": region_release_efficiency,
                "region_bend_angle_ratio": None if not isinstance(ratios, dict) or name not in ratios else float(ratios[name]),
                "region_thresholded_sign_correct": thresholded_correct,
                "region_center_s": float(region.get("center_s", 0.5)),
                "region_width_s": float(region.get("width_s", 0.1)),
                "optimized_amplitude": optimized_amplitudes[index] if index < len(optimized_amplitudes) else None,
                "optimized_center_s": optimized_centers[index] if index < len(optimized_centers) else None,
                "optimized_width_s": optimized_widths[index] if index < len(optimized_widths) else None,
            }
        )
    return rows


def run_experiment(config: dict, *, target_name: str, method_name: str, output_dir: Path) -> dict:
    requested_release_solver = config.get("release", {}).get("solver_name", "fallback_gradient_relaxation")
    optimization_config = copy.deepcopy(config)
    if requested_release_solver == "newton_vbd_forward":
        optimization_config.setdefault("release", {})["solver_name"] = "fallback_gradient_relaxation"

    pipeline = build_pipeline(optimization_config)
    sim = pipeline["sim"]
    initial_state = pipeline["initial_state"]
    target_shape = make_target_shape(
        target_name,
        sim.num_points,
        sim.config.dlo_length,
        pipeline["device"],
        pipeline["dtype"],
        shape_kwargs=get_target_kwargs(config, target_name),
    )

    optimizer = ResidualShapeOptimizer(
        sim=sim,
        material_params=pipeline["material_params"],
        action_parameterization=pipeline["action_parameterization"],
        loss_config=pipeline["loss_config"],
        release_config=pipeline["release_config"],
        opt_config=pipeline["optimizer_config"],
    )

    start_time = time.perf_counter()
    result = optimizer.optimize(initial_state, target_shape)
    optimization_time = time.perf_counter() - start_time

    output_dir = ensure_dir(output_dir)
    final_release_config = copy.deepcopy(pipeline["release_config"])
    final_release_config.solver_name = _resolve_release_solver_name(requested_release_solver, sim)
    final_release_state, release_info = simulate_release_relaxation(
        result["best_loaded_state"],
        pipeline["material_params"],
        sim,
        final_release_config,
        return_info=True,
    )
    metrics = compute_shape_metrics(
        final_release_state,
        target_shape,
        loaded_state=result["best_loaded_state"],
        material_params=pipeline["material_params"],
        rest_lengths=sim.rest_lengths,
    )
    final_grasped_centerline_rmse = float(centerline_rmse(result["best_loaded_state"].positions, target_shape.centerline).detach().cpu())
    loaded_to_released_gap = float(
        np.linalg.norm(
            result["best_loaded_state"].positions.detach().cpu().numpy()
            - final_release_state.positions.detach().cpu().numpy(),
            axis=-1,
        ).mean()
    )
    elastic_rebound_distance = float(centerline_rmse(result["best_loaded_state"].positions, final_release_state.positions).detach().cpu())
    release_solver = str(release_info.get("solver_name", final_release_config.solver_name))
    plastic_update_during_manipulation = config.get("planning", {}).get("plastic_mode", "full") != "elastic_only"
    plastic_update_during_release = bool(config["release"].get("update_plastic_during_release", False))
    metrics_payload = {
        "target": target_name,
        "method": method_name,
        "model_definition": str(
            config.get("model", {}).get("model_definition", "bending_plastic_elastic_twist_stretch")
            if isinstance(config.get("model", {}), dict)
            else "bending_plastic_elastic_twist_stretch"
        ),
        "implementation_level": str(
            config.get("model", {}).get("implementation_level", "newton_vbd_compatible_wrapper")
            if isinstance(config.get("model", {}), dict)
            else "newton_vbd_compatible_wrapper"
        ),
        "native_newton_vbd_differentiable_release": bool(
            config.get("model", {}).get("native_newton_vbd_differentiable_release", False)
            if isinstance(config.get("model", {}), dict)
            else False
        ),
        "seed": int(config["optimization"]["seed"]),
        "objective_state": result["objective_state"],
        "evaluation_state": result["evaluation_state"],
        "selection_metric": result["selection_metric"],
        "release_solver": release_solver,
        "release_solver_differentiable": bool(release_info.get("differentiable", release_solver == "fallback_gradient_relaxation")),
        "release_solver_backend": release_info.get(
            "release_solver_backend",
            "newton_vbd" if release_solver.startswith("newton_vbd") else "wrapper",
        ),
        "release_solver_notes": str(release_info.get("notes", "")),
        "newton_vbd_interface_used": bool(release_info.get("newton_vbd_interface_used", release_solver.startswith("newton_vbd"))),
        "newton_vbd_forward_available": bool(
            release_info.get("newton_vbd_forward_available", hasattr(sim, "simulate_newton_vbd_release_forward"))
        ),
        "newton_vbd_differentiable_available": bool(release_info.get("newton_vbd_differentiable_available", False)),
        "plastic_state_used_by_newton_backend": bool(release_info.get("plastic_state_used_by_newton_backend", False)),
        "release_converged": release_info.get("release_converged"),
        "release_num_steps_used": release_info.get("release_num_steps_used"),
        "release_final_energy": release_info.get("release_final_energy"),
        "release_final_grad_norm": release_info.get("release_final_grad_norm"),
        "release_final_step_norm": release_info.get("release_final_step_norm"),
        "release_length_error": release_info.get("release_length_error"),
        "release_constraint_status": release_info.get("release_constraint_status"),
        "gripper_constraints_removed": release_info.get("gripper_constraints_removed"),
        "curvature_integration_alignment_mode": release_info.get("curvature_integration_alignment_mode"),
        "curvature_integration_smoothing_sigma": release_info.get("curvature_integration_smoothing_sigma"),
        "plastic_update_during_manipulation": plastic_update_during_manipulation,
        "plastic_update_during_release": plastic_update_during_release,
        "action_init_mode": result.get("action_init_mode"),
        "restart_seeds": result.get("restart_seeds"),
        "num_random_restarts": int(result.get("num_random_restarts", config["optimization"]["num_random_restarts"])),
        "best_restart_id": int(result.get("best_restart_id", 0)),
        "initial_action_norm": float(result.get("initial_action_norm", 0.0)),
        "final_action_norm": float(result.get("final_action_norm", 0.0)),
        "initial_action_checksum": result.get("initial_action_checksum"),
        "final_action_checksum": result.get("final_action_checksum"),
        "final_centerline_rmse": metrics["centerline_rmse"],
        "final_grasped_centerline_rmse": final_grasped_centerline_rmse,
        "final_released_centerline_rmse": metrics["centerline_rmse"],
        "final_chamfer_distance": metrics["chamfer_distance"],
        "final_endpoint_error": metrics["endpoint_error"],
        "final_curvature_error": metrics["curvature_error"],
        "final_orientation_error": metrics.get("orientation_error"),
        "pseudo_twist_error": metrics.get("pseudo_twist_error"),
        "loaded_to_released_gap": loaded_to_released_gap,
        "length_error": metrics.get("length_error"),
        "energy_before_release": metrics.get("energy_before_release"),
        "energy_after_release": metrics.get("energy_after_release"),
        "release_energy_drop": metrics.get("release_energy_drop"),
        "plastic_curvature_norm_before_release": float(result["best_loaded_state"].plastic_strain.norm().detach().cpu())
        if result["best_loaded_state"].plastic_strain is not None
        else None,
        "plastic_curvature_norm_after_release": float(final_release_state.plastic_strain.norm().detach().cpu())
        if final_release_state.plastic_strain is not None
        else None,
        "elastic_rebound_distance": elastic_rebound_distance,
        "final_curvature_rmse": metrics.get("final_curvature_rmse"),
        "signed_curvature_rmse": metrics.get("signed_curvature_rmse"),
        "normalized_signed_curvature_rmse": metrics.get("normalized_signed_curvature_rmse"),
        "curvature_sign_accuracy": metrics.get("curvature_sign_accuracy"),
        "positive_region_curvature_error": metrics.get("positive_region_curvature_error"),
        "negative_region_curvature_error": metrics.get("negative_region_curvature_error"),
        "bend_region_curvature_errors": metrics.get("bend_region_curvature_errors"),
        "normalized_bend_region_curvature_error": metrics.get("normalized_bend_region_curvature_error"),
        "curvature_magnitude_ratio": metrics.get("curvature_magnitude_ratio"),
        "mean_abs_released_curvature": metrics.get("mean_abs_released_curvature"),
        "mean_abs_target_curvature": metrics.get("mean_abs_target_curvature"),
        "plastic_curvature_region_error": metrics.get("plastic_curvature_region_error"),
        "plastic_curvature_sign_accuracy": metrics.get("plastic_curvature_sign_accuracy"),
        "region_bend_angle_errors": metrics.get("region_bend_angle_errors"),
        "mean_region_bend_angle_error": metrics.get("mean_region_bend_angle_error"),
        "normalized_region_bend_angle_error": metrics.get("normalized_region_bend_angle_error"),
        "region_bend_angle_ratio": metrics.get("region_bend_angle_ratio"),
        "region_bend_angle_ratios": metrics.get("region_bend_angle_ratio"),
        "mean_region_bend_angle_ratio": metrics.get("mean_region_bend_angle_ratio"),
        "thresholded_curvature_sign_accuracy": metrics.get("thresholded_curvature_sign_accuracy"),
        "released_region_bend_angles": metrics.get("released_region_bend_angles"),
        "target_region_bend_angles": metrics.get("target_region_bend_angles"),
        "plastic_region_bend_angles": metrics.get("plastic_region_bend_angles"),
        "best_loss": float(result["best_loss"]),
        "num_iterations": int(config["optimization"]["num_iterations"]),
        "optimization_time_sec": float(optimization_time),
        "max_strain": float(result["rollout_info"]["max_strain"]),
        "mean_plastic_bending_strain": float(result["rollout_info"]["mean_plastic_bending_strain"]),
        "bending_plastic_norm": metrics.get("bending_plastic_norm"),
        "mean_plastic_curvature": metrics.get("mean_plastic_curvature"),
        "max_plastic_curvature": metrics.get("max_plastic_curvature"),
    }
    decoded_action = result.get("decoded_action", {})
    action_mode = str(decoded_action.get("action_mode", config.get("action", {}).get("action_mode", "waypoint")))
    bend_kernel_overlap = result["rollout_info"].get("bend_kernel_overlap_score")
    stage_write_diagnostics, mean_release_efficiency = _serialize_stage_write_diagnostics(
        result["rollout_info"].get("stage_write_diagnostics"),
        target_shape.metadata.get("bend_regions"),
        metrics,
    )
    metrics_payload.update(
        {
            "action_mode": action_mode,
            "sequential_parameterization_mode": decoded_action.get("sequential_parameterization_mode"),
            "target_bend_regions": target_shape.metadata.get("bend_regions"),
            "bend_centers_s": _tensor_or_list_to_list(decoded_action.get("bend_centers_s")),
            "bend_widths_s": _tensor_or_list_to_list(decoded_action.get("bend_widths_s")),
            "bend_signs": _tensor_or_list_to_list(decoded_action.get("bend_signs")),
            "optimized_bend_centers_s": _tensor_or_list_to_list(decoded_action.get("bend_centers_s")),
            "optimized_bend_widths_s": _tensor_or_list_to_list(decoded_action.get("bend_widths_s")),
            "optimized_bend_signs": _tensor_or_list_to_list(decoded_action.get("bend_signs")),
            "optimized_bend_amplitudes": _tensor_or_list_to_list(decoded_action.get("bend_amplitudes")),
            "optimized_bend_plane_angles": _tensor_or_list_to_list(decoded_action.get("bend_plane_angles")),
            "sequential_num_stages": decoded_action.get("sequential_num_stages"),
            "stage_order": decoded_action.get("stage_order"),
            "localize_plastic_update": bool(decoded_action.get("localize_plastic_update", False)),
            "plastic_update_mask_width_factor": decoded_action.get("plastic_update_mask_width_factor"),
            "plastic_update_mask_kernel": decoded_action.get("plastic_update_mask_kernel"),
            "plastic_update_mask_min_value": decoded_action.get("plastic_update_mask_min_value"),
            "kernel_type": decoded_action.get("kernel_type"),
            "manipulation_bend_gain": decoded_action.get("manipulation_bend_gain"),
            "bend_kernel_overlap_score": None
            if bend_kernel_overlap is None
            else float(bend_kernel_overlap.detach().cpu() if hasattr(bend_kernel_overlap, "detach") else bend_kernel_overlap),
            "stage_write_diagnostics": stage_write_diagnostics,
            "stage_region_traces": _json_safe(result["rollout_info"].get("stage_region_traces")),
            "region_retention_diagnostics": _json_safe(result["rollout_info"].get("region_retention_diagnostics")),
            "mean_region_retention": _to_float_or_none(result["rollout_info"].get("mean_region_retention")),
            "min_region_retention": _to_float_or_none(result["rollout_info"].get("min_region_retention")),
            "stage_overwrite_score": _to_float_or_none(result["rollout_info"].get("stage_overwrite_score")),
            "stage_cross_region_write_leakage_mean": _to_float_or_none(
                result["rollout_info"].get("stage_cross_region_write_leakage_mean")
            ),
            "stage_cross_region_write_leakage_max": _to_float_or_none(
                result["rollout_info"].get("stage_cross_region_write_leakage_max")
            ),
            "stage_active_mask_sums": _json_safe(result["rollout_info"].get("stage_active_mask_sums")),
            "stage_active_mask_means": _json_safe(result["rollout_info"].get("stage_active_mask_means")),
            "stage_active_mask_maxs": _json_safe(result["rollout_info"].get("stage_active_mask_maxs")),
            "active_plastic_mask_stats": {
                "stage_sums": _json_safe(result["rollout_info"].get("stage_active_mask_sums")),
                "stage_means": _json_safe(result["rollout_info"].get("stage_active_mask_means")),
                "stage_maxs": _json_safe(result["rollout_info"].get("stage_active_mask_maxs")),
            },
            "plastic_update_activation_mean": _to_float_or_none(result["rollout_info"].get("plastic_update_activation_mean")),
            "plastic_update_activation_max": _to_float_or_none(result["rollout_info"].get("plastic_update_activation_max")),
            "plastic_update_activation_fraction": _to_float_or_none(result["rollout_info"].get("plastic_update_activation_fraction")),
            "mean_stage_write_efficiency": _to_float_or_none(result["rollout_info"].get("mean_stage_write_efficiency")),
            "mean_release_efficiency": mean_release_efficiency,
            "commanded_bend_profile_norm": _to_float_or_none(result["rollout_info"].get("commanded_bend_profile_norm")),
            "commanded_bend_profile_max": _to_float_or_none(result["rollout_info"].get("commanded_bend_profile_max")),
            "region_release_diagnostics": _region_release_diagnostics(
                target_shape.metadata.get("bend_regions"),
                metrics,
                decoded_action,
            ),
        }
    )

    save_yaml(output_dir / "config.yaml", config)
    save_json(output_dir / "metrics.json", metrics_payload)
    save_history_csv(output_dir / "history.csv", result["history"])

    plot_loss_curve(result["history"], output_dir / "loss_curve.png")
    plot_final_shape_overlay(
        initial_state,
        target_shape,
        final_release_state,
        output_dir / "final_shape_overlay.png",
        loaded_state=result["best_loaded_state"],
    )
    plot_loaded_vs_released_overlay(
        target_shape,
        result["best_loaded_state"],
        final_release_state,
        output_dir / "loaded_vs_released_overlay.png",
        initial_state=initial_state,
    )
    plot_plastic_strain_distribution(
        final_release_state.plastic_strain,
        output_dir / "plastic_curvature_distribution.png",
        target_shape=target_shape,
    )
    from analysis.visualization import (
        plot_bend_kernel_profiles,
        plot_released_curvature_profile,
        plot_region_release_diagnostics,
        plot_release_convergence_diagnostics,
        plot_release_gap_diagnostics,
        plot_sequential_bend_stage_overlay,
        plot_sequential_stage_curvature_evolution,
        plot_plastic_update_mask_profiles,
        plot_region_retention_diagnostics,
        plot_stage_region_traces,
    )

    plot_released_curvature_profile(
        target_shape,
        final_release_state,
        output_dir / "released_curvature_profile.png",
        decoded_action=result.get("decoded_action"),
    )
    plot_sequential_bend_stage_overlay(
        target_shape,
        result["rollout_info"],
        final_release_state,
        output_dir / "sequential_bend_stage_overlay.png",
    )
    plot_bend_kernel_profiles(result["rollout_info"], output_dir / "bend_kernel_profiles.png")
    plot_sequential_stage_curvature_evolution(result["rollout_info"], output_dir / "sequential_stage_curvature_evolution.png")
    plot_release_gap_diagnostics(
        target_shape,
        result["best_loaded_state"],
        final_release_state,
        output_dir / "release_gap_diagnostics.png",
        elastic_rebound_distance=elastic_rebound_distance,
    )
    plot_release_energy_curve(list(release_info.get("energy_curve", [])), output_dir / "release_energy_curve.png")
    plot_release_convergence_diagnostics(release_info, output_dir / "release_convergence_diagnostics.png")
    plot_region_release_diagnostics(metrics_payload.get("region_release_diagnostics"), output_dir)
    plot_stage_region_traces(metrics_payload.get("stage_region_traces"), output_dir)
    plot_region_retention_diagnostics(metrics_payload.get("region_retention_diagnostics"), output_dir)
    plot_plastic_update_mask_profiles(result["rollout_info"], output_dir / "plastic_update_mask_profiles.png")

    trajectory_payload = {
        "initial_positions": initial_state.positions.detach().cpu().numpy(),
        "target_positions": target_shape.centerline.detach().cpu().numpy(),
        "loaded_positions": result["best_loaded_state"].positions.detach().cpu().numpy(),
        "release_positions": final_release_state.positions.detach().cpu().numpy(),
        "manipulation_positions": result["rollout_info"]["manipulation_positions"].detach().cpu().numpy(),
        "strain_history": result["rollout_info"]["strain_history"].detach().cpu().numpy(),
        "plastic_history": result["rollout_info"]["plastic_history"].detach().cpu().numpy(),
        "action_params": result["best_action_params"].detach().cpu().numpy(),
        "release_energy_curve": np.asarray(release_info.get("energy_curve", []), dtype=np.float64),
    }
    if result["rollout_info"].get("sequential_stage_positions") is not None:
        trajectory_payload["sequential_stage_positions"] = result["rollout_info"]["sequential_stage_positions"].detach().cpu().numpy()
    if result["rollout_info"].get("sequential_stage_plastic") is not None:
        trajectory_payload["sequential_stage_plastic"] = result["rollout_info"]["sequential_stage_plastic"].detach().cpu().numpy()
    if result["rollout_info"].get("bend_kernel_profiles") is not None:
        trajectory_payload["bend_kernel_profiles"] = result["rollout_info"]["bend_kernel_profiles"].detach().cpu().numpy()
    if result["rollout_info"].get("plastic_update_mask_profiles") is not None:
        trajectory_payload["plastic_update_mask_profiles"] = result["rollout_info"]["plastic_update_mask_profiles"].detach().cpu().numpy()
    np.savez(output_dir / "trajectory.npz", **trajectory_payload)

    video_status = "success"
    try:
        video_path = save_rollout_video(
            initial_state,
            target_shape,
            final_release_state,
            result["rollout_info"],
            output_dir / "rollout.mp4",
            loaded_state=result["best_loaded_state"],
        )
        if video_path.suffix != ".mp4":
            video_status = f"failed: mp4_unavailable_saved_{video_path.suffix}"
            save_json(output_dir / "video_fallback.json", {"saved_path": str(video_path)})
    except Exception as exc:  # pragma: no cover - exercised in runtime environments only
        video_status = f"failed: {exc}"
        video_path = output_dir / "rollout.mp4"
    metrics_payload["video_status"] = video_status
    save_json(output_dir / "metrics.json", metrics_payload)

    return {
        "config": config,
        "target_shape": target_shape,
        "result": result,
        "final_release_state": final_release_state,
        "release_info": release_info,
        "metrics": metrics_payload,
        "output_dir": output_dir,
        "video_path": video_path,
    }


def main() -> None:
    args = parse_args()
    config = apply_cli_overrides(load_yaml_config(args.config), args)
    set_global_seed(int(config["optimization"]["seed"]))
    action_mode = str(config.get("action", {}).get("action_mode", "waypoint"))
    stage_order = None
    localize_label = None
    sequential_config = config.get("action", {}).get("sequential_bend", {})
    if action_mode.startswith("sequential") and isinstance(sequential_config, dict):
        localize_label = "localized_update_on" if bool(sequential_config.get("localize_plastic_update", False)) else "localized_update_off"
    if action_mode == "sequential_multi_bend" and isinstance(sequential_config, dict):
        stage_order = str(sequential_config.get("stage_order", "metadata"))

    path_parts = [Path(args.output_dir), args.target, action_mode]
    if localize_label:
        path_parts.append(localize_label)
    if stage_order:
        path_parts.append(f"stage_order_{stage_order}")
    path_parts.extend([args.method, f"seed_{int(config['optimization']['seed'])}"])
    output_dir = Path(path_parts[0])
    for part in path_parts[1:]:
        output_dir = output_dir / part
    run_experiment(config, target_name=args.target, method_name=args.method, output_dir=output_dir)


if __name__ == "__main__":
    main()
