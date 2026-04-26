from __future__ import annotations

import copy
import warnings
from pathlib import Path
from typing import Any

import torch

from planning.action_parameterization import GripperTrajectoryConfig, GripperTrajectoryParameterization
from planning.residual_shape_loss import ResidualShapeLossConfig
from planning.residual_shape_optimizer import ResidualShapeOptimizerConfig
from sim.dlo_energy import DLOMaterialParams
from sim.release_relaxation import ReleaseRelaxationConfig
from sim.vbd_dlo_wrapper import DifferentiableVBDDLOConfig, DifferentiableVBDDLOWrapper

try:
    import yaml
except ImportError:  # pragma: no cover - runtime scripts typically have PyYAML
    yaml = None


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "residual_shape_default.yaml"


def load_yaml_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = DEFAULT_CONFIG_PATH if path is None else Path(path)
    if yaml is None:
        raise RuntimeError("PyYAML is required to load experiment configs")
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = value
    return result


def resolve_device(requested: str | None) -> str:
    if requested is None:
        return "cuda" if torch.cuda.is_available() else "cpu"
    requested = requested.lower()
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return requested


def get_target_kwargs(config: dict[str, Any], target_name: str) -> dict[str, Any]:
    target_settings = config.get("target_settings", {})
    if not isinstance(target_settings, dict):
        return {}
    per_target = target_settings.get(target_name, {})
    if not isinstance(per_target, dict):
        return {}
    return copy.deepcopy(per_target)


def build_sim_config(section: dict[str, Any], *, device: str) -> DifferentiableVBDDLOConfig:
    return DifferentiableVBDDLOConfig(
        num_segments=int(section["num_segments"]),
        dlo_length=float(section["dlo_length"]),
        dt=float(section["dt"]),
        manipulation_steps=int(section["manipulation_steps"]),
        release_steps=int(section["release_steps"]),
        device=device,
        manipulation_blend=float(section.get("manipulation_blend", 0.45)),
        rotation_blend=float(section.get("rotation_blend", 0.35)),
        smoothing_strength=float(section.get("smoothing_strength", 0.18)),
        smoothing_steps=int(section.get("smoothing_steps", 2)),
        gripper_sigma=float(section.get("gripper_sigma", 3.5)),
        transient_loaded_blend=float(section.get("transient_loaded_blend", 0.7)),
    )


def build_material_params(section: dict[str, Any]) -> DLOMaterialParams:
    deprecated_keys = [
        "twisting_yield",
        "stretching_yield",
        "shearing_stiffness",
        "shearing_yield",
        "twisting_plastic_rate",
        "stretching_plastic_rate",
        "shearing_plastic_rate",
        "shear_stiffness",
        "shear_yield",
        "shear_plastic_rate",
    ]
    present = [key for key in deprecated_keys if key in section]
    if present:
        warnings.warn(
            "Ignoring deprecated material keys for the bending-plastic DLO model: "
            + ", ".join(sorted(present)),
            UserWarning,
            stacklevel=2,
        )
    return DLOMaterialParams(
        bending_stiffness=section["bending_stiffness"],
        twisting_stiffness=section["twisting_stiffness"],
        stretching_stiffness=section["stretching_stiffness"],
        bending_yield=section["bending_yield"],
        bending_plastic_rate=section["bending_plastic_rate"],
        smooth_beta=float(section.get("smooth_beta", 1.0e-2)),
        eps=float(section.get("eps", 1.0e-8)),
    )


def build_action_parameterization(section: dict[str, Any]) -> GripperTrajectoryParameterization:
    sequential = section.get("sequential_bend", {})
    if not isinstance(sequential, dict):
        sequential = {}
    return GripperTrajectoryParameterization(
        GripperTrajectoryConfig(
            num_waypoints=int(section["num_waypoints"]),
            horizon_steps=int(section.get("horizon_steps", section.get("manipulation_steps", 100))),
            use_orientation=bool(section.get("use_orientation", True)),
            use_two_grippers=bool(section.get("use_two_grippers", True)),
            max_translation_per_waypoint=float(section["max_translation_per_waypoint"]),
            max_rotation_per_waypoint=float(section["max_rotation_per_waypoint"]),
            initialization=str(section.get("initialization", "heuristic")),
            random_init_std=float(section.get("random_init_std", 0.2)),
            heuristic_scale=float(section.get("heuristic_scale", 0.4)),
            interpolation_mode=str(section.get("interpolation_mode", "smoothstep")),
            action_mode=str(section.get("action_mode", "waypoint")),
            sequential_optimize_centers=bool(sequential.get("optimize_centers", False)),
            sequential_optimize_widths=bool(sequential.get("optimize_widths", False)),
            sequential_optimize_plane_angles=bool(sequential.get("optimize_plane_angles", False)),
            sequential_default_width_s=float(sequential.get("default_width_s", 0.18)),
            sequential_amplitude_init=float(sequential.get("amplitude_init", 1.0)),
            sequential_amplitude_max=float(sequential.get("amplitude_max", 3.0)),
            sequential_center_shift_max=float(sequential.get("center_shift_max", 0.08)),
            sequential_width_delta_max=float(sequential.get("width_delta_max", 0.08)),
            sequential_plane_angle_max=float(sequential.get("plane_angle_max", 3.141592653589793)),
            sequential_num_steps_per_stage=int(sequential.get("num_steps_per_stage", section.get("horizon_steps", 50))),
            sequential_width_min_s=float(sequential.get("width_min_s", 0.05)),
            sequential_width_max_s=float(sequential.get("width_max_s", 0.25)),
            sequential_center_bound_margin_s=float(sequential.get("center_bound_margin_s", 0.10)),
            sequential_kernel=str(sequential.get("kernel", "gaussian")),
            sequential_manipulation_bend_gain=float(sequential.get("manipulation_bend_gain", 1.0)),
            sequential_stage_order=str(sequential.get("stage_order", "metadata")),
            sequential_localize_plastic_update=bool(sequential.get("localize_plastic_update", False)),
            sequential_plastic_update_mask_width_factor=float(sequential.get("plastic_update_mask_width_factor", 1.2)),
            sequential_plastic_update_mask_kernel=str(sequential.get("plastic_update_mask_kernel", "same_as_bend")),
            sequential_plastic_update_mask_min_value=float(sequential.get("plastic_update_mask_min_value", 0.0)),
        )
    )


def build_loss_config(section: dict[str, Any]) -> ResidualShapeLossConfig:
    return ResidualShapeLossConfig(
        centerline_weight=float(section["centerline_weight"]),
        chamfer_weight=float(section["chamfer_weight"]),
        endpoint_weight=float(section["endpoint_weight"]),
        curvature_weight=float(section["curvature_weight"]),
        signed_curvature_weight=float(section.get("signed_curvature_weight", 0.0)),
        bend_region_curvature_weight=float(section.get("bend_region_curvature_weight", 0.0)),
        region_bend_angle_weight=float(section.get("region_bend_angle_weight", 0.0)),
        normalized_region_bend_angle_weight=float(section.get("normalized_region_bend_angle_weight", 0.0)),
        orientation_weight=float(section["orientation_weight"]),
        strain_limit_weight=float(section["strain_limit_weight"]),
        action_smoothness_weight=float(section["action_smoothness_weight"]),
        strain_limit=float(section.get("strain_limit", 1.5)),
    )


def build_release_config(section: dict[str, Any], *, dt: float) -> ReleaseRelaxationConfig:
    return ReleaseRelaxationConfig(
        num_steps=int(section["num_steps"]),
        dt=float(section.get("dt", dt)),
        damping=float(section["damping"]),
        convergence_tol=float(section.get("convergence_tol", 1.0e-5)),
        update_plastic_during_release=bool(section.get("update_plastic_during_release", False)),
        detach_plastic_update_during_release=bool(section.get("detach_plastic_update_during_release", False)),
        solver_name=str(section.get("solver_name", section.get("release_solver", "fallback_gradient_relaxation"))),
        fixed_num_steps=bool(section.get("fixed_num_steps", False)),
        curvature_integration_alignment_mode=str(
            section.get("curvature_integration", {}).get("alignment_mode", "initial_start_tangent")
            if isinstance(section.get("curvature_integration", {}), dict)
            else "initial_start_tangent"
        ),
        curvature_integration_smoothing_sigma=float(
            section.get("curvature_integration", {}).get("smoothing_sigma", 0.0)
            if isinstance(section.get("curvature_integration", {}), dict)
            else 0.0
        ),
    )


def build_optimizer_config(section: dict[str, Any], planning_section: dict[str, Any]) -> ResidualShapeOptimizerConfig:
    return ResidualShapeOptimizerConfig(
        num_iterations=int(section["num_iterations"]),
        optimizer=str(section["optimizer"]),
        learning_rate=float(section["learning_rate"]),
        gradient_clip_norm=float(section["gradient_clip_norm"]),
        num_random_restarts=int(section["num_random_restarts"]),
        use_lbfgs_refinement=bool(section.get("use_lbfgs_refinement", False)),
        seed=int(section["seed"]),
        log_every=int(section.get("log_every", 10)),
        plastic_mode=str(planning_section.get("plastic_mode", "full")),
        objective_state=str(planning_section.get("objective_state", "released")),
        search_strategy=str(planning_section.get("search_strategy", "gradient")),
        cem_iterations=int(planning_section.get("cem_iterations", 5)),
        cem_elite_fraction=float(planning_section.get("cem_elite_fraction", 0.2)),
        action_init_mode=str(planning_section.get("action_init_mode", "heuristic_plus_noise")),
    )


def build_pipeline(config: dict[str, Any]) -> dict[str, Any]:
    simulation = copy.deepcopy(config["simulation"])
    device = resolve_device(simulation.get("device"))
    simulation["device"] = device
    dtype_name = str(simulation.get("dtype", "float32")).lower()
    if dtype_name == "float64":
        dtype = torch.float64
    elif dtype_name == "float32":
        dtype = torch.float32
    else:
        raise ValueError(f"Unsupported dtype: {dtype_name}")

    sim_config = build_sim_config(simulation, device=device)
    sim = DifferentiableVBDDLOWrapper(sim_config, dtype=dtype)

    action_section = copy.deepcopy(config["action"])
    action_section.setdefault("horizon_steps", sim_config.manipulation_steps)
    action_parameterization = build_action_parameterization(action_section)

    material_params = build_material_params(config["material"])
    loss_config = build_loss_config(config["loss"])
    release_config = build_release_config(config["release"], dt=sim_config.dt)
    optimizer_config = build_optimizer_config(config["optimization"], config.get("planning", {}))

    return {
        "device": device,
        "dtype": dtype,
        "sim": sim,
        "initial_state": sim.make_initial_state(),
        "material_params": material_params,
        "action_parameterization": action_parameterization,
        "loss_config": loss_config,
        "release_config": release_config,
        "optimizer_config": optimizer_config,
    }
