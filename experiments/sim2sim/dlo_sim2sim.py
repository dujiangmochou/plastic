from __future__ import annotations

import argparse
import copy
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp

import newton
from newton._src.sim import JointType

PARAMETER_NAMES = (
    "bend_stiffness",
    "stretch_stiffness",
    "twist_stiffness",
    "body_mass",
    "yield_bend",
    "plastic_flow_rate",
    "yield_bend_hardening",
)
PARAMETER_BOUNDS = {
    "bend_stiffness": (1.0e-4, 10.0),
    "stretch_stiffness": (1.0e-2, 1.0e3),
    "twist_stiffness": (1.0e-4, 10.0),
    "body_mass": (1.0e-4, 1.0),
    "yield_bend": (1.0e-4, math.pi),
    "plastic_flow_rate": (1.0e-4, 1.0),
    "yield_bend_hardening": (0.0, 10.0),
}
PARAMETER_LR_DEFAULTS = {
    "bend_stiffness": 2.0e-2,
    "stretch_stiffness": 2.0e-1,
    "twist_stiffness": 2.0e-2,
    "body_mass": 2.0e-3,
    "yield_bend": 1.0e-3,
    "plastic_flow_rate": 1.0e-3,
    "yield_bend_hardening": 2.0e-3,
}


@wp.kernel
def _set_kinematic_body_pose(
    body_id: wp.int32,
    pose: wp.transform,
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
):
    body_q[body_id] = pose
    body_qd[body_id] = wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.kernel
def _apply_uniform_cable_parameters(
    joint_type: wp.array(dtype=int),
    joint_qd_start: wp.array(dtype=int),
    joint_constraint_start: wp.array(dtype=int),
    stretch_stiffness: wp.array(dtype=float),
    bend_stiffness: wp.array(dtype=float),
    twist_stiffness: wp.array(dtype=float),
    yield_bend: wp.array(dtype=float),
    plastic_flow_rate: wp.array(dtype=float),
    yield_bend_hardening: wp.array(dtype=float),
    segment_length: float,
    joint_target_ke: wp.array(dtype=float),
    joint_yield_bend: wp.array(dtype=float),
    joint_plastic_flow_rate: wp.array(dtype=float),
    joint_yield_bend_hardening: wp.array(dtype=float),
    joint_penalty_k: wp.array(dtype=float),
    joint_penalty_k_min: wp.array(dtype=float),
    joint_penalty_k_max: wp.array(dtype=float),
    joint_penalty_kd: wp.array(dtype=float),
):
    j = wp.tid()
    if joint_type[j] != JointType.CABLE:
        return

    dof0 = joint_qd_start[j]
    c0 = joint_constraint_start[j]
    stretch_ke = stretch_stiffness[0] / segment_length
    bend_ke = bend_stiffness[0] / segment_length
    twist_ke = twist_stiffness[0] / segment_length

    joint_target_ke[dof0 + 0] = stretch_ke
    joint_target_ke[dof0 + 1] = stretch_ke
    joint_target_ke[dof0 + 2] = stretch_ke
    joint_target_ke[dof0 + 3] = bend_ke
    joint_target_ke[dof0 + 4] = bend_ke
    joint_target_ke[dof0 + 5] = twist_ke
    joint_yield_bend[j] = yield_bend[0]
    joint_plastic_flow_rate[j] = plastic_flow_rate[0]
    joint_yield_bend_hardening[j] = yield_bend_hardening[0]

    joint_penalty_k[c0 + 0] = stretch_ke
    joint_penalty_k[c0 + 1] = stretch_ke
    joint_penalty_k[c0 + 2] = stretch_ke
    joint_penalty_k[c0 + 3] = bend_ke
    joint_penalty_k[c0 + 4] = bend_ke
    joint_penalty_k[c0 + 5] = twist_ke

    joint_penalty_k_min[c0 + 0] = stretch_ke
    joint_penalty_k_min[c0 + 1] = stretch_ke
    joint_penalty_k_min[c0 + 2] = stretch_ke
    joint_penalty_k_min[c0 + 3] = bend_ke
    joint_penalty_k_min[c0 + 4] = bend_ke
    joint_penalty_k_min[c0 + 5] = twist_ke

    joint_penalty_k_max[c0 + 0] = stretch_ke
    joint_penalty_k_max[c0 + 1] = stretch_ke
    joint_penalty_k_max[c0 + 2] = stretch_ke
    joint_penalty_k_max[c0 + 3] = bend_ke
    joint_penalty_k_max[c0 + 4] = bend_ke
    joint_penalty_k_max[c0 + 5] = twist_ke

    joint_penalty_kd[c0 + 0] = 0.0
    joint_penalty_kd[c0 + 1] = 0.0
    joint_penalty_kd[c0 + 2] = 0.0
    joint_penalty_kd[c0 + 3] = 0.0
    joint_penalty_kd[c0 + 4] = 0.0
    joint_penalty_kd[c0 + 5] = 0.0


@wp.kernel
def _apply_uniform_body_mass_and_inertia(
    body_ids: wp.array(dtype=wp.int32),
    body_flags: wp.array(dtype=int),
    kinematic_flag: int,
    body_mass_param: wp.array(dtype=float),
    radius: float,
    segment_length: float,
    body_mass: wp.array(dtype=float),
    body_inertia: wp.array(dtype=wp.mat33),
    body_inv_inertia: wp.array(dtype=wp.mat33),
    eff_inv_mass: wp.array(dtype=float),
    eff_inv_inertia: wp.array(dtype=wp.mat33),
):
    tid = wp.tid()
    body_id = body_ids[tid]
    mass = body_mass_param[0]
    radius_sq = radius * radius
    length_sq = segment_length * segment_length
    i_xx = mass * (3.0 * radius_sq + length_sq) / 12.0
    i_yy = i_xx
    i_zz = 0.5 * mass * radius_sq

    inv_i_xx = 0.0
    inv_i_yy = 0.0
    inv_i_zz = 0.0
    if i_xx > 0.0:
        inv_i_xx = 1.0 / i_xx
        inv_i_yy = 1.0 / i_yy
    if i_zz > 0.0:
        inv_i_zz = 1.0 / i_zz

    body_mass[body_id] = mass
    body_inertia[body_id] = wp.mat33(i_xx, 0.0, 0.0, 0.0, i_yy, 0.0, 0.0, 0.0, i_zz)
    body_inv_inertia[body_id] = wp.mat33(inv_i_xx, 0.0, 0.0, 0.0, inv_i_yy, 0.0, 0.0, 0.0, inv_i_zz)
    if (body_flags[body_id] & kinematic_flag) != 0:
        eff_inv_mass[body_id] = 0.0
        eff_inv_inertia[body_id] = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    else:
        eff_inv_mass[body_id] = 0.0 if mass <= 0.0 else 1.0 / mass
        eff_inv_inertia[body_id] = wp.mat33(inv_i_xx, 0.0, 0.0, 0.0, inv_i_yy, 0.0, 0.0, 0.0, inv_i_zz)


@wp.kernel
def _copy_float_array(src: wp.array(dtype=float), dst: wp.array(dtype=float)):
    i = wp.tid()
    dst[i] = src[i]


@wp.kernel
def _accumulate_position_loss(
    body_q: wp.array(dtype=wp.transform),
    body_ids: wp.array(dtype=wp.int32),
    frame_index: int,
    gt_positions: wp.array(dtype=wp.vec3, ndim=2),
    body_count: int,
    state_norm: float,
    endpoint_norm: float,
    state_loss: wp.array(dtype=float),
    endpoint_loss: wp.array(dtype=float),
):
    tid = wp.tid()
    body_id = body_ids[tid]
    pred = wp.transform_get_translation(body_q[body_id])
    gt = gt_positions[frame_index, tid]
    diff = pred - gt
    wp.atomic_add(state_loss, 0, state_norm * wp.dot(diff, diff))
    if tid == body_count - 1:
        wp.atomic_add(endpoint_loss, 0, endpoint_norm * wp.dot(diff, diff))


@wp.kernel
def _compute_parameter_regularization(
    bend_stiffness: wp.array(dtype=float),
    stretch_stiffness: wp.array(dtype=float),
    twist_stiffness: wp.array(dtype=float),
    body_mass: wp.array(dtype=float),
    yield_bend: wp.array(dtype=float),
    plastic_flow_rate: wp.array(dtype=float),
    yield_bend_hardening: wp.array(dtype=float),
    bend_ref: float,
    stretch_ref: float,
    twist_ref: float,
    body_mass_ref: float,
    yield_ref: float,
    plastic_flow_rate_ref: float,
    yield_bend_hardening_ref: float,
    reg_loss: wp.array(dtype=float),
):
    bend_delta = bend_stiffness[0] - bend_ref
    stretch_delta = stretch_stiffness[0] - stretch_ref
    twist_delta = twist_stiffness[0] - twist_ref
    mass_delta = body_mass[0] - body_mass_ref
    yield_delta = yield_bend[0] - yield_ref
    plastic_flow_rate_delta = plastic_flow_rate[0] - plastic_flow_rate_ref
    yield_bend_hardening_delta = yield_bend_hardening[0] - yield_bend_hardening_ref
    reg_loss[0] = 0.25 * (
        bend_delta * bend_delta
        + stretch_delta * stretch_delta
        + twist_delta * twist_delta
        + mass_delta * mass_delta
        + yield_delta * yield_delta
        + plastic_flow_rate_delta * plastic_flow_rate_delta
        + yield_bend_hardening_delta * yield_bend_hardening_delta
    )


@wp.kernel
def _combine_scalar_losses(
    state_loss: wp.array(dtype=float),
    endpoint_loss: wp.array(dtype=float),
    reg_loss: wp.array(dtype=float),
    endpoint_weight: float,
    reg_weight: float,
    total_loss: wp.array(dtype=float),
):
    total_loss[0] = state_loss[0] + endpoint_weight * endpoint_loss[0] + reg_weight * reg_loss[0]


@dataclass(slots=True)
class PhysicalParameters:
    bend_stiffness: float = 0.8
    stretch_stiffness: float = 30.0
    twist_stiffness: float = 0.8
    body_mass: float = 0.03
    yield_bend: float = 0.08
    plastic_flow_rate: float = 1.0
    yield_bend_hardening: float = 0.0

    def get(self, name: str) -> float:
        return float(getattr(self, name))

    def set(self, name: str, value: float) -> None:
        setattr(self, name, float(value))

    def copy(self) -> "PhysicalParameters":
        return PhysicalParameters(**asdict(self))


@dataclass(slots=True)
class DriveConfig:
    bend_small_y: float = 0.012
    bend_small_rot_z: float = 0.28
    bend_small_z: float = 0.0018
    bend_small_hold_ratio: float = 0.0
    twist_small_rot_x: float = 0.45
    twist_small_hold_ratio: float = 0.40
    stretch_pulse_x: float = 0.060
    stretch_pulse_y: float = 0.0
    stretch_pulse_rot_y: float = 0.0
    stretch_pulse_hold_ratio: float = 0.40
    plastic_bend_y: float = 0.050
    plastic_bend_rot_z: float = 1.15
    plastic_bend_load_ratio: float = 0.55
    plastic_cycle_y: float = 0.042
    plastic_cycle_rot_z: float = 0.95
    plastic_cycle_active_ratio: float = 0.75
    hardening_cycle_y: float = 0.070
    hardening_cycle_rot_z: float = 1.40
    hardening_cycle_active_ratio: float = 0.85
    hardening_cycle_cycles: int = 5
    mixed_x: float = 0.020
    mixed_y: float = 0.022
    mixed_z: float = 0.010
    mixed_rot_z: float = 0.55
    mixed_rot_y: float = 0.22


@dataclass(slots=True, frozen=True)
class MotionSpec:
    name: str
    drive_type: str
    residual_start_ratio: float | None = None


def _default_train_motions() -> tuple[MotionSpec, ...]:
    return (
        MotionSpec(name="bend_small", drive_type="bend_small"),
        MotionSpec(name="stretch_pulse", drive_type="stretch_pulse"),
        MotionSpec(name="bend_large_unload", drive_type="bend_large_unload", residual_start_ratio=0.65),
        MotionSpec(name="bend_cycle", drive_type="bend_cycle", residual_start_ratio=0.75),
    )


def _default_validation_motions() -> tuple[MotionSpec, ...]:
    return (
        MotionSpec(name="mixed_bend_stretch", drive_type="mixed_bend_stretch", residual_start_ratio=0.75),
        MotionSpec(name="long_cycle_validation", drive_type="long_cycle_validation", residual_start_ratio=0.80),
    )


@dataclass(slots=True)
class DLOSim2SimConfig:
    device: str = "cpu"
    output_dir: str = "artifacts/sim2sim_dlo"
    num_segments: int = 8
    segment_length: float = 0.08
    rope_radius: float = 0.01
    gravity: float = 0.0
    solver_iterations: int = 6
    frame_dt: float = 1.0 / 60.0
    probe_spacing: float = 1.0 / 20.0
    num_frames: int = 10
    num_iters: int = 25
    optimization_schedule: str = "joint"
    stage1_num_iters: int | None = None
    stage2_num_iters: int | None = None
    rollout_mode: str = "sequential"
    params_to_optimize: tuple[str, ...] = ("bend_stiffness", "stretch_stiffness", "yield_bend")
    gt: PhysicalParameters = field(default_factory=PhysicalParameters)
    init: PhysicalParameters = field(
        default_factory=lambda: PhysicalParameters(
            bend_stiffness=0.25,
            stretch_stiffness=18.0,
            twist_stiffness=0.25,
            body_mass=0.03,
            yield_bend=0.16,
            plastic_flow_rate=0.8,
            yield_bend_hardening=0.4,
        )
    )
    drive: DriveConfig = field(default_factory=DriveConfig)
    train_motions: tuple[MotionSpec, ...] = field(default_factory=_default_train_motions)
    validation_motions: tuple[MotionSpec, ...] = field(default_factory=_default_validation_motions)
    endpoint_loss_weight: float = 0.5
    velocity_loss_weight: float = 0.15
    residual_loss_weight: float = 1.0
    bend_loss_weight: float = 0.0
    effective_bend_loss_weight: float = 0.0
    stretch_loss_weight: float = 0.0
    twist_loss_weight: float = 0.0
    plastic_loss_weight: float = 0.0
    plastic_measure_loss_weight: float = 0.0
    lambda_reg: float = 0.0
    grad_check_relative_eps: float = 1.0e-2
    grad_check_rel_tol: float = 1.0e-1
    optimization_grad_source: str = "finite_difference"
    optimizer_grad_clip: float = 1.0e3
    num_restarts: int = 1
    init_perturb_scale: float = 0.0
    init_perturb_mode: str = "relative"
    seed: int = 0
    save_plots: bool = True
    save_rollouts: bool = True

    @property
    def trajectory_length(self) -> int:
        return self.num_frames


def _default_learning_rates() -> dict[str, float]:
    return {name: float(value) for name, value in PARAMETER_LR_DEFAULTS.items()}


def _synchronize_fixed_parameters(
    config: DLOSim2SimConfig,
    *,
    init_overrides: set[str] | None = None,
) -> None:
    """Keep non-optimized parameters fixed unless the user explicitly overrides them.

    For the current identification workflow this primarily keeps ``body_mass`` fixed
    to the ground-truth / measured value when it is not part of the optimization
    variable set, while still allowing explicit manual fixed values through
    ``init_*`` overrides.
    """
    init_overrides = set() if init_overrides is None else init_overrides
    optimized = set(config.params_to_optimize)
    for name in PARAMETER_NAMES:
        if name not in optimized and name not in init_overrides:
            config.init.set(name, config.gt.get(name))


def _make_parameter_arrays(
    params: PhysicalParameters,
    device: str,
    requires_grad: bool = True,
) -> dict[str, wp.array]:
    arrays: dict[str, wp.array] = {}
    for name in PARAMETER_NAMES:
        arrays[name] = wp.array([params.get(name)], dtype=wp.float32, device=device, requires_grad=requires_grad)
    return arrays


def _parameter_dict_from_arrays(arrays: dict[str, wp.array]) -> dict[str, float]:
    return {name: float(arrays[name].numpy()[0]) for name in PARAMETER_NAMES}


def _parameters_from_dict(values: dict[str, float]) -> PhysicalParameters:
    return PhysicalParameters(**{name: float(values[name]) for name in PARAMETER_NAMES})


def _parameter_grad_dict(arrays: dict[str, wp.array]) -> dict[str, float]:
    grads: dict[str, float] = {}
    for name, array in arrays.items():
        grad = getattr(array, "grad", None)
        grads[name] = 0.0 if grad is None else float(grad.numpy()[0])
    return grads


def _clip_parameter_value(name: str, value: float) -> float:
    lower, upper = PARAMETER_BOUNDS[name]
    return float(np.clip(value, lower, upper))


def _finite_difference_epsilon(name: str, value: float, rel_eps: float) -> float:
    scale = max(abs(value), PARAMETER_BOUNDS[name][0] * 10.0)
    return float(scale * rel_eps)


def _trajectory_metrics(gt_traj: np.ndarray, pred_traj: np.ndarray) -> dict[str, Any]:
    diff = pred_traj - gt_traj
    per_frame_mse = np.mean(np.sum(diff * diff, axis=-1), axis=-1)
    return {
        "per_frame_mse": per_frame_mse.tolist(),
        "mean_mse": float(np.mean(per_frame_mse)),
        "final_mse": float(per_frame_mse[-1]),
        "tail_final_error": float(np.linalg.norm(diff[-1, -1])),
    }


def _velocity_metrics(gt_traj: np.ndarray, pred_traj: np.ndarray, dt: float) -> dict[str, float]:
    if gt_traj.shape[0] < 2:
        return {"mean_mse": 0.0, "final_mse": 0.0}
    gt_vel = np.diff(gt_traj, axis=0) / dt
    pred_vel = np.diff(pred_traj, axis=0) / dt
    diff = pred_vel - gt_vel
    per_frame_mse = np.mean(np.sum(diff * diff, axis=-1), axis=-1)
    return {
        "mean_mse": float(np.mean(per_frame_mse)),
        "final_mse": float(per_frame_mse[-1]),
    }


def _stretch_metrics(gt_traj: np.ndarray, pred_traj: np.ndarray) -> dict[str, float]:
    gt_span_x = gt_traj[:, -1, 0] - gt_traj[:, 0, 0]
    pred_span_x = pred_traj[:, -1, 0] - pred_traj[:, 0, 0]
    diff = pred_span_x - gt_span_x
    return {
        "mean_mse": float(np.mean(diff * diff)),
        "final_mse": float(diff[-1] * diff[-1]),
    }


def _bend_metrics(gt_traj: np.ndarray, pred_traj: np.ndarray) -> dict[str, float]:
    if gt_traj.shape[1] < 3:
        return {"mean_mse": 0.0, "final_mse": 0.0}
    gt_curvature = gt_traj[:, 2:] - 2.0 * gt_traj[:, 1:-1] + gt_traj[:, :-2]
    pred_curvature = pred_traj[:, 2:] - 2.0 * pred_traj[:, 1:-1] + pred_traj[:, :-2]
    diff = pred_curvature - gt_curvature
    per_frame_mse = np.mean(np.sum(diff * diff, axis=-1), axis=-1)
    return {
        "mean_mse": float(np.mean(per_frame_mse)),
        "final_mse": float(per_frame_mse[-1]),
    }


def _effective_bend_metrics(gt_effective: np.ndarray, pred_effective: np.ndarray) -> dict[str, float]:
    if gt_effective.size == 0 or pred_effective.size == 0:
        return {"mean_mse": 0.0, "final_mse": 0.0}
    gt_bend = gt_effective[:, :2]
    pred_bend = pred_effective[:, :2]
    diff = pred_bend - gt_bend
    per_joint = np.sum(diff * diff, axis=-1)
    return {
        "mean_mse": float(np.mean(per_joint)),
        "final_mse": float(np.mean(per_joint)),
    }


def _twist_metrics(gt_effective: np.ndarray, pred_effective: np.ndarray) -> dict[str, float]:
    if gt_effective.size == 0 or pred_effective.size == 0:
        return {"mean_mse": 0.0, "final_mse": 0.0}
    diff = pred_effective[:, 2] - gt_effective[:, 2]
    mse = float(np.mean(diff * diff))
    return {
        "mean_mse": mse,
        "final_mse": mse,
    }


def _plastic_curvature_metrics(gt_plastic: np.ndarray, pred_plastic: np.ndarray) -> dict[str, float]:
    if gt_plastic.size == 0 or pred_plastic.size == 0:
        return {"mean_mse": 0.0, "final_mse": 0.0}
    gt_bend = gt_plastic[:, :2]
    pred_bend = pred_plastic[:, :2]
    diff = pred_bend - gt_bend
    per_joint = np.sum(diff * diff, axis=-1)
    return {
        "mean_mse": float(np.mean(per_joint)),
        "final_mse": float(np.mean(per_joint)),
    }


def _plastic_measure_metrics(gt_measure: np.ndarray, pred_measure: np.ndarray) -> dict[str, float]:
    if gt_measure.size == 0 or pred_measure.size == 0:
        return {"mean_mse": 0.0, "final_mse": 0.0}
    diff = pred_measure - gt_measure
    per_joint = diff * diff
    return {
        "mean_mse": float(np.mean(per_joint)),
        "final_mse": float(np.mean(per_joint)),
    }


def _motion_residual_start_index(config: DLOSim2SimConfig, motion: MotionSpec) -> int | None:
    if motion.residual_start_ratio is None:
        return None
    if config.num_frames <= 1:
        return 0
    index = int(round((config.num_frames - 1) * motion.residual_start_ratio))
    return int(np.clip(index, 0, config.num_frames - 1))


def _aggregate_scalar_dicts(values: list[dict[str, float]]) -> dict[str, float]:
    if not values:
        return {}
    keys = values[0].keys()
    return {key: float(np.mean([item[key] for item in values])) for key in keys}


def _parameter_error_metrics(gt: PhysicalParameters, estimate: PhysicalParameters) -> dict[str, Any]:
    absolute: dict[str, float] = {}
    relative: dict[str, float] = {}
    for name in PARAMETER_NAMES:
        gt_value = gt.get(name)
        estimate_value = estimate.get(name)
        absolute[name] = abs(estimate_value - gt_value)
        relative[name] = absolute[name] / max(abs(gt_value), 1.0e-8)
    return {"absolute": absolute, "relative": relative}


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _ensure_output_dir(path: str | Path) -> Path:
    output_dir = Path(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _probe_time(config: DLOSim2SimConfig, probe_index: int) -> float:
    return probe_index * config.probe_spacing


class DLOSystem:
    def __init__(self, config: DLOSim2SimConfig, requires_grad: bool):
        self.config = config
        self.device = config.device
        self.model, self.rope_body_ids, self.rope_joint_ids = self._build_model(requires_grad=requires_grad)
        self.observed_body_ids = self.rope_body_ids[1:]
        self.observed_body_ids_wp = wp.array(self.observed_body_ids, dtype=wp.int32, device=self.device)
        self.all_body_ids_wp = wp.array(self.rope_body_ids, dtype=wp.int32, device=self.device)
        self.root_body_id = int(self.rope_body_ids[0])
        self.base_position = self.model.body_q.numpy()[self.root_body_id, :3].astype(np.float32)
        self.solver = newton.solvers.SolverVBD(
            self.model,
            iterations=self.config.solver_iterations,
            rigid_enable_yield_plasticity=True,
        )

    def _build_model(self, requires_grad: bool) -> tuple[newton.Model, list[int], list[int]]:
        builder = newton.ModelBuilder(gravity=self.config.gravity)
        newton.solvers.SolverVBD.register_custom_attributes(builder)

        points, quats = newton.utils.create_straight_cable_points_and_quaternions(
            start=wp.vec3(0.0, 0.0, 0.0),
            direction=wp.vec3(1.0, 0.0, 0.0),
            length=self.config.num_segments * self.config.segment_length,
            num_segments=self.config.num_segments,
        )
        rod_bodies, rod_joints = builder.add_rod(
            positions=points,
            quaternions=quats,
            radius=self.config.rope_radius,
            stretch_stiffness=self.config.gt.stretch_stiffness,
            stretch_damping=0.0,
            bend_stiffness=self.config.gt.bend_stiffness,
            bend_damping=0.0,
            twist_stiffness=self.config.gt.twist_stiffness,
            yield_bend=self.config.gt.yield_bend,
            plastic_flow_rate=self.config.gt.plastic_flow_rate,
            yield_bend_hardening=self.config.gt.yield_bend_hardening,
            wrap_in_articulation=True,
            label="sim2sim_rope",
        )
        for body_id in rod_bodies:
            builder.body_mass[body_id] = self.config.gt.body_mass
        builder.body_flags[rod_bodies[0]] = int(newton.BodyFlags.KINEMATIC)
        builder.color()

        model = builder.finalize(device=self.device, requires_grad=requires_grad)
        model.set_gravity((0.0, 0.0, self.config.gravity))
        return model, rod_bodies, rod_joints

    def reset_solver_history(self) -> None:
        if hasattr(self.solver, "body_q_prev") and hasattr(self.solver, "body_q_joint_rest"):
            self.solver.body_q_prev.assign(self.solver.body_q_joint_rest)
        if hasattr(self.solver, "joint_penalty_k"):
            self.solver.joint_penalty_k.zero_()
        for attr in (
            "joint_sigma_prev",
            "joint_kappa_prev",
            "joint_dkappa_prev",
            "joint_sigma_start",
            "joint_C_fric",
            "joint_kappa_plastic_prev",
            "joint_kappa_plastic_next",
            "joint_bending_plastic_measure_prev",
            "joint_bending_plastic_measure_next",
            "joint_bending_plastic_measure_bend1_prev",
            "joint_bending_plastic_measure_bend1_next",
            "joint_bending_plastic_measure_bend2_prev",
            "joint_bending_plastic_measure_bend2_next",
            "joint_kappa_elastic_effective",
        ):
            if hasattr(self.solver, attr):
                getattr(self.solver, attr).zero_()

    def _apply_drive_pose(self, state: newton.State, motion: MotionSpec, frame_index: int) -> None:
        drive = self.config.drive
        t = _probe_time(self.config, frame_index)
        phase = 0.0 if self.config.num_frames <= 1 else frame_index / float(self.config.num_frames - 1)
        dx = 0.0
        dy = 0.0
        dz = 0.0
        rot_x = 0.0
        rot_z = 0.0
        rot_y = 0.0

        if motion.drive_type == "bend_small":
            hold_ratio = min(max(drive.bend_small_hold_ratio, 0.0), 0.95)
            if hold_ratio > 0.0:
                edge_ratio = 0.5 * (1.0 - hold_ratio)
                release_start = edge_ratio + hold_ratio
                if phase < edge_ratio:
                    envelope = phase / max(edge_ratio, 1.0e-6)
                elif phase < release_start:
                    envelope = 1.0
                else:
                    envelope = max(0.0, 1.0 - (phase - release_start) / max(1.0 - release_start, 1.0e-6))
            else:
                envelope = math.sin(math.pi * phase)
            dy = drive.bend_small_y * envelope
            rot_z = drive.bend_small_rot_z * envelope
            dz = drive.bend_small_z * envelope if hold_ratio > 0.0 else drive.bend_small_z * math.sin(2.0 * math.pi * t)
        elif motion.drive_type == "twist_small":
            hold_ratio = min(max(drive.twist_small_hold_ratio, 0.0), 0.95)
            edge_ratio = 0.5 * (1.0 - hold_ratio)
            release_start = edge_ratio + hold_ratio
            if phase < edge_ratio:
                envelope = phase / max(edge_ratio, 1.0e-6)
            elif phase < release_start:
                envelope = 1.0
            else:
                envelope = max(0.0, 1.0 - (phase - release_start) / max(1.0 - release_start, 1.0e-6))
            rot_x = drive.twist_small_rot_x * envelope
        elif motion.drive_type == "stretch_pulse":
            hold_ratio = min(max(drive.stretch_pulse_hold_ratio, 0.0), 0.95)
            edge_ratio = 0.5 * (1.0 - hold_ratio)
            release_start = edge_ratio + hold_ratio
            if phase < edge_ratio:
                envelope = phase / max(edge_ratio, 1.0e-6)
            elif phase < release_start:
                envelope = 1.0
            else:
                envelope = max(0.0, 1.0 - (phase - release_start) / max(1.0 - release_start, 1.0e-6))
            dx = drive.stretch_pulse_x * envelope
            rot_y = drive.stretch_pulse_rot_y * envelope
            dy = drive.stretch_pulse_y * envelope
        elif motion.drive_type == "bend_large_unload":
            load_ratio = min(max(drive.plastic_bend_load_ratio, 1.0e-3), 0.999)
            unload_ratio = 1.0 - load_ratio
            load_phase = min(phase / load_ratio, 1.0)
            unload_phase = max((phase - load_ratio) / unload_ratio, 0.0)
            load = math.sin(math.pi * min(load_phase, 1.0))
            relax = 1.0 - min(unload_phase, 1.0)
            dy = drive.plastic_bend_y * load * relax
            rot_z = drive.plastic_bend_rot_z * load * relax
            dz = 0.18 * drive.plastic_bend_y * load * relax
        elif motion.drive_type == "bend_cycle":
            active_ratio = min(max(drive.plastic_cycle_active_ratio, 1.0e-3), 0.999)
            relax_ratio = 1.0 - active_ratio
            active_phase = min(phase / active_ratio, 1.0)
            relax = 1.0 if phase < active_ratio else max(0.0, 1.0 - (phase - active_ratio) / relax_ratio)
            dy = drive.plastic_cycle_y * math.sin(4.0 * math.pi * active_phase) * relax
            rot_z = drive.plastic_cycle_rot_z * math.sin(4.0 * math.pi * active_phase + 0.4) * relax
            dz = 0.12 * drive.plastic_cycle_y * math.sin(2.0 * math.pi * active_phase) * relax
        elif motion.drive_type == "hardening_cycle":
            active_ratio = min(max(drive.hardening_cycle_active_ratio, 1.0e-3), 0.999)
            relax_ratio = 1.0 - active_ratio
            active_phase = min(phase / active_ratio, 1.0)
            relax = 1.0 if phase < active_ratio else max(0.0, 1.0 - (phase - active_ratio) / relax_ratio)
            cycle_phase = 2.0 * math.pi * max(drive.hardening_cycle_cycles, 1) * active_phase
            dy = drive.hardening_cycle_y * math.sin(cycle_phase) * relax
            rot_z = drive.hardening_cycle_rot_z * math.sin(cycle_phase + 0.4) * relax
            dz = 0.10 * drive.hardening_cycle_y * math.sin(0.5 * cycle_phase) * relax
        elif motion.drive_type == "mixed_bend_stretch":
            dx = drive.mixed_x * math.sin(2.0 * math.pi * phase)
            dy = drive.mixed_y * math.sin(3.0 * math.pi * phase)
            dz = drive.mixed_z * math.sin(2.0 * math.pi * phase + 0.3)
            rot_z = drive.mixed_rot_z * math.sin(2.0 * math.pi * phase + 0.15)
            rot_y = drive.mixed_rot_y * math.sin(4.0 * math.pi * phase)
        elif motion.drive_type == "long_cycle_validation":
            envelope = math.sin(math.pi * phase)
            dx = 0.8 * drive.mixed_x * math.sin(3.0 * math.pi * phase)
            dy = 1.1 * drive.mixed_y * math.sin(5.0 * math.pi * phase) * envelope
            dz = 0.8 * drive.mixed_z * math.sin(4.0 * math.pi * phase)
            rot_z = 0.9 * drive.plastic_cycle_rot_z * math.sin(5.0 * math.pi * phase + 0.2) * envelope
            rot_y = 0.9 * drive.mixed_rot_y * math.sin(3.0 * math.pi * phase + 0.25)
        else:
            raise ValueError(f"Unsupported drive_type: {motion.drive_type}")

        q_x = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), rot_x)
        q_z = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), rot_z)
        q_y = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), rot_y)
        pose = wp.transform(
            wp.vec3(
                float(self.base_position[0] + dx),
                float(self.base_position[1] + dy),
                float(self.base_position[2] + dz),
            ),
            wp.mul(wp.mul(q_x, q_z), q_y),
        )
        wp.launch(
            _set_kinematic_body_pose,
            dim=1,
            inputs=[wp.int32(self.root_body_id), pose, state.body_q, state.body_qd],
            device=self.device,
        )

    def _apply_physical_parameters(self, params: PhysicalParameters) -> None:
        arrays = _make_parameter_arrays(params, device=self.device, requires_grad=False)
        self._apply_parameter_arrays(arrays)

    def _apply_parameter_arrays(self, param_arrays: dict[str, wp.array]) -> None:
        wp.launch(
            _apply_uniform_cable_parameters,
            dim=self.model.joint_count,
            inputs=[
                self.model.joint_type,
                self.model.joint_qd_start,
                self.solver.joint_constraint_start,
                param_arrays["stretch_stiffness"],
                param_arrays["bend_stiffness"],
                param_arrays["twist_stiffness"],
                param_arrays["yield_bend"],
                param_arrays["plastic_flow_rate"],
                param_arrays["yield_bend_hardening"],
                float(self.config.segment_length),
                self.model.joint_target_ke,
                self.solver.joint_yield_bend,
                self.solver.joint_plastic_flow_rate,
                self.solver.joint_yield_bend_hardening,
                self.solver.joint_penalty_k,
                self.solver.joint_penalty_k_min,
                self.solver.joint_penalty_k_max,
                self.solver.joint_penalty_kd,
            ],
            device=self.device,
        )
        wp.launch(
            _apply_uniform_body_mass_and_inertia,
            dim=len(self.rope_body_ids),
            inputs=[
                self.all_body_ids_wp,
                self.model.body_flags,
                int(newton.BodyFlags.KINEMATIC),
                param_arrays["body_mass"],
                float(self.config.rope_radius),
                float(self.config.segment_length),
                self.model.body_mass,
                self.model.body_inertia,
                self.model.body_inv_inertia,
                self.solver.body_inv_mass_effective,
                self.solver.body_inv_inertia_effective,
            ],
            device=self.device,
        )

    def _prepare_probe_states(self) -> tuple[newton.State, newton.State, newton.Control]:
        state0 = self.model.state(requires_grad=self.model.requires_grad)
        state1 = self.model.state(requires_grad=self.model.requires_grad)
        control = self.model.control(requires_grad=False)
        return state0, state1, control

    def _rollout_independent_probes(self, params: PhysicalParameters, motion: MotionSpec) -> dict[str, Any]:
        trajectory = np.zeros(
            (self.config.trajectory_length, len(self.observed_body_ids), 3),
            dtype=np.float32,
        )

        for frame in range(self.config.num_frames):
            self.reset_solver_history()
            self._apply_physical_parameters(params)
            state0, state1, control = self._prepare_probe_states()
            self._apply_drive_pose(state0, motion, frame)
            self.solver.step(state0, state1, control, None, self.config.frame_dt)
            trajectory[frame] = state1.body_q.numpy()[self.observed_body_ids, :3]

        result = {
            "trajectory": trajectory,
            "final_plastic_curvature": self.solver.joint_kappa_plastic_prev.numpy().copy(),
            "final_effective_curvature": self.solver.joint_kappa_elastic_effective.numpy().copy(),
        }
        return result

    def _rollout_sequential(self, params: PhysicalParameters, motion: MotionSpec) -> dict[str, Any]:
        trajectory = np.zeros(
            (self.config.trajectory_length, len(self.observed_body_ids), 3),
            dtype=np.float32,
        )

        self.reset_solver_history()
        self._apply_physical_parameters(params)
        state_in, state_out, control = self._prepare_probe_states()

        for frame in range(self.config.num_frames):
            self._apply_drive_pose(state_in, motion, frame)
            self.solver.step(state_in, state_out, control, None, self.config.frame_dt)
            trajectory[frame] = state_out.body_q.numpy()[self.observed_body_ids, :3]
            state_in, state_out = state_out, state_in

        return {
            "trajectory": trajectory,
            "final_plastic_curvature": self.solver.joint_kappa_plastic_prev.numpy().copy(),
            "final_effective_curvature": self.solver.joint_kappa_elastic_effective.numpy().copy(),
            "final_plastic_measure": self.solver.joint_bending_plastic_measure_prev.numpy().copy(),
        }

    def rollout_trajectory(self, params: PhysicalParameters, motion: MotionSpec) -> dict[str, Any]:
        if self.config.rollout_mode == "independent_probes":
            return self._rollout_independent_probes(params, motion)
        if self.config.rollout_mode == "sequential":
            return self._rollout_sequential(params, motion)
        raise ValueError(f"Unsupported rollout_mode: {self.config.rollout_mode}")

    def rollout_dataset(self, params: PhysicalParameters, motions: tuple[MotionSpec, ...]) -> dict[str, dict[str, Any]]:
        return {motion.name: self.rollout_trajectory(params, motion) for motion in motions}


def differentiable_probe_bank_loss(
    probe_systems: list[DLOSystem],
    gt_trajectory: wp.array,
    param_arrays: dict[str, wp.array],
    config: DLOSim2SimConfig,
    reg_target: PhysicalParameters | None,
) -> dict[str, wp.array]:
    device = probe_systems[0].device
    motion = config.train_motions[0]
    state_loss = wp.zeros(1, dtype=wp.float32, device=device, requires_grad=True)
    endpoint_loss = wp.zeros(1, dtype=wp.float32, device=device, requires_grad=True)
    reg_loss = wp.zeros(1, dtype=wp.float32, device=device, requires_grad=True)
    total_loss = wp.zeros(1, dtype=wp.float32, device=device, requires_grad=True)

    body_count = len(probe_systems[0].observed_body_ids)
    state_norm = 1.0 / max(config.num_frames * body_count, 1)
    endpoint_norm = 1.0 / max(config.num_frames, 1)

    for frame_index, system in enumerate(probe_systems):
        system.reset_solver_history()
        system._apply_parameter_arrays(param_arrays)

        state0, state1, control = system._prepare_probe_states()
        system._apply_drive_pose(state0, motion, frame_index)
        system.solver.step(state0, state1, control, None, config.frame_dt)
        wp.launch(
            _accumulate_position_loss,
            dim=body_count,
            inputs=[
                state1.body_q,
                system.observed_body_ids_wp,
                int(frame_index),
                gt_trajectory,
                int(body_count),
                float(state_norm),
                float(endpoint_norm),
                state_loss,
                endpoint_loss,
            ],
            device=device,
        )

    if reg_target is not None:
        wp.launch(
            _compute_parameter_regularization,
            dim=1,
            inputs=[
                param_arrays["bend_stiffness"],
                param_arrays["stretch_stiffness"],
                param_arrays["twist_stiffness"],
                param_arrays["body_mass"],
                param_arrays["yield_bend"],
                param_arrays["plastic_flow_rate"],
                param_arrays["yield_bend_hardening"],
                float(reg_target.bend_stiffness),
                float(reg_target.stretch_stiffness),
                float(reg_target.twist_stiffness),
                float(reg_target.body_mass),
                float(reg_target.yield_bend),
                float(reg_target.plastic_flow_rate),
                float(reg_target.yield_bend_hardening),
                reg_loss,
            ],
            device=device,
        )

    wp.launch(
        _combine_scalar_losses,
        dim=1,
        inputs=[
            state_loss,
            endpoint_loss,
            reg_loss,
            float(config.endpoint_loss_weight),
            float(config.lambda_reg),
            total_loss,
        ],
        device=device,
    )
    return {
        "total_loss": total_loss,
        "state_loss": state_loss,
        "endpoint_loss": endpoint_loss,
        "reg_loss": reg_loss,
    }

def _project_parameters_in_place(param_arrays: dict[str, wp.array]) -> None:
    for name, array in param_arrays.items():
        value = _clip_parameter_value(name, float(array.numpy()[0]))
        array.assign(np.array([value], dtype=np.float32))


def _compute_total_gradient_norm(gradients: dict[str, float], params_to_optimize: tuple[str, ...]) -> float:
    return float(math.sqrt(sum(float(gradients[name]) ** 2 for name in params_to_optimize)))


def _compute_identifiability_hints(
    parameter_errors: dict[str, Any],
    params_to_optimize: tuple[str, ...],
) -> list[str]:
    hints: list[str] = []
    rel_errors = parameter_errors["relative"]
    for name in params_to_optimize:
        rel_error = rel_errors[name]
        if rel_error > 0.25:
            hints.append(
                f"{name} final relative error is {rel_error:.2%}; under the current excitation it appears weakly recoverable or strongly coupled."
            )
    if not hints:
        hints.append("No obvious identifiability failure detected in the optimized parameter subset.")
    return hints


def _motion_loss_dict_from_trajectory(
    config: DLOSim2SimConfig,
    motion: MotionSpec,
    gt_trajectory: np.ndarray,
    pred_trajectory: np.ndarray,
    gt_plastic_curvature: np.ndarray,
    pred_plastic_curvature: np.ndarray,
    gt_effective_curvature: np.ndarray,
    pred_effective_curvature: np.ndarray,
    gt_plastic_measure: np.ndarray,
    pred_plastic_measure: np.ndarray,
) -> dict[str, float]:
    diff = pred_trajectory - gt_trajectory
    state_loss = float(np.mean(np.sum(diff * diff, axis=-1)))
    endpoint_loss = float(np.mean(np.sum(diff[:, -1] * diff[:, -1], axis=-1)))
    velocity_loss = _velocity_metrics(gt_trajectory, pred_trajectory, config.frame_dt)["mean_mse"]
    bend_loss = _bend_metrics(gt_trajectory, pred_trajectory)["mean_mse"]
    effective_bend_loss = _effective_bend_metrics(gt_effective_curvature, pred_effective_curvature)["mean_mse"]
    stretch_loss = _stretch_metrics(gt_trajectory, pred_trajectory)["mean_mse"]
    twist_loss = _twist_metrics(gt_effective_curvature, pred_effective_curvature)["mean_mse"]
    plastic_loss = _plastic_curvature_metrics(gt_plastic_curvature, pred_plastic_curvature)["mean_mse"]
    plastic_measure_loss = _plastic_measure_metrics(gt_plastic_measure, pred_plastic_measure)["mean_mse"]
    residual_loss = 0.0
    residual_start = _motion_residual_start_index(config, motion)
    if residual_start is not None and residual_start < pred_trajectory.shape[0]:
        residual_diff = pred_trajectory[residual_start:] - gt_trajectory[residual_start:]
        residual_loss = float(np.mean(np.sum(residual_diff * residual_diff, axis=-1)))
    total_loss = (
        state_loss
        + config.endpoint_loss_weight * endpoint_loss
        + config.velocity_loss_weight * velocity_loss
        + config.residual_loss_weight * residual_loss
        + config.bend_loss_weight * bend_loss
        + config.effective_bend_loss_weight * effective_bend_loss
        + config.stretch_loss_weight * stretch_loss
        + config.twist_loss_weight * twist_loss
        + config.plastic_loss_weight * plastic_loss
        + config.plastic_measure_loss_weight * plastic_measure_loss
    )
    return {
        "total_loss": float(total_loss),
        "state_loss": float(state_loss),
        "endpoint_loss": float(endpoint_loss),
        "velocity_loss": float(velocity_loss),
        "bend_loss": float(bend_loss),
        "effective_bend_loss": float(effective_bend_loss),
        "stretch_loss": float(stretch_loss),
        "twist_loss": float(twist_loss),
        "plastic_loss": float(plastic_loss),
        "plastic_measure_loss": float(plastic_measure_loss),
        "residual_loss": float(residual_loss),
    }


def _dataset_rollout_metrics(
    config: DLOSim2SimConfig,
    gt_dataset: dict[str, dict[str, Any]],
    pred_rollouts: dict[str, dict[str, Any]],
    params: PhysicalParameters,
    reg_target: PhysicalParameters | None,
) -> dict[str, Any]:
    loss_entries: list[dict[str, float]] = []
    trajectory_entries: list[dict[str, float]] = []
    motion_metrics: dict[str, Any] = {}
    motion_losses: dict[str, dict[str, float]] = {}

    for motion_name, gt_entry in gt_dataset.items():
        motion = gt_entry["motion"]
        gt_trajectory = gt_entry["trajectory"]
        pred_trajectory = pred_rollouts[motion_name]["trajectory"]
        gt_plastic_curvature = gt_entry["final_plastic_curvature"]
        pred_plastic_curvature = pred_rollouts[motion_name]["final_plastic_curvature"]
        gt_effective_curvature = gt_entry["final_effective_curvature"]
        pred_effective_curvature = pred_rollouts[motion_name]["final_effective_curvature"]
        gt_plastic_measure = gt_entry["final_plastic_measure"]
        pred_plastic_measure = pred_rollouts[motion_name]["final_plastic_measure"]
        motion_loss = _motion_loss_dict_from_trajectory(
            config,
            motion,
            gt_trajectory,
            pred_trajectory,
            gt_plastic_curvature,
            pred_plastic_curvature,
            gt_effective_curvature,
            pred_effective_curvature,
            gt_plastic_measure,
            pred_plastic_measure,
        )
        traj_metrics = _trajectory_metrics(gt_trajectory, pred_trajectory)
        vel_metrics = _velocity_metrics(gt_trajectory, pred_trajectory, config.frame_dt)
        bend_metrics = _bend_metrics(gt_trajectory, pred_trajectory)
        effective_bend_metrics = _effective_bend_metrics(gt_effective_curvature, pred_effective_curvature)
        stretch_metrics = _stretch_metrics(gt_trajectory, pred_trajectory)
        twist_metrics = _twist_metrics(gt_effective_curvature, pred_effective_curvature)
        plastic_metrics = _plastic_curvature_metrics(gt_plastic_curvature, pred_plastic_curvature)
        plastic_measure_metrics = _plastic_measure_metrics(gt_plastic_measure, pred_plastic_measure)
        residual_start = _motion_residual_start_index(config, motion)
        residual_mse = 0.0
        if residual_start is not None and residual_start < pred_trajectory.shape[0]:
            residual_diff = pred_trajectory[residual_start:] - gt_trajectory[residual_start:]
            residual_mse = float(np.mean(np.sum(residual_diff * residual_diff, axis=-1)))

        motion_losses[motion_name] = motion_loss
        motion_metrics[motion_name] = {
            **traj_metrics,
            "velocity_mean_mse": vel_metrics["mean_mse"],
            "velocity_final_mse": vel_metrics["final_mse"],
            "bend_mean_mse": bend_metrics["mean_mse"],
            "bend_final_mse": bend_metrics["final_mse"],
            "effective_bend_mean_mse": effective_bend_metrics["mean_mse"],
            "effective_bend_final_mse": effective_bend_metrics["final_mse"],
            "stretch_mean_mse": stretch_metrics["mean_mse"],
            "stretch_final_mse": stretch_metrics["final_mse"],
            "twist_mean_mse": twist_metrics["mean_mse"],
            "twist_final_mse": twist_metrics["final_mse"],
            "plastic_mean_mse": plastic_metrics["mean_mse"],
            "plastic_final_mse": plastic_metrics["final_mse"],
            "plastic_measure_mean_mse": plastic_measure_metrics["mean_mse"],
            "plastic_measure_final_mse": plastic_measure_metrics["final_mse"],
            "residual_mse": residual_mse,
            "residual_start_frame": residual_start,
        }
        loss_entries.append(motion_loss)
        trajectory_entries.append(
            {
                "mean_mse": traj_metrics["mean_mse"],
                "final_mse": traj_metrics["final_mse"],
                "tail_final_error": traj_metrics["tail_final_error"],
                "velocity_mean_mse": vel_metrics["mean_mse"],
                "bend_mean_mse": bend_metrics["mean_mse"],
                "effective_bend_mean_mse": effective_bend_metrics["mean_mse"],
                "stretch_mean_mse": stretch_metrics["mean_mse"],
                "twist_mean_mse": twist_metrics["mean_mse"],
                "plastic_mean_mse": plastic_metrics["mean_mse"],
                "plastic_measure_mean_mse": plastic_measure_metrics["mean_mse"],
                "residual_mse": residual_mse,
            }
        )

    aggregate_loss = _aggregate_scalar_dicts(loss_entries)
    aggregate_trajectory = _aggregate_scalar_dicts(trajectory_entries)
    reg_loss = 0.0
    if reg_target is not None:
        reg_loss = 0.25 * sum((params.get(name) - reg_target.get(name)) ** 2 for name in PARAMETER_NAMES)
        aggregate_loss["total_loss"] = float(aggregate_loss["total_loss"] + config.lambda_reg * reg_loss)
    aggregate_loss["reg_loss"] = float(reg_loss)

    return {
        "aggregate_loss": aggregate_loss,
        "aggregate_trajectory_metrics": aggregate_trajectory,
        "motion_losses": motion_losses,
        "motion_metrics": motion_metrics,
    }


def _init_adam_state(params_to_optimize: tuple[str, ...]) -> dict[str, dict[str, float]]:
    return {name: {"m": 0.0, "v": 0.0, "t": 0} for name in params_to_optimize}


def _finite_difference_parameter_grads(
    system: DLOSystem,
    gt_dataset: dict[str, dict[str, Any]],
    params: PhysicalParameters,
    params_to_optimize: tuple[str, ...],
    reg_target: PhysicalParameters | None,
    rel_eps: float,
) -> dict[str, float]:
    grads = {name: 0.0 for name in PARAMETER_NAMES}
    for name in params_to_optimize:
        center = params.get(name)
        eps = _finite_difference_epsilon(name, center, rel_eps)
        plus_params = params.copy()
        minus_params = params.copy()
        plus_params.set(name, _clip_parameter_value(name, center + eps))
        minus_params.set(name, _clip_parameter_value(name, center - eps))
        denom = plus_params.get(name) - minus_params.get(name)
        if abs(denom) < 1.0e-12:
            grads[name] = 0.0
            continue
        plus_loss = evaluate_loss(system, gt_dataset, plus_params, reg_target)["aggregate_loss"]["total_loss"]
        minus_loss = evaluate_loss(system, gt_dataset, minus_params, reg_target)["aggregate_loss"]["total_loss"]
        grads[name] = float((plus_loss - minus_loss) / denom)
    return grads


def _adam_step_in_place(
    param_arrays: dict[str, wp.array],
    gradients: dict[str, float],
    params_to_optimize: tuple[str, ...],
    learning_rates: dict[str, float],
    adam_state: dict[str, dict[str, float]],
    grad_clip: float,
) -> None:
    beta1 = 0.9
    beta2 = 0.999
    eps = 1.0e-8
    for name in params_to_optimize:
        state = adam_state[name]
        grad = float(np.clip(gradients[name], -grad_clip, grad_clip))
        state["t"] += 1
        state["m"] = beta1 * state["m"] + (1.0 - beta1) * grad
        state["v"] = beta2 * state["v"] + (1.0 - beta2) * grad * grad
        m_hat = state["m"] / (1.0 - beta1**state["t"])
        v_hat = state["v"] / (1.0 - beta2**state["t"])
        value = float(param_arrays[name].numpy()[0]) - float(learning_rates[name]) * m_hat / (math.sqrt(v_hat) + eps)
        value = _clip_parameter_value(name, value)
        param_arrays[name].assign(np.array([value], dtype=np.float32))


def finite_difference_gradient_check(
    probe_systems: list[DLOSystem],
    forward_system: DLOSystem,
    gt_dataset: dict[str, dict[str, Any]],
    param_arrays: dict[str, wp.array],
    params_to_check: tuple[str, ...],
    reg_target: PhysicalParameters | None,
) -> dict[str, Any]:
    base_params = _parameters_from_dict(_parameter_dict_from_arrays(param_arrays))
    results: dict[str, Any] = {}
    for name in params_to_check:
        center = base_params.get(name)
        eps = _finite_difference_epsilon(name, center, forward_system.config.grad_check_relative_eps)
        plus_params = base_params.copy()
        minus_params = base_params.copy()
        plus_params.set(name, _clip_parameter_value(name, center + eps))
        minus_params.set(name, _clip_parameter_value(name, center - eps))

        plus_loss = evaluate_loss(forward_system, gt_dataset, plus_params, reg_target)["aggregate_loss"]["total_loss"]
        minus_loss = evaluate_loss(forward_system, gt_dataset, minus_params, reg_target)["aggregate_loss"]["total_loss"]
        fd_grad = (plus_loss - minus_loss) / (plus_params.get(name) - minus_params.get(name))
        results[name] = {
            "analytic": None,
            "finite_difference": float(fd_grad),
            "relative_error": None,
            "passed": None,
            "note": "Paper-style multi-motion experiment uses finite-difference gradient checking.",
        }
    return results


def evaluate_loss(
    system: DLOSystem,
    gt_dataset: dict[str, dict[str, Any]],
    params: PhysicalParameters,
    reg_target: PhysicalParameters | None,
) -> dict[str, Any]:
    pred_rollouts = system.rollout_dataset(params, tuple(entry["motion"] for entry in gt_dataset.values()))
    return _dataset_rollout_metrics(system.config, gt_dataset, pred_rollouts, params, reg_target)


def _build_ground_truth_dataset(
    system: DLOSystem,
    params: PhysicalParameters,
    motions: tuple[MotionSpec, ...],
) -> dict[str, dict[str, Any]]:
    rollouts = system.rollout_dataset(params, motions)
    dataset: dict[str, dict[str, Any]] = {}
    for motion in motions:
        rollout = rollouts[motion.name]
        dataset[motion.name] = {
            "motion": motion,
            "trajectory": rollout["trajectory"],
            "final_plastic_curvature": rollout["final_plastic_curvature"],
            "final_effective_curvature": rollout["final_effective_curvature"],
            "final_plastic_measure": rollout["final_plastic_measure"],
        }
    return dataset


def _resolve_staged_iteration_counts(config: DLOSim2SimConfig) -> tuple[int, int]:
    if config.stage1_num_iters is not None and config.stage2_num_iters is not None:
        return int(max(1, config.stage1_num_iters)), int(max(1, config.stage2_num_iters))

    if config.num_iters <= 1:
        return 1, 1

    if config.stage1_num_iters is not None:
        stage1 = int(max(1, config.stage1_num_iters))
        stage2 = int(max(1, config.num_iters - stage1))
        return stage1, stage2

    if config.stage2_num_iters is not None:
        stage2 = int(max(1, config.stage2_num_iters))
        stage1 = int(max(1, config.num_iters - stage2))
        return stage1, stage2

    stage1 = int(max(1, math.ceil(config.num_iters * 0.6)))
    stage1 = min(stage1, config.num_iters - 1)
    stage2 = max(1, config.num_iters - stage1)
    return stage1, stage2


def _resolve_staged_parameter_sets(config: DLOSim2SimConfig) -> tuple[tuple[str, ...], tuple[str, ...]]:
    stage2_params = tuple(config.params_to_optimize)
    plastic_params = {"yield_bend", "plastic_flow_rate", "yield_bend_hardening"}
    if plastic_params.isdisjoint(stage2_params):
        return stage2_params, stage2_params

    stage1_params = tuple(name for name in stage2_params if name not in plastic_params)
    if not stage1_params:
        return stage2_params, stage2_params
    return stage1_params, stage2_params


def _make_stage_config(
    base_config: DLOSim2SimConfig,
    *,
    params_to_optimize: tuple[str, ...],
    num_iters: int,
    init_params: PhysicalParameters,
) -> DLOSim2SimConfig:
    stage_config = copy.deepcopy(base_config)
    stage_config.params_to_optimize = params_to_optimize
    stage_config.num_iters = int(max(1, num_iters))
    stage_config.init = init_params.copy()
    return stage_config


def run_single_restart(
    config: DLOSim2SimConfig,
    train_gt_dataset: dict[str, dict[str, Any]],
    validation_gt_dataset: dict[str, dict[str, Any]],
    restart_index: int = 0,
    output_dir: str | Path | None = None,
    learning_rates: dict[str, float] | None = None,
) -> dict[str, Any]:
    learning_rates = _default_learning_rates() if learning_rates is None else learning_rates
    rng = np.random.default_rng(config.seed + restart_index)
    init_params = config.init.copy()
    if config.init_perturb_scale > 0.0:
        for name in config.params_to_optimize:
            value = init_params.get(name)
            noise = rng.normal()
            if config.init_perturb_mode == "absolute":
                value = value + config.init_perturb_scale * noise
            else:
                value = value * (1.0 + config.init_perturb_scale * noise)
            init_params.set(name, _clip_parameter_value(name, value))

    if config.optimization_grad_source == "autodiff":
        raise ValueError(
            "The paper-style multi-motion sim-to-sim experiment currently optimizes with finite differences only. "
            "Use --gradient-source finite_difference."
        )

    forward_system = DLOSystem(config, requires_grad=False)
    probe_systems: list[DLOSystem] = []
    initial_train_rollouts = forward_system.rollout_dataset(init_params, config.train_motions)
    initial_validation_rollouts = forward_system.rollout_dataset(init_params, config.validation_motions)
    initial_eval = evaluate_loss(
        forward_system,
        train_gt_dataset,
        init_params,
        config.init if config.lambda_reg > 0.0 else None,
    )
    initial_validation_eval = evaluate_loss(forward_system, validation_gt_dataset, init_params, None)

    param_arrays = _make_parameter_arrays(init_params, forward_system.device, requires_grad=True)
    adam_state = _init_adam_state(config.params_to_optimize)

    history: dict[str, Any] = {
        "total_loss": [],
        "state_loss": [],
        "endpoint_loss": [],
        "velocity_loss": [],
        "bend_loss": [],
        "effective_bend_loss": [],
        "stretch_loss": [],
        "twist_loss": [],
        "plastic_loss": [],
        "plastic_measure_loss": [],
        "residual_loss": [],
        "reg_loss": [],
        "validation_total_loss": [],
        "validation_state_loss": [],
        "validation_endpoint_loss": [],
        "validation_velocity_loss": [],
        "validation_bend_loss": [],
        "validation_effective_bend_loss": [],
        "validation_stretch_loss": [],
        "validation_twist_loss": [],
        "validation_plastic_loss": [],
        "validation_plastic_measure_loss": [],
        "validation_residual_loss": [],
        "gradient_norm": [],
        "parameter_values": {name: [] for name in PARAMETER_NAMES},
        "parameter_grads": {name: [] for name in PARAMETER_NAMES},
        "parameter_abs_error": {name: [] for name in PARAMETER_NAMES},
        "parameter_rel_error": {name: [] for name in PARAMETER_NAMES},
    }

    reg_target = config.init if config.lambda_reg > 0.0 else None

    for _iter in range(config.num_iters):
        current_values = _parameter_dict_from_arrays(param_arrays)
        current_params = _parameters_from_dict(current_values)
        current_eval = evaluate_loss(forward_system, train_gt_dataset, current_params, reg_target)
        current_validation_eval = evaluate_loss(forward_system, validation_gt_dataset, current_params, None)
        current_loss = current_eval["aggregate_loss"]
        current_grads = _finite_difference_parameter_grads(
            forward_system,
            train_gt_dataset,
            current_params,
            config.params_to_optimize,
            reg_target,
            config.grad_check_relative_eps,
        )
        current_errors = _parameter_error_metrics(config.gt, current_params)

        history["total_loss"].append(current_loss["total_loss"])
        history["state_loss"].append(current_loss["state_loss"])
        history["endpoint_loss"].append(current_loss["endpoint_loss"])
        history["velocity_loss"].append(current_loss["velocity_loss"])
        history["bend_loss"].append(current_loss["bend_loss"])
        history["effective_bend_loss"].append(current_loss["effective_bend_loss"])
        history["stretch_loss"].append(current_loss["stretch_loss"])
        history["twist_loss"].append(current_loss["twist_loss"])
        history["plastic_loss"].append(current_loss["plastic_loss"])
        history["plastic_measure_loss"].append(current_loss["plastic_measure_loss"])
        history["residual_loss"].append(current_loss["residual_loss"])
        history["reg_loss"].append(current_loss["reg_loss"])
        history["validation_total_loss"].append(current_validation_eval["aggregate_loss"]["total_loss"])
        history["validation_state_loss"].append(current_validation_eval["aggregate_loss"]["state_loss"])
        history["validation_endpoint_loss"].append(current_validation_eval["aggregate_loss"]["endpoint_loss"])
        history["validation_velocity_loss"].append(current_validation_eval["aggregate_loss"]["velocity_loss"])
        history["validation_bend_loss"].append(current_validation_eval["aggregate_loss"]["bend_loss"])
        history["validation_effective_bend_loss"].append(current_validation_eval["aggregate_loss"]["effective_bend_loss"])
        history["validation_stretch_loss"].append(current_validation_eval["aggregate_loss"]["stretch_loss"])
        history["validation_twist_loss"].append(current_validation_eval["aggregate_loss"]["twist_loss"])
        history["validation_plastic_loss"].append(current_validation_eval["aggregate_loss"]["plastic_loss"])
        history["validation_plastic_measure_loss"].append(current_validation_eval["aggregate_loss"]["plastic_measure_loss"])
        history["validation_residual_loss"].append(current_validation_eval["aggregate_loss"]["residual_loss"])
        history["gradient_norm"].append(_compute_total_gradient_norm(current_grads, config.params_to_optimize))
        for name in PARAMETER_NAMES:
            history["parameter_values"][name].append(current_values[name])
            history["parameter_grads"][name].append(current_grads[name])
            history["parameter_abs_error"][name].append(current_errors["absolute"][name])
            history["parameter_rel_error"][name].append(current_errors["relative"][name])

        _adam_step_in_place(
            param_arrays,
            current_grads,
            config.params_to_optimize,
            learning_rates,
            adam_state,
            config.optimizer_grad_clip,
        )
        _project_parameters_in_place(param_arrays)

    final_values = _parameter_dict_from_arrays(param_arrays)
    final_params = _parameters_from_dict(final_values)
    final_train_rollouts = forward_system.rollout_dataset(final_params, config.train_motions)
    final_validation_rollouts = forward_system.rollout_dataset(final_params, config.validation_motions)
    final_train_eval = evaluate_loss(forward_system, train_gt_dataset, final_params, reg_target)
    final_validation_eval = evaluate_loss(forward_system, validation_gt_dataset, final_params, None)
    parameter_errors = _parameter_error_metrics(config.gt, final_params)
    gradient_check = finite_difference_gradient_check(
        probe_systems,
        forward_system,
        train_gt_dataset,
        param_arrays,
        config.params_to_optimize,
        reg_target,
    )
    identifiability_hints = _compute_identifiability_hints(parameter_errors, config.params_to_optimize)

    result = {
        "restart_index": restart_index,
        "config": _config_to_dict(config),
        "gt_parameters": asdict(config.gt),
        "initial_parameters": asdict(init_params),
        "final_parameters": asdict(final_params),
        "train_motion_names": [motion.name for motion in config.train_motions],
        "validation_motion_names": [motion.name for motion in config.validation_motions],
        "initial_loss": initial_eval["aggregate_loss"],
        "initial_validation_loss": initial_validation_eval["aggregate_loss"],
        "final_loss": final_train_eval["aggregate_loss"],
        "final_validation_loss": final_validation_eval["aggregate_loss"],
        "parameter_errors": parameter_errors,
        "trajectory_metrics": final_train_eval["aggregate_trajectory_metrics"],
        "validation_trajectory_metrics": final_validation_eval["aggregate_trajectory_metrics"],
        "train_motion_losses": final_train_eval["motion_losses"],
        "validation_motion_losses": final_validation_eval["motion_losses"],
        "train_motion_metrics": final_train_eval["motion_metrics"],
        "validation_motion_metrics": final_validation_eval["motion_metrics"],
        "gradient_check": gradient_check,
        "identifiability_hints": identifiability_hints,
        "history": history,
        "artifacts": {},
    }

    if output_dir is not None:
        restart_dir = _ensure_output_dir(Path(output_dir) / f"restart_{restart_index:02d}")
        result["artifacts"] = save_experiment_artifacts(
            restart_dir,
            config,
            train_gt_dataset,
            validation_gt_dataset,
            initial_train_rollouts,
            initial_validation_rollouts,
            final_train_rollouts,
            final_validation_rollouts,
            history,
            result,
        )

    return result


def run_staged_single_restart(
    config: DLOSim2SimConfig,
    train_gt_dataset: dict[str, dict[str, Any]],
    validation_gt_dataset: dict[str, dict[str, Any]],
    restart_index: int = 0,
    output_dir: str | Path | None = None,
    learning_rates: dict[str, float] | None = None,
) -> dict[str, Any]:
    stage1_params, stage2_params = _resolve_staged_parameter_sets(config)
    stage1_num_iters, stage2_num_iters = _resolve_staged_iteration_counts(config)

    stage1_config = _make_stage_config(
        config,
        params_to_optimize=stage1_params,
        num_iters=stage1_num_iters,
        init_params=config.init,
    )
    stage1_output = Path(output_dir) / "stage1" if output_dir is not None else None
    stage1_result = run_single_restart(
        stage1_config,
        train_gt_dataset,
        validation_gt_dataset,
        restart_index=restart_index,
        output_dir=stage1_output,
        learning_rates=learning_rates,
    )

    stage2_init = PhysicalParameters(**stage1_result["final_parameters"])
    stage2_config = _make_stage_config(
        config,
        params_to_optimize=stage2_params,
        num_iters=stage2_num_iters,
        init_params=stage2_init,
    )
    stage2_output = Path(output_dir) / "stage2" if output_dir is not None else None
    stage2_result = run_single_restart(
        stage2_config,
        train_gt_dataset,
        validation_gt_dataset,
        restart_index=restart_index,
        output_dir=stage2_output,
        learning_rates=learning_rates,
    )

    combined_result = copy.deepcopy(stage2_result)
    combined_result["config"] = _config_to_dict(config)
    combined_result["initial_parameters"] = asdict(config.init)
    combined_result["stage_results"] = {
        "stage1": stage1_result,
        "stage2": stage2_result,
    }
    combined_result["staged_schedule"] = {
        "stage1_params": list(stage1_params),
        "stage2_params": list(stage2_params),
        "stage1_num_iters": int(stage1_num_iters),
        "stage2_num_iters": int(stage2_num_iters),
    }
    return combined_result


def run_experiment(
    config: DLOSim2SimConfig,
    output_dir: str | Path | None = None,
    learning_rates: dict[str, float] | None = None,
) -> dict[str, Any]:
    _synchronize_fixed_parameters(config)
    gt_system = DLOSystem(config, requires_grad=False)
    train_gt_dataset = _build_ground_truth_dataset(gt_system, config.gt, config.train_motions)
    validation_gt_dataset = _build_ground_truth_dataset(gt_system, config.gt, config.validation_motions)

    if config.optimization_schedule == "joint":
        restarts = [
            run_single_restart(
                config,
                train_gt_dataset,
                validation_gt_dataset,
                restart_index=restart_index,
                output_dir=output_dir,
                learning_rates=learning_rates,
            )
            for restart_index in range(config.num_restarts)
        ]
    elif config.optimization_schedule == "staged_yield":
        restarts = [
            run_staged_single_restart(
                config,
                train_gt_dataset,
                validation_gt_dataset,
                restart_index=restart_index,
                output_dir=output_dir,
                learning_rates=learning_rates,
            )
            for restart_index in range(config.num_restarts)
        ]
    else:
        raise ValueError(f"Unsupported optimization_schedule: {config.optimization_schedule}")
    best_restart = min(restarts, key=lambda item: item["final_loss"]["total_loss"])

    summary = {
        "config": _config_to_dict(config),
        "gt_parameters": asdict(config.gt),
        "train_motion_names": [motion.name for motion in config.train_motions],
        "validation_motion_names": [motion.name for motion in config.validation_motions],
        "restarts": restarts,
        "best_restart_index": int(best_restart["restart_index"]),
        "best_restart": best_restart,
    }
    if output_dir is not None:
        output_path = _ensure_output_dir(output_dir)
        _save_json(output_path / "summary.json", summary)
        if config.save_rollouts:
            gt_payload: dict[str, Any] = {}
            for prefix, dataset in (("train", train_gt_dataset), ("validation", validation_gt_dataset)):
                for motion_name, entry in dataset.items():
                    gt_payload[f"{prefix}_{motion_name}_trajectory"] = entry["trajectory"]
                    gt_payload[f"{prefix}_{motion_name}_plastic"] = entry["final_plastic_curvature"]
                    gt_payload[f"{prefix}_{motion_name}_elastic"] = entry["final_effective_curvature"]
                    gt_payload[f"{prefix}_{motion_name}_plastic_measure"] = entry["final_plastic_measure"]
            np.savez(output_path / "ground_truth_trajectories.npz", **gt_payload)
    return summary


def save_experiment_artifacts(
    output_dir: Path,
    config: DLOSim2SimConfig,
    train_gt_dataset: dict[str, dict[str, Any]],
    validation_gt_dataset: dict[str, dict[str, Any]],
    initial_train_rollouts: dict[str, dict[str, Any]],
    initial_validation_rollouts: dict[str, dict[str, Any]],
    final_train_rollouts: dict[str, dict[str, Any]],
    final_validation_rollouts: dict[str, dict[str, Any]],
    history: dict[str, Any],
    summary: dict[str, Any],
) -> dict[str, str]:
    artifacts: dict[str, str] = {}

    if config.save_rollouts:
        trajectory_path = output_dir / "trajectories.npz"
        payload: dict[str, Any] = {}
        for prefix, gt_dataset, initial_rollouts, final_rollouts in (
            ("train", train_gt_dataset, initial_train_rollouts, final_train_rollouts),
            ("validation", validation_gt_dataset, initial_validation_rollouts, final_validation_rollouts),
        ):
            for motion_name, entry in gt_dataset.items():
                payload[f"{prefix}_{motion_name}_gt"] = entry["trajectory"]
                payload[f"{prefix}_{motion_name}_initial"] = initial_rollouts[motion_name]["trajectory"]
                payload[f"{prefix}_{motion_name}_final"] = final_rollouts[motion_name]["trajectory"]
        np.savez(trajectory_path, **payload)
        artifacts["trajectories"] = str(trajectory_path)

    history_path = output_dir / "history.json"
    _save_json(history_path, history)
    artifacts["history"] = str(history_path)

    metrics_path = output_dir / "metrics.json"
    _save_json(metrics_path, summary)
    artifacts["metrics"] = str(metrics_path)

    if config.save_plots:
        artifacts.update(
            _save_plots(
                output_dir=output_dir,
                train_gt_dataset=train_gt_dataset,
                validation_gt_dataset=validation_gt_dataset,
                initial_train_rollouts=initial_train_rollouts,
                initial_validation_rollouts=initial_validation_rollouts,
                final_train_rollouts=final_train_rollouts,
                final_validation_rollouts=final_validation_rollouts,
                history=history,
                gt_params=config.gt,
            )
        )

    return artifacts


def _save_plots(
    output_dir: Path,
    train_gt_dataset: dict[str, dict[str, Any]],
    validation_gt_dataset: dict[str, dict[str, Any]],
    initial_train_rollouts: dict[str, dict[str, Any]],
    initial_validation_rollouts: dict[str, dict[str, Any]],
    final_train_rollouts: dict[str, dict[str, Any]],
    final_validation_rollouts: dict[str, dict[str, Any]],
    history: dict[str, Any],
    gt_params: PhysicalParameters,
) -> dict[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    artifacts: dict[str, str] = {}

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history["total_loss"], label="total_loss")
    ax.plot(history["state_loss"], label="state_loss")
    ax.plot(history["endpoint_loss"], label="endpoint_loss")
    ax.plot(history["velocity_loss"], label="velocity_loss")
    if any(value > 0.0 for value in history["bend_loss"]):
        ax.plot(history["bend_loss"], label="bend_loss")
    if any(value > 0.0 for value in history["effective_bend_loss"]):
        ax.plot(history["effective_bend_loss"], label="effective_bend_loss")
    if any(value > 0.0 for value in history["stretch_loss"]):
        ax.plot(history["stretch_loss"], label="stretch_loss")
    if any(value > 0.0 for value in history["twist_loss"]):
        ax.plot(history["twist_loss"], label="twist_loss")
    if any(value > 0.0 for value in history["plastic_loss"]):
        ax.plot(history["plastic_loss"], label="plastic_loss")
    if any(value > 0.0 for value in history["plastic_measure_loss"]):
        ax.plot(history["plastic_measure_loss"], label="plastic_measure_loss")
    if any(value > 0.0 for value in history["residual_loss"]):
        ax.plot(history["residual_loss"], label="residual_loss")
    ax.plot(history["validation_total_loss"], linestyle="--", label="validation_total_loss")
    if any(value > 0.0 for value in history["reg_loss"]):
        ax.plot(history["reg_loss"], label="reg_loss")
    ax.set_xlabel("iteration")
    ax.set_ylabel("loss")
    ax.set_title("Loss Convergence")
    ax.legend()
    fig.tight_layout()
    loss_path = output_dir / "loss_curve.png"
    fig.savefig(loss_path, dpi=160)
    plt.close(fig)
    artifacts["loss_curve"] = str(loss_path)

    n_params = len(PARAMETER_NAMES)
    n_cols = 2
    n_rows = int(math.ceil(n_params / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(9, 3 * n_rows), squeeze=False)
    flat_axes = list(axes.flat)
    for axis, name in zip(flat_axes[:n_params], PARAMETER_NAMES, strict=True):
        axis.plot(history["parameter_values"][name], label=f"estimate:{name}")
        axis.axhline(gt_params.get(name), color="k", linestyle="--", label="ground truth")
        axis.set_title(name)
        axis.set_xlabel("iteration")
        axis.set_ylabel("value")
        axis.legend()
    for axis in flat_axes[n_params:]:
        axis.axis("off")
    fig.tight_layout()
    params_path = output_dir / "parameter_convergence.png"
    fig.savefig(params_path, dpi=160)
    plt.close(fig)
    artifacts["parameter_convergence"] = str(params_path)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history["gradient_norm"], label="gradient_norm")
    ax.set_xlabel("iteration")
    ax.set_ylabel("L2 norm")
    ax.set_title("Gradient Norm")
    ax.legend()
    fig.tight_layout()
    grad_path = output_dir / "gradient_norm.png"
    fig.savefig(grad_path, dpi=160)
    plt.close(fig)
    artifacts["gradient_norm"] = str(grad_path)

    dataset_specs = (
        ("train", train_gt_dataset, initial_train_rollouts, final_train_rollouts),
        ("validation", validation_gt_dataset, initial_validation_rollouts, final_validation_rollouts),
    )
    for prefix, gt_dataset, initial_rollouts, final_rollouts in dataset_specs:
        for motion_name, entry in gt_dataset.items():
            gt_trajectory = entry["trajectory"]
            initial_trajectory = initial_rollouts[motion_name]["trajectory"]
            final_trajectory = final_rollouts[motion_name]["trajectory"]
            time = np.arange(gt_trajectory.shape[0])

            fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
            labels = ("x", "y", "z")
            for axis_idx, axis in enumerate(axes):
                axis.plot(time, gt_trajectory[:, -1, axis_idx], label="ground truth")
                axis.plot(time, initial_trajectory[:, -1, axis_idx], label="initial")
                axis.plot(time, final_trajectory[:, -1, axis_idx], label="final")
                axis.set_ylabel(labels[axis_idx])
                axis.legend()
            axes[-1].set_xlabel("frame")
            axes[0].set_title(f"{prefix}:{motion_name} endpoint")
            fig.tight_layout()
            endpoint_path = output_dir / f"{prefix}_{motion_name}_endpoint.png"
            fig.savefig(endpoint_path, dpi=160)
            plt.close(fig)
            artifacts[f"{prefix}_{motion_name}_endpoint"] = str(endpoint_path)

            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            for data, label in (
                (gt_trajectory[-1], "ground truth"),
                (initial_trajectory[-1], "initial"),
                (final_trajectory[-1], "final"),
            ):
                axes[0].plot(data[:, 0], data[:, 1], marker="o", label=label)
                axes[1].plot(data[:, 0], data[:, 2], marker="o", label=label)
            axes[0].set_title(f"{prefix}:{motion_name} final XY")
            axes[1].set_title(f"{prefix}:{motion_name} final XZ")
            for axis in axes:
                axis.set_xlabel("x")
                axis.legend()
            axes[0].set_ylabel("y")
            axes[1].set_ylabel("z")
            fig.tight_layout()
            centerline_path = output_dir / f"{prefix}_{motion_name}_centerline.png"
            fig.savefig(centerline_path, dpi=160)
            plt.close(fig)
            artifacts[f"{prefix}_{motion_name}_centerline"] = str(centerline_path)

    return artifacts


def _config_to_dict(config: DLOSim2SimConfig) -> dict[str, Any]:
    payload = asdict(config)
    payload["params_to_optimize"] = list(config.params_to_optimize)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sim-to-sim parameter identification for differentiable DLO cables.")
    parser.add_argument("--device", default="cpu", help="Warp device, e.g. cpu or cuda:0.")
    parser.add_argument("--output-dir", default="artifacts/sim2sim_dlo", help="Directory for logs and plots.")
    parser.add_argument(
        "--params",
        default="bend_stiffness,stretch_stiffness,yield_bend",
        help="Comma-separated subset of parameters to optimize.",
    )
    parser.add_argument("--num-iters", type=int, default=25, help="Number of Adam updates.")
    parser.add_argument(
        "--optimization-schedule",
        choices=("joint", "staged_yield"),
        default="joint",
        help="Optimize all selected parameters jointly or fit the elastic terms before opening yield_bend.",
    )
    parser.add_argument("--stage1-num-iters", type=int, default=None, help="Optional iteration count for stage 1.")
    parser.add_argument("--stage2-num-iters", type=int, default=None, help="Optional iteration count for stage 2.")
    parser.add_argument("--num-frames", type=int, default=24, help="Number of rollout frames.")
    parser.add_argument("--probe-spacing", type=float, default=1.0 / 20.0, help="Time spacing between probe poses.")
    parser.add_argument("--solver-iterations", type=int, default=6, help="SolverVBD iterations per substep.")
    parser.add_argument(
        "--rollout-mode",
        choices=("independent_probes", "sequential"),
        default="sequential",
        help="Use independent one-step probes or a sequential multi-step rollout with state history.",
    )
    parser.add_argument(
        "--gradient-source",
        choices=("autodiff", "finite_difference"),
        default="finite_difference",
        help="Gradient source for the optimizer. The paper-style multi-motion experiment currently uses finite differences.",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0e3,
        help="Elementwise gradient clip used by the scalar Adam optimizer.",
    )
    parser.add_argument("--num-restarts", type=int, default=1, help="Number of random restarts.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for restart perturbations.")
    parser.add_argument(
        "--init-perturb-scale",
        type=float,
        default=0.0,
        help="Optional Gaussian perturbation magnitude applied to the configured initial guess.",
    )
    parser.add_argument(
        "--init-perturb-mode",
        choices=("relative", "absolute"),
        default="relative",
        help="Whether restart perturbations are relative or absolute.",
    )
    parser.add_argument("--no-plots", action="store_true", help="Skip matplotlib plot generation.")
    parser.add_argument("--no-rollouts", action="store_true", help="Skip saving rollout npz artifacts.")

    for prefix in ("gt", "init"):
        for name in PARAMETER_NAMES:
            parser.add_argument(f"--{prefix}-{name.replace('_', '-')}", type=float, default=None)

    for name, default_lr in PARAMETER_LR_DEFAULTS.items():
        parser.add_argument(
            f"--lr-{name.replace('_', '-')}",
            type=float,
            default=default_lr,
            help=f"Adam learning rate for {name}.",
        )

    return parser


def config_from_args(args: argparse.Namespace) -> tuple[DLOSim2SimConfig, dict[str, float]]:
    config = DLOSim2SimConfig()
    config.device = args.device
    config.output_dir = args.output_dir
    config.params_to_optimize = tuple(filter(None, (name.strip() for name in args.params.split(","))))
    config.num_iters = args.num_iters
    config.optimization_schedule = args.optimization_schedule
    config.stage1_num_iters = args.stage1_num_iters
    config.stage2_num_iters = args.stage2_num_iters
    config.num_frames = args.num_frames
    config.probe_spacing = args.probe_spacing
    config.solver_iterations = args.solver_iterations
    config.rollout_mode = args.rollout_mode
    config.optimization_grad_source = args.gradient_source
    config.optimizer_grad_clip = args.grad_clip
    config.num_restarts = args.num_restarts
    config.seed = args.seed
    config.init_perturb_scale = args.init_perturb_scale
    config.init_perturb_mode = args.init_perturb_mode
    config.save_plots = not args.no_plots
    config.save_rollouts = not args.no_rollouts

    gt = config.gt.copy()
    init = config.init.copy()
    init_overrides: set[str] = set()
    for prefix, params in (("gt", gt), ("init", init)):
        for name in PARAMETER_NAMES:
            value = getattr(args, f"{prefix}_{name}")
            if value is not None:
                params.set(name, value)
                if prefix == "init":
                    init_overrides.add(name)
    config.gt = gt
    config.init = init
    _synchronize_fixed_parameters(config, init_overrides=init_overrides)

    learning_rates = {
        name: float(getattr(args, f"lr_{name}"))
        for name in PARAMETER_NAMES
    }
    return config, learning_rates


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    config, learning_rates = config_from_args(args)
    output_dir = _ensure_output_dir(config.output_dir)
    summary = run_experiment(config, output_dir=output_dir, learning_rates=learning_rates)
    best = summary["best_restart"]
    print(f"Sim-to-sim run complete. Best restart: {summary['best_restart_index']}")
    print(f"  train total loss: {best['final_loss']['total_loss']:.6e}")
    print(f"  validation total loss: {best['final_validation_loss']['total_loss']:.6e}")
    print(f"  train mean trajectory MSE: {best['trajectory_metrics']['mean_mse']:.6e}")
    print(f"  validation mean trajectory MSE: {best['validation_trajectory_metrics']['mean_mse']:.6e}")
    for name in config.params_to_optimize:
        final_value = best["final_parameters"][name]
        gt_value = best["gt_parameters"][name]
        rel_error = best["parameter_errors"]["relative"][name]
        print(f"  {name}: {final_value:.6g} (gt={gt_value:.6g}, rel_err={rel_error:.2%})")
    return summary


if __name__ == "__main__":
    main()
