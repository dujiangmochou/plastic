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

PARAMETER_NAMES = ("rope_shape_material_mu", "target_surface_mu")
PARAMETER_BOUNDS = {
    "rope_shape_material_mu": (1.0e-3, 10.0),
    "target_surface_mu": (1.0e-3, 10.0),
}
PARAMETER_LR_DEFAULTS = {
    "rope_shape_material_mu": 5.0e-2,
    "target_surface_mu": 5.0e-2,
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


@dataclass(slots=True)
class ContactMuParameters:
    rope_shape_material_mu: float = 0.8
    target_surface_mu: float = 0.3

    def get(self, name: str) -> float:
        return float(getattr(self, name))

    def set(self, name: str, value: float) -> None:
        setattr(self, name, float(value))

    def copy(self) -> "ContactMuParameters":
        return ContactMuParameters(**asdict(self))


@dataclass(slots=True, frozen=True)
class MuDatasetSpec:
    name: str
    surface_kind: str
    pull_distance: float
    hold_ratio: float
    drag_depth: float = 0.0


def _default_train_datasets() -> tuple[MuDatasetSpec, ...]:
    return (
        MuDatasetSpec(name="reference_short_drag", surface_kind="reference", pull_distance=0.28, hold_ratio=0.35, drag_depth=0.003),
        MuDatasetSpec(name="target_short_drag", surface_kind="target", pull_distance=0.28, hold_ratio=0.35, drag_depth=0.003),
    )


def _default_validation_datasets() -> tuple[MuDatasetSpec, ...]:
    return (
        MuDatasetSpec(name="reference_long_drag", surface_kind="reference", pull_distance=0.42, hold_ratio=0.55, drag_depth=0.004),
        MuDatasetSpec(name="target_long_drag", surface_kind="target", pull_distance=0.42, hold_ratio=0.55, drag_depth=0.004),
    )


@dataclass(slots=True)
class ContactMuSim2SimConfig:
    device: str = "cpu"
    output_dir: str = "artifacts/sim2sim_contact_mu"
    num_segments: int = 4
    segment_length: float = 0.08
    rope_radius: float = 0.01
    gravity: float = -9.81
    solver_iterations: int = 4
    frame_dt: float = 1.0 / 60.0
    settle_steps: int = 8
    num_frames: int = 12
    num_iters: int = 80
    params_to_optimize: tuple[str, ...] = ("rope_shape_material_mu", "target_surface_mu")
    reference_surface_mu: float = 0.45
    bend_stiffness: float = 0.8
    stretch_stiffness: float = 30.0
    twist_stiffness: float = 0.9
    body_mass: float = 0.03
    yield_bend: float = 0.08
    gt: ContactMuParameters = field(default_factory=ContactMuParameters)
    init: ContactMuParameters = field(
        default_factory=lambda: ContactMuParameters(
            rope_shape_material_mu=0.25,
            target_surface_mu=0.9,
        )
    )
    train_datasets: tuple[MuDatasetSpec, ...] = field(default_factory=_default_train_datasets)
    validation_datasets: tuple[MuDatasetSpec, ...] = field(default_factory=_default_validation_datasets)
    endpoint_loss_weight: float = 0.5
    slip_loss_weight: float = 80.0
    mean_x_loss_weight: float = 25.0
    lambda_reg: float = 0.0
    grad_check_relative_eps: float = 1.0e-2
    optimizer_grad_clip: float = 1.0e3
    save_plots: bool = True
    save_rollouts: bool = True


def _ensure_output_dir(path: str | Path) -> Path:
    output_dir = Path(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _default_learning_rates() -> dict[str, float]:
    return {name: float(value) for name, value in PARAMETER_LR_DEFAULTS.items()}


def _clip_parameter_value(name: str, value: float) -> float:
    lower, upper = PARAMETER_BOUNDS[name]
    return float(np.clip(value, lower, upper))


def _finite_difference_epsilon(name: str, value: float, rel_eps: float) -> float:
    scale = max(abs(value), PARAMETER_BOUNDS[name][0] * 10.0)
    return float(scale * rel_eps)


def _make_parameter_arrays(
    params: ContactMuParameters,
    device: str,
    requires_grad: bool = True,
) -> dict[str, wp.array]:
    return {
        name: wp.array([params.get(name)], dtype=wp.float32, device=device, requires_grad=requires_grad)
        for name in PARAMETER_NAMES
    }


def _parameter_dict_from_arrays(arrays: dict[str, wp.array]) -> dict[str, float]:
    return {name: float(arrays[name].numpy()[0]) for name in PARAMETER_NAMES}


def _parameters_from_dict(values: dict[str, float]) -> ContactMuParameters:
    return ContactMuParameters(**{name: float(values[name]) for name in PARAMETER_NAMES})


def _project_parameters_in_place(param_arrays: dict[str, wp.array]) -> None:
    for name, array in param_arrays.items():
        value = _clip_parameter_value(name, float(array.numpy()[0]))
        array.assign(np.array([value], dtype=np.float32))


def _init_adam_state(params_to_optimize: tuple[str, ...]) -> dict[str, dict[str, float]]:
    return {name: {"m": 0.0, "v": 0.0, "t": 0} for name in params_to_optimize}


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


def _parameter_error_metrics(gt: ContactMuParameters, estimate: ContactMuParameters) -> dict[str, Any]:
    absolute: dict[str, float] = {}
    relative: dict[str, float] = {}
    for name in PARAMETER_NAMES:
        gt_value = gt.get(name)
        estimate_value = estimate.get(name)
        absolute[name] = abs(estimate_value - gt_value)
        relative[name] = absolute[name] / max(abs(gt_value), 1.0e-8)
    return {"absolute": absolute, "relative": relative}


def _compute_total_gradient_norm(gradients: dict[str, float], params_to_optimize: tuple[str, ...]) -> float:
    return float(math.sqrt(sum(float(gradients[name]) ** 2 for name in params_to_optimize)))


def _trajectory_metrics(gt_traj: np.ndarray, pred_traj: np.ndarray) -> dict[str, float]:
    diff = pred_traj - gt_traj
    per_frame_mse = np.mean(np.sum(diff * diff, axis=-1), axis=-1)
    return {
        "mean_mse": float(np.mean(per_frame_mse)),
        "final_mse": float(per_frame_mse[-1]),
        "tail_final_error": float(np.linalg.norm(diff[-1, -1])),
    }


def _mu_loss_dict_from_trajectory(
    gt_traj: np.ndarray,
    pred_traj: np.ndarray,
    root_x_traj: np.ndarray,
    config: ContactMuSim2SimConfig,
) -> dict[str, float]:
    diff = pred_traj - gt_traj
    state_loss = float(np.mean(np.sum(diff * diff, axis=-1)))
    endpoint_loss = float(np.mean(np.sum(diff[:, -1] * diff[:, -1], axis=-1)))
    pred_tail_lag = root_x_traj - pred_traj[:, -1, 0]
    gt_tail_lag = root_x_traj - gt_traj[:, -1, 0]
    pred_mean_lag = root_x_traj - np.mean(pred_traj[:, :, 0], axis=-1)
    gt_mean_lag = root_x_traj - np.mean(gt_traj[:, :, 0], axis=-1)
    tail_x_diff = pred_tail_lag - gt_tail_lag
    mean_x_diff = pred_mean_lag - gt_mean_lag
    slip_loss = float(np.mean(tail_x_diff * tail_x_diff))
    mean_x_loss = float(np.mean(mean_x_diff * mean_x_diff))
    total_loss = (
        state_loss
        + config.endpoint_loss_weight * endpoint_loss
        + config.slip_loss_weight * slip_loss
        + config.mean_x_loss_weight * mean_x_loss
    )
    return {
        "total_loss": total_loss,
        "state_loss": state_loss,
        "endpoint_loss": endpoint_loss,
        "slip_loss": slip_loss,
        "mean_x_loss": mean_x_loss,
    }


class ContactMuSystem:
    def __init__(self, config: ContactMuSim2SimConfig, dataset: MuDatasetSpec):
        self.config = config
        self.dataset = dataset
        self.device = config.device
        self.model, self.rope_body_ids, self.root_body_id, self.rope_shape_ids, self.surface_shape_id = self._build_model()
        self.observed_body_ids = self.rope_body_ids[1:]
        self.base_position = self.model.body_q.numpy()[self.root_body_id, :3].astype(np.float32)
        self.solver = newton.solvers.SolverVBD(self.model, iterations=self.config.solver_iterations)

    def _build_model(self) -> tuple[newton.Model, list[int], int, list[int], int]:
        builder = newton.ModelBuilder(gravity=self.config.gravity)
        newton.solvers.SolverVBD.register_custom_attributes(builder)
        surface_cfg = builder.default_shape_cfg.copy()
        surface_cfg.ke = 1.0e4
        surface_cfg.kd = 1.0e1
        surface_cfg.mu = self.config.reference_surface_mu if self.dataset.surface_kind == "reference" else self.config.init.target_surface_mu
        surface_shape_id = builder.add_ground_plane(height=0.0, cfg=surface_cfg, label=f"{self.dataset.name}_surface")

        z0 = 1.10 * self.config.rope_radius
        points, quats = newton.utils.create_straight_cable_points_and_quaternions(
            start=wp.vec3(0.0, 0.0, z0),
            direction=wp.vec3(1.0, 0.0, 0.0),
            length=self.config.num_segments * self.config.segment_length,
            num_segments=self.config.num_segments,
        )
        rope_cfg = builder.default_shape_cfg.copy()
        rope_cfg.ke = 1.0e4
        rope_cfg.kd = 1.0e1
        rope_cfg.mu = self.config.gt.rope_shape_material_mu
        rod_bodies, _ = builder.add_rod(
            positions=points,
            quaternions=quats,
            radius=self.config.rope_radius,
            cfg=rope_cfg,
            stretch_stiffness=self.config.stretch_stiffness,
            stretch_damping=0.0,
            bend_stiffness=self.config.bend_stiffness,
            bend_damping=0.0,
            twist_stiffness=self.config.twist_stiffness,
            yield_bend=self.config.yield_bend,
            wrap_in_articulation=True,
            label=f"{self.dataset.name}_rope",
        )
        for body_id in rod_bodies:
            builder.body_mass[body_id] = self.config.body_mass
        builder.body_flags[rod_bodies[0]] = int(newton.BodyFlags.KINEMATIC)
        builder.color()

        model = builder.finalize(device=self.device, requires_grad=False)
        model.set_gravity((0.0, 0.0, self.config.gravity))
        shape_body = model.shape_body.numpy()
        rope_body_set = set(int(body_id) for body_id in rod_bodies)
        rope_shape_ids = [shape_id for shape_id, body_id in enumerate(shape_body) if int(body_id) in rope_body_set]
        return model, [int(body_id) for body_id in rod_bodies], int(rod_bodies[0]), rope_shape_ids, int(surface_shape_id)

    def reset_solver_history(self) -> None:
        if hasattr(self.solver, "body_q_prev") and hasattr(self.solver, "body_q_joint_rest"):
            self.solver.body_q_prev.assign(self.solver.body_q_joint_rest)
        if hasattr(self.solver, "joint_penalty_k"):
            self.solver.joint_penalty_k.zero_()

    def _apply_mu_parameters(self, params: ContactMuParameters) -> None:
        mu = self.model.shape_material_mu.numpy()
        mu[self.rope_shape_ids] = params.rope_shape_material_mu
        mu[self.surface_shape_id] = (
            self.config.reference_surface_mu
            if self.dataset.surface_kind == "reference"
            else params.target_surface_mu
        )
        self.model.shape_material_mu.assign(mu)

    def _root_x_trajectory(self) -> np.ndarray:
        root_x = np.zeros(self.config.num_frames, dtype=np.float32)
        for frame_index in range(self.config.num_frames):
            phase = 0.0 if self.config.num_frames <= 1 else frame_index / float(self.config.num_frames - 1)
            if phase < self.dataset.hold_ratio:
                envelope = phase / max(self.dataset.hold_ratio, 1.0e-6)
            else:
                envelope = 1.0
            root_x[frame_index] = float(self.base_position[0] + self.dataset.pull_distance * envelope)
        return root_x

    def _apply_root_pose(self, state: newton.State, frame_index: int) -> None:
        phase = 0.0 if self.config.num_frames <= 1 else frame_index / float(self.config.num_frames - 1)
        if phase < self.dataset.hold_ratio:
            envelope = phase / max(self.dataset.hold_ratio, 1.0e-6)
        else:
            envelope = 1.0
        pose = wp.transform(
            wp.vec3(
                float(self.base_position[0] + self.dataset.pull_distance * envelope),
                float(self.base_position[1]),
                float(self.base_position[2] - self.dataset.drag_depth * envelope),
            ),
            wp.quat_identity(),
        )
        wp.launch(
            kernel=_set_kinematic_body_pose,
            dim=1,
            inputs=[wp.int32(self.root_body_id), pose, state.body_q, state.body_qd],
            device=self.device,
        )

    def rollout_trajectory(self, params: ContactMuParameters) -> np.ndarray:
        self.reset_solver_history()
        self._apply_mu_parameters(params)
        state_in = self.model.state(requires_grad=False)
        state_out = self.model.state(requires_grad=False)
        control = self.model.control(requires_grad=False)
        contacts = self.model.contacts()

        for _ in range(self.config.settle_steps):
            state_in.clear_forces()
            self._apply_root_pose(state_in, 0)
            self.model.collide(state_in, contacts)
            self.solver.step(state_in, state_out, control, contacts, self.config.frame_dt)
            state_in, state_out = state_out, state_in

        trajectory = np.zeros((self.config.num_frames, len(self.observed_body_ids), 3), dtype=np.float32)
        for frame_index in range(self.config.num_frames):
            state_in.clear_forces()
            self._apply_root_pose(state_in, frame_index)
            self.model.collide(state_in, contacts)
            self.solver.step(state_in, state_out, control, contacts, self.config.frame_dt)
            trajectory[frame_index] = state_out.body_q.numpy()[self.observed_body_ids, :3]
            state_in, state_out = state_out, state_in
        return trajectory


def _build_ground_truth_dataset(
    systems: dict[str, ContactMuSystem],
    params: ContactMuParameters,
) -> dict[str, dict[str, Any]]:
    return {
        name: {
            "dataset": system.dataset,
            "trajectory": system.rollout_trajectory(params),
            "root_x_trajectory": system._root_x_trajectory(),
        }
        for name, system in systems.items()
    }


def _evaluate_loss(
    systems: dict[str, ContactMuSystem],
    gt_dataset: dict[str, dict[str, Any]],
    params: ContactMuParameters,
    config: ContactMuSim2SimConfig,
    reg_target: ContactMuParameters | None,
) -> dict[str, Any]:
    motion_losses: dict[str, dict[str, float]] = {}
    motion_metrics: dict[str, dict[str, float]] = {}
    loss_entries: list[dict[str, float]] = []
    traj_entries: list[dict[str, float]] = []
    predicted_rollouts: dict[str, np.ndarray] = {}

    for name, gt_entry in gt_dataset.items():
        pred = systems[name].rollout_trajectory(params)
        gt = gt_entry["trajectory"]
        predicted_rollouts[name] = pred
        motion_loss = _mu_loss_dict_from_trajectory(gt, pred, gt_entry["root_x_trajectory"], config)
        motion_metric = _trajectory_metrics(gt, pred)
        motion_metric["tail_x_mse"] = motion_loss["slip_loss"]
        motion_metric["mean_x_mse"] = motion_loss["mean_x_loss"]
        motion_losses[name] = motion_loss
        motion_metrics[name] = motion_metric
        loss_entries.append(motion_loss)
        traj_entries.append(motion_metric)

    aggregate_loss = {
        key: float(np.mean([entry[key] for entry in loss_entries])) for key in loss_entries[0]
    }
    reg_loss = 0.0
    if reg_target is not None:
        reg_loss = 0.25 * sum((params.get(name) - reg_target.get(name)) ** 2 for name in PARAMETER_NAMES)
        aggregate_loss["total_loss"] = float(aggregate_loss["total_loss"] + config.lambda_reg * reg_loss)
    aggregate_loss["reg_loss"] = float(reg_loss)
    aggregate_metrics = {
        key: float(np.mean([entry[key] for entry in traj_entries])) for key in traj_entries[0]
    }
    return {
        "aggregate_loss": aggregate_loss,
        "aggregate_trajectory_metrics": aggregate_metrics,
        "motion_losses": motion_losses,
        "motion_metrics": motion_metrics,
        "predicted_rollouts": predicted_rollouts,
    }


def _finite_difference_parameter_grads(
    systems: dict[str, ContactMuSystem],
    gt_dataset: dict[str, dict[str, Any]],
    params: ContactMuParameters,
    params_to_optimize: tuple[str, ...],
    config: ContactMuSim2SimConfig,
    reg_target: ContactMuParameters | None,
) -> dict[str, float]:
    grads = {name: 0.0 for name in PARAMETER_NAMES}
    for name in params_to_optimize:
        center = params.get(name)
        eps = _finite_difference_epsilon(name, center, config.grad_check_relative_eps)
        plus_params = params.copy()
        minus_params = params.copy()
        plus_params.set(name, _clip_parameter_value(name, center + eps))
        minus_params.set(name, _clip_parameter_value(name, center - eps))
        denom = plus_params.get(name) - minus_params.get(name)
        if abs(denom) < 1.0e-12:
            continue
        plus_loss = _evaluate_loss(systems, gt_dataset, plus_params, config, reg_target)["aggregate_loss"]["total_loss"]
        minus_loss = _evaluate_loss(systems, gt_dataset, minus_params, config, reg_target)["aggregate_loss"]["total_loss"]
        grads[name] = float((plus_loss - minus_loss) / denom)
    return grads


def _compute_identifiability_hints(
    parameter_errors: dict[str, Any],
    config: ContactMuSim2SimConfig,
) -> list[str]:
    hints: list[str] = []
    if "rope_shape_material_mu" in config.params_to_optimize and "target_surface_mu" in config.params_to_optimize:
        hints.append(
            "rope_shape_material_mu is identified jointly with target_surface_mu while reference_surface_mu is fixed; "
            "this breaks the single-contact scaling ambiguity."
        )
    for name in config.params_to_optimize:
        rel_error = parameter_errors["relative"][name]
        if rel_error > 0.25:
            hints.append(f"{name} final relative error is {rel_error:.2%}; contact excitation may still be too weak.")
    return hints


def run_experiment(
    config: ContactMuSim2SimConfig,
    output_dir: str | Path | None = None,
    learning_rates: dict[str, float] | None = None,
) -> dict[str, Any]:
    learning_rates = _default_learning_rates() if learning_rates is None else learning_rates
    train_systems = {spec.name: ContactMuSystem(config, spec) for spec in config.train_datasets}
    validation_systems = {spec.name: ContactMuSystem(config, spec) for spec in config.validation_datasets}

    train_gt_dataset = _build_ground_truth_dataset(train_systems, config.gt)
    validation_gt_dataset = _build_ground_truth_dataset(validation_systems, config.gt)

    reg_target = config.init if config.lambda_reg > 0.0 else None
    param_arrays = _make_parameter_arrays(config.init, config.device, requires_grad=False)
    adam_state = _init_adam_state(config.params_to_optimize)

    history: dict[str, Any] = {
        "total_loss": [],
        "state_loss": [],
        "endpoint_loss": [],
        "slip_loss": [],
        "mean_x_loss": [],
        "reg_loss": [],
        "validation_total_loss": [],
        "validation_state_loss": [],
        "validation_endpoint_loss": [],
        "validation_slip_loss": [],
        "validation_mean_x_loss": [],
        "gradient_norm": [],
        "parameter_values": {name: [] for name in PARAMETER_NAMES},
        "parameter_grads": {name: [] for name in PARAMETER_NAMES},
        "parameter_abs_error": {name: [] for name in PARAMETER_NAMES},
        "parameter_rel_error": {name: [] for name in PARAMETER_NAMES},
    }

    initial_params = config.init.copy()
    initial_train_eval = _evaluate_loss(train_systems, train_gt_dataset, initial_params, config, reg_target)
    initial_validation_eval = _evaluate_loss(validation_systems, validation_gt_dataset, initial_params, config, None)

    for _ in range(config.num_iters):
        current_values = _parameter_dict_from_arrays(param_arrays)
        current_params = _parameters_from_dict(current_values)
        current_train_eval = _evaluate_loss(train_systems, train_gt_dataset, current_params, config, reg_target)
        current_validation_eval = _evaluate_loss(validation_systems, validation_gt_dataset, current_params, config, None)
        current_loss = current_train_eval["aggregate_loss"]
        current_grads = _finite_difference_parameter_grads(
            train_systems,
            train_gt_dataset,
            current_params,
            config.params_to_optimize,
            config,
            reg_target,
        )
        current_errors = _parameter_error_metrics(config.gt, current_params)

        history["total_loss"].append(current_loss["total_loss"])
        history["state_loss"].append(current_loss["state_loss"])
        history["endpoint_loss"].append(current_loss["endpoint_loss"])
        history["slip_loss"].append(current_loss["slip_loss"])
        history["mean_x_loss"].append(current_loss["mean_x_loss"])
        history["reg_loss"].append(current_loss["reg_loss"])
        history["validation_total_loss"].append(current_validation_eval["aggregate_loss"]["total_loss"])
        history["validation_state_loss"].append(current_validation_eval["aggregate_loss"]["state_loss"])
        history["validation_endpoint_loss"].append(current_validation_eval["aggregate_loss"]["endpoint_loss"])
        history["validation_slip_loss"].append(current_validation_eval["aggregate_loss"]["slip_loss"])
        history["validation_mean_x_loss"].append(current_validation_eval["aggregate_loss"]["mean_x_loss"])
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

    final_params = _parameters_from_dict(_parameter_dict_from_arrays(param_arrays))
    final_train_eval = _evaluate_loss(train_systems, train_gt_dataset, final_params, config, reg_target)
    final_validation_eval = _evaluate_loss(validation_systems, validation_gt_dataset, final_params, config, None)
    parameter_errors = _parameter_error_metrics(config.gt, final_params)

    summary = {
        "config": asdict(config),
        "gt_parameters": asdict(config.gt),
        "initial_parameters": asdict(initial_params),
        "final_parameters": asdict(final_params),
        "train_dataset_names": list(train_systems.keys()),
        "validation_dataset_names": list(validation_systems.keys()),
        "initial_loss": initial_train_eval["aggregate_loss"],
        "initial_validation_loss": initial_validation_eval["aggregate_loss"],
        "final_loss": final_train_eval["aggregate_loss"],
        "final_validation_loss": final_validation_eval["aggregate_loss"],
        "parameter_errors": parameter_errors,
        "trajectory_metrics": final_train_eval["aggregate_trajectory_metrics"],
        "validation_trajectory_metrics": final_validation_eval["aggregate_trajectory_metrics"],
        "train_dataset_losses": final_train_eval["motion_losses"],
        "validation_dataset_losses": final_validation_eval["motion_losses"],
        "train_dataset_metrics": final_train_eval["motion_metrics"],
        "validation_dataset_metrics": final_validation_eval["motion_metrics"],
        "identifiability_hints": _compute_identifiability_hints(parameter_errors, config),
        "history": history,
    }

    if output_dir is not None:
        output_path = _ensure_output_dir(output_dir)
        _save_json(output_path / "summary.json", summary)
        if config.save_rollouts:
            payload: dict[str, Any] = {}
            for prefix, dataset, eval_result in (
                ("train", train_gt_dataset, final_train_eval),
                ("validation", validation_gt_dataset, final_validation_eval),
            ):
                for name, entry in dataset.items():
                    payload[f"{prefix}_{name}_gt"] = entry["trajectory"]
                    payload[f"{prefix}_{name}_pred"] = eval_result["predicted_rollouts"][name]
            np.savez(output_path / "trajectories.npz", **payload)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Contact-focused sim-to-sim friction identification for rope and surface mu.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", default="artifacts/sim2sim_contact_mu")
    parser.add_argument("--num-iters", type=int, default=80)
    parser.add_argument("--num-frames", type=int, default=12)
    parser.add_argument("--settle-steps", type=int, default=8)
    parser.add_argument("--reference-surface-mu", type=float, default=0.45)
    parser.add_argument("--gt-rope-shape-material-mu", type=float, default=0.8)
    parser.add_argument("--gt-target-surface-mu", type=float, default=0.3)
    parser.add_argument("--init-rope-shape-material-mu", type=float, default=0.25)
    parser.add_argument("--init-target-surface-mu", type=float, default=0.9)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--no-rollouts", action="store_true")
    for name, default_lr in PARAMETER_LR_DEFAULTS.items():
        parser.add_argument(f"--lr-{name.replace('_', '-')}", type=float, default=default_lr)
    return parser


def config_from_args(args: argparse.Namespace) -> tuple[ContactMuSim2SimConfig, dict[str, float]]:
    config = ContactMuSim2SimConfig()
    config.device = args.device
    config.output_dir = args.output_dir
    config.num_iters = args.num_iters
    config.num_frames = args.num_frames
    config.settle_steps = args.settle_steps
    config.reference_surface_mu = args.reference_surface_mu
    config.gt = ContactMuParameters(
        rope_shape_material_mu=args.gt_rope_shape_material_mu,
        target_surface_mu=args.gt_target_surface_mu,
    )
    config.init = ContactMuParameters(
        rope_shape_material_mu=args.init_rope_shape_material_mu,
        target_surface_mu=args.init_target_surface_mu,
    )
    config.save_plots = not args.no_plots
    config.save_rollouts = not args.no_rollouts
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
    print(f"Contact mu sim-to-sim run complete.")
    print(f"  train total loss: {summary['final_loss']['total_loss']:.6e}")
    print(f"  validation total loss: {summary['final_validation_loss']['total_loss']:.6e}")
    for name in PARAMETER_NAMES:
        final_value = summary["final_parameters"][name]
        gt_value = summary["gt_parameters"][name]
        rel_error = summary["parameter_errors"]["relative"][name]
        print(f"  {name}: {final_value:.6g} (gt={gt_value:.6g}, rel_err={rel_error:.2%})")
    return summary


if __name__ == "__main__":
    main()
