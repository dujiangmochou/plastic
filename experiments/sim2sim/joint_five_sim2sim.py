from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from experiments.sim2sim.contact_mu_sim2sim import (
    ContactMuParameters,
    ContactMuSim2SimConfig,
    ContactMuSystem,
    _build_ground_truth_dataset as _build_mu_ground_truth_dataset,
    _evaluate_loss as _evaluate_mu_loss,
)
from experiments.sim2sim.dlo_sim2sim import (
    DLOSim2SimConfig,
    DLOSystem,
    MotionSpec,
    PhysicalParameters,
    _build_ground_truth_dataset as _build_dlo_ground_truth_dataset,
    _ensure_output_dir,
    _save_json,
    evaluate_loss as _evaluate_dlo_loss,
)

PARAMETER_NAMES = (
    "bend_stiffness",
    "stretch_stiffness",
    "twist_stiffness",
    "yield_bend",
    "rope_shape_material_mu",
    "target_surface_mu",
)
PARAMETER_BOUNDS = {
    "bend_stiffness": (1.0e-4, 10.0),
    "stretch_stiffness": (1.0e-2, 1.0e3),
    "twist_stiffness": (1.0e-4, 10.0),
    "yield_bend": (1.0e-4, math.pi),
    "rope_shape_material_mu": (1.0e-3, 10.0),
    "target_surface_mu": (1.0e-3, 10.0),
}
PARAMETER_LR_DEFAULTS = {
    "bend_stiffness": 5.0e-2,
    "stretch_stiffness": 2.0e-1,
    "twist_stiffness": 2.0e-2,
    "yield_bend": 5.0e-3,
    "rope_shape_material_mu": 5.0e-2,
    "target_surface_mu": 5.0e-2,
}


@dataclass(slots=True)
class JointFiveParameters:
    bend_stiffness: float = 0.8
    stretch_stiffness: float = 30.0
    twist_stiffness: float = 0.9
    yield_bend: float = 0.08
    rope_shape_material_mu: float = 0.8
    target_surface_mu: float = 0.3

    def get(self, name: str) -> float:
        return float(getattr(self, name))

    def set(self, name: str, value: float) -> None:
        setattr(self, name, float(value))

    def copy(self) -> "JointFiveParameters":
        return JointFiveParameters(**asdict(self))


def _default_train_motions() -> tuple[MotionSpec, ...]:
    return (
        MotionSpec(name="bend_small", drive_type="bend_small"),
        MotionSpec(name="stretch_pulse", drive_type="stretch_pulse"),
        MotionSpec(name="twist_small", drive_type="twist_small"),
        MotionSpec(name="bend_large_unload", drive_type="bend_large_unload", residual_start_ratio=0.65),
        MotionSpec(name="bend_cycle", drive_type="bend_cycle", residual_start_ratio=0.75),
    )


def _default_validation_motions() -> tuple[MotionSpec, ...]:
    return (
        MotionSpec(name="bend_small", drive_type="bend_small"),
        MotionSpec(name="stretch_pulse", drive_type="stretch_pulse"),
        MotionSpec(name="twist_small", drive_type="twist_small"),
        MotionSpec(name="mixed_bend_stretch", drive_type="mixed_bend_stretch", residual_start_ratio=0.75),
        MotionSpec(name="long_cycle_validation", drive_type="long_cycle_validation", residual_start_ratio=0.80),
    )


@dataclass(slots=True)
class JointFiveSim2SimConfig:
    device: str = "cpu"
    output_dir: str = "artifacts/sim2sim_joint_five"
    num_iters: int = 120
    params_to_optimize: tuple[str, ...] = PARAMETER_NAMES
    gt: JointFiveParameters = field(default_factory=JointFiveParameters)
    init: JointFiveParameters = field(
        default_factory=lambda: JointFiveParameters(
            bend_stiffness=0.25,
            stretch_stiffness=18.0,
            twist_stiffness=0.25,
            yield_bend=0.16,
            rope_shape_material_mu=0.25,
            target_surface_mu=0.9,
        )
    )
    body_mass: float = 0.03
    contact_reference_surface_mu: float = 0.45
    dlo_loss_weight: float | None = None
    mu_loss_weight: float | None = None
    grad_check_relative_eps: float = 1.0e-2
    optimizer_grad_clip: float = 1.0e3
    save_rollouts: bool = True


def _default_learning_rates() -> dict[str, float]:
    return dict(PARAMETER_LR_DEFAULTS)


def _clip_parameter_value(name: str, value: float) -> float:
    lower, upper = PARAMETER_BOUNDS[name]
    return float(np.clip(value, lower, upper))


def _finite_difference_epsilon(name: str, value: float, rel_eps: float) -> float:
    scale = max(abs(value), PARAMETER_BOUNDS[name][0] * 10.0)
    return float(scale * rel_eps)


def _dlo_config_from_joint(config: JointFiveSim2SimConfig, params_to_optimize: tuple[str, ...]) -> DLOSim2SimConfig:
    dlo = DLOSim2SimConfig()
    dlo.device = config.device
    dlo.num_iters = 1
    dlo.num_frames = 12
    dlo.rollout_mode = "sequential"
    dlo.optimization_grad_source = "finite_difference"
    dlo.params_to_optimize = tuple(name for name in params_to_optimize if name in {"bend_stiffness", "stretch_stiffness", "twist_stiffness", "yield_bend"})
    dlo.train_motions = _default_train_motions()
    dlo.validation_motions = _default_validation_motions()
    dlo.velocity_loss_weight = 0.0
    dlo.residual_loss_weight = 25.0
    dlo.bend_loss_weight = 20.0
    dlo.stretch_loss_weight = 20.0
    dlo.twist_loss_weight = 50.0
    dlo.plastic_loss_weight = 50.0
    dlo.save_plots = False
    dlo.save_rollouts = False
    dlo.gt = PhysicalParameters(
        bend_stiffness=config.gt.bend_stiffness,
        stretch_stiffness=config.gt.stretch_stiffness,
        twist_stiffness=config.gt.twist_stiffness,
        body_mass=config.body_mass,
        yield_bend=config.gt.yield_bend,
    )
    dlo.init = PhysicalParameters(
        bend_stiffness=config.init.bend_stiffness,
        stretch_stiffness=config.init.stretch_stiffness,
        twist_stiffness=config.init.twist_stiffness,
        body_mass=config.body_mass,
        yield_bend=config.init.yield_bend,
    )
    return dlo


def _mu_config_from_joint(config: JointFiveSim2SimConfig, params_to_optimize: tuple[str, ...]) -> ContactMuSim2SimConfig:
    mu = ContactMuSim2SimConfig()
    mu.device = config.device
    mu.num_iters = 1
    mu.num_frames = 12
    mu.settle_steps = 8
    mu.save_plots = False
    mu.save_rollouts = False
    mu_params = []
    if "rope_shape_material_mu" in params_to_optimize:
        mu_params.append("rope_shape_material_mu")
    if "target_surface_mu" in params_to_optimize:
        mu_params.append("target_surface_mu")
    mu.params_to_optimize = tuple(mu_params)
    mu.reference_surface_mu = config.contact_reference_surface_mu
    mu.gt = ContactMuParameters(
        rope_shape_material_mu=config.gt.rope_shape_material_mu,
        target_surface_mu=config.gt.target_surface_mu,
    )
    mu.init = ContactMuParameters(
        rope_shape_material_mu=config.init.rope_shape_material_mu,
        target_surface_mu=config.init.target_surface_mu,
    )
    return mu


def _to_dlo_params(params: JointFiveParameters, body_mass: float) -> PhysicalParameters:
    return PhysicalParameters(
        bend_stiffness=params.bend_stiffness,
        stretch_stiffness=params.stretch_stiffness,
        twist_stiffness=params.twist_stiffness,
        body_mass=body_mass,
        yield_bend=params.yield_bend,
    )


def _to_mu_params(params: JointFiveParameters) -> ContactMuParameters:
    return ContactMuParameters(
        rope_shape_material_mu=params.rope_shape_material_mu,
        target_surface_mu=params.target_surface_mu,
    )


def _compute_total_gradient_norm(gradients: dict[str, float], params_to_optimize: tuple[str, ...]) -> float:
    return float(math.sqrt(sum(float(gradients[name]) ** 2 for name in params_to_optimize)))


def _joint_parameter_error_metrics(gt: JointFiveParameters, estimate: JointFiveParameters) -> dict[str, Any]:
    absolute: dict[str, float] = {}
    relative: dict[str, float] = {}
    for name in PARAMETER_NAMES:
        gt_value = gt.get(name)
        estimate_value = estimate.get(name)
        absolute[name] = abs(estimate_value - gt_value)
        relative[name] = absolute[name] / max(abs(gt_value), 1.0e-8)
    return {"absolute": absolute, "relative": relative}


def _init_adam_state(params_to_optimize: tuple[str, ...]) -> dict[str, dict[str, float]]:
    return {name: {"m": 0.0, "v": 0.0, "t": 0} for name in params_to_optimize}


def _adam_step(params: JointFiveParameters, gradients: dict[str, float], config: JointFiveSim2SimConfig, learning_rates: dict[str, float], adam_state: dict[str, dict[str, float]]) -> None:
    beta1 = 0.9
    beta2 = 0.999
    eps = 1.0e-8
    for name in config.params_to_optimize:
        state = adam_state[name]
        grad = float(np.clip(gradients[name], -config.optimizer_grad_clip, config.optimizer_grad_clip))
        state["t"] += 1
        state["m"] = beta1 * state["m"] + (1.0 - beta1) * grad
        state["v"] = beta2 * state["v"] + (1.0 - beta2) * grad * grad
        m_hat = state["m"] / (1.0 - beta1**state["t"])
        v_hat = state["v"] / (1.0 - beta2**state["t"])
        value = params.get(name) - float(learning_rates[name]) * m_hat / (math.sqrt(v_hat) + eps)
        params.set(name, _clip_parameter_value(name, value))


def _combine_evaluations(
    dlo_eval: dict[str, Any],
    mu_eval: dict[str, Any],
    dlo_weight: float,
    mu_weight: float,
) -> dict[str, Any]:
    total_loss = dlo_weight * dlo_eval["aggregate_loss"]["total_loss"] + mu_weight * mu_eval["aggregate_loss"]["total_loss"]
    total_val_metrics = {
        "dlo_weighted_loss": float(dlo_weight * dlo_eval["aggregate_loss"]["total_loss"]),
        "mu_weighted_loss": float(mu_weight * mu_eval["aggregate_loss"]["total_loss"]),
        "dlo_loss": float(dlo_eval["aggregate_loss"]["total_loss"]),
        "mu_loss": float(mu_eval["aggregate_loss"]["total_loss"]),
    }
    trajectory_metrics = {
        "dlo_mean_mse": float(dlo_eval["aggregate_trajectory_metrics"]["mean_mse"]),
        "mu_mean_mse": float(mu_eval["aggregate_trajectory_metrics"]["mean_mse"]),
        "dlo_tail_final_error": float(dlo_eval["aggregate_trajectory_metrics"]["tail_final_error"]),
        "mu_tail_final_error": float(mu_eval["aggregate_trajectory_metrics"]["tail_final_error"]),
    }
    return {
        "total_loss": float(total_loss),
        "components": total_val_metrics,
        "trajectory_metrics": trajectory_metrics,
    }


def _evaluate_joint(
    config: JointFiveSim2SimConfig,
    dlo_system: DLOSystem,
    dlo_dataset: dict[str, dict[str, Any]],
    mu_systems: dict[str, ContactMuSystem],
    mu_dataset: dict[str, dict[str, Any]],
    params: JointFiveParameters,
    dlo_weight: float,
    mu_weight: float,
) -> dict[str, Any]:
    dlo_params = _to_dlo_params(params, config.body_mass)
    mu_params = _to_mu_params(params)
    dlo_eval = _evaluate_dlo_loss(dlo_system, dlo_dataset, dlo_params, None)
    mu_eval = _evaluate_mu_loss(mu_systems, mu_dataset, mu_params, _mu_config_from_joint(config, config.params_to_optimize), None)
    combined = _combine_evaluations(dlo_eval, mu_eval, dlo_weight, mu_weight)
    return {
        "dlo": dlo_eval,
        "mu": mu_eval,
        "combined": combined,
    }


def _finite_difference_grads(
    config: JointFiveSim2SimConfig,
    dlo_system: DLOSystem,
    dlo_train_gt: dict[str, dict[str, Any]],
    mu_train_systems: dict[str, ContactMuSystem],
    mu_train_gt: dict[str, dict[str, Any]],
    params: JointFiveParameters,
    dlo_weight: float,
    mu_weight: float,
) -> dict[str, float]:
    grads = {name: 0.0 for name in PARAMETER_NAMES}
    for name in config.params_to_optimize:
        center = params.get(name)
        eps = _finite_difference_epsilon(name, center, config.grad_check_relative_eps)
        plus_params = params.copy()
        minus_params = params.copy()
        plus_params.set(name, _clip_parameter_value(name, center + eps))
        minus_params.set(name, _clip_parameter_value(name, center - eps))
        denom = plus_params.get(name) - minus_params.get(name)
        if abs(denom) < 1.0e-12:
            continue
        plus_eval = _evaluate_joint(config, dlo_system, dlo_train_gt, mu_train_systems, mu_train_gt, plus_params, dlo_weight, mu_weight)
        minus_eval = _evaluate_joint(config, dlo_system, dlo_train_gt, mu_train_systems, mu_train_gt, minus_params, dlo_weight, mu_weight)
        grads[name] = float((plus_eval["combined"]["total_loss"] - minus_eval["combined"]["total_loss"]) / denom)
    return grads


def run_experiment(
    config: JointFiveSim2SimConfig,
    output_dir: str | Path | None = None,
    learning_rates: dict[str, float] | None = None,
) -> dict[str, Any]:
    learning_rates = _default_learning_rates() if learning_rates is None else learning_rates
    dlo_config = _dlo_config_from_joint(config, config.params_to_optimize)
    mu_config = _mu_config_from_joint(config, config.params_to_optimize)

    dlo_system = DLOSystem(dlo_config, requires_grad=False)
    dlo_train_gt = _build_dlo_ground_truth_dataset(dlo_system, dlo_config.gt, dlo_config.train_motions)
    dlo_validation_gt = _build_dlo_ground_truth_dataset(dlo_system, dlo_config.gt, dlo_config.validation_motions)

    mu_train_systems = {spec.name: ContactMuSystem(mu_config, spec) for spec in mu_config.train_datasets}
    mu_validation_systems = {spec.name: ContactMuSystem(mu_config, spec) for spec in mu_config.validation_datasets}
    mu_train_gt = _build_mu_ground_truth_dataset(mu_train_systems, mu_config.gt)
    mu_validation_gt = _build_mu_ground_truth_dataset(mu_validation_systems, mu_config.gt)

    initial_params = config.init.copy()
    initial_train_eval = _evaluate_joint(config, dlo_system, dlo_train_gt, mu_train_systems, mu_train_gt, initial_params, 1.0, 1.0)
    initial_validation_eval = _evaluate_joint(config, dlo_system, dlo_validation_gt, mu_validation_systems, mu_validation_gt, initial_params, 1.0, 1.0)

    dlo_weight = config.dlo_loss_weight
    mu_weight = config.mu_loss_weight
    if dlo_weight is None:
        dlo_weight = 1.0 / max(initial_train_eval["dlo"]["aggregate_loss"]["total_loss"], 1.0e-12)
    if mu_weight is None:
        mu_weight = 1.0 / max(initial_train_eval["mu"]["aggregate_loss"]["total_loss"], 1.0e-12)

    params = config.init.copy()
    adam_state = _init_adam_state(config.params_to_optimize)
    history: dict[str, Any] = {
        "total_loss": [],
        "validation_total_loss": [],
        "gradient_norm": [],
        "dlo_loss": [],
        "mu_loss": [],
        "validation_dlo_loss": [],
        "validation_mu_loss": [],
        "parameter_values": {name: [] for name in PARAMETER_NAMES},
        "parameter_grads": {name: [] for name in PARAMETER_NAMES},
        "parameter_abs_error": {name: [] for name in PARAMETER_NAMES},
        "parameter_rel_error": {name: [] for name in PARAMETER_NAMES},
    }

    gt_error_reference = JointFiveParameters(**asdict(config.gt))

    for _ in range(config.num_iters):
        train_eval = _evaluate_joint(config, dlo_system, dlo_train_gt, mu_train_systems, mu_train_gt, params, dlo_weight, mu_weight)
        validation_eval = _evaluate_joint(config, dlo_system, dlo_validation_gt, mu_validation_systems, mu_validation_gt, params, dlo_weight, mu_weight)
        gradients = _finite_difference_grads(config, dlo_system, dlo_train_gt, mu_train_systems, mu_train_gt, params, dlo_weight, mu_weight)
        errors = _joint_parameter_error_metrics(gt_error_reference, params)

        history["total_loss"].append(train_eval["combined"]["total_loss"])
        history["validation_total_loss"].append(validation_eval["combined"]["total_loss"])
        history["gradient_norm"].append(_compute_total_gradient_norm(gradients, config.params_to_optimize))
        history["dlo_loss"].append(train_eval["dlo"]["aggregate_loss"]["total_loss"])
        history["mu_loss"].append(train_eval["mu"]["aggregate_loss"]["total_loss"])
        history["validation_dlo_loss"].append(validation_eval["dlo"]["aggregate_loss"]["total_loss"])
        history["validation_mu_loss"].append(validation_eval["mu"]["aggregate_loss"]["total_loss"])
        for name in PARAMETER_NAMES:
            history["parameter_values"][name].append(params.get(name))
            history["parameter_grads"][name].append(gradients[name])
            history["parameter_abs_error"][name].append(errors["absolute"][name])
            history["parameter_rel_error"][name].append(errors["relative"][name])

        _adam_step(params, gradients, config, learning_rates, adam_state)

    final_train_eval = _evaluate_joint(config, dlo_system, dlo_train_gt, mu_train_systems, mu_train_gt, params, dlo_weight, mu_weight)
    final_validation_eval = _evaluate_joint(config, dlo_system, dlo_validation_gt, mu_validation_systems, mu_validation_gt, params, dlo_weight, mu_weight)
    parameter_errors = _joint_parameter_error_metrics(gt_error_reference, params)

    summary = {
        "config": asdict(config),
        "learning_rates": learning_rates,
        "loss_weights": {"dlo": float(dlo_weight), "mu": float(mu_weight)},
        "gt_parameters": asdict(config.gt),
        "initial_parameters": asdict(initial_params),
        "final_parameters": asdict(params),
        "initial_loss": initial_train_eval["combined"],
        "initial_validation_loss": initial_validation_eval["combined"],
        "final_loss": final_train_eval["combined"],
        "final_validation_loss": final_validation_eval["combined"],
        "final_dlo_loss": final_train_eval["dlo"]["aggregate_loss"],
        "final_mu_loss": final_train_eval["mu"]["aggregate_loss"],
        "final_validation_dlo_loss": final_validation_eval["dlo"]["aggregate_loss"],
        "final_validation_mu_loss": final_validation_eval["mu"]["aggregate_loss"],
        "final_dlo_motion_metrics": final_train_eval["dlo"]["motion_metrics"],
        "final_mu_dataset_metrics": final_train_eval["mu"]["motion_metrics"],
        "parameter_errors": parameter_errors,
        "history": history,
    }
    if output_dir is not None:
        output_path = _ensure_output_dir(output_dir)
        _save_json(output_path / "summary.json", summary)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Joint five-parameter sim-to-sim for bend/stretch/twist/yield/rope_mu.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", default="artifacts/sim2sim_joint_five")
    parser.add_argument("--num-iters", type=int, default=120)
    parser.add_argument("--contact-reference-surface-mu", type=float, default=0.45)
    for name in PARAMETER_NAMES:
        parser.add_argument(f"--gt-{name.replace('_', '-')}", type=float, default=JointFiveParameters().get(name))
    parser.add_argument("--init-bend-stiffness", type=float, default=0.25)
    parser.add_argument("--init-stretch-stiffness", type=float, default=18.0)
    parser.add_argument("--init-twist-stiffness", type=float, default=0.25)
    parser.add_argument("--init-yield-bend", type=float, default=0.16)
    parser.add_argument("--init-rope-shape-material-mu", type=float, default=0.25)
    parser.add_argument("--init-target-surface-mu", type=float, default=0.9)
    for name, default_lr in PARAMETER_LR_DEFAULTS.items():
        parser.add_argument(f"--lr-{name.replace('_', '-')}", type=float, default=default_lr)
    return parser


def config_from_args(args: argparse.Namespace) -> tuple[JointFiveSim2SimConfig, dict[str, float]]:
    config = JointFiveSim2SimConfig()
    config.device = args.device
    config.output_dir = args.output_dir
    config.num_iters = args.num_iters
    config.contact_reference_surface_mu = args.contact_reference_surface_mu
    config.gt = JointFiveParameters(
        bend_stiffness=args.gt_bend_stiffness,
        stretch_stiffness=args.gt_stretch_stiffness,
        twist_stiffness=args.gt_twist_stiffness,
        yield_bend=args.gt_yield_bend,
        rope_shape_material_mu=args.gt_rope_shape_material_mu,
        target_surface_mu=args.gt_target_surface_mu,
    )
    config.init = JointFiveParameters(
        bend_stiffness=args.init_bend_stiffness,
        stretch_stiffness=args.init_stretch_stiffness,
        twist_stiffness=args.init_twist_stiffness,
        yield_bend=args.init_yield_bend,
        rope_shape_material_mu=args.init_rope_shape_material_mu,
        target_surface_mu=args.init_target_surface_mu,
    )
    learning_rates = {name: float(getattr(args, f"lr_{name}")) for name in PARAMETER_NAMES}
    return config, learning_rates


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    config, learning_rates = config_from_args(args)
    output_dir = _ensure_output_dir(config.output_dir)
    summary = run_experiment(config, output_dir=output_dir, learning_rates=learning_rates)
    print("Joint five-parameter sim-to-sim run complete.")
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
