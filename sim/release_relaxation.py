from __future__ import annotations

from dataclasses import dataclass

import torch

from .dlo_energy import compute_elastoplastic_energy
from .dlo_state import DLOState
from .dlo_strain import PLASTIC_BENDING_DIM, compute_dlo_strain
from .curvature_release_proxy import integrate_planar_curvature_release
from .plasticity import update_plastic_strain

Tensor = torch.Tensor


@dataclass(slots=True)
class ReleaseRelaxationConfig:
    num_steps: int = 100
    dt: float = 0.01
    damping: float = 0.95
    convergence_tol: float = 1.0e-5
    update_plastic_during_release: bool = False
    detach_plastic_update_during_release: bool = False
    solver_name: str = "fallback_gradient_relaxation"
    fixed_num_steps: bool = False
    curvature_integration_alignment_mode: str = "initial_start_tangent"
    curvature_integration_smoothing_sigma: float = 0.0


def _compute_release_energy(current_state: DLOState, params, rest_lengths: Tensor) -> Tensor:
    plastic = current_state.plastic_strain
    if plastic is None:
        plastic = torch.zeros((current_state.num_segments, PLASTIC_BENDING_DIM), device=current_state.device, dtype=current_state.dtype)
    return compute_elastoplastic_energy(compute_dlo_strain(current_state, rest_lengths), plastic, params)


def _polyline_length(points: Tensor) -> Tensor:
    if points.shape[0] < 2:
        return points.new_tensor(0.0)
    return torch.linalg.norm(points[1:] - points[:-1], dim=-1).sum()


def simulate_release_relaxation(
    state: DLOState,
    params,
    solver,
    config: ReleaseRelaxationConfig,
    *,
    return_info: bool = False,
) -> DLOState:
    """Simulate released DLO until static equilibrium."""

    if not hasattr(solver, "release_target_state"):
        raise TypeError("solver must provide a release_target_state(state) method")

    if config.solver_name == "newton_vbd_differentiable":
        raise RuntimeError("newton_vbd_differentiable is not verified in this repo; use newton_vbd_forward for evaluation.")

    if config.solver_name == "newton_vbd_forward":
        if not hasattr(solver, "simulate_newton_vbd_release_forward"):
            raise TypeError("solver must provide simulate_newton_vbd_release_forward() for newton_vbd_forward release")
        release_state, info = solver.simulate_newton_vbd_release_forward(state, params, config)
        if return_info:
            info = dict(info)
            info.setdefault("solver_name", "newton_vbd_forward")
            info.setdefault("differentiable", False)
            info.setdefault("release_solver_backend", "newton_vbd")
            info.setdefault("newton_vbd_interface_used", True)
            info.setdefault("newton_vbd_forward_available", True)
            info.setdefault("newton_vbd_differentiable_available", False)
            info.setdefault("plastic_state_used_by_newton_backend", state.plastic_strain is not None)
            return release_state, info
        return release_state

    if config.solver_name == "curvature_integration_proxy":
        final_state = integrate_planar_curvature_release(
            state,
            solver.rest_lengths,
            alignment_mode=config.curvature_integration_alignment_mode,
            smoothing_sigma=config.curvature_integration_smoothing_sigma,
        )
        if return_info:
            final_energy = float(_compute_release_energy(final_state, params, solver.rest_lengths).detach().cpu())
            length_error = float(torch.abs(_polyline_length(final_state.positions) - torch.sum(solver.rest_lengths)).detach().cpu())
            return final_state, {
                "energy_curve": [final_energy],
                "grad_norm_curve": [0.0],
                "step_norm_curve": [0.0],
                "solver_name": "curvature_integration_proxy",
                "differentiable": True,
                "release_solver_backend": "wrapper",
                "newton_vbd_interface_used": False,
                "newton_vbd_forward_available": hasattr(solver, "simulate_newton_vbd_release_forward"),
                "newton_vbd_differentiable_available": False,
                "plastic_state_used_by_newton_backend": False,
                "notes": "Differentiable planar curvature integration proxy from plastic rest curvature.",
                "release_converged": True,
                "release_num_steps_used": 1,
                "release_final_energy": final_energy,
                "release_final_grad_norm": 0.0,
                "release_final_step_norm": 0.0,
                "release_length_error": length_error,
                "release_constraint_status": "unconstrained_curvature_integration",
                "gripper_constraints_removed": True,
                "plastic_update_during_release": False,
                "curvature_integration_alignment_mode": config.curvature_integration_alignment_mode,
                "curvature_integration_smoothing_sigma": float(config.curvature_integration_smoothing_sigma),
            }
        return final_state

    current_state = state.clone()
    target_state = solver.release_target_state(current_state)
    velocities = (
        torch.zeros_like(current_state.positions)
        if current_state.velocities is None
        else current_state.velocities.clone()
    )
    angular_velocities = (
        torch.zeros((current_state.num_segments, 3), device=current_state.device, dtype=current_state.dtype)
        if current_state.angular_velocities is None
        else current_state.angular_velocities.clone()
    )

    energy_curve = []
    step_norm_curve = []
    grad_norm_curve = []
    converged = False
    steps_used = 0
    for step_index in range(config.num_steps):
        position_delta = target_state.positions - current_state.positions
        max_displacement = torch.max(torch.linalg.norm(position_delta, dim=-1))
        grad_norm_curve.append(float(max_displacement.detach().cpu()))
        velocities = config.damping * velocities + position_delta / max(config.dt, 1.0e-8)
        angular_velocities = config.damping * angular_velocities
        new_positions = current_state.positions + config.dt * velocities
        step_norm = torch.max(torch.linalg.norm(new_positions - current_state.positions, dim=-1))

        current_state = current_state.replace(
            positions=new_positions,
            orientations=target_state.orientations,
            velocities=velocities,
            angular_velocities=angular_velocities,
        )

        if config.update_plastic_during_release and current_state.plastic_strain is not None:
            plastic_strain = current_state.plastic_strain
            if config.detach_plastic_update_during_release:
                plastic_strain = plastic_strain.detach()
            current_state = current_state.replace(
                plastic_strain=update_plastic_strain(
                    compute_dlo_strain(current_state, solver.rest_lengths),
                    plastic_strain,
                    params,
                    dt=config.dt,
                    mode="full",
                )
            )
            target_state = solver.release_target_state(current_state)

        energy_curve.append(float(_compute_release_energy(current_state, params, solver.rest_lengths).detach().cpu()))
        step_norm_curve.append(float(step_norm.detach().cpu()))
        steps_used = step_index + 1
        if (not config.fixed_num_steps) and max_displacement <= config.convergence_tol:
            converged = True
            break

    final_velocities = torch.zeros_like(velocities)
    final_angular_velocities = torch.zeros_like(angular_velocities)
    final_state = target_state.replace(
        velocities=final_velocities,
        angular_velocities=final_angular_velocities,
        plastic_strain=current_state.plastic_strain,
    )
    if return_info:
        final_energy = float(_compute_release_energy(final_state, params, solver.rest_lengths).detach().cpu())
        length_error = float(torch.abs(_polyline_length(final_state.positions) - torch.sum(solver.rest_lengths)).detach().cpu())
        return final_state, {
            "energy_curve": energy_curve,
            "grad_norm_curve": grad_norm_curve,
            "step_norm_curve": step_norm_curve,
            "solver_name": "fallback_gradient_relaxation",
            "differentiable": True,
            "release_solver_backend": "wrapper",
            "newton_vbd_interface_used": False,
            "newton_vbd_forward_available": hasattr(solver, "simulate_newton_vbd_release_forward"),
            "newton_vbd_differentiable_available": False,
            "plastic_state_used_by_newton_backend": False,
            "notes": "Differentiable relaxation toward wrapper-side plastic rest state.",
            "release_converged": converged,
            "release_num_steps_used": steps_used,
            "release_final_energy": final_energy,
            "release_final_grad_norm": grad_norm_curve[-1] if grad_norm_curve else None,
            "release_final_step_norm": step_norm_curve[-1] if step_norm_curve else None,
            "release_length_error": length_error,
            "release_constraint_status": "unconstrained_wrapper_release",
            "gripper_constraints_removed": True,
            "plastic_update_during_release": bool(config.update_plastic_during_release),
        }
    return final_state
