from __future__ import annotations

import torch

from planning.action_parameterization import GripperTrajectoryConfig, GripperTrajectoryParameterization
from sim.dlo_energy import DLOMaterialParams
from sim.dlo_strain import compute_dlo_strain
from sim.release_relaxation import ReleaseRelaxationConfig, simulate_release_relaxation
from sim.vbd_dlo_wrapper import DifferentiableVBDDLOConfig, DifferentiableVBDDLOWrapper
from targets.target_shapes import make_target_shape


def _sim() -> DifferentiableVBDDLOWrapper:
    return DifferentiableVBDDLOWrapper(
        DifferentiableVBDDLOConfig(
            num_segments=12,
            dlo_length=0.35,
            manipulation_steps=20,
            release_steps=20,
            device="cpu",
            transient_loaded_blend=0.7,
        )
    )


def _params() -> DLOMaterialParams:
    return DLOMaterialParams(
        bending_stiffness=1.0,
        twisting_stiffness=0.5,
        stretching_stiffness=4.0,
        bending_yield=0.1,
        bending_plastic_rate=0.2,
        smooth_beta=0.02,
    )


def test_release_rebounds_when_plastic_strain_is_zero() -> None:
    sim = _sim()
    params = _params()
    initial = sim.make_initial_state()
    assert tuple(initial.plastic_strain.shape) == (sim.config.num_segments, 2)
    assert tuple(compute_dlo_strain(initial, sim.rest_lengths).shape) == (sim.config.num_segments, 4)
    bent_strain = torch.zeros((sim.config.num_segments, 4), dtype=torch.float32)
    bent_strain[:, 1] = 0.7
    bent_state = sim.reconstruct_state_from_strain(bent_strain).replace(
        plastic_strain=torch.zeros((sim.config.num_segments, 2), dtype=torch.float32)
    )
    released = simulate_release_relaxation(bent_state, params, sim, ReleaseRelaxationConfig(num_steps=30, dt=0.01, damping=0.9))
    bent_error = torch.mean(torch.linalg.norm(bent_state.positions - initial.positions, dim=-1))
    released_error = torch.mean(torch.linalg.norm(released.positions - initial.positions, dim=-1))
    assert float(released_error) < float(bent_error)


def test_release_matches_plastic_rest_curvature() -> None:
    sim = _sim()
    params = _params()
    plastic_strain = torch.zeros((sim.config.num_segments, 2), dtype=torch.float32)
    plastic_strain[:, 1] = 0.55
    state = sim.make_initial_state().replace(plastic_strain=plastic_strain)
    released = simulate_release_relaxation(state, params, sim, ReleaseRelaxationConfig(num_steps=20, dt=0.01, damping=0.9))
    target_strain = torch.zeros((sim.config.num_segments, 4), dtype=torch.float32)
    target_strain[:, :2] = plastic_strain
    target = sim.reconstruct_state_from_strain(target_strain).positions
    assert torch.mean(torch.linalg.norm(released.positions - target, dim=-1)) < 1.0e-4


def test_release_velocities_are_near_zero() -> None:
    sim = _sim()
    params = _params()
    state = sim.make_initial_state()
    released = simulate_release_relaxation(state, params, sim, ReleaseRelaxationConfig(num_steps=10, dt=0.01, damping=0.9))
    assert released.velocities is not None
    assert released.angular_velocities is not None
    assert torch.max(torch.abs(released.velocities)) < 1.0e-8
    assert torch.max(torch.abs(released.angular_velocities)) < 1.0e-8


def test_release_relaxation_supports_backward() -> None:
    sim = _sim()
    params = _params()
    plastic_base = torch.zeros((sim.config.num_segments, 2), dtype=torch.float32)
    plastic_base[:, 1] = 0.3
    plastic = plastic_base.requires_grad_(True)
    state = sim.make_initial_state().replace(plastic_strain=plastic)
    released = simulate_release_relaxation(state, params, sim, ReleaseRelaxationConfig(num_steps=20, dt=0.01, damping=0.9))
    loss = released.positions[:, 1].square().mean()
    loss.backward()
    assert plastic.grad is not None
    assert torch.isfinite(plastic.grad).all()


def test_release_does_not_update_plastic_by_default() -> None:
    sim = _sim()
    params = _params()
    plastic = torch.zeros((sim.config.num_segments, 2), dtype=torch.float32)
    plastic[:, 0] = 0.2
    state = sim.make_initial_state().replace(plastic_strain=plastic)
    released = simulate_release_relaxation(state, params, sim, ReleaseRelaxationConfig(num_steps=10, dt=0.01, damping=0.9))
    assert torch.allclose(released.plastic_strain, plastic)


def test_full_and_elastic_release_shapes_differ() -> None:
    sim = _sim()
    params = _params()
    initial = sim.make_initial_state()
    target = make_target_shape("c_shape", sim.num_points, sim.config.dlo_length, "cpu", torch.float32)
    action = GripperTrajectoryParameterization(
        GripperTrajectoryConfig(
            num_waypoints=4,
            horizon_steps=20,
            max_translation_per_waypoint=0.03,
            max_rotation_per_waypoint=0.25,
            heuristic_scale=0.6,
        )
    )
    action_params = action.initialize(target, initial)
    decoded = action.decode(action_params)
    loaded_full, _ = sim.simulate_manipulation_rollout(initial, decoded, params, plastic_mode="full")
    loaded_elastic, _ = sim.simulate_manipulation_rollout(initial, decoded, params, plastic_mode="elastic_only")
    released_full = simulate_release_relaxation(loaded_full, params, sim, ReleaseRelaxationConfig(num_steps=20, dt=0.01, damping=0.9))
    released_elastic = simulate_release_relaxation(loaded_elastic, params, sim, ReleaseRelaxationConfig(num_steps=20, dt=0.01, damping=0.9))
    difference = torch.mean(torch.linalg.norm(released_full.positions - released_elastic.positions, dim=-1))
    assert float(difference) > 1.0e-5
