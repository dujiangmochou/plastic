from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import warp as wp

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import newton  # noqa: E402


@wp.kernel
def _cable_diff_loss_kernel(
    body_q: wp.array(dtype=wp.transform),
    body_index: int,
    joint_kappa_elastic_effective: wp.array(dtype=wp.vec3),
    joint_index: int,
    loss: wp.array(dtype=float),
):
    p = wp.transform_get_translation(body_q[body_index])
    q = wp.transform_get_rotation(body_q[body_index])
    kappa = joint_kappa_elastic_effective[joint_index]
    loss[0] = p[0] + 0.25 * q[2] + 0.25 * kappa[0]


@wp.kernel
def _cable_position_loss_kernel(
    body_q: wp.array(dtype=wp.transform),
    body_index: int,
    loss: wp.array(dtype=float),
):
    p = wp.transform_get_translation(body_q[body_index])
    loss[0] = p[0] + 0.5 * p[1] + 0.25 * p[2]


@wp.kernel
def _cable_orientation_loss_kernel(
    body_q: wp.array(dtype=wp.transform),
    body_index: int,
    loss: wp.array(dtype=float),
):
    q = wp.transform_get_rotation(body_q[body_index])
    loss[0] = q[2] + 0.25 * q[1]


@wp.kernel
def _cable_kappa_loss_kernel(
    joint_kappa_elastic_effective: wp.array(dtype=wp.vec3),
    joint_index: int,
    component: int,
    loss: wp.array(dtype=float),
):
    kappa = joint_kappa_elastic_effective[joint_index]
    if component == 0:
        loss[0] = kappa[0]
    elif component == 1:
        loss[0] = kappa[1]
    else:
        loss[0] = kappa[2]


@dataclass
class RuntimeGradientCheckResult:
    analytic: float
    finite_difference: float
    relative_error: float


def _build_system(device: str, iterations: int) -> tuple[newton.Model, newton.solvers.SolverVBD, int, int, int]:
    builder = newton.ModelBuilder()
    newton.solvers.SolverVBD.register_custom_attributes(builder)
    points, quats = newton.utils.create_straight_cable_points_and_quaternions(
        start=wp.vec3(0.0, 0.0, 0.0),
        direction=wp.vec3(1.0, 0.0, 0.0),
        length=0.2,
        num_segments=2,
    )
    builder.add_rod(
        positions=points,
        quaternions=quats,
        radius=0.01,
        bend_stiffness=8.0,
        bend_damping=0.0,
        stretch_stiffness=20.0,
        stretch_damping=0.0,
        yield_bend=0.0,
        yield_bend_per_joint={0: 0.4},
        wrap_in_articulation=True,
        label="runtime_grad_diag",
    )
    builder.color()
    model = builder.finalize(device=device, requires_grad=True)
    model.set_gravity((0.0, 0.0, 0.0))
    solver = newton.solvers.SolverVBD(model, iterations=iterations, rigid_enable_yield_plasticity=True)

    joint_index = 0
    child_body = int(model.joint_child.numpy()[joint_index])
    dof0 = int(model.joint_qd_start.numpy()[joint_index])
    return model, solver, joint_index, child_body, dof0


def _build_single_body_world_anchor_system(
    device: str, iterations: int
) -> tuple[newton.Model, newton.solvers.SolverVBD, int, int, int]:
    builder = newton.ModelBuilder()
    newton.solvers.SolverVBD.register_custom_attributes(builder)

    q_align = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), np.pi / 2.0)
    body = builder.add_link(
        xform=wp.transform((0.1, 0.0, 0.0), wp.quat_identity()),
        mass=0.2,
        inertia=wp.mat33(np.diag([1.0e-3, 1.0e-3, 1.0e-3]).astype(np.float32)),
        lock_inertia=True,
        label="single_body_world_anchor",
    )
    joint = builder.add_joint_cable(
        parent=-1,
        child=body,
        parent_xform=wp.transform((0.0, 0.0, 0.0), q_align),
        child_xform=wp.transform((0.0, 0.0, -0.1), q_align),
        stretch_stiffness=20.0,
        stretch_damping=0.0,
        bend_stiffness=8.0,
        bend_damping=0.0,
        label="single_body_world_anchor_joint",
    )
    builder.add_articulation([joint])
    builder.color()

    model = builder.finalize(device=device, requires_grad=True)
    model.set_gravity((0.0, 0.0, 0.0))
    solver = newton.solvers.SolverVBD(model, iterations=iterations, rigid_enable_yield_plasticity=True)
    dof0 = int(model.joint_qd_start.numpy()[0])
    return model, solver, 0, body, dof0


def _apply_runtime_parameters(
    model: newton.Model,
    dof0: int,
    child_body: int,
    stretch_stiffness: float,
    bend_stiffness: float,
    twist_stiffness: float,
    body_mass: float,
    yield_bend: float,
) -> None:
    joint_target_ke = model.joint_target_ke.numpy()
    joint_target_ke[dof0 + 0 : dof0 + 3] = stretch_stiffness
    joint_target_ke[dof0 + 3 : dof0 + 5] = bend_stiffness
    joint_target_ke[dof0 + 5] = twist_stiffness
    model.joint_target_ke.assign(joint_target_ke)

    yield_buffer = model.vbd.yield_bend.numpy()
    yield_buffer[0] = yield_bend
    model.vbd.yield_bend.assign(yield_buffer)

    body_mass_buffer = model.body_mass.numpy()
    body_mass_buffer[child_body] = body_mass
    model.body_mass.assign(body_mass_buffer)


def _make_state(model: newton.Model, child_body: int) -> tuple[newton.State, newton.State, newton.Control]:
    return _make_state_with_excitation(model, child_body, 0.01, 0.0, 1.0, 0.2, 0.0, angle_axis="z")


def _make_state_with_excitation(
    model: newton.Model,
    child_body: int,
    offset_x: float,
    offset_y: float,
    angle_z: float,
    force_x: float,
    force_y: float,
    angle_axis: str = "z",
) -> tuple[newton.State, newton.State, newton.Control]:
    state_in = model.state(requires_grad=True)
    state_out = model.state(requires_grad=True)
    control = model.control(requires_grad=False)

    body_q = state_in.body_q.numpy()
    body_q[child_body, 0] += offset_x
    body_q[child_body, 1] += offset_y
    axis = {
        "x": wp.vec3(1.0, 0.0, 0.0),
        "y": wp.vec3(0.0, 1.0, 0.0),
        "z": wp.vec3(0.0, 0.0, 1.0),
    }[angle_axis]
    quat = wp.quat_from_axis_angle(axis, angle_z)
    body_q[child_body, 3:7] = np.array(quat)
    state_in.body_q.assign(body_q)

    body_f = state_in.body_f.numpy()
    body_f[child_body, 0] = force_x
    body_f[child_body, 1] = force_y
    state_in.body_f.assign(body_f)
    return state_in, state_out, control


def _eval_loss(
    device: str,
    iterations: int,
    stretch_stiffness: float,
    bend_stiffness: float,
    twist_stiffness: float,
    body_mass: float,
    yield_bend: float,
    loss_mode: str,
    offset_x: float,
    offset_y: float,
    angle_z: float,
    force_x: float,
    force_y: float,
    angle_axis: str = "z",
    system_variant: str = "rod_chain",
) -> float:
    if system_variant == "single_body_world_anchor":
        model, solver, joint_index, child_body, dof0 = _build_single_body_world_anchor_system(device, iterations)
    else:
        model, solver, joint_index, child_body, dof0 = _build_system(device, iterations)
    _apply_runtime_parameters(
        model,
        dof0,
        child_body,
        stretch_stiffness,
        bend_stiffness,
        twist_stiffness,
        body_mass,
        yield_bend,
    )
    state_in, state_out, control = _make_state_with_excitation(
        model, child_body, offset_x, offset_y, angle_z, force_x, force_y, angle_axis=angle_axis
    )
    loss = wp.zeros(1, dtype=wp.float32, device=device, requires_grad=True)
    solver.step(state_in, state_out, control, None, 1.0 / 60.0)
    if loss_mode == "mixed":
        wp.launch(
            _cable_diff_loss_kernel,
            dim=1,
            inputs=[state_out.body_q, child_body, solver.joint_kappa_elastic_effective, joint_index, loss],
            device=device,
        )
    elif loss_mode == "position":
        wp.launch(
            _cable_position_loss_kernel,
            dim=1,
            inputs=[state_out.body_q, child_body, loss],
            device=device,
        )
    elif loss_mode == "orientation":
        wp.launch(
            _cable_orientation_loss_kernel,
            dim=1,
            inputs=[state_out.body_q, child_body, loss],
            device=device,
        )
    elif loss_mode == "kappa_x":
        wp.launch(
            _cable_kappa_loss_kernel,
            dim=1,
            inputs=[solver.joint_kappa_elastic_effective, joint_index, 0, loss],
            device=device,
        )
    elif loss_mode == "kappa_y":
        wp.launch(
            _cable_kappa_loss_kernel,
            dim=1,
            inputs=[solver.joint_kappa_elastic_effective, joint_index, 1, loss],
            device=device,
        )
    elif loss_mode == "kappa_z":
        wp.launch(
            _cable_kappa_loss_kernel,
            dim=1,
            inputs=[solver.joint_kappa_elastic_effective, joint_index, 2, loss],
            device=device,
        )
    else:
        raise ValueError(f"Unsupported loss_mode: {loss_mode}")
    return float(loss.numpy()[0])


def _analytic_gradients(
    device: str,
    iterations: int,
    stretch_stiffness: float,
    bend_stiffness: float,
    twist_stiffness: float,
    body_mass: float,
    yield_bend: float,
    loss_mode: str,
    offset_x: float,
    offset_y: float,
    angle_z: float,
    force_x: float,
    force_y: float,
    angle_axis: str = "z",
    system_variant: str = "rod_chain",
) -> dict[str, float]:
    if system_variant == "single_body_world_anchor":
        model, solver, joint_index, child_body, dof0 = _build_single_body_world_anchor_system(device, iterations)
    else:
        model, solver, joint_index, child_body, dof0 = _build_system(device, iterations)
    _apply_runtime_parameters(
        model,
        dof0,
        child_body,
        stretch_stiffness,
        bend_stiffness,
        twist_stiffness,
        body_mass,
        yield_bend,
    )
    state_in, state_out, control = _make_state_with_excitation(
        model, child_body, offset_x, offset_y, angle_z, force_x, force_y, angle_axis=angle_axis
    )
    loss = wp.zeros(1, dtype=wp.float32, device=device, requires_grad=True)

    with wp.Tape() as tape:
        solver.step(state_in, state_out, control, None, 1.0 / 60.0)
        if loss_mode == "mixed":
            wp.launch(
                _cable_diff_loss_kernel,
                dim=1,
                inputs=[state_out.body_q, child_body, solver.joint_kappa_elastic_effective, joint_index, loss],
                device=device,
            )
        elif loss_mode == "position":
            wp.launch(
                _cable_position_loss_kernel,
                dim=1,
                inputs=[state_out.body_q, child_body, loss],
                device=device,
            )
        elif loss_mode == "orientation":
            wp.launch(
                _cable_orientation_loss_kernel,
                dim=1,
                inputs=[state_out.body_q, child_body, loss],
                device=device,
            )
        elif loss_mode == "kappa_x":
            wp.launch(
                _cable_kappa_loss_kernel,
                dim=1,
                inputs=[solver.joint_kappa_elastic_effective, joint_index, 0, loss],
                device=device,
            )
        elif loss_mode == "kappa_y":
            wp.launch(
                _cable_kappa_loss_kernel,
                dim=1,
                inputs=[solver.joint_kappa_elastic_effective, joint_index, 1, loss],
                device=device,
            )
        elif loss_mode == "kappa_z":
            wp.launch(
                _cable_kappa_loss_kernel,
                dim=1,
                inputs=[solver.joint_kappa_elastic_effective, joint_index, 2, loss],
                device=device,
            )
        else:
            raise ValueError(f"Unsupported loss_mode: {loss_mode}")
    tape.backward(loss)

    grad_ke = tape.gradients[model.joint_target_ke].numpy()
    grad_mass = tape.gradients[model.body_mass].numpy()
    grad_yield = tape.gradients[model.vbd.yield_bend].numpy()
    return {
        "stretch_stiffness": float(np.sum(grad_ke[dof0 + 0 : dof0 + 3])),
        "bend_stiffness": float(np.sum(grad_ke[dof0 + 3 : dof0 + 5])),
        "twist_stiffness": float(grad_ke[dof0 + 5]),
        "body_mass": float(grad_mass[child_body]),
        "yield_bend": float(grad_yield[joint_index]),
    }


def _finite_difference_gradients(
    device: str,
    iterations: int,
    stretch_stiffness: float,
    bend_stiffness: float,
    twist_stiffness: float,
    body_mass: float,
    yield_bend: float,
    rel_eps: float,
    loss_mode: str,
    offset_x: float,
    offset_y: float,
    angle_z: float,
    force_x: float,
    force_y: float,
    angle_axis: str = "z",
    system_variant: str = "rod_chain",
) -> dict[str, float]:
    values = {
        "stretch_stiffness": stretch_stiffness,
        "bend_stiffness": bend_stiffness,
        "twist_stiffness": twist_stiffness,
        "body_mass": body_mass,
        "yield_bend": yield_bend,
    }
    gradients: dict[str, float] = {}
    for name, center in values.items():
        eps = max(abs(center), 1.0e-3) * rel_eps
        plus = dict(values)
        minus = dict(values)
        plus[name] = center + eps
        minus[name] = max(1.0e-6, center - eps)
        use_one_sided = False
        if plus[name] == minus[name]:
            minus[name] = center
            use_one_sided = True
        plus_loss = _eval_loss(
            device,
            iterations,
            loss_mode=loss_mode,
            offset_x=offset_x,
            offset_y=offset_y,
            angle_z=angle_z,
            force_x=force_x,
            force_y=force_y,
            angle_axis=angle_axis,
            system_variant=system_variant,
            **plus,
        )
        minus_loss = _eval_loss(
            device,
            iterations,
            loss_mode=loss_mode,
            offset_x=offset_x,
            offset_y=offset_y,
            angle_z=angle_z,
            force_x=force_x,
            force_y=force_y,
            angle_axis=angle_axis,
            system_variant=system_variant,
            **minus,
        )
        if use_one_sided:
            gradients[name] = float((plus_loss - minus_loss) / eps)
        else:
            gradients[name] = float((plus_loss - minus_loss) / (plus[name] - minus[name]))
    return gradients


def run_runtime_gradient_diagnostic(
    device: str,
    iterations: int,
    rel_eps: float,
    loss_mode: str = "mixed",
    offset_x: float = 0.01,
    offset_y: float = 0.0,
    angle_z: float = 1.0,
    force_x: float = 0.2,
    force_y: float = 0.0,
    angle_axis: str = "z",
    system_variant: str = "rod_chain",
    base_stretch_stiffness: float = 3.0,
    base_bend_stiffness: float = 1.5,
    base_twist_stiffness: float = 1.5,
    base_body_mass: float | None = None,
    base_yield_bend: float = 0.01,
) -> dict[str, dict[str, float]]:
    if system_variant == "single_body_world_anchor":
        model, _, _, child_body, _ = _build_single_body_world_anchor_system(device, iterations)
    else:
        model, _, _, child_body, _ = _build_system(device, iterations)
    body_mass = float(model.body_mass.numpy()[child_body]) * 0.5 if base_body_mass is None else base_body_mass
    base_params = {
        "stretch_stiffness": base_stretch_stiffness,
        "bend_stiffness": base_bend_stiffness,
        "twist_stiffness": base_twist_stiffness,
        "body_mass": body_mass,
        "yield_bend": base_yield_bend,
    }
    analytic = _analytic_gradients(
        device,
        iterations,
        loss_mode=loss_mode,
        offset_x=offset_x,
        offset_y=offset_y,
        angle_z=angle_z,
        force_x=force_x,
        force_y=force_y,
        angle_axis=angle_axis,
        system_variant=system_variant,
        **base_params,
    )
    finite_difference = _finite_difference_gradients(
        device,
        iterations,
        rel_eps=rel_eps,
        loss_mode=loss_mode,
        offset_x=offset_x,
        offset_y=offset_y,
        angle_z=angle_z,
        force_x=force_x,
        force_y=force_y,
        angle_axis=angle_axis,
        system_variant=system_variant,
        **base_params,
    )
    results: dict[str, dict[str, float]] = {}
    for name in base_params:
        analytic_value = analytic[name]
        fd_value = finite_difference[name]
        rel_error = abs(analytic_value - fd_value) / max(1.0e-8, abs(analytic_value) + abs(fd_value))
        results[name] = asdict(
            RuntimeGradientCheckResult(
                analytic=analytic_value,
                finite_difference=fd_value,
                relative_error=float(rel_error),
            )
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose autodiff vs finite-difference gradients for runtime cable parameters.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--rel-eps", type=float, default=1.0e-3)
    parser.add_argument(
        "--loss-mode",
        choices=("mixed", "position", "orientation", "kappa_x", "kappa_y", "kappa_z"),
        default="mixed",
    )
    parser.add_argument("--offset-x", type=float, default=0.01)
    parser.add_argument("--offset-y", type=float, default=0.0)
    parser.add_argument("--angle-z", type=float, default=1.0)
    parser.add_argument("--force-x", type=float, default=0.2)
    parser.add_argument("--force-y", type=float, default=0.0)
    parser.add_argument("--angle-axis", choices=("x", "y", "z"), default="z")
    parser.add_argument("--system-variant", choices=("rod_chain", "single_body_world_anchor"), default="rod_chain")
    parser.add_argument("--base-stretch-stiffness", type=float, default=3.0)
    parser.add_argument("--base-bend-stiffness", type=float, default=1.5)
    parser.add_argument("--base-twist-stiffness", type=float, default=1.5)
    parser.add_argument("--base-body-mass", type=float, default=None)
    parser.add_argument("--base-yield-bend", type=float, default=0.01)
    args = parser.parse_args()

    results = run_runtime_gradient_diagnostic(
        args.device,
        args.iterations,
        args.rel_eps,
        loss_mode=args.loss_mode,
        offset_x=args.offset_x,
        offset_y=args.offset_y,
        angle_z=args.angle_z,
        force_x=args.force_x,
        force_y=args.force_y,
        angle_axis=args.angle_axis,
        system_variant=args.system_variant,
        base_stretch_stiffness=args.base_stretch_stiffness,
        base_bend_stiffness=args.base_bend_stiffness,
        base_twist_stiffness=args.base_twist_stiffness,
        base_body_mass=args.base_body_mass,
        base_yield_bend=args.base_yield_bend,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
