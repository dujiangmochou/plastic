# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# ruff: noqa: RUF059

"""
Rigid body VBD solver kernels and utilities.

This module contains all rigid body-specific kernels, device functions, data structures,
and constants for the VBD solver's rigid body domain (AVBD algorithm).

Organization:
- Constants: Solver parameters and thresholds
- Data structures: RigidForceElementAdjacencyInfo and related structs
- Device functions: Helper functions for rigid body dynamics
- Utility kernels: Adjacency building
- Pre-iteration kernels: Forward integration, warmstarting, Dahl parameter computation
- Iteration kernels: Contact accumulation, rigid body solve, dual updates
- Post-iteration kernels: Velocity updates, Dahl state updates
"""

import warp as wp

from newton._src.core.types import MAXVAL
from newton._src.math import quat_velocity
from newton._src.sim import JointType
from newton._src.solvers.solver import integrate_rigid_body

# Enable backward so cable/rigid AVBD state participates in differentiable simulation.
wp.set_module_options({"enable_backward": True})

# ---------------------------------
# Constants
# ---------------------------------

_SMALL_ANGLE_EPS = wp.constant(1.0e-7)
"""Small-angle threshold [rad] for guards and series expansions"""

_SMALL_ANGLE_EPS2 = _SMALL_ANGLE_EPS * _SMALL_ANGLE_EPS
"""Square of _SMALL_ANGLE_EPS"""

_DRIVE_LIMIT_MODE_NONE = wp.constant(0)
_DRIVE_LIMIT_MODE_LIMIT_LOWER = wp.constant(1)
_DRIVE_LIMIT_MODE_LIMIT_UPPER = wp.constant(2)
_DRIVE_LIMIT_MODE_DRIVE = wp.constant(3)

_SMALL_LENGTH_EPS = wp.constant(1.0e-9)
"""Small length tolerance (e.g., segment length checks)"""

_USE_SMALL_ANGLE_APPROX = wp.constant(True)
"""If True use first-order small-angle rotation approximation; if False use closed-form rotation update"""

_DAHL_KAPPADOT_DEADBAND = wp.constant(1.0e-6)
"""Deadband threshold for hysteresis direction selection"""

_SMOOTH_YIELD_EPS = wp.constant(1.0e-6)
"""Smoothing width for differentiable cable yield clipping"""

_NUM_CONTACT_THREADS_PER_BODY = 16
"""Threads per body for contact accumulation using strided iteration"""

_DIFF_SOLVE_REG = wp.constant(1.0e-4)
"""Extra diagonal regularization for the differentiable dense rigid solve."""

_MASS_ANGULAR_UPDATE_REG = wp.constant(1.0e-4)
"""Regularization used when differentiating angular updates through explicit inertia inversion."""


# ---------------------------------
# Helper classes and device functions
# ---------------------------------


@wp.func
def smooth_positive_part(x: float, eps: float):
    return 0.5 * (x + wp.sqrt(x * x + eps * eps))


@wp.func
def compute_cable_bending_return_mapping(
    kappa_trial: wp.vec3,
    yield_bend: float,
    plastic_flow_rate: float,
    yield_hardening: float,
    plastic_measure_prev: float,
):
    return compute_cable_bending_return_mapping_anisotropic(
        kappa_trial,
        yield_bend,
        0.0,
        0.0,
        plastic_flow_rate,
        yield_hardening,
        0.0,
        0.0,
        plastic_measure_prev,
        0.0,
        0.0,
    )


@wp.func
def compute_cable_bending_return_mapping_anisotropic(
    kappa_trial: wp.vec3,
    yield_bend: float,
    yield_bend_bend1: float,
    yield_bend_bend2: float,
    plastic_flow_rate: float,
    yield_hardening: float,
    yield_hardening_bend1: float,
    yield_hardening_bend2: float,
    plastic_measure_prev: float,
    plastic_measure_bend1_prev: float,
    plastic_measure_bend2_prev: float,
):
    """Return-map cable bending curvature onto an evolving elliptical yield surface.

    Returns ``vec4(projected_bend_x, projected_bend_y, twist, plastic_increment_mag)``.
    ``plastic_flow_rate`` in [0, 1] under-relaxes the plastic increment, while
    ``yield_hardening`` expands both ellipse radii isotropically. The per-axis
    ``yield_hardening_bend1``/``yield_hardening_bend2`` terms expand only their
    corresponding bend axis as directional plastic bending accumulates.
    When ``yield_bend_bend1`` or ``yield_bend_bend2`` is non-positive, that axis falls
    back to the isotropic ``yield_bend`` threshold.
    """
    base_yield_bend1 = yield_bend_bend1 if yield_bend_bend1 > 0.0 else yield_bend
    base_yield_bend2 = yield_bend_bend2 if yield_bend_bend2 > 0.0 else yield_bend
    flow = wp.clamp(plastic_flow_rate, 0.0, 1.0)
    hardening_iso = wp.max(yield_hardening, 0.0)
    hardening_bend1 = wp.max(yield_hardening_bend1, 0.0)
    hardening_bend2 = wp.max(yield_hardening_bend2, 0.0)
    if base_yield_bend1 <= 0.0 or base_yield_bend2 <= 0.0 or flow <= 0.0:
        return wp.vec4(kappa_trial[0], kappa_trial[1], kappa_trial[2], 0.0)

    bend_x = kappa_trial[0]
    bend_y = kappa_trial[1]
    bend_sq = bend_x * bend_x + bend_y * bend_y
    bend_norm = wp.sqrt(bend_sq)
    bend_norm_safe = wp.sqrt(bend_sq + _SMOOTH_YIELD_EPS * _SMOOTH_YIELD_EPS)
    plastic_measure_iso = wp.max(plastic_measure_prev, 0.0)
    plastic_measure_bend1 = wp.max(plastic_measure_bend1_prev, 0.0)
    plastic_measure_bend2 = wp.max(plastic_measure_bend2_prev, 0.0)
    yield_bend1_prev = wp.max(
        base_yield_bend1 + hardening_iso * plastic_measure_iso + hardening_bend1 * plastic_measure_bend1,
        0.0,
    )
    yield_bend2_prev = wp.max(
        base_yield_bend2 + hardening_iso * plastic_measure_iso + hardening_bend2 * plastic_measure_bend2,
        0.0,
    )
    ellipse_norm = wp.sqrt(
        bend_x * bend_x / (yield_bend1_prev * yield_bend1_prev + _SMOOTH_YIELD_EPS * _SMOOTH_YIELD_EPS)
        + bend_y * bend_y / (yield_bend2_prev * yield_bend2_prev + _SMOOTH_YIELD_EPS * _SMOOTH_YIELD_EPS)
    )
    yield_radius_prev = bend_norm / wp.max(ellipse_norm, 1.0e-12)
    dir_weight_bend1 = wp.abs(bend_x) / bend_norm_safe
    dir_weight_bend2 = wp.abs(bend_y) / bend_norm_safe
    effective_hardening = hardening_iso + hardening_bend1 * dir_weight_bend1 + hardening_bend2 * dir_weight_bend2
    delta_full = smooth_positive_part(bend_norm - yield_radius_prev, _SMOOTH_YIELD_EPS) / (1.0 + effective_hardening)
    delta = flow * delta_full
    projected_norm = bend_norm - delta
    scale = projected_norm / bend_norm_safe
    return wp.vec4(scale * bend_x, scale * bend_y, kappa_trial[2], delta)


@wp.func
def project_cable_bending_elastic_kappa(kappa_trial: wp.vec3, yield_bend: float):
    """Return-map cable bending curvature onto an isotropic yield surface.

    This adapts the paper's trial-state + return-mapping idea to the rope model:
    we treat the two bending components as an isotropic 2D "stress-like" vector,
    keep its direction, and project only its magnitude back to the yield radius.

    Twist remains elastic-only in the current rope model.
    """
    result = compute_cable_bending_return_mapping(kappa_trial, yield_bend, 1.0, 0.0, 0.0)
    return wp.vec3(result[0], result[1], result[2])


class vec6(wp.types.vector(length=6, dtype=wp.float32)):
    """Packed lower-triangular 3x3 matrix storage: [L00, L10, L11, L20, L21, L22]."""

    pass


@wp.func
def chol33(A: wp.mat33) -> vec6:
    """
    Compute Cholesky factorization A = L*L^T for 3x3 SPD matrix.

    Uses packed storage for lower-triangular L to save memory and improve cache efficiency.
    Packed format: [L00, L10, L11, L20, L21, L22] stores only the 6 non-zero elements.

    Algorithm: Standard column-by-column Cholesky decomposition
      Column 0: L00 = sqrt(a00), L10 = a10/L00, L20 = a20/L00
      Column 1: L11 = sqrt(a11 - L10^2), L21 = (a21 - L20*L10)/L11
      Column 2: L22 = sqrt(a22 - L20^2 - L21^2)

    Args:
        A: Symmetric positive-definite 3x3 matrix (only lower triangle is accessed)

    Returns:
        vec6: Packed lower-triangular Cholesky factor L
              Layout: [L00, L10, L11, L20, L21, L22]
              Represents: L = [[L00,   0,   0],
                               [L10, L11,   0],
                               [L20, L21, L22]]

    Note: Assumes A is SPD. No checking for negative square roots.
    """
    # Extract lower triangle (A is symmetric, only lower half needed)
    a00 = A[0, 0]
    a10 = A[1, 0]
    a11 = A[1, 1]
    a20 = A[2, 0]
    a21 = A[2, 1]
    a22 = A[2, 2]

    # Column 0: Compute first column of L
    L00 = wp.sqrt(a00)
    L10 = a10 / L00
    L20 = a20 / L00

    # Column 1: Compute second column of L
    L11 = wp.sqrt(a11 - L10 * L10)
    L21 = (a21 - L20 * L10) / L11

    # Column 2: Compute third column of L
    L22 = wp.sqrt(a22 - L20 * L20 - L21 * L21)

    # Pack into vec6: [L00, L10, L11, L20, L21, L22]
    return vec6(L00, L10, L11, L20, L21, L22)


@wp.func
def chol33_solve(Lp: vec6, b: wp.vec3) -> wp.vec3:
    """
    Solve A*x = b given packed Cholesky factorization A = L*L^T.

    Uses two-stage triangular solve:
      1. Forward substitution:  L*y = b   (solve for y)
      2. Backward substitution: L^T*x = y (solve for x)

    This is more efficient than computing A^-1 explicitly and avoids
    numerical issues from matrix inversion.

    Args:
        Lp: Packed lower-triangular Cholesky factor from chol33()
            Layout: [L00, L10, L11, L20, L21, L22]
        b: Right-hand side vector

    Returns:
        vec3: Solution x to A*x = b

    Complexity: 6 multiplies, 6 divides (optimal for 3x3)
    """
    # Unpack Cholesky factor for readability
    L00 = Lp[0]
    L10 = Lp[1]
    L11 = Lp[2]
    L20 = Lp[3]
    L21 = Lp[4]
    L22 = Lp[5]

    # Forward substitution: L*y = b
    y0 = b[0] / L00
    y1 = (b[1] - L10 * y0) / L11
    y2 = (b[2] - L20 * y0 - L21 * y1) / L22

    # Backward substitution: L^T*x = y
    x2 = y2 / L22
    x1 = (y1 - L21 * x2) / L11
    x0 = (y0 - L10 * x1 - L20 * x2) / L00

    return wp.vec3(x0, x1, x2)


@wp.func
def cable_get_kappa(q_wp: wp.quat, q_wc: wp.quat, q_wp_rest: wp.quat, q_wc_rest: wp.quat) -> wp.vec3:
    """Compute cable bending curvature vector kappa in the parent frame.

    Kappa is the rotation vector (theta*axis) from the rest-aligned relative rotation.

    Args:
        q_wp: Parent orientation (world).
        q_wc: Child orientation (world).
        q_wp_rest: Parent rest orientation (world).
        q_wc_rest: Child rest orientation (world).

    Returns:
        wp.vec3: Curvature vector kappa in parent frame (rotation vector form).
    """
    # Build R_align = R_rel * R_rel_rest^T using quaternions
    q_rel = wp.mul(wp.quat_inverse(q_wp), q_wc)
    q_rel_rest = wp.mul(wp.quat_inverse(q_wp_rest), q_wc_rest)
    q_align = wp.mul(q_rel, wp.quat_inverse(q_rel_rest))

    # Enforce shortest path (w > 0) to avoid double-cover ambiguity
    if q_align[3] < 0.0:
        q_align = wp.quat(-q_align[0], -q_align[1], -q_align[2], -q_align[3])

    # Log map to rotation vector
    axis, angle = wp.quat_to_axis_angle(q_align)
    return axis * angle


@wp.func
def compute_right_jacobian_inverse(kappa: wp.vec3) -> wp.mat33:
    """Inverse right Jacobian Jr^{-1}(kappa) for SO(3) rotation vectors.

    Args:
        kappa: Rotation vector theta*axis (any frame).

    Returns:
        wp.mat33: Jr^{-1}(kappa) in the same frame as kappa.
    """
    theta = wp.length(kappa)
    kappa_skew = wp.skew(kappa)

    if (theta < _SMALL_ANGLE_EPS) or (_USE_SMALL_ANGLE_APPROX):
        return wp.identity(3, float) + 0.5 * kappa_skew + (1.0 / 12.0) * (kappa_skew * kappa_skew)

    sin_theta = wp.sin(theta)
    cos_theta = wp.cos(theta)
    b = (1.0 / (theta * theta)) - (1.0 + cos_theta) / (2.0 * theta * sin_theta)
    return wp.identity(3, float) + 0.5 * kappa_skew + b * (kappa_skew * kappa_skew)


@wp.func
def compute_kappa_dot_analytic(
    q_wp: wp.quat,
    q_wc: wp.quat,
    q_wp_rest: wp.quat,
    q_wc_rest: wp.quat,
    omega_p_world: wp.vec3,
    omega_c_world: wp.vec3,
    kappa_now: wp.vec3,
) -> wp.vec3:
    """Analytical time derivative of curvature vector d(kappa)/dt in parent frame.

    R_align = R_rel * R_rel_rest^T represents the rotation from rest to current configuration,
    which is the same deformation measure used in cable_get_kappa. This removes the rest offset
    so bending is measured relative to the undeformed state.

    Args:
        q_wp: Parent orientation (world).
        q_wc: Child orientation (world).
        q_wp_rest: Parent rest orientation (world).
        q_wc_rest: Child rest orientation (world).
        omega_p_world: Parent angular velocity (world) [rad/s].
        omega_c_world: Child angular velocity (world) [rad/s].
        kappa_now: Current curvature vector in parent frame.

    Returns:
        wp.vec3: Curvature rate kappa_dot in parent frame [rad/s].
    """
    R_wp = wp.quat_to_matrix(q_wp)
    omega_rel_parent = wp.transpose(R_wp) * (omega_c_world - omega_p_world)

    q_rel = wp.quat_inverse(q_wp) * q_wc
    q_rel_rest = wp.quat_inverse(q_wp_rest) * q_wc_rest
    R_align = wp.quat_to_matrix(q_rel * wp.quat_inverse(q_rel_rest))

    Jr_inv = compute_right_jacobian_inverse(kappa_now)
    omega_right = wp.transpose(R_align) * omega_rel_parent
    return Jr_inv * omega_right


@wp.func
def build_joint_projectors(
    jt: int,
    joint_axis: wp.array(dtype=wp.vec3),
    qd_start: int,
    lin_count: int,
    ang_count: int,
    q_wp_rot: wp.quat,
):
    """Build orthogonal-complement projectors P_lin and P_ang for a joint.

    P = I - sum(ai * ai^T) removes free DOF directions.
    Invariant: free axes must be orthonormal for P to be a valid projector (P^2 = P).

    Args:
        jt: Joint type (JointType enum).
        joint_axis: Per-DOF axis directions.
        qd_start: Start index into joint_axis for this joint's DOFs.
        lin_count: Number of free linear DOFs (0 for most joints; 1 for PRISMATIC; 0-3 for D6).
        ang_count: Number of free angular DOFs (0 for most joints; 1 for REVOLUTE; 0-3 for D6).
        q_wp_rot: Parent joint frame rotation (world). Used to rotate linear axes to world space.

    Returns:
        (P_lin, P_ang): Orthogonal-complement projectors for linear and angular constraints.
    """
    P_lin = wp.identity(3, float)
    P_ang = wp.identity(3, float)

    if jt == JointType.PRISMATIC:
        a_w = wp.normalize(wp.quat_rotate(q_wp_rot, joint_axis[qd_start]))
        P_lin = P_lin - wp.outer(a_w, a_w)
    elif jt == JointType.D6:
        if lin_count > 0:
            a0_w = wp.normalize(wp.quat_rotate(q_wp_rot, joint_axis[qd_start]))
            P_lin = P_lin - wp.outer(a0_w, a0_w)
        if lin_count > 1:
            a1_w = wp.normalize(wp.quat_rotate(q_wp_rot, joint_axis[qd_start + 1]))
            P_lin = P_lin - wp.outer(a1_w, a1_w)
        if lin_count > 2:
            a2_w = wp.normalize(wp.quat_rotate(q_wp_rot, joint_axis[qd_start + 2]))
            P_lin = P_lin - wp.outer(a2_w, a2_w)

    if jt == JointType.REVOLUTE:
        a = wp.normalize(joint_axis[qd_start])
        P_ang = P_ang - wp.outer(a, a)
    elif jt == JointType.D6:
        if ang_count > 0:
            a0 = wp.normalize(joint_axis[qd_start + lin_count])
            P_ang = P_ang - wp.outer(a0, a0)
        if ang_count > 1:
            a1 = wp.normalize(joint_axis[qd_start + lin_count + 1])
            P_ang = P_ang - wp.outer(a1, a1)
        if ang_count > 2:
            a2 = wp.normalize(joint_axis[qd_start + lin_count + 2])
            P_ang = P_ang - wp.outer(a2, a2)

    return P_lin, P_ang


@wp.func
def evaluate_angular_constraint_force_hessian(
    q_wp: wp.quat,
    q_wc: wp.quat,
    q_wp_rest: wp.quat,
    q_wc_rest: wp.quat,
    q_wp_prev: wp.quat,
    q_wc_prev: wp.quat,
    is_parent: bool,
    k_eff: float,
    P: wp.mat33,
    kappa_plastic: wp.vec3,
    sigma0: wp.vec3,
    C_fric: wp.vec3,
    damping: float,
    dt: float,
):
    """Projected angular constraint force/Hessian using rotation-vector error (kappa).

    Unified evaluator for all joint types. Computes constraint force and Hessian
    in the constrained subspace defined by the orthogonal-complement projector P.

    Special cases by projector:
      - P = I: isotropic (CABLE bend, FIXED angular)
      - P = I - a*a^T: revolute (1 free angular axis)
      - arbitrary P: D6 (0-3 free angular axes)

    Dahl friction (sigma0, C_fric) is only valid when P = I (isotropic).
    Pass vec3(0) for both when P != I.

    Returns:
        (tau_world, H_aa, kappa, J_world) -- constraint torque and Hessian in world
        frame, plus the curvature vector and world-frame Jacobian for reuse by the
        drive/limit block.
    """
    inv_dt = 1.0 / dt

    kappa_total_vec = cable_get_kappa(q_wp, q_wc, q_wp_rest, q_wc_rest)
    # Plastic curvature shifts the elastic reference but does not change the Jacobian
    # of the geometric curvature with respect to body orientations.
    kappa_now_vec = kappa_total_vec - kappa_plastic
    kappa_perp = P * kappa_now_vec

    Jr_inv = compute_right_jacobian_inverse(kappa_total_vec)
    R_wp = wp.quat_to_matrix(q_wp)

    q_rel = wp.quat_inverse(q_wp) * q_wc
    q_rel_rest = wp.quat_inverse(q_wp_rest) * q_wc_rest
    R_align = wp.quat_to_matrix(q_rel * wp.quat_inverse(q_rel_rest))

    J_world = R_wp * (R_align * wp.transpose(Jr_inv))

    f_local = k_eff * kappa_perp + sigma0

    H_local = k_eff * P + wp.mat33(
        C_fric[0],
        0.0,
        0.0,
        0.0,
        C_fric[1],
        0.0,
        0.0,
        0.0,
        C_fric[2],
    )

    if damping > 0.0:
        omega_p_world = quat_velocity(q_wp, q_wp_prev, dt)
        omega_c_world = quat_velocity(q_wc, q_wc_prev, dt)

        dkappa_dt_vec = compute_kappa_dot_analytic(
            q_wp, q_wc, q_wp_rest, q_wc_rest, omega_p_world, omega_c_world, kappa_total_vec
        )
        dkappa_perp = P * dkappa_dt_vec
        f_damp_local = (damping * k_eff) * dkappa_perp
        f_local = f_local + f_damp_local

        k_damp = (damping * inv_dt) * k_eff
        H_local = H_local + k_damp * P

    H_aa = J_world * (H_local * wp.transpose(J_world))

    tau_world = J_world * f_local
    if not is_parent:
        tau_world = -tau_world

    return tau_world, H_aa, kappa_now_vec, J_world


@wp.func
def evaluate_linear_constraint_force_hessian(
    X_wp: wp.transform,
    X_wc: wp.transform,
    X_wp_prev: wp.transform,
    X_wc_prev: wp.transform,
    parent_pose: wp.transform,
    child_pose: wp.transform,
    parent_com: wp.vec3,
    child_com: wp.vec3,
    is_parent: bool,
    penalty_k: float,
    P: wp.mat33,
    damping: float,
    dt: float,
):
    """Projected linear constraint force/Hessian for anchor coincidence.

    Unified evaluator for all joint types. Computes C = x_c - x_p, projects
    with P, and returns force/Hessian in world frame.

    Special cases by projector:
      - P = I: isotropic (BALL, CABLE stretch, FIXED linear, REVOLUTE linear)
      - P = I - a*a^T: prismatic (1 free linear axis)
      - arbitrary P: D6 (0-3 free linear axes)

    Returns:
      - force (wp.vec3): Linear force (world)
      - torque (wp.vec3): Angular torque (world)
      - H_ll (wp.mat33): Linear-linear block
      - H_al (wp.mat33): Angular-linear block
      - H_aa (wp.mat33): Angular-angular block
    """
    x_p = wp.transform_get_translation(X_wp)
    x_c = wp.transform_get_translation(X_wc)

    if is_parent:
        com_w = wp.transform_point(parent_pose, parent_com)
        r = x_p - com_w
    else:
        com_w = wp.transform_point(child_pose, child_com)
        r = x_c - com_w

    C_vec = x_c - x_p
    C_perp = P * C_vec

    f_attachment = penalty_k * C_perp

    rx = wp.skew(r)
    K_point = penalty_k * P

    H_ll = K_point
    H_al = rx * K_point
    H_aa = wp.transpose(rx) * K_point * rx

    if damping > 0.0:
        x_p_prev = wp.transform_get_translation(X_wp_prev)
        x_c_prev = wp.transform_get_translation(X_wc_prev)
        C_vec_prev = x_c_prev - x_p_prev
        inv_dt = 1.0 / dt
        dC_dt = (C_vec - C_vec_prev) * inv_dt
        dC_dt_perp = P * dC_dt

        damping_coeff = damping * penalty_k
        f_damping = damping_coeff * dC_dt_perp
        f_attachment = f_attachment + f_damping

        damp_scale = damping * inv_dt
        H_ll_damp = damp_scale * H_ll
        H_al_damp = damp_scale * H_al
        H_aa_damp = damp_scale * H_aa

        H_ll = H_ll + H_ll_damp
        H_al = H_al + H_al_damp
        H_aa = H_aa + H_aa_damp

    force = f_attachment if is_parent else -f_attachment
    torque = wp.cross(r, force)

    return force, torque, H_ll, H_al, H_aa


# ---------------------------------
# Data structures
# ---------------------------------


@wp.struct
class RigidForceElementAdjacencyInfo:
    r"""
    Stores adjacency information for rigid bodies and their connected joints using CSR (Compressed Sparse Row) format.

    - body_adj_joints: Flattened array of joint IDs. Size is sum over all bodies of N_i, where N_i is the
      number of joints connected to body i.

    - body_adj_joints_offsets: Offset array indicating where each body's joint list starts.
      Size is |B|+1 (number of bodies + 1).
      The number of joints adjacent to body i is: body_adj_joints_offsets[i+1] - body_adj_joints_offsets[i]
    """

    # Rigid body joint adjacency
    body_adj_joints: wp.array(dtype=wp.int32)
    body_adj_joints_offsets: wp.array(dtype=wp.int32)

    def to(self, device):
        if device == self.body_adj_joints.device:
            return self
        else:
            adjacency_gpu = RigidForceElementAdjacencyInfo()
            adjacency_gpu.body_adj_joints = self.body_adj_joints.to(device)
            adjacency_gpu.body_adj_joints_offsets = self.body_adj_joints_offsets.to(device)

            return adjacency_gpu


@wp.func
def get_body_num_adjacent_joints(adjacency: RigidForceElementAdjacencyInfo, body: wp.int32):
    """Number of joints adjacent to the given body from CSR offsets."""
    return adjacency.body_adj_joints_offsets[body + 1] - adjacency.body_adj_joints_offsets[body]


@wp.func
def get_body_adjacent_joint_id(adjacency: RigidForceElementAdjacencyInfo, body: wp.int32, joint: wp.int32):
    """Joint id at local index `joint` within the body's CSR-adjacent joint list."""
    offset = adjacency.body_adj_joints_offsets[body]
    return adjacency.body_adj_joints[offset + joint]


@wp.func
def evaluate_rigid_contact_from_collision(
    body_a_index: int,
    body_b_index: int,
    body_q: wp.array(dtype=wp.transform),
    body_q_prev: wp.array(dtype=wp.transform),
    body_com: wp.array(dtype=wp.vec3),
    contact_point_a_local: wp.vec3,  # Local contact point on body A
    contact_point_b_local: wp.vec3,  # Local contact point on body B
    contact_normal: wp.vec3,  # Contact normal (A to B)
    penetration_depth: float,  # Penetration depth (> 0 when penetrating)
    contact_ke: float,  # Contact normal stiffness
    contact_kd: float,  # Contact damping coefficient
    friction_mu: float,  # Coulomb friction coefficient
    friction_epsilon: float,  # Friction regularization parameter
    dt: float,
):
    """Compute contact forces and 3x3 Hessian blocks for a rigid contact pair.

    All returned forces, torques, and Hessians are in world frame.

    Args:
        body_a_index: Body A index (-1 for static/kinematic).
        body_b_index: Body B index (-1 for static/kinematic).
        body_q: Current body transforms (world frame).
        body_q_prev: Previous body transforms (world frame) used as the
            "previous" pose for finite-difference contact-relative velocity.
        body_com: Body COM offsets (local body frame).
        contact_point_a_local: Contact point on A (local body frame).
        contact_point_b_local: Contact point on B (local body frame).
        contact_normal: Unit normal from A to B (world frame).
        penetration_depth: Penetration depth (> 0 when penetrating).
        contact_ke: Normal stiffness.
        contact_kd: Damping coefficient.
        friction_mu: Coulomb friction coefficient.
        friction_epsilon: Friction regularization length.
        dt: Time window [s] for finite-difference contact damping/friction.

    Returns:
        tuple: (force_a, torque_a, h_ll_a, h_al_a, h_aa_a,
                force_b, torque_b, h_ll_b, h_al_b, h_aa_b)
            - h_ll: Linear-linear block
            - h_al: Angular-linear block
            - h_aa: Angular-angular block
    """

    # Early exit: no penetration or zero stiffness
    if penetration_depth <= 0.0 or contact_ke <= 0.0:
        zero_vec = wp.vec3(0.0)
        zero_mat = wp.mat33(0.0)
        return (zero_vec, zero_vec, zero_mat, zero_mat, zero_mat, zero_vec, zero_vec, zero_mat, zero_mat, zero_mat)

    if body_a_index < 0:
        X_wa = wp.transform_identity()
        X_wa_prev = wp.transform_identity()
        body_a_com_local = wp.vec3(0.0)
    else:
        X_wa = body_q[body_a_index]
        X_wa_prev = body_q_prev[body_a_index]
        body_a_com_local = body_com[body_a_index]

    if body_b_index < 0:
        X_wb = wp.transform_identity()
        X_wb_prev = wp.transform_identity()
        body_b_com_local = wp.vec3(0.0)
    else:
        X_wb = body_q[body_b_index]
        X_wb_prev = body_q_prev[body_b_index]
        body_b_com_local = body_com[body_b_index]

    # Centers of mass in world coordinates
    x_com_a_now = wp.transform_point(X_wa, body_a_com_local)
    x_com_b_now = wp.transform_point(X_wb, body_b_com_local)

    # Contact points in world coordinates (current and previous)
    x_c_a_now = wp.transform_point(X_wa, contact_point_a_local)
    x_c_b_now = wp.transform_point(X_wb, contact_point_b_local)
    x_c_a_prev = wp.transform_point(X_wa_prev, contact_point_a_local)
    x_c_b_prev = wp.transform_point(X_wb_prev, contact_point_b_local)

    # Contact motion for damping and friction (finite difference velocity estimation)
    dx_a = x_c_a_now - x_c_a_prev  # Motion of contact point on A over timestep dt
    dx_b = x_c_b_now - x_c_b_prev  # Motion of contact point on B over timestep dt
    dx_rel = dx_b - dx_a  # Relative contact motion (B relative to A)

    # Contact geometry - assume contact_normal is already unit length from collision detection

    # Normal force: f = contact_ke * penetration
    n_outer = wp.outer(contact_normal, contact_normal)
    elastic_normal_load = contact_ke * penetration_depth
    f_total = contact_normal * elastic_normal_load
    K_total = contact_ke * n_outer
    normal_load = elastic_normal_load

    # Compute relative velocity for damping and friction
    v_rel = dx_rel / dt
    v_dot_n = wp.dot(contact_normal, v_rel)

    # Damping only when compressing (v_n < 0, bodies approaching)
    if contact_kd > 0.0 and v_dot_n < 0.0:
        damping_coeff = contact_kd * contact_ke
        damping_normal_load = -damping_coeff * v_dot_n
        damping_force = damping_normal_load * contact_normal
        damping_hessian = (damping_coeff / dt) * n_outer
        f_total = f_total + damping_force
        K_total = K_total + damping_hessian
        normal_load = normal_load + damping_normal_load

    # Normal load for friction (elastic + compressive damping contribution).
    # Using effective compressive normal load reduces friction-cap jitter on
    # small contact patches (e.g., thin rope against finger pads).
    normal_load = wp.max(normal_load, wp.dot(f_total, contact_normal))

    # Friction forces (isotropic, no explicit tangent basis)
    if friction_mu > 0.0 and normal_load > 0.0:
        # Tangential slip (world space)
        v_n = contact_normal * v_dot_n
        v_t = v_rel - v_n
        u = v_t * dt
        eps_u = friction_epsilon * dt

        # Projected isotropic friction (no explicit tangent basis)
        f_friction, K_friction = compute_projected_isotropic_friction(
            friction_mu, normal_load, contact_normal, u, eps_u
        )
        f_total = f_total + f_friction
        K_total = K_total + K_friction

    # Split total contact force to both bodies (Newton's 3rd law)
    force_a = -f_total  # Force on A (opposite to normal, pushes A away from B)
    force_b = f_total  # Force on B (along normal, pushes B away from A)

    # Torque arms and resulting torques
    r_a = x_c_a_now - x_com_a_now  # Moment arm from A's COM to contact point
    r_b = x_c_b_now - x_com_b_now  # Moment arm from B's COM to contact point

    # Angular/linear coupling using contact-point Jacobian J = [-[r]x, I]
    r_a_skew = wp.skew(r_a)
    r_a_skew_T_K = wp.transpose(r_a_skew) * K_total
    torque_a = wp.cross(r_a, force_a)
    h_aa_a = r_a_skew_T_K * r_a_skew
    h_al_a = -r_a_skew_T_K

    h_ll_a = K_total  # Linear-linear

    r_b_skew = wp.skew(r_b)
    r_b_skew_T_K = wp.transpose(r_b_skew) * K_total
    torque_b = wp.cross(r_b, force_b)
    h_aa_b = r_b_skew_T_K * r_b_skew
    h_al_b = -r_b_skew_T_K

    h_ll_b = K_total  # Linear-linear

    return (force_a, torque_a, h_ll_a, h_al_a, h_aa_a, force_b, torque_b, h_ll_b, h_al_b, h_aa_b)


@wp.func
def evaluate_body_particle_contact(
    particle_index: int,
    particle_pos: wp.vec3,
    particle_prev_pos: wp.vec3,
    contact_index: int,
    body_particle_contact_ke: float,
    body_particle_contact_kd: float,
    friction_mu: float,
    friction_epsilon: float,
    particle_radius: wp.array(dtype=float),
    shape_material_mu: wp.array(dtype=float),
    shape_body: wp.array(dtype=int),
    body_q: wp.array(dtype=wp.transform),
    body_q_prev: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_com: wp.array(dtype=wp.vec3),
    contact_shape: wp.array(dtype=int),
    contact_body_pos: wp.array(dtype=wp.vec3),
    contact_body_vel: wp.array(dtype=wp.vec3),
    contact_normal: wp.array(dtype=wp.vec3),
    dt: float,
):
    """
    Evaluate particle-rigid body contact force and Hessian (on particle side).

    Computes contact forces and Hessians for a particle interacting with a rigid body shape.
    The function is agnostic to whether the rigid body is static, kinematic, or dynamic.

    Contact model:
    - Normal: Linear spring-damper (stiffness: body_particle_contact_ke, damping: body_particle_contact_kd)
    - Friction: 3D projector-based Coulomb friction with IPC regularization
    - Normal direction: Points from rigid surface towards particle (into particle)

    Args:
        particle_index: Index of the particle
        particle_pos: Current particle position (world frame)
        particle_prev_pos: Previous particle position (world frame) used as the
            "previous" position for finite-difference contact-relative velocity.
        contact_index: Index in the body-particle contact arrays
        body_particle_contact_ke: Contact stiffness (model-level or AVBD adaptive)
        body_particle_contact_kd: Contact damping (model-level or AVBD averaged)
        friction_mu: Friction coefficient (model-level or AVBD averaged)
        friction_epsilon: Friction regularization distance
        particle_radius: Array of particle radii
        shape_material_mu: Array of shape friction coefficients
        shape_body: Array mapping shape index to body index
        body_q: Current body transforms
        body_q_prev: Previous body transforms (for finite-difference body
            velocity when available)
        body_qd: Body spatial velocities (fallback when no previous pose is provided)
        body_com: Body centers of mass (local frame)
        contact_shape: Array of shape indices for each soft contact
        contact_body_pos: Array of contact points (local to shape)
        contact_body_vel: Array of contact velocities (local frame)
        contact_normal: Array of contact normals (world frame, from rigid to particle)
        dt: Time window [s] used for finite-difference damping/friction.

    Returns:
        tuple[wp.vec3, wp.mat33]: (force, Hessian) on the particle (world frame)
    """
    shape_index = contact_shape[contact_index]
    body_index = shape_body[shape_index]

    X_wb = wp.transform_identity()
    X_com = wp.vec3()
    if body_index >= 0:
        X_wb = body_q[body_index]
        X_com = body_com[body_index]

    # body position in world space
    bx = wp.transform_point(X_wb, contact_body_pos[contact_index])

    n = contact_normal[contact_index]

    penetration_depth = -(wp.dot(n, particle_pos - bx) - particle_radius[particle_index])
    if penetration_depth > 0.0:
        body_contact_force_norm = penetration_depth * body_particle_contact_ke
        body_contact_force = n * body_contact_force_norm
        body_contact_hessian = body_particle_contact_ke * wp.outer(n, n)
        normal_load = body_contact_force_norm

        # Combine body-particle friction and shape material friction using geometric mean.
        mu = wp.sqrt(friction_mu * shape_material_mu[shape_index])

        dx = particle_pos - particle_prev_pos

        v_dot_n = wp.dot(n, dx) / dt
        if v_dot_n < 0.0:
            # Damping coefficient is scaled by contact stiffness (consistent with rigid-rigid)
            damping_coeff = body_particle_contact_kd * body_particle_contact_ke
            damping_normal_load = -damping_coeff * v_dot_n
            damping_hessian = (damping_coeff / dt) * wp.outer(n, n)
            body_contact_hessian = body_contact_hessian + damping_hessian
            body_contact_force = body_contact_force - damping_hessian * dx
            normal_load = normal_load + damping_normal_load


        # body velocity
        if body_q_prev:
            # if body_q_prev is available, compute velocity using finite difference method
            # this is more accurate for simulating static friction
            X_wb_prev = wp.transform_identity()
            if body_index >= 0:
                X_wb_prev = body_q_prev[body_index]
            bx_prev = wp.transform_point(X_wb_prev, contact_body_pos[contact_index])
            bv = (bx - bx_prev) / dt + wp.transform_vector(X_wb, contact_body_vel[contact_index])

        else:
            # otherwise use the instantaneous velocity
            r = bx - wp.transform_point(X_wb, X_com)
            body_v_s = wp.spatial_vector()
            if body_index >= 0:
                body_v_s = body_qd[body_index]

            body_w = wp.spatial_bottom(body_v_s)
            body_v = wp.spatial_top(body_v_s)

            # compute the body velocity at the particle position
            bv = body_v + wp.cross(body_w, r) + wp.transform_vector(X_wb, contact_body_vel[contact_index])

        relative_translation = dx - bv * dt

        # Friction using 3D projector approach (consistent with rigid-rigid contacts)
        eps_u = friction_epsilon * dt
        friction_force, friction_hessian = compute_projected_isotropic_friction(
            mu, normal_load, n, relative_translation, eps_u
        )
        body_contact_force = body_contact_force + friction_force
        body_contact_hessian = body_contact_hessian + friction_hessian
    else:
        body_contact_force = wp.vec3(0.0, 0.0, 0.0)
        body_contact_hessian = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    return body_contact_force, body_contact_hessian


@wp.func
def compute_projected_isotropic_friction(
    friction_mu: float,
    normal_load: float,
    n_hat: wp.vec3,
    slip_u: wp.vec3,
    eps_u: float,
) -> tuple[wp.vec3, wp.mat33]:
    """Isotropic Coulomb friction in world frame using projector P = I - n n^T.

    Regularization: if ||u_t|| <= eps_u, uses a linear ramp; otherwise 1/||u_t||.

    Args:
        friction_mu: Coulomb friction coefficient (>= 0).
        normal_load: Normal load magnitude (>= 0).
        n_hat: Unit contact normal (world frame).
        slip_u: Tangential slip displacement over dt (world frame).
        eps_u: Smoothing distance (same units as slip_u, > 0).

    Returns:
        tuple[wp.vec3, wp.mat33]: (force, Hessian) in world frame.
    """
    # Tangential slip in the contact tangent plane without forming P: u_t = u - n * (n dot u)
    dot_nu = wp.dot(n_hat, slip_u)
    u_t = slip_u - n_hat * dot_nu
    u_norm = wp.length(u_t)

    if u_norm > 0.0:
        # IPC-style regularization
        if u_norm > eps_u:
            f1_SF_over_x = 1.0 / u_norm
        else:
            f1_SF_over_x = (-u_norm / eps_u + 2.0) / eps_u

        # Factor common scalar; force aligned with u_t, Hessian proportional to projector
        scale = friction_mu * normal_load * f1_SF_over_x
        f = -(scale * u_t)
        K = scale * (wp.identity(3, float) - wp.outer(n_hat, n_hat))
    else:
        f = wp.vec3(0.0)
        K = wp.mat33(0.0)

    return f, K


@wp.func
def resolve_drive_limit_mode(
    q: float,
    target_pos: float,
    lim_lower: float,
    lim_upper: float,
    has_drive: bool,
    has_limits: bool,
):
    mode = _DRIVE_LIMIT_MODE_NONE
    err_pos = float(0.0)
    drive_target = target_pos
    if has_limits:
        drive_target = wp.clamp(target_pos, lim_lower, lim_upper)
        if q < lim_lower:
            mode = _DRIVE_LIMIT_MODE_LIMIT_LOWER
            err_pos = q - lim_lower
        elif q > lim_upper:
            mode = _DRIVE_LIMIT_MODE_LIMIT_UPPER
            err_pos = q - lim_upper
    if mode == _DRIVE_LIMIT_MODE_NONE and has_drive:
        mode = _DRIVE_LIMIT_MODE_DRIVE
        err_pos = q - drive_target
    return mode, err_pos


@wp.func
def compute_kappa_and_jacobian(
    q_wp: wp.quat,
    q_wc: wp.quat,
    q_wp_rest: wp.quat,
    q_wc_rest: wp.quat,
):
    kappa = cable_get_kappa(q_wp, q_wc, q_wp_rest, q_wc_rest)
    Jr_inv = compute_right_jacobian_inverse(kappa)
    R_wp = wp.quat_to_matrix(q_wp)
    q_rel = wp.quat_inverse(q_wp) * q_wc
    q_rel_rest = wp.quat_inverse(q_wp_rest) * q_wc_rest
    R_align = wp.quat_to_matrix(q_rel * wp.quat_inverse(q_rel_rest))
    J_world = R_wp * (R_align * wp.transpose(Jr_inv))
    return kappa, J_world


@wp.func
def apply_angular_drive_limit_torque(
    a: wp.vec3,
    J_world: wp.mat33,
    is_parent: bool,
    f_scalar: float,
    H_scalar: float,
):
    f_local = f_scalar * a
    H_local = H_scalar * wp.outer(a, a)
    tau = J_world * f_local
    Haa = J_world * (H_local * wp.transpose(J_world))
    if not is_parent:
        tau = -tau
    return tau, Haa


@wp.func
def apply_linear_drive_limit_force(
    axis_w: wp.vec3,
    r: wp.vec3,
    is_parent: bool,
    f_scalar: float,
    H_scalar: float,
):
    f_attachment = f_scalar * axis_w
    aa = wp.outer(axis_w, axis_w)
    K_point = H_scalar * aa
    rx = wp.skew(r)
    Hll = K_point
    Hal = rx * K_point
    Haa = wp.transpose(rx) * K_point * rx
    force = f_attachment if is_parent else -f_attachment
    torque = wp.cross(r, force)
    return force, torque, Hll, Hal, Haa


@wp.func
def evaluate_joint_force_hessian(
    body_index: int,
    joint_index: int,
    body_q: wp.array(dtype=wp.transform),
    body_q_prev: wp.array(dtype=wp.transform),
    body_q_rest: wp.array(dtype=wp.transform),
    body_com: wp.array(dtype=wp.vec3),
    joint_type: wp.array(dtype=int),
    joint_enabled: wp.array(dtype=bool),
    joint_parent: wp.array(dtype=int),
    joint_child: wp.array(dtype=int),
    joint_X_p: wp.array(dtype=wp.transform),
    joint_X_c: wp.array(dtype=wp.transform),
    joint_axis: wp.array(dtype=wp.vec3),
    joint_qd_start: wp.array(dtype=int),
    joint_constraint_start: wp.array(dtype=int),
    joint_penalty_k: wp.array(dtype=float),
    joint_penalty_kd: wp.array(dtype=float),
    joint_kappa_plastic: wp.array(dtype=wp.vec3),
    joint_sigma_start: wp.array(dtype=wp.vec3),
    joint_C_fric: wp.array(dtype=wp.vec3),
    # Drive parameters (DOF-indexed via joint_qd_start)
    joint_target_ke: wp.array(dtype=float),
    joint_target_kd: wp.array(dtype=float),
    joint_target_pos: wp.array(dtype=float),
    joint_target_vel: wp.array(dtype=float),
    # Limit parameters (DOF-indexed via joint_qd_start)
    joint_limit_lower: wp.array(dtype=float),
    joint_limit_upper: wp.array(dtype=float),
    joint_limit_ke: wp.array(dtype=float),
    joint_limit_kd: wp.array(dtype=float),
    joint_dof_dim: wp.array(dtype=int, ndim=2),
    joint_rest_angle: wp.array(dtype=float),
    dt: float,
):
    """Compute AVBD joint force and Hessian contributions for one body.

    Supported joint types: CABLE, BALL, FIXED, REVOLUTE, PRISMATIC, D6.
    Uses unified projector-based constraint evaluators for all joint types.

    Indexing:
        ``joint_constraint_start[j]`` is a solver-owned start offset into the per-constraint arrays
        (``joint_penalty_k``, ``joint_penalty_kd``). The layout is:
          - ``JointType.CABLE``: 6 scalars -> [stretch, shear1, shear2, bend1, bend2, twist]
          - ``JointType.BALL``: 1 scalar  -> [linear]
          - ``JointType.FIXED``: 2 scalars -> [linear, angular]
          - ``JointType.REVOLUTE``: 3 scalars -> [linear, angular, ang_drive_limit]
          - ``JointType.PRISMATIC``: 3 scalars -> [linear, angular, lin_drive_limit]
          - ``JointType.D6``: 2 + lin_count + ang_count scalars
            -> [linear, angular, lin_dl_0, ..., ang_dl_0, ...]
    """
    jt = joint_type[joint_index]
    if (
        jt != JointType.CABLE
        and jt != JointType.BALL
        and jt != JointType.FIXED
        and jt != JointType.REVOLUTE
        and jt != JointType.PRISMATIC
        and jt != JointType.D6
    ):
        return wp.vec3(0.0), wp.vec3(0.0), wp.mat33(0.0), wp.mat33(0.0), wp.mat33(0.0)

    if not joint_enabled[joint_index]:
        return wp.vec3(0.0), wp.vec3(0.0), wp.mat33(0.0), wp.mat33(0.0), wp.mat33(0.0)

    parent_index = joint_parent[joint_index]
    child_index = joint_child[joint_index]
    if body_index != child_index and (parent_index < 0 or body_index != parent_index):
        return wp.vec3(0.0), wp.vec3(0.0), wp.mat33(0.0), wp.mat33(0.0), wp.mat33(0.0)

    is_parent_body = parent_index >= 0 and body_index == parent_index

    X_pj = joint_X_p[joint_index]
    X_cj = joint_X_c[joint_index]

    if parent_index >= 0:
        parent_pose = body_q[parent_index]
        parent_pose_prev = body_q_prev[parent_index]
        parent_pose_rest = body_q_rest[parent_index]
        parent_com = body_com[parent_index]
    else:
        parent_pose = wp.transform(wp.vec3(0.0), wp.quat_identity())
        parent_pose_prev = parent_pose
        parent_pose_rest = parent_pose
        parent_com = wp.vec3(0.0)

    child_pose = body_q[child_index]
    child_pose_prev = body_q_prev[child_index]
    child_pose_rest = body_q_rest[child_index]
    child_com = body_com[child_index]

    X_wp = parent_pose * X_pj
    X_wc = child_pose * X_cj
    X_wp_prev = parent_pose_prev * X_pj
    X_wc_prev = child_pose_prev * X_cj
    X_wp_rest = parent_pose_rest * X_pj
    X_wc_rest = child_pose_rest * X_cj

    c_start = joint_constraint_start[joint_index]

    # Hoist quaternion extraction (shared by all angular constraints and drive/limits)
    q_wp = wp.transform_get_rotation(X_wp)
    q_wc = wp.transform_get_rotation(X_wc)
    q_wp_rest = wp.transform_get_rotation(X_wp_rest)
    q_wc_rest = wp.transform_get_rotation(X_wc_rest)
    q_wp_prev = wp.transform_get_rotation(X_wp_prev)
    q_wc_prev = wp.transform_get_rotation(X_wc_prev)

    P_I = wp.identity(3, float)
    no_plastic = wp.vec3(0.0)
    no_dahl = wp.vec3(0.0)

    if jt == JointType.CABLE:
        # 6 DOFs: [stretch, shear1, shear2, bend1, bend2, twist]
        k_stretch = joint_penalty_k[c_start + 0]
        k_shear1 = joint_penalty_k[c_start + 1]
        k_shear2 = joint_penalty_k[c_start + 2]
        k_bend1 = joint_penalty_k[c_start + 3]
        k_bend2 = joint_penalty_k[c_start + 4]
        k_twist = joint_penalty_k[c_start + 5]
        kd_stretch = joint_penalty_kd[c_start + 0]
        kd_shear1 = joint_penalty_kd[c_start + 1]
        kd_shear2 = joint_penalty_kd[c_start + 2]
        kd_bend1 = joint_penalty_kd[c_start + 3]
        kd_bend2 = joint_penalty_kd[c_start + 4]
        kd_twist = joint_penalty_kd[c_start + 5]

        total_force = wp.vec3(0.0)
        total_torque = wp.vec3(0.0)
        total_H_ll = wp.mat33(0.0)
        total_H_al = wp.mat33(0.0)
        total_H_aa = wp.mat33(0.0)

        # Cable local basis in world for linear projector axes.
        axis_x_w = wp.quat_rotate(q_wp, wp.vec3(1.0, 0.0, 0.0))
        axis_y_w = wp.quat_rotate(q_wp, wp.vec3(0.0, 1.0, 0.0))
        axis_z_w = wp.quat_rotate(q_wp, wp.vec3(0.0, 0.0, 1.0))
        P_lin_stretch = wp.outer(axis_z_w, axis_z_w)
        P_lin_shear1 = wp.outer(axis_x_w, axis_x_w)
        P_lin_shear2 = wp.outer(axis_y_w, axis_y_w)

        # Angular projector axes live in parent joint-local frame (same frame as kappa).
        axis_x_local = wp.vec3(1.0, 0.0, 0.0)
        axis_y_local = wp.vec3(0.0, 1.0, 0.0)
        axis_z_local = wp.vec3(0.0, 0.0, 1.0)
        P_ang_bend1 = wp.outer(axis_x_local, axis_x_local)
        P_ang_bend2 = wp.outer(axis_y_local, axis_y_local)
        P_ang_twist = wp.outer(axis_z_local, axis_z_local)

        # Linear DOFs
        if k_stretch > 0.0:
            force_s, torque_s, Hll_s, Hal_s, Haa_s = evaluate_linear_constraint_force_hessian(
                X_wp,
                X_wc,
                X_wp_prev,
                X_wc_prev,
                parent_pose,
                child_pose,
                parent_com,
                child_com,
                is_parent_body,
                k_stretch,
                P_lin_stretch,
                kd_stretch,
                dt,
            )
            total_force = total_force + force_s
            total_torque = total_torque + torque_s
            total_H_ll = total_H_ll + Hll_s
            total_H_al = total_H_al + Hal_s
            total_H_aa = total_H_aa + Haa_s

        if k_shear1 > 0.0:
            force_sh1, torque_sh1, Hll_sh1, Hal_sh1, Haa_sh1 = evaluate_linear_constraint_force_hessian(
                X_wp,
                X_wc,
                X_wp_prev,
                X_wc_prev,
                parent_pose,
                child_pose,
                parent_com,
                child_com,
                is_parent_body,
                k_shear1,
                P_lin_shear1,
                kd_shear1,
                dt,
            )
            total_force = total_force + force_sh1
            total_torque = total_torque + torque_sh1
            total_H_ll = total_H_ll + Hll_sh1
            total_H_al = total_H_al + Hal_sh1
            total_H_aa = total_H_aa + Haa_sh1

        if k_shear2 > 0.0:
            force_sh2, torque_sh2, Hll_sh2, Hal_sh2, Haa_sh2 = evaluate_linear_constraint_force_hessian(
                X_wp,
                X_wc,
                X_wp_prev,
                X_wc_prev,
                parent_pose,
                child_pose,
                parent_com,
                child_com,
                is_parent_body,
                k_shear2,
                P_lin_shear2,
                kd_shear2,
                dt,
            )
            total_force = total_force + force_sh2
            total_torque = total_torque + torque_sh2
            total_H_ll = total_H_ll + Hll_sh2
            total_H_al = total_H_al + Hal_sh2
            total_H_aa = total_H_aa + Haa_sh2

        # Angular DOFs
        kappa_plastic = joint_kappa_plastic[joint_index]
        sigma0 = joint_sigma_start[joint_index]
        C_fric = joint_C_fric[joint_index]

        if k_bend1 > 0.0:
            sigma0_b1 = wp.vec3(sigma0[0], 0.0, 0.0)
            C_fric_b1 = wp.vec3(C_fric[0], 0.0, 0.0)
            torque_b1, Haa_b1, kappa_b1, J_world_b1 = evaluate_angular_constraint_force_hessian(
                q_wp,
                q_wc,
                q_wp_rest,
                q_wc_rest,
                q_wp_prev,
                q_wc_prev,
                is_parent_body,
                k_bend1,
                P_ang_bend1,
                kappa_plastic,
                sigma0_b1,
                C_fric_b1,
                kd_bend1,
                dt,
            )
            total_torque = total_torque + torque_b1
            total_H_aa = total_H_aa + Haa_b1

        if k_bend2 > 0.0:
            sigma0_b2 = wp.vec3(0.0, sigma0[1], 0.0)
            C_fric_b2 = wp.vec3(0.0, C_fric[1], 0.0)
            torque_b2, Haa_b2, kappa_b2, J_world_b2 = evaluate_angular_constraint_force_hessian(
                q_wp,
                q_wc,
                q_wp_rest,
                q_wc_rest,
                q_wp_prev,
                q_wc_prev,
                is_parent_body,
                k_bend2,
                P_ang_bend2,
                kappa_plastic,
                sigma0_b2,
                C_fric_b2,
                kd_bend2,
                dt,
            )
            total_torque = total_torque + torque_b2
            total_H_aa = total_H_aa + Haa_b2

        if k_twist > 0.0:
            torque_tw, Haa_tw, kappa_tw, J_world_tw = evaluate_angular_constraint_force_hessian(
                q_wp,
                q_wc,
                q_wp_rest,
                q_wc_rest,
                q_wp_prev,
                q_wc_prev,
                is_parent_body,
                k_twist,
                P_ang_twist,
                kappa_plastic,
                no_dahl,
                no_dahl,
                kd_twist,
                dt,
            )
            total_torque = total_torque + torque_tw
            total_H_aa = total_H_aa + Haa_tw

        return total_force, total_torque, total_H_ll, total_H_al, total_H_aa

    elif jt == JointType.BALL:
        k = joint_penalty_k[c_start]
        damping = joint_penalty_kd[c_start]
        if k > 0.0:
            return evaluate_linear_constraint_force_hessian(
                X_wp,
                X_wc,
                X_wp_prev,
                X_wc_prev,
                parent_pose,
                child_pose,
                parent_com,
                child_com,
                is_parent_body,
                k,
                P_I,
                damping,
                dt,
            )
        return wp.vec3(0.0), wp.vec3(0.0), wp.mat33(0.0), wp.mat33(0.0), wp.mat33(0.0)

    elif jt == JointType.FIXED:
        k_lin = joint_penalty_k[c_start + 0]
        kd_lin = joint_penalty_kd[c_start + 0]
        if k_lin > 0.0:
            f_lin, t_lin, Hll_lin, Hal_lin, Haa_lin = evaluate_linear_constraint_force_hessian(
                X_wp,
                X_wc,
                X_wp_prev,
                X_wc_prev,
                parent_pose,
                child_pose,
                parent_com,
                child_com,
                is_parent_body,
                k_lin,
                P_I,
                kd_lin,
                dt,
            )
        else:
            f_lin = wp.vec3(0.0)
            t_lin = wp.vec3(0.0)
            Hll_lin = wp.mat33(0.0)
            Hal_lin = wp.mat33(0.0)
            Haa_lin = wp.mat33(0.0)

        k_ang = joint_penalty_k[c_start + 1]
        kd_ang = joint_penalty_kd[c_start + 1]
        if k_ang > 0.0:
            t_ang, Haa_ang, _ang_kappa, _ang_J = evaluate_angular_constraint_force_hessian(
                q_wp,
                q_wc,
                q_wp_rest,
                q_wc_rest,
                q_wp_prev,
                q_wc_prev,
                is_parent_body,
                k_ang,
                P_I,
                no_plastic,
                no_dahl,
                no_dahl,
                kd_ang,
                dt,
            )
        else:
            t_ang = wp.vec3(0.0)
            Haa_ang = wp.mat33(0.0)

        return f_lin, t_lin + t_ang, Hll_lin, Hal_lin, Haa_lin + Haa_ang

    elif jt == JointType.REVOLUTE:
        qd_start = joint_qd_start[joint_index]
        P_lin, P_ang = build_joint_projectors(jt, joint_axis, qd_start, 0, 1, q_wp)
        a = wp.normalize(joint_axis[qd_start])

        k_lin = joint_penalty_k[c_start + 0]
        kd_lin = joint_penalty_kd[c_start + 0]
        if k_lin > 0.0:
            f_lin, t_lin, Hll_lin, Hal_lin, Haa_lin = evaluate_linear_constraint_force_hessian(
                X_wp,
                X_wc,
                X_wp_prev,
                X_wc_prev,
                parent_pose,
                child_pose,
                parent_com,
                child_com,
                is_parent_body,
                k_lin,
                P_lin,
                kd_lin,
                dt,
            )
        else:
            f_lin = wp.vec3(0.0)
            t_lin = wp.vec3(0.0)
            Hll_lin = wp.mat33(0.0)
            Hal_lin = wp.mat33(0.0)
            Haa_lin = wp.mat33(0.0)

        k_ang = joint_penalty_k[c_start + 1]
        kd_ang = joint_penalty_kd[c_start + 1]

        kappa_cached = wp.vec3(0.0)
        J_world_cached = wp.mat33(0.0)
        has_cached = False

        if k_ang > 0.0:
            t_ang, Haa_ang, kappa_cached, J_world_cached = evaluate_angular_constraint_force_hessian(
                q_wp,
                q_wc,
                q_wp_rest,
                q_wc_rest,
                q_wp_prev,
                q_wc_prev,
                is_parent_body,
                k_ang,
                P_ang,
                no_plastic,
                no_dahl,
                no_dahl,
                kd_ang,
                dt,
            )
            has_cached = True
        else:
            t_ang = wp.vec3(0.0)
            Haa_ang = wp.mat33(0.0)

        # Drive + limits on free angular DOF
        dof_idx = qd_start
        model_drive_ke = joint_target_ke[dof_idx]
        drive_kd = joint_target_kd[dof_idx]
        target_pos = joint_target_pos[dof_idx]
        target_vel = joint_target_vel[dof_idx]
        lim_lower = joint_limit_lower[dof_idx]
        lim_upper = joint_limit_upper[dof_idx]
        model_limit_ke = joint_limit_ke[dof_idx]
        lim_kd = joint_limit_kd[dof_idx]

        has_drive = model_drive_ke > 0.0 or drive_kd > 0.0
        has_limits = model_limit_ke > 0.0 and (lim_lower > -MAXVAL or lim_upper < MAXVAL)

        avbd_ke = joint_penalty_k[c_start + 2]
        drive_ke = wp.min(avbd_ke, model_drive_ke)
        lim_ke = wp.min(avbd_ke, model_limit_ke)

        if has_drive or has_limits:
            inv_dt = 1.0 / dt

            if has_cached:
                kappa = kappa_cached
                J_world = J_world_cached
            else:
                kappa, J_world = compute_kappa_and_jacobian(q_wp, q_wc, q_wp_rest, q_wc_rest)

            theta = wp.dot(kappa, a)
            theta_abs = theta + joint_rest_angle[dof_idx]
            omega_p = quat_velocity(q_wp, q_wp_prev, dt)
            omega_c = quat_velocity(q_wc, q_wc_prev, dt)
            dkappa_dt = compute_kappa_dot_analytic(q_wp, q_wc, q_wp_rest, q_wc_rest, omega_p, omega_c, kappa)
            dtheta_dt = wp.dot(dkappa_dt, a)

            mode, err_pos = resolve_drive_limit_mode(theta_abs, target_pos, lim_lower, lim_upper, has_drive, has_limits)
            f_scalar = float(0.0)
            H_scalar = float(0.0)
            if mode == _DRIVE_LIMIT_MODE_LIMIT_LOWER or mode == _DRIVE_LIMIT_MODE_LIMIT_UPPER:
                lim_d = lim_kd * lim_ke
                f_scalar = lim_ke * err_pos + lim_d * dtheta_dt
                H_scalar = lim_ke + lim_d * inv_dt
            elif mode == _DRIVE_LIMIT_MODE_DRIVE:
                drive_d = drive_kd * drive_ke
                vel_err = dtheta_dt - target_vel
                f_scalar = drive_ke * err_pos + drive_d * vel_err
                H_scalar = drive_ke + drive_d * inv_dt

            if H_scalar > 0.0:
                tau_drive, Haa_drive = apply_angular_drive_limit_torque(a, J_world, is_parent_body, f_scalar, H_scalar)
                t_ang = t_ang + tau_drive
                Haa_ang = Haa_ang + Haa_drive

        return f_lin, t_lin + t_ang, Hll_lin, Hal_lin, Haa_lin + Haa_ang

    elif jt == JointType.PRISMATIC:
        qd_start = joint_qd_start[joint_index]
        axis_local = joint_axis[qd_start]
        P_lin, P_ang = build_joint_projectors(jt, joint_axis, qd_start, 1, 0, q_wp)

        k_lin = joint_penalty_k[c_start + 0]
        kd_lin = joint_penalty_kd[c_start + 0]
        if k_lin > 0.0:
            f_lin, t_lin, Hll_lin, Hal_lin, Haa_lin = evaluate_linear_constraint_force_hessian(
                X_wp,
                X_wc,
                X_wp_prev,
                X_wc_prev,
                parent_pose,
                child_pose,
                parent_com,
                child_com,
                is_parent_body,
                k_lin,
                P_lin,
                kd_lin,
                dt,
            )
        else:
            f_lin = wp.vec3(0.0)
            t_lin = wp.vec3(0.0)
            Hll_lin = wp.mat33(0.0)
            Hal_lin = wp.mat33(0.0)
            Haa_lin = wp.mat33(0.0)

        k_ang = joint_penalty_k[c_start + 1]
        kd_ang = joint_penalty_kd[c_start + 1]
        if k_ang > 0.0:
            t_ang, Haa_ang, _ang_kappa, _ang_J = evaluate_angular_constraint_force_hessian(
                q_wp,
                q_wc,
                q_wp_rest,
                q_wc_rest,
                q_wp_prev,
                q_wc_prev,
                is_parent_body,
                k_ang,
                P_ang,
                no_plastic,
                no_dahl,
                no_dahl,
                kd_ang,
                dt,
            )
        else:
            t_ang = wp.vec3(0.0)
            Haa_ang = wp.mat33(0.0)

        # Drive + limits on free linear DOF
        dof_idx = qd_start
        model_drive_ke = joint_target_ke[dof_idx]
        drive_kd = joint_target_kd[dof_idx]
        target_pos = joint_target_pos[dof_idx]
        target_vel = joint_target_vel[dof_idx]
        lim_lower = joint_limit_lower[dof_idx]
        lim_upper = joint_limit_upper[dof_idx]
        model_limit_ke = joint_limit_ke[dof_idx]
        lim_kd = joint_limit_kd[dof_idx]

        has_drive = model_drive_ke > 0.0 or drive_kd > 0.0
        has_limits = model_limit_ke > 0.0 and (lim_lower > -MAXVAL or lim_upper < MAXVAL)

        avbd_ke = joint_penalty_k[c_start + 2]
        drive_ke = wp.min(avbd_ke, model_drive_ke)
        lim_ke = wp.min(avbd_ke, model_limit_ke)

        if has_drive or has_limits:
            inv_dt = 1.0 / dt

            x_p = wp.transform_get_translation(X_wp)
            x_c = wp.transform_get_translation(X_wc)
            C_vec = x_c - x_p
            axis_w = wp.normalize(wp.quat_rotate(q_wp, axis_local))

            d_along = wp.dot(C_vec, axis_w)
            x_p_prev = wp.transform_get_translation(X_wp_prev)
            x_c_prev = wp.transform_get_translation(X_wc_prev)
            C_vec_prev = x_c_prev - x_p_prev
            dC_dt = (C_vec - C_vec_prev) * inv_dt
            dd_dt = wp.dot(dC_dt, axis_w)

            mode, err_pos = resolve_drive_limit_mode(d_along, target_pos, lim_lower, lim_upper, has_drive, has_limits)
            f_scalar = float(0.0)
            H_scalar = float(0.0)
            if mode == _DRIVE_LIMIT_MODE_LIMIT_LOWER or mode == _DRIVE_LIMIT_MODE_LIMIT_UPPER:
                lim_d = lim_kd * lim_ke
                f_scalar = lim_ke * err_pos + lim_d * dd_dt
                H_scalar = lim_ke + lim_d * inv_dt
            elif mode == _DRIVE_LIMIT_MODE_DRIVE:
                drive_d = drive_kd * drive_ke
                vel_err = dd_dt - target_vel
                f_scalar = drive_ke * err_pos + drive_d * vel_err
                H_scalar = drive_ke + drive_d * inv_dt

            if H_scalar > 0.0:
                if is_parent_body:
                    com_w = wp.transform_point(parent_pose, parent_com)
                    r = x_p - com_w
                else:
                    com_w = wp.transform_point(child_pose, child_com)
                    r = x_c - com_w

                force_drive, torque_drive, Hll_drive, Hal_drive, Haa_drive = apply_linear_drive_limit_force(
                    axis_w, r, is_parent_body, f_scalar, H_scalar
                )

                f_lin = f_lin + force_drive
                t_lin = t_lin + torque_drive
                Hll_lin = Hll_lin + Hll_drive
                Hal_lin = Hal_lin + Hal_drive
                Haa_lin = Haa_lin + Haa_drive

        return f_lin, t_lin + t_ang, Hll_lin, Hal_lin, Haa_lin + Haa_ang

    elif jt == JointType.D6:
        lin_count = joint_dof_dim[joint_index, 0]
        ang_count = joint_dof_dim[joint_index, 1]
        qd_start = joint_qd_start[joint_index]

        P_lin, P_ang = build_joint_projectors(
            jt,
            joint_axis,
            qd_start,
            lin_count,
            ang_count,
            q_wp,
        )

        total_force = wp.vec3(0.0)
        total_torque = wp.vec3(0.0)
        total_H_ll = wp.mat33(0.0)
        total_H_al = wp.mat33(0.0)
        total_H_aa = wp.mat33(0.0)

        # Linear constraint (constrained when lin_count < 3)
        k_lin = joint_penalty_k[c_start + 0]
        kd_lin = joint_penalty_kd[c_start + 0]

        if lin_count < 3 and k_lin > 0.0:
            f_l, t_l, Hll_l, Hal_l, Haa_l = evaluate_linear_constraint_force_hessian(
                X_wp,
                X_wc,
                X_wp_prev,
                X_wc_prev,
                parent_pose,
                child_pose,
                parent_com,
                child_com,
                is_parent_body,
                k_lin,
                P_lin,
                kd_lin,
                dt,
            )
            total_force = total_force + f_l
            total_torque = total_torque + t_l
            total_H_ll = total_H_ll + Hll_l
            total_H_al = total_H_al + Hal_l
            total_H_aa = total_H_aa + Haa_l

        # Angular constraint (constrained when ang_count < 3)
        k_ang = joint_penalty_k[c_start + 1]
        kd_ang = joint_penalty_kd[c_start + 1]

        kappa_cached = wp.vec3(0.0)
        J_world_cached = wp.mat33(0.0)
        has_cached = False

        if ang_count < 3 and k_ang > 0.0:
            t_ang, Haa_ang, kappa_cached, J_world_cached = evaluate_angular_constraint_force_hessian(
                q_wp,
                q_wc,
                q_wp_rest,
                q_wc_rest,
                q_wp_prev,
                q_wc_prev,
                is_parent_body,
                k_ang,
                P_ang,
                no_plastic,
                no_dahl,
                no_dahl,
                kd_ang,
                dt,
            )
            has_cached = True

            total_torque = total_torque + t_ang
            total_H_aa = total_H_aa + Haa_ang

        # Linear drives/limits (per free linear DOF)
        if lin_count > 0:
            x_p = wp.transform_get_translation(X_wp)
            x_c = wp.transform_get_translation(X_wc)
            C_vec = x_c - x_p
            q_wp_rot = q_wp
            x_p_prev = wp.transform_get_translation(X_wp_prev)
            x_c_prev = wp.transform_get_translation(X_wc_prev)
            C_vec_prev = x_c_prev - x_p_prev
            inv_dt = 1.0 / dt
            dC_dt = (C_vec - C_vec_prev) * inv_dt

            if is_parent_body:
                com_w = wp.transform_point(parent_pose, parent_com)
                r_drive = x_p - com_w
            else:
                com_w = wp.transform_point(child_pose, child_com)
                r_drive = x_c - com_w

            for li in range(3):
                if li < lin_count:
                    dof_idx = qd_start + li
                    model_drive_ke = joint_target_ke[dof_idx]
                    drive_kd = joint_target_kd[dof_idx]
                    target_pos = joint_target_pos[dof_idx]
                    target_vel = joint_target_vel[dof_idx]
                    lim_lower = joint_limit_lower[dof_idx]
                    lim_upper = joint_limit_upper[dof_idx]
                    model_limit_ke = joint_limit_ke[dof_idx]
                    lim_kd = joint_limit_kd[dof_idx]

                    has_drive = model_drive_ke > 0.0 or drive_kd > 0.0
                    has_limits = model_limit_ke > 0.0 and (lim_lower > -MAXVAL or lim_upper < MAXVAL)

                    avbd_ke = joint_penalty_k[c_start + 2 + li]
                    drive_ke = wp.min(avbd_ke, model_drive_ke)
                    lim_ke = wp.min(avbd_ke, model_limit_ke)

                    if has_drive or has_limits:
                        axis_w = wp.normalize(wp.quat_rotate(q_wp_rot, joint_axis[dof_idx]))
                        d_along = wp.dot(C_vec, axis_w)
                        dd_dt = wp.dot(dC_dt, axis_w)

                        mode, err_pos = resolve_drive_limit_mode(
                            d_along, target_pos, lim_lower, lim_upper, has_drive, has_limits
                        )
                        f_scalar = float(0.0)
                        H_scalar = float(0.0)
                        if mode == _DRIVE_LIMIT_MODE_LIMIT_LOWER or mode == _DRIVE_LIMIT_MODE_LIMIT_UPPER:
                            lim_d = lim_kd * lim_ke
                            f_scalar = lim_ke * err_pos + lim_d * dd_dt
                            H_scalar = lim_ke + lim_d * inv_dt
                        elif mode == _DRIVE_LIMIT_MODE_DRIVE:
                            drive_d = drive_kd * drive_ke
                            vel_err = dd_dt - target_vel
                            f_scalar = drive_ke * err_pos + drive_d * vel_err
                            H_scalar = drive_ke + drive_d * inv_dt

                        if H_scalar > 0.0:
                            force_drive, torque_drive, Hll_drive, Hal_drive, Haa_drive = apply_linear_drive_limit_force(
                                axis_w, r_drive, is_parent_body, f_scalar, H_scalar
                            )

                            total_force = total_force + force_drive
                            total_torque = total_torque + torque_drive
                            total_H_ll = total_H_ll + Hll_drive
                            total_H_al = total_H_al + Hal_drive
                            total_H_aa = total_H_aa + Haa_drive

        # Angular drives/limits (per free angular DOF)
        if ang_count > 0:
            inv_dt = 1.0 / dt

            if has_cached:
                kappa = kappa_cached
                J_world = J_world_cached
            else:
                kappa, J_world = compute_kappa_and_jacobian(q_wp, q_wc, q_wp_rest, q_wc_rest)

            omega_p = quat_velocity(q_wp, q_wp_prev, dt)
            omega_c = quat_velocity(q_wc, q_wc_prev, dt)
            dkappa_dt = compute_kappa_dot_analytic(q_wp, q_wc, q_wp_rest, q_wc_rest, omega_p, omega_c, kappa)

            for ai in range(3):
                if ai < ang_count:
                    dof_idx = qd_start + lin_count + ai
                    model_drive_ke = joint_target_ke[dof_idx]
                    drive_kd = joint_target_kd[dof_idx]
                    target_pos = joint_target_pos[dof_idx]
                    target_vel = joint_target_vel[dof_idx]
                    lim_lower = joint_limit_lower[dof_idx]
                    lim_upper = joint_limit_upper[dof_idx]
                    model_limit_ke = joint_limit_ke[dof_idx]
                    lim_kd = joint_limit_kd[dof_idx]

                    has_drive = model_drive_ke > 0.0 or drive_kd > 0.0
                    has_limits = model_limit_ke > 0.0 and (lim_lower > -MAXVAL or lim_upper < MAXVAL)

                    avbd_ke = joint_penalty_k[c_start + 2 + lin_count + ai]
                    drive_ke = wp.min(avbd_ke, model_drive_ke)
                    lim_ke = wp.min(avbd_ke, model_limit_ke)

                    if has_drive or has_limits:
                        a = wp.normalize(joint_axis[dof_idx])
                        theta = wp.dot(kappa, a)
                        theta_abs = theta + joint_rest_angle[dof_idx]
                        dtheta_dt = wp.dot(dkappa_dt, a)

                        mode, err_pos = resolve_drive_limit_mode(
                            theta_abs, target_pos, lim_lower, lim_upper, has_drive, has_limits
                        )
                        f_scalar = float(0.0)
                        H_scalar = float(0.0)
                        if mode == _DRIVE_LIMIT_MODE_LIMIT_LOWER or mode == _DRIVE_LIMIT_MODE_LIMIT_UPPER:
                            lim_d = lim_kd * lim_ke
                            f_scalar = lim_ke * err_pos + lim_d * dtheta_dt
                            H_scalar = lim_ke + lim_d * inv_dt
                        elif mode == _DRIVE_LIMIT_MODE_DRIVE:
                            drive_d = drive_kd * drive_ke
                            vel_err = dtheta_dt - target_vel
                            f_scalar = drive_ke * err_pos + drive_d * vel_err
                            H_scalar = drive_ke + drive_d * inv_dt

                        if H_scalar > 0.0:
                            tau_drive, Haa_drive = apply_angular_drive_limit_torque(
                                a, J_world, is_parent_body, f_scalar, H_scalar
                            )
                            total_torque = total_torque + tau_drive
                            total_H_aa = total_H_aa + Haa_drive

        return total_force, total_torque, total_H_ll, total_H_al, total_H_aa

    return wp.vec3(0.0), wp.vec3(0.0), wp.mat33(0.0), wp.mat33(0.0), wp.mat33(0.0)


# -----------------------------
# Utility kernels
# -----------------------------
@wp.kernel
def _count_num_adjacent_joints(
    joint_parent: wp.array(dtype=wp.int32),
    joint_child: wp.array(dtype=wp.int32),
    num_body_adjacent_joints: wp.array(dtype=wp.int32),
):
    joint_count = joint_parent.shape[0]
    for joint_id in range(joint_count):
        parent_id = joint_parent[joint_id]
        child_id = joint_child[joint_id]

        # Skip world joints (parent/child == -1)
        if parent_id >= 0:
            num_body_adjacent_joints[parent_id] = num_body_adjacent_joints[parent_id] + 1
        if child_id >= 0:
            num_body_adjacent_joints[child_id] = num_body_adjacent_joints[child_id] + 1


@wp.kernel
def _fill_adjacent_joints(
    joint_parent: wp.array(dtype=wp.int32),
    joint_child: wp.array(dtype=wp.int32),
    body_adjacent_joints_offsets: wp.array(dtype=wp.int32),
    body_adjacent_joints_fill_count: wp.array(dtype=wp.int32),
    body_adjacent_joints: wp.array(dtype=wp.int32),
):
    joint_count = joint_parent.shape[0]
    for joint_id in range(joint_count):
        parent_id = joint_parent[joint_id]
        child_id = joint_child[joint_id]

        # Add joint to parent body's adjacency list
        if parent_id >= 0:
            fill_count_parent = body_adjacent_joints_fill_count[parent_id]
            buffer_offset_parent = body_adjacent_joints_offsets[parent_id]
            body_adjacent_joints[buffer_offset_parent + fill_count_parent] = joint_id
            body_adjacent_joints_fill_count[parent_id] = fill_count_parent + 1

        # Add joint to child body's adjacency list
        if child_id >= 0:
            fill_count_child = body_adjacent_joints_fill_count[child_id]
            buffer_offset_child = body_adjacent_joints_offsets[child_id]
            body_adjacent_joints[buffer_offset_child + fill_count_child] = joint_id
            body_adjacent_joints_fill_count[child_id] = fill_count_child + 1


# -----------------------------
# Pre-iteration kernels (once per step)
# -----------------------------
@wp.kernel
def forward_step_rigid_bodies(
    # Inputs
    dt: float,
    gravity: wp.array(dtype=wp.vec3),
    body_world: wp.array(dtype=wp.int32),
    body_f: wp.array(dtype=wp.spatial_vector),
    body_com: wp.array(dtype=wp.vec3),
    body_inertia: wp.array(dtype=wp.mat33),
    body_inv_mass: wp.array(dtype=float),
    body_inv_inertia: wp.array(dtype=wp.mat33),
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_inertia_q: wp.array(dtype=wp.transform),
    body_q_prev: wp.array(dtype=wp.transform),
):
    """
    Forward integration step for rigid bodies in the AVBD/VBD solver.

    Snapshots ``body_q_prev`` for dynamic bodies only. Kinematic bodies keep
    the previous step's pose so contact friction sees correct velocity.

    Args:
        dt: Time step [s].
        gravity: Gravity vector array (world frame).
        body_world: World index for each body.
        body_f: External forces on bodies (spatial wrenches, world frame).
        body_com: Centers of mass (local body frame).
        body_inertia: Inertia tensors (local body frame).
        body_inv_mass: Inverse masses (0 for kinematic bodies).
        body_inv_inertia: Inverse inertia tensors (local body frame).
        body_q: Body transforms (input: start-of-step pose, output: integrated pose).
        body_qd: Body velocities (input: start-of-step velocity, output: integrated velocity).
        body_inertia_q: Inertial target body transforms for the AVBD solve (output).
        body_q_prev: Previous body transforms (output, dynamic bodies only).
    """
    tid = wp.tid()

    q_current = body_q[tid]

    # Early exit for kinematic bodies (inv_mass == 0).
    # Do not snapshot body_q_prev here: kinematic bodies need body_q_prev from previous step.
    inv_m = body_inv_mass[tid]
    if inv_m == 0.0:
        body_inertia_q[tid] = q_current
        return

    # Snapshot current pose as previous before integration (dynamic bodies only).
    body_q_prev[tid] = q_current

    # Read body state (only for dynamic bodies)
    qd_current = body_qd[tid]
    f_current = body_f[tid]
    com_local = body_com[tid]
    I_local = body_inertia[tid]
    inv_I = body_inv_inertia[tid]
    world_idx = body_world[tid]
    world_g = gravity[wp.max(world_idx, 0)]

    # Integrate rigid body motion (semi-implicit Euler, no angular damping)
    q_new, qd_new = integrate_rigid_body(
        q_current,
        qd_current,
        f_current,
        com_local,
        I_local,
        inv_m,
        inv_I,
        world_g,
        0.0,  # angular_damping = 0 (consistent with particle VBD)
        dt,
    )

    # Update current transform, velocity, and set inertial target
    body_q[tid] = q_new
    body_qd[tid] = qd_new
    body_inertia_q[tid] = q_new


@wp.kernel(module="unique", enable_backward=True)
def forward_step_rigid_bodies_differentiable(
    dt: float,
    gravity: wp.array(dtype=wp.vec3),
    body_world: wp.array(dtype=wp.int32),
    body_f: wp.array(dtype=wp.spatial_vector),
    body_com: wp.array(dtype=wp.vec3),
    body_inertia: wp.array(dtype=wp.mat33),
    body_inv_mass: wp.array(dtype=float),
    body_inv_inertia: wp.array(dtype=wp.mat33),
    body_q_in: wp.array(dtype=wp.transform),
    body_qd_in: wp.array(dtype=wp.spatial_vector),
    body_inertia_q: wp.array(dtype=wp.transform),
    body_q_prev: wp.array(dtype=wp.transform),
    body_q_work: wp.array(dtype=wp.transform),
):
    """Backward-enabled variant of ``forward_step_rigid_bodies`` for parameter identification."""
    tid = wp.tid()

    q_current = body_q_in[tid]
    inv_m = body_inv_mass[tid]
    if inv_m == 0.0:
        body_inertia_q[tid] = q_current
        body_q_work[tid] = q_current
        return

    body_q_prev[tid] = q_current

    qd_current = body_qd_in[tid]
    f_current = body_f[tid]
    com_local = body_com[tid]
    I_local = body_inertia[tid]
    inv_I = body_inv_inertia[tid]
    world_idx = body_world[tid]
    world_g = gravity[wp.max(world_idx, 0)]

    q_new, qd_new = integrate_rigid_body(
        q_current,
        qd_current,
        f_current,
        com_local,
        I_local,
        inv_m,
        inv_I,
        world_g,
        0.0,
        dt,
    )

    body_q_work[tid] = q_new
    body_inertia_q[tid] = q_new


@wp.kernel
def build_body_body_contact_lists(
    rigid_contact_count: wp.array(dtype=int),
    rigid_contact_shape0: wp.array(dtype=int),
    rigid_contact_shape1: wp.array(dtype=int),
    shape_body: wp.array(dtype=wp.int32),
    body_contact_buffer_pre_alloc: int,
    body_contact_counts: wp.array(dtype=wp.int32),
    body_contact_indices: wp.array(dtype=wp.int32),
):
    """
    Build per-body contact lists for body-centric per-color contact evaluation.

    Each contact index t_id is appended to both bodies' lists (shape0's body and
    shape1's body), enabling efficient lookup of all contacts involving a given body
    during per-body solve iterations.

    Notes:
      - body_contact_counts[b] is reset to 0 on the host before launch and
        atomically incremented here; consumers must only read the first
        body_contact_counts[b] indices for each body.
      - If a body has more than body_contact_buffer_pre_alloc contacts, extra indices
        are dropped (overflow is safely ignored here).
      - body_contact_indices is not cleared each step; only the prefix defined
        by body_contact_counts is considered valid.
    """
    t_id = wp.tid()
    if t_id >= rigid_contact_count[0]:
        return

    s0 = rigid_contact_shape0[t_id]
    s1 = rigid_contact_shape1[t_id]
    b0 = shape_body[s0] if s0 >= 0 else -1
    b1 = shape_body[s1] if s1 >= 0 else -1

    # Add contact to body0's list
    if b0 >= 0:
        idx = wp.atomic_add(body_contact_counts, b0, 1)
        if idx < body_contact_buffer_pre_alloc:
            body_contact_indices[b0 * body_contact_buffer_pre_alloc + idx] = t_id

    # Add contact to body1's list
    if b1 >= 0:
        idx = wp.atomic_add(body_contact_counts, b1, 1)
        if idx < body_contact_buffer_pre_alloc:
            body_contact_indices[b1 * body_contact_buffer_pre_alloc + idx] = t_id


@wp.kernel
def build_body_particle_contact_lists(
    body_particle_contact_count: wp.array(dtype=int),
    body_particle_contact_shape: wp.array(dtype=int),
    shape_body: wp.array(dtype=wp.int32),
    body_particle_contact_buffer_pre_alloc: int,
    body_particle_contact_counts: wp.array(dtype=wp.int32),
    body_particle_contact_indices: wp.array(dtype=wp.int32),
):
    """
    Build per-body contact lists for body-particle (particle-rigid) contacts.

    Each body-particle contact index tid (from the external contacts.soft_contact_*
    arrays) is appended to the list of the rigid body associated with
    body_particle_contact_shape[tid] via shape_body. This enables efficient
    per-body processing of particle-rigid contacts during the rigid-body solve
    (e.g., Gauss-Seidel color sweeps).

    Notes:
      - body_particle_contact_counts[b] must be zeroed on the host before launch.
      - Only the first body_particle_contact_counts[b] entries in the flat
        body_particle_contact_indices array are considered valid for body b.
      - If a body has more than body_particle_contact_buffer_pre_alloc body-particle
        contacts, extra indices are dropped (overflow is ignored safely).
    """
    tid = wp.tid()
    if tid >= body_particle_contact_count[0]:
        return

    shape = body_particle_contact_shape[tid]
    body = shape_body[shape] if shape >= 0 else -1

    if body < 0:
        return

    idx = wp.atomic_add(body_particle_contact_counts, body, 1)
    if idx < body_particle_contact_buffer_pre_alloc:
        body_particle_contact_indices[body * body_particle_contact_buffer_pre_alloc + idx] = tid


@wp.kernel
def warmstart_joints(
    # Inputs
    joint_penalty_k_max: wp.array(dtype=float),
    joint_penalty_k_min: wp.array(dtype=float),
    gamma: float,
    # Input/output
    joint_penalty_k: wp.array(dtype=float),
):
    """
    Warm-start per-scalar-constraint penalty stiffness for rigid joint constraints (runs once per step).

    Algorithm (per constraint scalar i):
      - Decay previous penalty: k <- gamma * k   (typically gamma in [0, 1])
      - Clamp to [joint_penalty_k_min[i], joint_penalty_k_max[i]] so k_min <= k <= k_max always.
    """
    i = wp.tid()

    k_prev = joint_penalty_k[i]
    k_new = wp.clamp(gamma * k_prev, joint_penalty_k_min[i], joint_penalty_k_max[i])
    joint_penalty_k[i] = k_new


@wp.kernel
def warmstart_body_body_contacts(
    rigid_contact_count: wp.array(dtype=int),
    rigid_contact_shape0: wp.array(dtype=int),
    rigid_contact_shape1: wp.array(dtype=int),
    shape_material_ke: wp.array(dtype=float),
    shape_material_kd: wp.array(dtype=float),
    shape_material_mu: wp.array(dtype=float),
    k_start_body_contact: float,
    # Outputs
    contact_penalty_k: wp.array(dtype=float),
    contact_material_ke: wp.array(dtype=float),
    contact_material_kd: wp.array(dtype=float),
    contact_material_mu: wp.array(dtype=float),
):
    """
    Warm-start contact penalties and cache material properties.

    Computes averaged material properties for each rigid contact and resets the
    AVBD penalty to a bounded initial value based on `k_start_body_contact` and the
    material stiffness.
    """
    i = wp.tid()
    if i >= rigid_contact_count[0]:
        return

    # Read shape indices
    shape_id_0 = rigid_contact_shape0[i]
    shape_id_1 = rigid_contact_shape1[i]

    # Cache averaged material properties (arithmetic mean for stiffness/damping, geometric for friction)
    avg_ke = 0.5 * (shape_material_ke[shape_id_0] + shape_material_ke[shape_id_1])
    avg_kd = 0.5 * (shape_material_kd[shape_id_0] + shape_material_kd[shape_id_1])
    avg_mu = wp.sqrt(shape_material_mu[shape_id_0] * shape_material_mu[shape_id_1])

    contact_material_ke[i] = avg_ke
    contact_material_kd[i] = avg_kd
    contact_material_mu[i] = avg_mu

    # Reset contact penalty to k_start every frame because contact indices are not persistent across frames.
    k_new = wp.min(k_start_body_contact, avg_ke)
    contact_penalty_k[i] = k_new


@wp.kernel
def warmstart_body_particle_contacts(
    body_particle_contact_count: wp.array(dtype=int),
    body_particle_contact_shape: wp.array(dtype=int),
    soft_contact_ke: float,
    soft_contact_kd: float,
    soft_contact_mu: float,
    shape_material_ke: wp.array(dtype=float),
    shape_material_kd: wp.array(dtype=float),
    shape_material_mu: wp.array(dtype=float),
    k_start_body_contact: float,
    # Outputs
    body_particle_contact_penalty_k: wp.array(dtype=float),
    body_particle_contact_material_ke: wp.array(dtype=float),
    body_particle_contact_material_kd: wp.array(dtype=float),
    body_particle_contact_material_mu: wp.array(dtype=float),
):
    """
    Warm-start body-particle (particle-rigid) contact penalties and cache material
    properties.

    The scalar inputs `soft_contact_ke/kd/mu` are the particle-side soft-contact
    material parameters (from `model.soft_contact_*`). For each body-particle
    contact, this kernel averages those particle-side values with the rigid
    shape's material parameters and resets the AVBD penalty to a bounded
    initial value based on `k_start_body_contact` and the averaged stiffness.
    """
    i = wp.tid()
    if i >= body_particle_contact_count[0]:
        return

    # Read shape index for the rigid body side
    shape_idx = body_particle_contact_shape[i]

    # Cache averaged material properties (arithmetic mean for stiffness/damping, geometric for friction)
    avg_ke = 0.5 * (soft_contact_ke + shape_material_ke[shape_idx])
    avg_kd = 0.5 * (soft_contact_kd + shape_material_kd[shape_idx])
    avg_mu = wp.sqrt(soft_contact_mu * shape_material_mu[shape_idx])

    body_particle_contact_material_ke[i] = avg_ke
    body_particle_contact_material_kd[i] = avg_kd
    body_particle_contact_material_mu[i] = avg_mu

    # Reset contact penalty to k_start every frame because contact indices are not persistent across frames.
    k_new = wp.min(k_start_body_contact, avg_ke)
    body_particle_contact_penalty_k[i] = k_new


@wp.kernel
def compute_cable_dahl_parameters(
    # Inputs
    joint_type: wp.array(dtype=int),
    joint_enabled: wp.array(dtype=bool),
    joint_parent: wp.array(dtype=int),
    joint_child: wp.array(dtype=int),
    joint_X_p: wp.array(dtype=wp.transform),
    joint_X_c: wp.array(dtype=wp.transform),
    joint_constraint_start: wp.array(dtype=int),
    joint_penalty_k_max: wp.array(dtype=float),
    body_q: wp.array(dtype=wp.transform),
    body_q_rest: wp.array(dtype=wp.transform),
    joint_kappa_plastic: wp.array(dtype=wp.vec3),
    joint_sigma_prev: wp.array(dtype=wp.vec3),
    joint_kappa_prev: wp.array(dtype=wp.vec3),
    joint_dkappa_prev: wp.array(dtype=wp.vec3),
    joint_eps_max: wp.array(dtype=float),
    joint_tau: wp.array(dtype=float),
    # Outputs
    joint_sigma_start: wp.array(dtype=wp.vec3),
    joint_C_fric: wp.array(dtype=wp.vec3),
):
    """
    Compute Dahl hysteresis parameters (sigma0, C_fric) for cable bending,
    given the current curvature state and the stored previous Dahl state.

    The outputs are:
      - sigma0: linearized friction stress at the start of the step (per component)
      - C_fric: tangent stiffness d(sigma)/d(kappa) (per component)
    """
    j = wp.tid()

    if not joint_enabled[j]:
        joint_sigma_start[j] = wp.vec3(0.0)
        joint_C_fric[j] = wp.vec3(0.0)
        return

    # Only process cable joints
    if joint_type[j] != JointType.CABLE:
        joint_sigma_start[j] = wp.vec3(0.0)
        joint_C_fric[j] = wp.vec3(0.0)
        return

    parent = joint_parent[j]
    child = joint_child[j]

    # World-parent joints are valid; child body must exist.
    if child < 0:
        joint_sigma_start[j] = wp.vec3(0.0)
        joint_C_fric[j] = wp.vec3(0.0)
        return

    # Compute joint frames in world space (current and rest only)
    if parent >= 0:
        X_wp = body_q[parent] * joint_X_p[j]
        X_wp_rest = body_q_rest[parent] * joint_X_p[j]
    else:
        X_wp = joint_X_p[j]
        X_wp_rest = joint_X_p[j]

    X_wc = body_q[child] * joint_X_c[j]
    X_wc_rest = body_q_rest[child] * joint_X_c[j]

    # Extract quaternions (current and rest configurations)
    q_wp = wp.transform_get_rotation(X_wp)
    q_wc = wp.transform_get_rotation(X_wc)
    q_wp_rest = wp.transform_get_rotation(X_wp_rest)
    q_wc_rest = wp.transform_get_rotation(X_wc_rest)

    # Compute current elastic curvature at beginning-of-step (predicted state).
    kappa_total = cable_get_kappa(q_wp, q_wc, q_wp_rest, q_wc_rest)
    kappa_now = kappa_total - joint_kappa_plastic[j]

    # Read previous state (from last converged timestep)
    kappa_prev = joint_kappa_prev[j]
    d_kappa_prev = joint_dkappa_prev[j]
    sigma_prev = joint_sigma_prev[j]

    # Read per-joint Dahl parameters (isotropic)
    eps_max = joint_eps_max[j]
    tau = joint_tau[j]

    # Use the effective per-joint bend stiffness target (cap) from cable bend slots.
    # Cable slot layout: [stretch, shear1, shear2, bend1, bend2, twist]
    c_start = joint_constraint_start[j]
    k_bend_target = 0.5 * (joint_penalty_k_max[c_start + 3] + joint_penalty_k_max[c_start + 4])

    # Friction envelope: sigma_max = k_bend_target * eps_max.

    sigma_max = k_bend_target * eps_max
    if sigma_max <= 0.0 or tau <= 0.0:
        joint_sigma_start[j] = wp.vec3(0.0)
        joint_C_fric[j] = wp.vec3(0.0)
        return

    sigma_out = wp.vec3(0.0)
    C_fric_out = wp.vec3(0.0)

    # Dahl bending hysteresis is applied to bend components only (x/y in kappa), not twist (z).
    for axis in range(2):
        kappa_i = kappa_now[axis]
        kappa_i_prev = kappa_prev[axis]
        sigma_i_prev = sigma_prev[axis]

        # Geometric curvature change
        d_kappa_i = kappa_i - kappa_i_prev

        # Direction flag based primarily on geometric change, with stored Delta-kappa fallback
        s_i = 1.0
        if d_kappa_i > _DAHL_KAPPADOT_DEADBAND:
            s_i = 1.0
        elif d_kappa_i < -_DAHL_KAPPADOT_DEADBAND:
            s_i = -1.0
        else:
            # Within deadband: maintain previous direction from stored Delta kappa
            s_i = 1.0 if d_kappa_prev[axis] >= 0.0 else -1.0
        exp_term = wp.exp(-s_i * d_kappa_i / tau)
        sigma0_i = s_i * sigma_max * (1.0 - exp_term) + sigma_i_prev * exp_term
        sigma0_i = wp.clamp(sigma0_i, -sigma_max, sigma_max)

        numerator = sigma_max - s_i * sigma0_i
        # Use geometric curvature change for the length scale
        denominator = tau + wp.abs(d_kappa_i)

        # Store pure stiffness K = numerator / (tau + |d_kappa|)
        C_fric_i = wp.max(numerator / denominator, 0.0)
        sigma_out[axis] = sigma0_i
        C_fric_out[axis] = C_fric_i

    joint_sigma_start[j] = sigma_out
    joint_C_fric[j] = C_fric_out


# -----------------------------
# Iteration kernels (per color per iteration)
# -----------------------------
@wp.kernel
def accumulate_body_body_contacts_per_body(
    dt: float,
    color_group: wp.array(dtype=wp.int32),
    body_q_prev: wp.array(dtype=wp.transform),
    body_q: wp.array(dtype=wp.transform),
    body_com: wp.array(dtype=wp.vec3),
    body_inv_mass: wp.array(dtype=float),
    friction_epsilon: float,
    contact_penalty_k: wp.array(dtype=float),
    contact_material_kd: wp.array(dtype=float),
    contact_material_mu: wp.array(dtype=float),
    rigid_contact_count: wp.array(dtype=int),
    rigid_contact_shape0: wp.array(dtype=int),
    rigid_contact_shape1: wp.array(dtype=int),
    rigid_contact_point0: wp.array(dtype=wp.vec3),
    rigid_contact_point1: wp.array(dtype=wp.vec3),
    rigid_contact_normal: wp.array(dtype=wp.vec3),
    rigid_contact_margin0: wp.array(dtype=float),
    rigid_contact_margin1: wp.array(dtype=float),
    shape_body: wp.array(dtype=wp.int32),
    body_contact_buffer_pre_alloc: int,
    body_contact_counts: wp.array(dtype=wp.int32),
    body_contact_indices: wp.array(dtype=wp.int32),
    body_forces: wp.array(dtype=wp.vec3),
    body_torques: wp.array(dtype=wp.vec3),
    body_hessian_ll: wp.array(dtype=wp.mat33),
    body_hessian_al: wp.array(dtype=wp.mat33),
    body_hessian_aa: wp.array(dtype=wp.mat33),
):
    """
    Per-body contact accumulation with _NUM_CONTACT_THREADS_PER_BODY strided threads.
    """
    tid = wp.tid()
    body_idx_in_group = tid // _NUM_CONTACT_THREADS_PER_BODY
    thread_id_within_body = tid % _NUM_CONTACT_THREADS_PER_BODY

    if body_idx_in_group >= color_group.shape[0]:
        return

    body_id = color_group[body_idx_in_group]
    if body_inv_mass[body_id] <= 0.0:
        return

    num_contacts = body_contact_counts[body_id]
    if num_contacts > body_contact_buffer_pre_alloc:
        num_contacts = body_contact_buffer_pre_alloc

    force_acc = wp.vec3(0.0)
    torque_acc = wp.vec3(0.0)
    h_ll_acc = wp.mat33(0.0)
    h_al_acc = wp.mat33(0.0)
    h_aa_acc = wp.mat33(0.0)

    i = thread_id_within_body
    while i < num_contacts:
        contact_idx = body_contact_indices[body_id * body_contact_buffer_pre_alloc + i]
        if contact_idx >= rigid_contact_count[0]:
            i += _NUM_CONTACT_THREADS_PER_BODY
            continue

        s0 = rigid_contact_shape0[contact_idx]
        s1 = rigid_contact_shape1[contact_idx]
        b0 = shape_body[s0] if s0 >= 0 else -1
        b1 = shape_body[s1] if s1 >= 0 else -1

        if b0 != body_id and b1 != body_id:
            i += _NUM_CONTACT_THREADS_PER_BODY
            continue

        cp0_local = rigid_contact_point0[contact_idx]
        cp1_local = rigid_contact_point1[contact_idx]
        contact_normal = rigid_contact_normal[contact_idx]
        cp0_world = wp.transform_point(body_q[b0], cp0_local) if b0 >= 0 else cp0_local
        cp1_world = wp.transform_point(body_q[b1], cp1_local) if b1 >= 0 else cp1_local
        thickness = rigid_contact_margin0[contact_idx] + rigid_contact_margin1[contact_idx]
        dist = wp.dot(contact_normal, cp1_world - cp0_world)
        penetration = thickness - dist

        if penetration <= _SMALL_LENGTH_EPS:
            i += _NUM_CONTACT_THREADS_PER_BODY
            continue

        contact_ke = contact_penalty_k[contact_idx]
        contact_kd = contact_material_kd[contact_idx]
        contact_mu = contact_material_mu[contact_idx]
        (
            force_0,
            torque_0,
            h_ll_0,
            h_al_0,
            h_aa_0,
            force_1,
            torque_1,
            h_ll_1,
            h_al_1,
            h_aa_1,
        ) = evaluate_rigid_contact_from_collision(
            b0,
            b1,
            body_q,
            body_q_prev,
            body_com,
            cp0_local,
            cp1_local,
            contact_normal,
            penetration,
            contact_ke,
            contact_kd,
            contact_mu,
            friction_epsilon,
            dt,
        )

        if body_id == b0:
            force_acc += force_0
            torque_acc += torque_0
            h_ll_acc += h_ll_0
            h_al_acc += h_al_0
            h_aa_acc += h_aa_0
        else:
            force_acc += force_1
            torque_acc += torque_1
            h_ll_acc += h_ll_1
            h_al_acc += h_al_1
            h_aa_acc += h_aa_1

        i += _NUM_CONTACT_THREADS_PER_BODY

    wp.atomic_add(body_forces, body_id, force_acc)
    wp.atomic_add(body_torques, body_id, torque_acc)
    wp.atomic_add(body_hessian_ll, body_id, h_ll_acc)
    wp.atomic_add(body_hessian_al, body_id, h_al_acc)
    wp.atomic_add(body_hessian_aa, body_id, h_aa_acc)


@wp.kernel
def compute_rigid_contact_forces(
    dt: float,
    # Contact data
    rigid_contact_count: wp.array(dtype=int),
    rigid_contact_shape0: wp.array(dtype=int),
    rigid_contact_shape1: wp.array(dtype=int),
    rigid_contact_point0: wp.array(dtype=wp.vec3),
    rigid_contact_point1: wp.array(dtype=wp.vec3),
    rigid_contact_normal: wp.array(dtype=wp.vec3),
    rigid_contact_thickness0: wp.array(dtype=float),
    rigid_contact_thickness1: wp.array(dtype=float),
    # Model/state
    shape_body: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    body_q_prev: wp.array(dtype=wp.transform),
    body_com: wp.array(dtype=wp.vec3),
    # Contact material properties (per-contact)
    contact_penalty_k: wp.array(dtype=float),
    contact_material_kd: wp.array(dtype=float),
    contact_material_mu: wp.array(dtype=float),
    friction_epsilon: float,
    # Outputs (length = rigid_contact_max)
    out_body0: wp.array(dtype=wp.int32),
    out_body1: wp.array(dtype=wp.int32),
    out_point0_world: wp.array(dtype=wp.vec3),
    out_point1_world: wp.array(dtype=wp.vec3),
    out_force_on_body1: wp.array(dtype=wp.vec3),
):
    """Compute per-contact forces in world space, matching the AVBD rigid contact model.

    Produces a **contact-specific** force vector (world frame) for each rigid contact.

    Conventions:
      - The computed force is the force **on body1** (shape1/body1) in world frame.
      - The force on body0 is `-out_force_on_body1`.
      - World-space contact points for both shapes are provided for wrench construction.
    """
    contact_idx = wp.tid()

    rc = rigid_contact_count[0]
    if contact_idx >= rc:
        # Fill sentinel values for inactive entries (useful when launching with rigid_contact_max)
        out_body0[contact_idx] = wp.int32(-1)
        out_body1[contact_idx] = wp.int32(-1)
        out_point0_world[contact_idx] = wp.vec3(0.0)
        out_point1_world[contact_idx] = wp.vec3(0.0)
        out_force_on_body1[contact_idx] = wp.vec3(0.0)
        return

    s0 = rigid_contact_shape0[contact_idx]
    s1 = rigid_contact_shape1[contact_idx]
    if s0 < 0 or s1 < 0:
        out_body0[contact_idx] = wp.int32(-1)
        out_body1[contact_idx] = wp.int32(-1)
        out_point0_world[contact_idx] = wp.vec3(0.0)
        out_point1_world[contact_idx] = wp.vec3(0.0)
        out_force_on_body1[contact_idx] = wp.vec3(0.0)
        return

    b0 = shape_body[s0]
    b1 = shape_body[s1]
    out_body0[contact_idx] = b0
    out_body1[contact_idx] = b1

    cp0_local = rigid_contact_point0[contact_idx]
    cp1_local = rigid_contact_point1[contact_idx]

    contact_normal = rigid_contact_normal[contact_idx]

    # Static/kinematic shapes use shape_body == -1. In that case, contact points are already in world
    # frame for that side and must not index into body_q[-1].
    cp0_world = wp.transform_point(body_q[b0], cp0_local) if b0 >= 0 else cp0_local
    cp1_world = wp.transform_point(body_q[b1], cp1_local) if b1 >= 0 else cp1_local
    out_point0_world[contact_idx] = cp0_world
    out_point1_world[contact_idx] = cp1_world

    thickness = rigid_contact_thickness0[contact_idx] + rigid_contact_thickness1[contact_idx]
    dist = wp.dot(contact_normal, cp1_world - cp0_world)
    penetration = thickness - dist

    if penetration <= _SMALL_LENGTH_EPS:
        out_force_on_body1[contact_idx] = wp.vec3(0.0)
        return

    contact_ke = contact_penalty_k[contact_idx]
    contact_kd = contact_material_kd[contact_idx]
    contact_mu = contact_material_mu[contact_idx]

    # Reuse the exact same contact model used by AVBD accumulation
    (
        _force_0,
        _torque_0,
        _h_ll_0,
        _h_al_0,
        _h_aa_0,
        force_1,
        _torque_1,
        _h_ll_1,
        _h_al_1,
        _h_aa_1,
    ) = evaluate_rigid_contact_from_collision(
        int(b0),
        int(b1),
        body_q,
        body_q_prev,
        body_com,
        cp0_local,
        cp1_local,
        contact_normal,
        penetration,
        contact_ke,
        contact_kd,
        contact_mu,
        friction_epsilon,
        dt,
    )

    out_force_on_body1[contact_idx] = force_1


@wp.kernel
def accumulate_body_particle_contacts_per_body(
    dt: float,
    color_group: wp.array(dtype=wp.int32),
    # Particle state
    particle_q: wp.array(dtype=wp.vec3),
    particle_q_prev: wp.array(dtype=wp.vec3),
    particle_radius: wp.array(dtype=float),
    # Rigid body state
    body_q_prev: wp.array(dtype=wp.transform),
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_com: wp.array(dtype=wp.vec3),
    body_inv_mass: wp.array(dtype=float),
    # AVBD body-particle soft contact penalties and material properties
    friction_epsilon: float,
    body_particle_contact_penalty_k: wp.array(dtype=float),
    body_particle_contact_material_kd: wp.array(dtype=float),
    body_particle_contact_material_mu: wp.array(dtype=float),
    # Soft contact data (body-particle)
    body_particle_contact_count: wp.array(dtype=int),
    body_particle_contact_particle: wp.array(dtype=int),
    body_particle_contact_shape: wp.array(dtype=int),
    body_particle_contact_body_pos: wp.array(dtype=wp.vec3),
    body_particle_contact_body_vel: wp.array(dtype=wp.vec3),
    body_particle_contact_normal: wp.array(dtype=wp.vec3),
    # Shape/material data
    shape_material_mu: wp.array(dtype=float),
    shape_body: wp.array(dtype=wp.int32),
    # Per-body soft-contact adjacency (body-particle)
    body_particle_contact_buffer_pre_alloc: int,
    body_particle_contact_counts: wp.array(dtype=wp.int32),
    body_particle_contact_indices: wp.array(dtype=wp.int32),
    # Outputs
    body_forces: wp.array(dtype=wp.vec3),
    body_torques: wp.array(dtype=wp.vec3),
    body_hessian_ll: wp.array(dtype=wp.mat33),
    body_hessian_al: wp.array(dtype=wp.mat33),
    body_hessian_aa: wp.array(dtype=wp.mat33),
):
    """
    Per-body accumulation of body-particle (particle-rigid) soft contact forces and
    Hessians on rigid bodies.

    This kernel mirrors the Gauss-Seidel per-body pattern used for body-body contacts,
    but iterates over body-particle contacts associated with each body via the
    precomputed body_particle_contact_* adjacency.

    For each body-particle contact, we:
      1. Reuse the particle-side contact model via evaluate_body_particle_contact to
         compute the force and Hessian on the particle using adaptive AVBD penalties.
      2. Apply the equal-and-opposite reaction force, torque, and Hessian contributions
         to the rigid body.

    Notes:
      - Only dynamic bodies (inv_mass > 0) are updated.
      - Hessian contributions are accumulated into body_hessian_ll/al/aa.
      - Uses AVBD adaptive penalty parameters (warmstarted and updated per iteration).
    """
    tid = wp.tid()
    body_idx_in_group = tid // _NUM_CONTACT_THREADS_PER_BODY
    thread_id_within_body = tid % _NUM_CONTACT_THREADS_PER_BODY

    if body_idx_in_group >= color_group.shape[0]:
        return

    body_id = color_group[body_idx_in_group]
    if body_inv_mass[body_id] <= 0.0:
        return

    num_contacts = body_particle_contact_counts[body_id]
    if num_contacts > body_particle_contact_buffer_pre_alloc:
        num_contacts = body_particle_contact_buffer_pre_alloc

    i = thread_id_within_body
    max_contacts = body_particle_contact_count[0]

    while i < num_contacts:
        contact_idx = body_particle_contact_indices[body_id * body_particle_contact_buffer_pre_alloc + i]
        if contact_idx >= max_contacts:
            i += _NUM_CONTACT_THREADS_PER_BODY
            continue

        particle_idx = body_particle_contact_particle[contact_idx]
        if particle_idx < 0:
            i += _NUM_CONTACT_THREADS_PER_BODY
            continue

        # Early penetration check to avoid unnecessary function call
        particle_pos = particle_q[particle_idx]
        X_wb = body_q[body_id]
        cp_local = body_particle_contact_body_pos[contact_idx]
        cp_world = wp.transform_point(X_wb, cp_local)
        n = body_particle_contact_normal[contact_idx]
        radius = particle_radius[particle_idx]
        penetration_depth = -(wp.dot(n, particle_pos - cp_world) - radius)

        if penetration_depth <= 0.0:
            i += _NUM_CONTACT_THREADS_PER_BODY
            continue

        # Compute contact force and Hessian on particle using AVBD adaptive penalty
        particle_prev_pos = particle_q_prev[particle_idx]

        # Read per-contact AVBD penalty and material properties
        contact_ke = body_particle_contact_penalty_k[contact_idx]
        contact_kd = body_particle_contact_material_kd[contact_idx]
        contact_mu = body_particle_contact_material_mu[contact_idx]

        force_on_particle, hessian_particle = evaluate_body_particle_contact(
            particle_idx,
            particle_pos,
            particle_prev_pos,
            contact_idx,
            contact_ke,
            contact_kd,
            contact_mu,
            friction_epsilon,
            particle_radius,
            shape_material_mu,
            shape_body,
            body_q,
            body_q_prev,
            body_qd,
            body_com,
            body_particle_contact_shape,
            body_particle_contact_body_pos,
            body_particle_contact_body_vel,
            body_particle_contact_normal,
            dt,
        )

        # Reaction on the body (Newton's 3rd law)
        f_body = -force_on_particle

        # Compute torque and Hessian contributions: tau = r x f, where r is from COM to contact point
        com_world = wp.transform_point(X_wb, body_com[body_id])
        r = cp_world - com_world
        tau_body = wp.cross(r, f_body)

        # Hessian contributions for the rigid body
        # The particle Hessian K_particle contributes to the body's linear-linear block
        # and we need to add angular-linear and angular-angular blocks from the moment arm
        K_total = hessian_particle
        r_skew = wp.skew(r)
        r_skew_T_K = wp.transpose(r_skew) * K_total

        h_ll_body = K_total  # Linear-linear block
        h_al_body = -r_skew_T_K  # Angular-linear block
        h_aa_body = r_skew_T_K * r_skew  # Angular-angular block

        wp.atomic_add(body_forces, body_id, f_body)
        wp.atomic_add(body_torques, body_id, tau_body)
        wp.atomic_add(body_hessian_ll, body_id, h_ll_body)
        wp.atomic_add(body_hessian_al, body_id, h_al_body)
        wp.atomic_add(body_hessian_aa, body_id, h_aa_body)

        i += _NUM_CONTACT_THREADS_PER_BODY


@wp.kernel
def solve_rigid_body(
    dt: float,
    body_ids_in_color: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    body_q_prev: wp.array(dtype=wp.transform),
    body_q_rest: wp.array(dtype=wp.transform),
    body_mass: wp.array(dtype=float),
    body_inv_mass: wp.array(dtype=float),
    body_inertia: wp.array(dtype=wp.mat33),
    body_inertia_q: wp.array(dtype=wp.transform),
    body_com: wp.array(dtype=wp.vec3),
    adjacency: RigidForceElementAdjacencyInfo,
    # Joint data
    joint_type: wp.array(dtype=int),
    joint_enabled: wp.array(dtype=bool),
    joint_parent: wp.array(dtype=int),
    joint_child: wp.array(dtype=int),
    joint_X_p: wp.array(dtype=wp.transform),
    joint_X_c: wp.array(dtype=wp.transform),
    joint_axis: wp.array(dtype=wp.vec3),
    joint_qd_start: wp.array(dtype=int),
    joint_constraint_start: wp.array(dtype=int),
    # AVBD per-constraint penalty state (scalar constraints indexed via joint_constraint_start)
    joint_penalty_k: wp.array(dtype=float),
    joint_penalty_kd: wp.array(dtype=float),
    joint_kappa_plastic: wp.array(dtype=wp.vec3),
    # Dahl hysteresis parameters (frozen for this timestep, component-wise vec3 per joint)
    joint_sigma_start: wp.array(dtype=wp.vec3),
    joint_C_fric: wp.array(dtype=wp.vec3),
    # Drive parameters (DOF-indexed via joint_qd_start)
    joint_target_ke: wp.array(dtype=float),
    joint_target_kd: wp.array(dtype=float),
    joint_target_pos: wp.array(dtype=float),
    joint_target_vel: wp.array(dtype=float),
    # Limit parameters (DOF-indexed via joint_qd_start)
    joint_limit_lower: wp.array(dtype=float),
    joint_limit_upper: wp.array(dtype=float),
    joint_limit_ke: wp.array(dtype=float),
    joint_limit_kd: wp.array(dtype=float),
    joint_dof_dim: wp.array(dtype=int, ndim=2),
    joint_rest_angle: wp.array(dtype=float),
    external_forces: wp.array(dtype=wp.vec3),
    external_torques: wp.array(dtype=wp.vec3),
    external_hessian_ll: wp.array(dtype=wp.mat33),  # Linear-linear block from rigid contacts
    external_hessian_al: wp.array(dtype=wp.mat33),  # Angular-linear coupling block from rigid contacts
    external_hessian_aa: wp.array(dtype=wp.mat33),  # Angular-angular block from rigid contacts
    # Output
    body_q_new: wp.array(dtype=wp.transform),
):
    """
    AVBD solve step for rigid bodies using block Cholesky decomposition.

    Solves the 6-DOF rigid body system by assembling inertial, joint, and collision
    contributions into a 6x6 block system:

        [ H_ll   H_al^T ]
        [ H_al   H_aa   ]

    and solving via Schur complement.
    Consistent with VBD particle solve pattern: inertia + external + constraint forces.

    Algorithm:
      1. Compute inertial forces/Hessians
      2. Accumulate external forces/Hessians from rigid contacts
      3. Accumulate joint forces/Hessians from adjacent joints
      4. Solve 6x6 block system via Schur complement: S = A - C*M^-1*C^T
      5. Update pose: rotation from angular increment, position from linear increment

    Args:
        dt: Time step.
        body_ids_in_color: Body indices in current color group (for parallel coloring).
        body_q_prev: Previous body transforms (for damping and friction).
        body_q_rest: Rest transforms (for joint targets).
        body_mass: Body masses.
        body_inv_mass: Inverse masses (0 for kinematic bodies).
        body_inertia: Inertia tensors (local body frame).
        body_inertia_q: Inertial target transforms (from forward integration).
        body_com: Center of mass offsets (local body frame).
        adjacency: Body-joint adjacency (CSR format).
        joint_*: Joint configuration arrays.
        joint_penalty_k: AVBD per-constraint penalty stiffness (one scalar per solver constraint component).
        joint_kappa_plastic: Per-joint plastic curvature offsets applied to cable angular constraints.
        joint_sigma_start: Dahl hysteresis state at start of step.
        joint_C_fric: Dahl friction configuration per joint.
        external_forces: External linear forces from rigid contacts.
        external_torques: External angular torques from rigid contacts.
        external_hessian_ll: Linear-linear Hessian block (3x3) from rigid contacts.
        external_hessian_al: Angular-linear coupling Hessian block (3x3) from rigid contacts.
        external_hessian_aa: Angular-angular Hessian block (3x3) from rigid contacts.
        body_q: Current body transforms (input).
        body_q_new: Updated body transforms (output) for the current solve sweep.

    Note:
      - All forces, torques, and Hessian blocks are expressed in the world frame.
    """
    tid = wp.tid()
    body_index = body_ids_in_color[tid]

    q_current = body_q[body_index]

    # Early exit for kinematic bodies
    if body_inv_mass[body_index] == 0.0:
        body_q_new[body_index] = q_current
        return

    # Inertial force and Hessian
    dt_sqr_reciprocal = 1.0 / (dt * dt)

    # Read body properties
    q_inertial = body_inertia_q[body_index]
    body_com_local = body_com[body_index]
    m = body_mass[body_index]
    I_body = body_inertia[body_index]

    # Extract poses
    pos_current = wp.transform_get_translation(q_current)
    rot_current = wp.transform_get_rotation(q_current)
    pos_star = wp.transform_get_translation(q_inertial)
    rot_star = wp.transform_get_rotation(q_inertial)

    # Compute COM positions
    com_current = pos_current + wp.quat_rotate(rot_current, body_com_local)
    com_star = pos_star + wp.quat_rotate(rot_star, body_com_local)

    # Linear inertial force and Hessian
    inertial_coeff = m * dt_sqr_reciprocal
    f_lin = (com_star - com_current) * inertial_coeff

    # Compute relative rotation via quaternion difference
    # dq = q_current^-1 * q_star
    q_delta = wp.mul(wp.quat_inverse(rot_current), rot_star)

    # Enforce shortest path (w > 0) to avoid double-cover ambiguity
    if q_delta[3] < 0.0:
        q_delta = wp.quat(-q_delta[0], -q_delta[1], -q_delta[2], -q_delta[3])

    # Rotation vector
    axis_body, angle_body = wp.quat_to_axis_angle(q_delta)
    theta_body = axis_body * angle_body

    # Angular inertial torque
    tau_body = I_body * (theta_body * dt_sqr_reciprocal)
    tau_world = wp.quat_rotate(rot_current, tau_body)

    # Angular Hessian in world frame: use full inertia (supports off-diagonal products of inertia)
    R_cur = wp.quat_to_matrix(rot_current)
    I_world = R_cur * I_body * wp.transpose(R_cur)
    angular_hessian = dt_sqr_reciprocal * I_world

    # Accumulate external forces (rigid contacts)
    # Read external contributions
    ext_torque = external_torques[body_index]
    ext_force = external_forces[body_index]
    ext_h_aa = external_hessian_aa[body_index]
    ext_h_al = external_hessian_al[body_index]
    ext_h_ll = external_hessian_ll[body_index]

    f_torque = tau_world + ext_torque
    f_force = f_lin + ext_force

    h_aa = angular_hessian + ext_h_aa
    h_al = ext_h_al
    h_ll = wp.mat33(
        ext_h_ll[0, 0] + inertial_coeff,
        ext_h_ll[0, 1],
        ext_h_ll[0, 2],
        ext_h_ll[1, 0],
        ext_h_ll[1, 1] + inertial_coeff,
        ext_h_ll[1, 2],
        ext_h_ll[2, 0],
        ext_h_ll[2, 1],
        ext_h_ll[2, 2] + inertial_coeff,
    )

    # Accumulate joint forces (constraints)
    num_adj_joints = get_body_num_adjacent_joints(adjacency, body_index)
    for joint_counter in range(num_adj_joints):
        joint_idx = get_body_adjacent_joint_id(adjacency, body_index, joint_counter)

        joint_force, joint_torque, joint_H_ll, joint_H_al, joint_H_aa = evaluate_joint_force_hessian(
            body_index,
            joint_idx,
            body_q,
            body_q_prev,
            body_q_rest,
            body_com,
            joint_type,
            joint_enabled,
            joint_parent,
            joint_child,
            joint_X_p,
            joint_X_c,
            joint_axis,
            joint_qd_start,
            joint_constraint_start,
            joint_penalty_k,
            joint_penalty_kd,
            joint_kappa_plastic,
            joint_sigma_start,
            joint_C_fric,
            joint_target_ke,
            joint_target_kd,
            joint_target_pos,
            joint_target_vel,
            joint_limit_lower,
            joint_limit_upper,
            joint_limit_ke,
            joint_limit_kd,
            joint_dof_dim,
            joint_rest_angle,
            dt,
        )

        f_force = f_force + joint_force
        f_torque = f_torque + joint_torque

        h_ll = h_ll + joint_H_ll
        h_al = h_al + joint_H_al
        h_aa = h_aa + joint_H_aa

    # Solve 6x6 block system via Schur complement
    # Regularize angular Hessian (in-place)
    trA = wp.trace(h_aa) / 3.0
    epsA = 1.0e-9 * (trA + 1.0)
    h_aa[0, 0] = h_aa[0, 0] + epsA
    h_aa[1, 1] = h_aa[1, 1] + epsA
    h_aa[2, 2] = h_aa[2, 2] + epsA

    # Factorize linear Hessian
    Lm_p = chol33(h_ll)

    # Compute M^-1 * f_force
    MinvF = chol33_solve(Lm_p, f_force)

    # Compute H_ll^{-1} * (H_al^T)
    C_r0 = wp.vec3(h_al[0, 0], h_al[0, 1], h_al[0, 2])
    C_r1 = wp.vec3(h_al[1, 0], h_al[1, 1], h_al[1, 2])
    C_r2 = wp.vec3(h_al[2, 0], h_al[2, 1], h_al[2, 2])

    X0 = chol33_solve(Lm_p, C_r0)
    X1 = chol33_solve(Lm_p, C_r1)
    X2 = chol33_solve(Lm_p, C_r2)

    # Columns are the solved vectors X0, X1, X2
    MinvCt = wp.mat33(X0[0], X1[0], X2[0], X0[1], X1[1], X2[1], X0[2], X1[2], X2[2])

    # Compute Schur complement
    S = h_aa - (h_al * MinvCt)

    # Factorize Schur complement
    Ls_p = chol33(S)

    # Solve for angular increment
    rhs_w = f_torque - (h_al * MinvF)
    w_world = chol33_solve(Ls_p, rhs_w)

    # Solve for linear increment
    Ct_w = wp.transpose(h_al) * w_world
    x_inc = chol33_solve(Lm_p, f_force - Ct_w)

    # Update pose from increments
    # Convert angular increment to quaternion
    ang_mag = wp.length(w_world)
    if ang_mag > _SMALL_ANGLE_EPS:
        dq_world = wp.quat_from_axis_angle(w_world / ang_mag, ang_mag)
    else:
        half_w = w_world * 0.5
        dq_world = wp.quat(half_w[0], half_w[1], half_w[2], 1.0)
        dq_world = wp.normalize(dq_world)

    # Apply rotation
    rot_new = wp.mul(dq_world, rot_current)
    rot_new = wp.normalize(rot_new)

    # Update position
    com_new = com_current + x_inc
    pos_new = com_new - wp.quat_rotate(rot_new, body_com_local)

    body_q_new[body_index] = wp.transform(pos_new, rot_new)


@wp.kernel(module="unique", enable_backward=True)
def solve_rigid_body_differentiable(
    dt: float,
    body_ids_in_color: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    body_q_prev: wp.array(dtype=wp.transform),
    body_q_rest: wp.array(dtype=wp.transform),
    body_mass: wp.array(dtype=float),
    body_inv_mass: wp.array(dtype=float),
    body_inertia: wp.array(dtype=wp.mat33),
    body_inv_inertia: wp.array(dtype=wp.mat33),
    body_inertia_q: wp.array(dtype=wp.transform),
    body_com: wp.array(dtype=wp.vec3),
    adjacency: RigidForceElementAdjacencyInfo,
    joint_type: wp.array(dtype=int),
    joint_enabled: wp.array(dtype=bool),
    joint_parent: wp.array(dtype=int),
    joint_child: wp.array(dtype=int),
    joint_X_p: wp.array(dtype=wp.transform),
    joint_X_c: wp.array(dtype=wp.transform),
    joint_axis: wp.array(dtype=wp.vec3),
    joint_qd_start: wp.array(dtype=int),
    joint_constraint_start: wp.array(dtype=int),
    joint_penalty_k: wp.array(dtype=float),
    joint_penalty_kd: wp.array(dtype=float),
    joint_kappa_plastic: wp.array(dtype=wp.vec3),
    joint_sigma_start: wp.array(dtype=wp.vec3),
    joint_C_fric: wp.array(dtype=wp.vec3),
    joint_target_ke: wp.array(dtype=float),
    joint_target_kd: wp.array(dtype=float),
    joint_target_pos: wp.array(dtype=float),
    joint_target_vel: wp.array(dtype=float),
    joint_limit_lower: wp.array(dtype=float),
    joint_limit_upper: wp.array(dtype=float),
    joint_limit_ke: wp.array(dtype=float),
    joint_limit_kd: wp.array(dtype=float),
    joint_dof_dim: wp.array(dtype=int, ndim=2),
    joint_rest_angle: wp.array(dtype=float),
    external_forces: wp.array(dtype=wp.vec3),
    external_torques: wp.array(dtype=wp.vec3),
    external_hessian_ll: wp.array(dtype=wp.mat33),
    external_hessian_al: wp.array(dtype=wp.mat33),
    external_hessian_aa: wp.array(dtype=wp.mat33),
    body_q_new: wp.array(dtype=wp.transform),
):
    """Backward-friendly explicit rigid correction step for parameter-identification mode."""
    tid = wp.tid()
    body_index = body_ids_in_color[tid]

    q_current = body_q[body_index]
    if body_inv_mass[body_index] == 0.0:
        body_q_new[body_index] = q_current
        return

    body_com_local = body_com[body_index]
    I_body = body_inertia[body_index]

    pos_current = wp.transform_get_translation(q_current)
    rot_current = wp.transform_get_rotation(q_current)
    com_current = pos_current + wp.quat_rotate(rot_current, body_com_local)

    ext_torque = external_torques[body_index]
    ext_force = external_forces[body_index]
    f_torque = ext_torque
    f_force = ext_force

    num_adj_joints = get_body_num_adjacent_joints(adjacency, body_index)
    for joint_counter in range(num_adj_joints):
        joint_idx = get_body_adjacent_joint_id(adjacency, body_index, joint_counter)
        joint_force, joint_torque, _, _, _ = evaluate_joint_force_hessian(
            body_index,
            joint_idx,
            body_q,
            body_q_prev,
            body_q_rest,
            body_com,
            joint_type,
            joint_enabled,
            joint_parent,
            joint_child,
            joint_X_p,
            joint_X_c,
            joint_axis,
            joint_qd_start,
            joint_constraint_start,
            joint_penalty_k,
            joint_penalty_kd,
            joint_kappa_plastic,
            joint_sigma_start,
            joint_C_fric,
            joint_target_ke,
            joint_target_kd,
            joint_target_pos,
            joint_target_vel,
            joint_limit_lower,
            joint_limit_upper,
            joint_limit_ke,
            joint_limit_kd,
            joint_dof_dim,
            joint_rest_angle,
            dt,
        )
        f_force = f_force + joint_force
        f_torque = f_torque + joint_torque

    x_inc = body_inv_mass[body_index] * f_force * (dt * dt)

    R_cur = wp.quat_to_matrix(rot_current)
    I_world = R_cur * I_body * wp.transpose(R_cur)
    rot_reg = _MASS_ANGULAR_UPDATE_REG * (wp.trace(I_world) / 3.0 + 1.0)
    I_world_reg = I_world
    I_world_reg[0, 0] = I_world_reg[0, 0] + rot_reg
    I_world_reg[1, 1] = I_world_reg[1, 1] + rot_reg
    I_world_reg[2, 2] = I_world_reg[2, 2] + rot_reg
    w_world = wp.inverse(I_world_reg) * (f_torque * (dt * dt))

    if _USE_SMALL_ANGLE_APPROX:
        half_w = w_world * 0.5
        dq_world = wp.quat(half_w[0], half_w[1], half_w[2], 1.0)
        dq_world = wp.normalize(dq_world)
    else:
        ang_mag = wp.length(w_world)
        if ang_mag > _SMALL_ANGLE_EPS:
            dq_world = wp.quat_from_axis_angle(w_world / ang_mag, ang_mag)
        else:
            half_w = w_world * 0.5
            dq_world = wp.quat(half_w[0], half_w[1], half_w[2], 1.0)
            dq_world = wp.normalize(dq_world)

    rot_new = wp.normalize(wp.mul(dq_world, rot_current))
    com_new = com_current + x_inc
    pos_new = com_new - wp.quat_rotate(rot_new, body_com_local)
    body_q_new[body_index] = wp.transform(pos_new, rot_new)


@wp.kernel(module="unique", enable_backward=True)
def solve_rigid_body_differentiable_dense_color(
    dt: float,
    current_color: int,
    body_colors: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    body_q_prev: wp.array(dtype=wp.transform),
    body_q_rest: wp.array(dtype=wp.transform),
    body_mass: wp.array(dtype=float),
    body_inv_mass: wp.array(dtype=float),
    body_inertia: wp.array(dtype=wp.mat33),
    body_inv_inertia: wp.array(dtype=wp.mat33),
    body_inertia_q: wp.array(dtype=wp.transform),
    body_com: wp.array(dtype=wp.vec3),
    adjacency: RigidForceElementAdjacencyInfo,
    joint_type: wp.array(dtype=int),
    joint_enabled: wp.array(dtype=bool),
    joint_parent: wp.array(dtype=int),
    joint_child: wp.array(dtype=int),
    joint_X_p: wp.array(dtype=wp.transform),
    joint_X_c: wp.array(dtype=wp.transform),
    joint_axis: wp.array(dtype=wp.vec3),
    joint_qd_start: wp.array(dtype=int),
    joint_constraint_start: wp.array(dtype=int),
    joint_penalty_k: wp.array(dtype=float),
    joint_penalty_kd: wp.array(dtype=float),
    joint_kappa_plastic: wp.array(dtype=wp.vec3),
    joint_sigma_start: wp.array(dtype=wp.vec3),
    joint_C_fric: wp.array(dtype=wp.vec3),
    joint_target_ke: wp.array(dtype=float),
    joint_target_kd: wp.array(dtype=float),
    joint_target_pos: wp.array(dtype=float),
    joint_target_vel: wp.array(dtype=float),
    joint_limit_lower: wp.array(dtype=float),
    joint_limit_upper: wp.array(dtype=float),
    joint_limit_ke: wp.array(dtype=float),
    joint_limit_kd: wp.array(dtype=float),
    joint_dof_dim: wp.array(dtype=int, ndim=2),
    joint_rest_angle: wp.array(dtype=float),
    external_forces: wp.array(dtype=wp.vec3),
    external_torques: wp.array(dtype=wp.vec3),
    external_hessian_ll: wp.array(dtype=wp.mat33),
    external_hessian_al: wp.array(dtype=wp.mat33),
    external_hessian_aa: wp.array(dtype=wp.mat33),
    body_q_new: wp.array(dtype=wp.transform),
):
    """Dense-color differentiable rigid solve for runtime-parameter identification.

    This avoids gather/scatter indexing through `body_ids_in_color` while preserving
    the same per-color semantics as the regular solver.
    """
    body_index = wp.tid()
    q_current = body_q[body_index]

    if body_colors[body_index] != current_color or body_inv_mass[body_index] == 0.0:
        body_q_new[body_index] = q_current
        return

    body_com_local = body_com[body_index]
    I_body = body_inertia[body_index]

    pos_current = wp.transform_get_translation(q_current)
    rot_current = wp.transform_get_rotation(q_current)
    com_current = pos_current + wp.quat_rotate(rot_current, body_com_local)

    ext_torque = external_torques[body_index]
    ext_force = external_forces[body_index]
    f_torque = ext_torque
    f_force = ext_force

    num_adj_joints = get_body_num_adjacent_joints(adjacency, body_index)
    for joint_counter in range(num_adj_joints):
        joint_idx = get_body_adjacent_joint_id(adjacency, body_index, joint_counter)
        joint_force, joint_torque, _, _, _ = evaluate_joint_force_hessian(
            body_index,
            joint_idx,
            body_q,
            body_q_prev,
            body_q_rest,
            body_com,
            joint_type,
            joint_enabled,
            joint_parent,
            joint_child,
            joint_X_p,
            joint_X_c,
            joint_axis,
            joint_qd_start,
            joint_constraint_start,
            joint_penalty_k,
            joint_penalty_kd,
            joint_kappa_plastic,
            joint_sigma_start,
            joint_C_fric,
            joint_target_ke,
            joint_target_kd,
            joint_target_pos,
            joint_target_vel,
            joint_limit_lower,
            joint_limit_upper,
            joint_limit_ke,
            joint_limit_kd,
            joint_dof_dim,
            joint_rest_angle,
            dt,
        )
        f_force = f_force + joint_force
        f_torque = f_torque + joint_torque

    x_inc = body_inv_mass[body_index] * f_force * (dt * dt)

    R_cur = wp.quat_to_matrix(rot_current)
    I_world = R_cur * I_body * wp.transpose(R_cur)
    rot_reg = _MASS_ANGULAR_UPDATE_REG * (wp.trace(I_world) / 3.0 + 1.0)
    I_world_reg = I_world
    I_world_reg[0, 0] = I_world_reg[0, 0] + rot_reg
    I_world_reg[1, 1] = I_world_reg[1, 1] + rot_reg
    I_world_reg[2, 2] = I_world_reg[2, 2] + rot_reg
    w_world = wp.inverse(I_world_reg) * (f_torque * (dt * dt))

    if _USE_SMALL_ANGLE_APPROX:
        half_w = w_world * 0.5
        dq_world = wp.quat(half_w[0], half_w[1], half_w[2], 1.0)
        dq_world = wp.normalize(dq_world)
    else:
        ang_mag = wp.length(w_world)
        if ang_mag > _SMALL_ANGLE_EPS:
            dq_world = wp.quat_from_axis_angle(w_world / ang_mag, ang_mag)
        else:
            half_w = w_world * 0.5
            dq_world = wp.quat(half_w[0], half_w[1], half_w[2], 1.0)
            dq_world = wp.normalize(dq_world)

    rot_new = wp.normalize(wp.mul(dq_world, rot_current))
    com_new = com_current + x_inc
    pos_new = com_new - wp.quat_rotate(rot_new, body_com_local)
    body_q_new[body_index] = wp.transform(pos_new, rot_new)


@wp.kernel(module="unique", enable_backward=True)
def compute_rigid_body_differentiable_updates_dense_color(
    dt: float,
    current_color: int,
    body_colors: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    body_q_prev: wp.array(dtype=wp.transform),
    body_q_rest: wp.array(dtype=wp.transform),
    body_inv_mass: wp.array(dtype=float),
    body_inv_inertia: wp.array(dtype=wp.mat33),
    body_com: wp.array(dtype=wp.vec3),
    adjacency: RigidForceElementAdjacencyInfo,
    joint_type: wp.array(dtype=int),
    joint_enabled: wp.array(dtype=bool),
    joint_parent: wp.array(dtype=int),
    joint_child: wp.array(dtype=int),
    joint_X_p: wp.array(dtype=wp.transform),
    joint_X_c: wp.array(dtype=wp.transform),
    joint_axis: wp.array(dtype=wp.vec3),
    joint_qd_start: wp.array(dtype=int),
    joint_constraint_start: wp.array(dtype=int),
    joint_penalty_k: wp.array(dtype=float),
    joint_penalty_kd: wp.array(dtype=float),
    joint_kappa_plastic: wp.array(dtype=wp.vec3),
    joint_sigma_start: wp.array(dtype=wp.vec3),
    joint_C_fric: wp.array(dtype=wp.vec3),
    joint_target_ke: wp.array(dtype=float),
    joint_target_kd: wp.array(dtype=float),
    joint_target_pos: wp.array(dtype=float),
    joint_target_vel: wp.array(dtype=float),
    joint_limit_lower: wp.array(dtype=float),
    joint_limit_upper: wp.array(dtype=float),
    joint_limit_ke: wp.array(dtype=float),
    joint_limit_kd: wp.array(dtype=float),
    joint_dof_dim: wp.array(dtype=int, ndim=2),
    joint_rest_angle: wp.array(dtype=float),
    external_forces: wp.array(dtype=wp.vec3),
    external_torques: wp.array(dtype=wp.vec3),
    linear_delta_out: wp.array(dtype=wp.vec3),
    angular_delta_out: wp.array(dtype=wp.vec3),
):
    """Compute differentiable rigid-body translation and angular increments for one color."""
    body_index = wp.tid()
    linear_delta_out[body_index] = wp.vec3(0.0, 0.0, 0.0)
    angular_delta_out[body_index] = wp.vec3(0.0, 0.0, 0.0)

    if body_colors[body_index] != current_color or body_inv_mass[body_index] == 0.0:
        return

    q_current = body_q[body_index]
    rot_current = wp.transform_get_rotation(q_current)

    ext_torque = external_torques[body_index]
    ext_force = external_forces[body_index]
    f_torque = ext_torque
    f_force = ext_force

    num_adj_joints = get_body_num_adjacent_joints(adjacency, body_index)
    for joint_counter in range(num_adj_joints):
        joint_idx = get_body_adjacent_joint_id(adjacency, body_index, joint_counter)
        joint_force, joint_torque, _, _, _ = evaluate_joint_force_hessian(
            body_index,
            joint_idx,
            body_q,
            body_q_prev,
            body_q_rest,
            body_com,
            joint_type,
            joint_enabled,
            joint_parent,
            joint_child,
            joint_X_p,
            joint_X_c,
            joint_axis,
            joint_qd_start,
            joint_constraint_start,
            joint_penalty_k,
            joint_penalty_kd,
            joint_kappa_plastic,
            joint_sigma_start,
            joint_C_fric,
            joint_target_ke,
            joint_target_kd,
            joint_target_pos,
            joint_target_vel,
            joint_limit_lower,
            joint_limit_upper,
            joint_limit_ke,
            joint_limit_kd,
            joint_dof_dim,
            joint_rest_angle,
            dt,
        )
        f_force = f_force + joint_force
        f_torque = f_torque + joint_torque

    linear_delta_out[body_index] = body_inv_mass[body_index] * f_force * (dt * dt)

    inv_I_body = body_inv_inertia[body_index]
    R_cur = wp.quat_to_matrix(rot_current)
    inv_I_world = R_cur * inv_I_body * wp.transpose(R_cur)
    angular_delta_out[body_index] = inv_I_world * (f_torque * (dt * dt))


@wp.kernel(module="unique", enable_backward=True)
def compute_rigid_body_differentiable_wrenches_dense_color(
    dt: float,
    current_color: int,
    body_colors: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    body_q_prev: wp.array(dtype=wp.transform),
    body_q_rest: wp.array(dtype=wp.transform),
    body_inv_mass: wp.array(dtype=float),
    body_com: wp.array(dtype=wp.vec3),
    adjacency: RigidForceElementAdjacencyInfo,
    joint_type: wp.array(dtype=int),
    joint_enabled: wp.array(dtype=bool),
    joint_parent: wp.array(dtype=int),
    joint_child: wp.array(dtype=int),
    joint_X_p: wp.array(dtype=wp.transform),
    joint_X_c: wp.array(dtype=wp.transform),
    joint_axis: wp.array(dtype=wp.vec3),
    joint_qd_start: wp.array(dtype=int),
    joint_constraint_start: wp.array(dtype=int),
    joint_penalty_k: wp.array(dtype=float),
    joint_penalty_kd: wp.array(dtype=float),
    joint_kappa_plastic: wp.array(dtype=wp.vec3),
    joint_sigma_start: wp.array(dtype=wp.vec3),
    joint_C_fric: wp.array(dtype=wp.vec3),
    joint_target_ke: wp.array(dtype=float),
    joint_target_kd: wp.array(dtype=float),
    joint_target_pos: wp.array(dtype=float),
    joint_target_vel: wp.array(dtype=float),
    joint_limit_lower: wp.array(dtype=float),
    joint_limit_upper: wp.array(dtype=float),
    joint_limit_ke: wp.array(dtype=float),
    joint_limit_kd: wp.array(dtype=float),
    joint_dof_dim: wp.array(dtype=int, ndim=2),
    joint_rest_angle: wp.array(dtype=float),
    external_forces: wp.array(dtype=wp.vec3),
    external_torques: wp.array(dtype=wp.vec3),
    body_force_out: wp.array(dtype=wp.vec3),
    body_torque_out: wp.array(dtype=wp.vec3),
):
    """Accumulate differentiable rigid-body force/torque totals for one color."""
    body_index = wp.tid()
    body_force_out[body_index] = wp.vec3(0.0, 0.0, 0.0)
    body_torque_out[body_index] = wp.vec3(0.0, 0.0, 0.0)

    if body_colors[body_index] != current_color or body_inv_mass[body_index] == 0.0:
        return

    f_force = external_forces[body_index]
    f_torque = external_torques[body_index]

    num_adj_joints = get_body_num_adjacent_joints(adjacency, body_index)
    for joint_counter in range(num_adj_joints):
        joint_idx = get_body_adjacent_joint_id(adjacency, body_index, joint_counter)
        joint_force, joint_torque, _, _, _ = evaluate_joint_force_hessian(
            body_index,
            joint_idx,
            body_q,
            body_q_prev,
            body_q_rest,
            body_com,
            joint_type,
            joint_enabled,
            joint_parent,
            joint_child,
            joint_X_p,
            joint_X_c,
            joint_axis,
            joint_qd_start,
            joint_constraint_start,
            joint_penalty_k,
            joint_penalty_kd,
            joint_kappa_plastic,
            joint_sigma_start,
            joint_C_fric,
            joint_target_ke,
            joint_target_kd,
            joint_target_pos,
            joint_target_vel,
            joint_limit_lower,
            joint_limit_upper,
            joint_limit_ke,
            joint_limit_kd,
            joint_dof_dim,
            joint_rest_angle,
            dt,
        )
        f_force = f_force + joint_force
        f_torque = f_torque + joint_torque

    body_force_out[body_index] = f_force
    body_torque_out[body_index] = f_torque


@wp.kernel(module="unique", enable_backward=True)
def compute_rigid_body_differentiable_increments(
    dt: float,
    body_q: wp.array(dtype=wp.transform),
    body_inv_mass: wp.array(dtype=float),
    body_inv_inertia: wp.array(dtype=wp.mat33),
    body_force: wp.array(dtype=wp.vec3),
    body_torque: wp.array(dtype=wp.vec3),
    linear_delta_out: wp.array(dtype=wp.vec3),
    angular_delta_out: wp.array(dtype=wp.vec3),
):
    """Map total rigid-body wrenches to translation and angular increments."""
    body_index = wp.tid()
    linear_delta_out[body_index] = wp.vec3(0.0, 0.0, 0.0)
    angular_delta_out[body_index] = wp.vec3(0.0, 0.0, 0.0)

    if body_inv_mass[body_index] == 0.0:
        return

    linear_delta_out[body_index] = body_inv_mass[body_index] * body_force[body_index] * (dt * dt)

    rot_current = wp.transform_get_rotation(body_q[body_index])
    inv_I_body = body_inv_inertia[body_index]
    R_cur = wp.quat_to_matrix(rot_current)
    inv_I_world = R_cur * inv_I_body * wp.transpose(R_cur)
    angular_delta_out[body_index] = inv_I_world * (body_torque[body_index] * (dt * dt))


@wp.kernel(module="unique", enable_backward=True)
def apply_rigid_body_differentiable_updates(
    body_q: wp.array(dtype=wp.transform),
    body_com: wp.array(dtype=wp.vec3),
    linear_delta: wp.array(dtype=wp.vec3),
    angular_delta: wp.array(dtype=wp.vec3),
    body_q_new: wp.array(dtype=wp.transform),
):
    """Apply precomputed differentiable rigid-body updates to poses."""
    body_index = wp.tid()
    q_current = body_q[body_index]
    body_com_local = body_com[body_index]

    pos_current = wp.transform_get_translation(q_current)
    rot_current = wp.transform_get_rotation(q_current)
    com_current = pos_current + wp.quat_rotate(rot_current, body_com_local)
    x_inc = linear_delta[body_index]
    w_world = angular_delta[body_index]

    if _USE_SMALL_ANGLE_APPROX:
        half_w = w_world * 0.5
        dq_world = wp.quat(half_w[0], half_w[1], half_w[2], 1.0)
        dq_world = wp.normalize(dq_world)
    else:
        ang_mag = wp.length(w_world)
        if ang_mag > _SMALL_ANGLE_EPS:
            dq_world = wp.quat_from_axis_angle(w_world / ang_mag, ang_mag)
        else:
            half_w = w_world * 0.5
            dq_world = wp.quat(half_w[0], half_w[1], half_w[2], 1.0)
            dq_world = wp.normalize(dq_world)

    rot_new = wp.normalize(wp.mul(dq_world, rot_current))
    com_new = com_current + x_inc
    pos_new = com_new - wp.quat_rotate(rot_new, body_com_local)
    body_q_new[body_index] = wp.transform(pos_new, rot_new)


@wp.kernel
def copy_rigid_body_transforms_back(
    body_ids_in_color: wp.array(dtype=wp.int32),
    body_q_in: wp.array(dtype=wp.transform),
    body_q_out: wp.array(dtype=wp.transform),
):
    """
    Copy body transforms for the current color group from source to destination.

    Used after the per-color solve to write updated world transforms from a temporary
    buffer back to the main array.

    Args:
        body_ids_in_color: Body indices in the current color group
        body_q_in: Source body transforms (input)
        body_q_out: Destination body transforms (output)
    """
    tid = wp.tid()
    body_index = body_ids_in_color[tid]
    body_q_out[body_index] = body_q_in[body_index]


@wp.kernel(module="unique", enable_backward=True)
def copy_rigid_body_transforms_back_differentiable(
    body_ids_in_color: wp.array(dtype=wp.int32),
    body_q_in: wp.array(dtype=wp.transform),
    body_q_out: wp.array(dtype=wp.transform),
):
    tid = wp.tid()
    body_index = body_ids_in_color[tid]
    body_q_out[body_index] = body_q_in[body_index]


@wp.kernel(module="unique", enable_backward=True)
def copy_rigid_body_transforms_dense_differentiable(
    body_q_in: wp.array(dtype=wp.transform),
    body_q_out: wp.array(dtype=wp.transform),
):
    tid = wp.tid()
    body_q_out[tid] = body_q_in[tid]


@wp.kernel(module="unique", enable_backward=True)
def combine_rigid_body_transforms_dense_differentiable(
    body_q_pos_src: wp.array(dtype=wp.transform),
    body_q_rot_src: wp.array(dtype=wp.transform),
    body_q_out: wp.array(dtype=wp.transform),
):
    tid = wp.tid()
    p = wp.transform_get_translation(body_q_pos_src[tid])
    q = wp.transform_get_rotation(body_q_rot_src[tid])
    body_q_out[tid] = wp.transform(p, q)


@wp.kernel
def update_duals_joint(
    joint_type: wp.array(dtype=int),
    joint_enabled: wp.array(dtype=bool),
    joint_parent: wp.array(dtype=int),
    joint_child: wp.array(dtype=int),
    joint_X_p: wp.array(dtype=wp.transform),
    joint_X_c: wp.array(dtype=wp.transform),
    joint_axis: wp.array(dtype=wp.vec3),
    joint_qd_start: wp.array(dtype=int),
    joint_constraint_start: wp.array(dtype=int),
    joint_penalty_k_max: wp.array(dtype=float),
    joint_kappa_plastic: wp.array(dtype=wp.vec3),
    body_q: wp.array(dtype=wp.transform),
    body_q_rest: wp.array(dtype=wp.transform),
    beta: float,
    joint_penalty_k: wp.array(dtype=float),  # input/output
    joint_dof_dim: wp.array(dtype=int, ndim=2),
    joint_rest_angle: wp.array(dtype=float),
    # Drive/limit parameters for adaptive drive/limit penalty growth
    joint_target_ke: wp.array(dtype=float),
    joint_target_pos: wp.array(dtype=float),
    joint_limit_lower: wp.array(dtype=float),
    joint_limit_upper: wp.array(dtype=float),
    joint_limit_ke: wp.array(dtype=float),
):
    """
    Update AVBD penalty parameters for joint constraints and drive/limits (per-iteration).

    Increases per-constraint penalties based on current constraint violation magnitudes,
    clamped by the per-constraint stiffness cap ``joint_penalty_k_max``.

    For drive/limit slots, the cap is conditional on the active mode:
    limit violated -> cap = ``model.joint_limit_ke``, drive active -> cap = ``model.joint_target_ke``.

    Solver invariant: For each free DOF, drive and limit are mutually exclusive at runtime.
    Limits have priority. The shared AVBD slot relies on this ordering.

    Notes:
      - For ``JointType.CABLE``, ``joint_penalty_k_max`` is populated from ``model.joint_target_ke`` (material/constraint tuning).
      - For rigid constraint slots like ``JointType.BALL``, ``JointType.FIXED``, ``JointType.REVOLUTE``,
        ``JointType.PRISMATIC``, and ``JointType.D6``, ``joint_penalty_k_max`` is populated from solver-level caps
        (e.g. ``rigid_joint_linear_ke`` / ``rigid_joint_angular_ke``).
      - For drive/limit slots, ``joint_penalty_k_max`` stores the conservative warmstart ceiling
        ``max(model.joint_target_ke, model.joint_limit_ke)``; the dual still clamps growth to the
        active branch's cap (drive or limit) on each iteration.

    Args:
        joint_type: Joint types
        joint_parent: Parent body indices
        joint_child: Child body indices
        joint_X_p: Parent joint frames (local)
        joint_X_c: Child joint frames (local)
        joint_axis: Joint axis directions (per-DOF, used by REVOLUTE, PRISMATIC, and D6)
        joint_qd_start: Joint DOF start indices (used to index into joint_axis)
        joint_constraint_start: Start index per joint in the solver constraint layout
        joint_penalty_k_max: Per-constraint stiffness cap (used for penalty clamping)
        joint_kappa_plastic: Per-joint plastic curvature offsets used to evaluate elastic cable violation
        body_q: Current body transforms (world)
        body_q_rest: Rest body transforms (world)
        beta: Adaptation rate
        joint_penalty_k: In/out per-constraint adaptive penalties
        joint_dof_dim: Per-joint [lin_count, ang_count] for D6 joints
        joint_target_ke: Model drive stiffness (for conditional cap in drive/limit dual update)
        joint_target_pos: Control drive target position/angle (for drive violation computation)
        joint_limit_lower: Model limit lower bound
        joint_limit_upper: Model limit upper bound
        joint_limit_ke: Model limit stiffness (for conditional cap in drive/limit dual update)
    """
    j = wp.tid()

    if not joint_enabled[j]:
        return

    parent = joint_parent[j]
    child = joint_child[j]

    # Early exit for invalid joints
    if child < 0:
        return

    jt = joint_type[j]
    if (
        jt != JointType.CABLE
        and jt != JointType.BALL
        and jt != JointType.FIXED
        and jt != JointType.REVOLUTE
        and jt != JointType.PRISMATIC
        and jt != JointType.D6
    ):
        return

    # Read solver constraint start index
    c_start = joint_constraint_start[j]

    # Compute joint frames in world space
    if parent >= 0:
        X_wp = body_q[parent] * joint_X_p[j]
        X_wp_rest = body_q_rest[parent] * joint_X_p[j]
    else:
        X_wp = joint_X_p[j]
        X_wp_rest = joint_X_p[j]
    X_wc = body_q[child] * joint_X_c[j]
    X_wc_rest = body_q_rest[child] * joint_X_c[j]

    # Cable joint: adaptive penalty for 6 constraints (stretch, 2 shear, 2 bend, twist)
    if jt == JointType.CABLE:
        # Read joint frame rotations
        q_wp = wp.transform_get_rotation(X_wp)
        q_wc = wp.transform_get_rotation(X_wc)
        q_wp_rest = wp.transform_get_rotation(X_wp_rest)
        q_wc_rest = wp.transform_get_rotation(X_wc_rest)

        # Compute linear violation magnitudes along cable local axes.
        x_p = wp.transform_get_translation(X_wp)
        x_c = wp.transform_get_translation(X_wc)
        C_vec = x_c - x_p
        R_wp = wp.quat_to_matrix(q_wp)
        C_local = wp.transpose(R_wp) * C_vec
        C_shear1 = wp.abs(C_local[0])
        C_shear2 = wp.abs(C_local[1])
        C_stretch = wp.abs(C_local[2])

        # Compute angular violation magnitudes in parent-local elastic kappa components.
        kappa_total = cable_get_kappa(q_wp, q_wc, q_wp_rest, q_wc_rest)
        kappa = kappa_total - joint_kappa_plastic[j]
        C_bend1 = wp.abs(kappa[0])
        C_bend2 = wp.abs(kappa[1])
        C_twist = wp.abs(kappa[2])

        # Update slots explicitly to keep per-DOF adaptation independent.
        idx_stretch = c_start + 0
        idx_shear1 = c_start + 1
        idx_shear2 = c_start + 2
        idx_bend1 = c_start + 3
        idx_bend2 = c_start + 4
        idx_twist = c_start + 5

        joint_penalty_k[idx_stretch] = wp.min(
            joint_penalty_k[idx_stretch] + beta * C_stretch, joint_penalty_k_max[idx_stretch]
        )
        joint_penalty_k[idx_shear1] = wp.min(
            joint_penalty_k[idx_shear1] + beta * C_shear1, joint_penalty_k_max[idx_shear1]
        )
        joint_penalty_k[idx_shear2] = wp.min(
            joint_penalty_k[idx_shear2] + beta * C_shear2, joint_penalty_k_max[idx_shear2]
        )
        joint_penalty_k[idx_bend1] = wp.min(
            joint_penalty_k[idx_bend1] + beta * C_bend1, joint_penalty_k_max[idx_bend1]
        )
        joint_penalty_k[idx_bend2] = wp.min(
            joint_penalty_k[idx_bend2] + beta * C_bend2, joint_penalty_k_max[idx_bend2]
        )
        joint_penalty_k[idx_twist] = wp.min(
            joint_penalty_k[idx_twist] + beta * C_twist, joint_penalty_k_max[idx_twist]
        )
        return

    # BALL joint: update isotropic linear anchor-coincidence penalty (single scalar).
    if jt == JointType.BALL:
        # Scalar violation magnitude used for penalty growth; force/Hessian uses C_vec directly.
        x_p = wp.transform_get_translation(X_wp)
        x_c = wp.transform_get_translation(X_wc)
        C_vec = x_c - x_p
        C_lin = wp.length(C_vec)

        i0 = c_start
        k0 = joint_penalty_k[i0]
        joint_penalty_k[i0] = wp.min(k0 + beta * C_lin, joint_penalty_k_max[i0])
        return

    # FIXED joint: update isotropic linear + isotropic angular penalties (2 scalars).
    if jt == JointType.FIXED:
        i_lin = c_start + 0
        i_ang = c_start + 1

        # Linear violation magnitude
        x_p = wp.transform_get_translation(X_wp)
        x_c = wp.transform_get_translation(X_wc)
        C_lin = wp.length(x_c - x_p)
        k_lin = joint_penalty_k[i_lin]
        joint_penalty_k[i_lin] = wp.min(k_lin + beta * C_lin, joint_penalty_k_max[i_lin])

        # Angular violation magnitude from kappa
        q_wp = wp.transform_get_rotation(X_wp)
        q_wc = wp.transform_get_rotation(X_wc)
        q_wp_rest = wp.transform_get_rotation(X_wp_rest)
        q_wc_rest = wp.transform_get_rotation(X_wc_rest)
        kappa = cable_get_kappa(q_wp, q_wc, q_wp_rest, q_wc_rest)
        C_ang = wp.length(kappa)
        k_ang = joint_penalty_k[i_ang]
        joint_penalty_k[i_ang] = wp.min(k_ang + beta * C_ang, joint_penalty_k_max[i_ang])
        return

    # REVOLUTE joint: isotropic linear + perpendicular angular penalties (2 scalars).
    if jt == JointType.REVOLUTE:
        i_lin = c_start + 0
        i_ang = c_start + 1
        qd_start = joint_qd_start[j]
        q_wp = wp.transform_get_rotation(X_wp)
        P_lin, P_ang = build_joint_projectors(jt, joint_axis, qd_start, 0, 1, q_wp)
        a = wp.normalize(joint_axis[qd_start])

        # Linear violation magnitude (full, P_lin = I for REVOLUTE)
        x_p = wp.transform_get_translation(X_wp)
        x_c = wp.transform_get_translation(X_wc)
        C_lin = wp.length(P_lin * (x_c - x_p))
        k_lin = joint_penalty_k[i_lin]
        joint_penalty_k[i_lin] = wp.min(k_lin + beta * C_lin, joint_penalty_k_max[i_lin])

        # Angular violation: projected perpendicular components of kappa
        q_wc = wp.transform_get_rotation(X_wc)
        q_wp_rest = wp.transform_get_rotation(X_wp_rest)
        q_wc_rest = wp.transform_get_rotation(X_wc_rest)
        kappa = cable_get_kappa(q_wp, q_wc, q_wp_rest, q_wc_rest)
        C_ang = wp.length(P_ang * kappa)
        k_ang = joint_penalty_k[i_ang]
        joint_penalty_k[i_ang] = wp.min(k_ang + beta * C_ang, joint_penalty_k_max[i_ang])

        # Drive/limit dual update for free angular DOF (slot c_start + 2)
        dof_idx = qd_start
        model_drive_ke = joint_target_ke[dof_idx]
        model_limit_ke = joint_limit_ke[dof_idx]
        lim_lower = joint_limit_lower[dof_idx]
        lim_upper = joint_limit_upper[dof_idx]
        has_drive = model_drive_ke > 0.0
        has_limits = model_limit_ke > 0.0 and (lim_lower > -MAXVAL or lim_upper < MAXVAL)

        if has_drive or has_limits:
            theta = wp.dot(kappa, a)
            theta_abs = theta + joint_rest_angle[dof_idx]
            target_pos = joint_target_pos[dof_idx]
            mode, err_pos = resolve_drive_limit_mode(theta_abs, target_pos, lim_lower, lim_upper, has_drive, has_limits)
            i_dl = c_start + 2
            k_dl = joint_penalty_k[i_dl]
            C_dl = wp.abs(err_pos)
            cap = joint_penalty_k_max[i_dl]
            if mode == _DRIVE_LIMIT_MODE_LIMIT_LOWER or mode == _DRIVE_LIMIT_MODE_LIMIT_UPPER:
                cap = model_limit_ke
            elif mode == _DRIVE_LIMIT_MODE_DRIVE:
                cap = model_drive_ke
            joint_penalty_k[i_dl] = wp.min(k_dl + beta * C_dl, cap)
        return

    # PRISMATIC joint: perpendicular linear + isotropic angular penalties (2 scalars).
    if jt == JointType.PRISMATIC:
        i_lin = c_start + 0
        i_ang = c_start + 1
        qd_start = joint_qd_start[j]
        axis_local = joint_axis[qd_start]
        q_wp = wp.transform_get_rotation(X_wp)
        P_lin, P_ang = build_joint_projectors(jt, joint_axis, qd_start, 1, 0, q_wp)

        # Linear violation: projected perpendicular components
        x_p = wp.transform_get_translation(X_wp)
        x_c = wp.transform_get_translation(X_wc)
        C_vec = x_c - x_p
        C_lin = wp.length(P_lin * C_vec)
        k_lin = joint_penalty_k[i_lin]
        joint_penalty_k[i_lin] = wp.min(k_lin + beta * C_lin, joint_penalty_k_max[i_lin])

        # Angular violation: full kappa (P_ang = I for PRISMATIC)
        q_wc = wp.transform_get_rotation(X_wc)
        q_wp_rest = wp.transform_get_rotation(X_wp_rest)
        q_wc_rest = wp.transform_get_rotation(X_wc_rest)
        kappa = cable_get_kappa(q_wp, q_wc, q_wp_rest, q_wc_rest)
        C_ang = wp.length(P_ang * kappa)
        k_ang = joint_penalty_k[i_ang]
        joint_penalty_k[i_ang] = wp.min(k_ang + beta * C_ang, joint_penalty_k_max[i_ang])

        # Drive/limit dual update for free linear DOF (slot c_start + 2)
        dof_idx = qd_start
        model_drive_ke = joint_target_ke[dof_idx]
        model_limit_ke = joint_limit_ke[dof_idx]
        lim_lower = joint_limit_lower[dof_idx]
        lim_upper = joint_limit_upper[dof_idx]
        has_drive = model_drive_ke > 0.0
        has_limits = model_limit_ke > 0.0 and (lim_lower > -MAXVAL or lim_upper < MAXVAL)

        if has_drive or has_limits:
            axis_w_dl = wp.normalize(wp.quat_rotate(q_wp, axis_local))
            d_along = wp.dot(C_vec, axis_w_dl)
            target_pos = joint_target_pos[dof_idx]
            mode, err_pos = resolve_drive_limit_mode(d_along, target_pos, lim_lower, lim_upper, has_drive, has_limits)
            i_dl = c_start + 2
            k_dl = joint_penalty_k[i_dl]
            C_dl = wp.abs(err_pos)
            cap = joint_penalty_k_max[i_dl]
            if mode == _DRIVE_LIMIT_MODE_LIMIT_LOWER or mode == _DRIVE_LIMIT_MODE_LIMIT_UPPER:
                cap = model_limit_ke
            elif mode == _DRIVE_LIMIT_MODE_DRIVE:
                cap = model_drive_ke
            joint_penalty_k[i_dl] = wp.min(k_dl + beta * C_dl, cap)
        return

    # D6 joint: projected linear + projected angular penalties (2 scalars).
    if jt == JointType.D6:
        i_lin = c_start + 0
        i_ang = c_start + 1
        lin_count = joint_dof_dim[j, 0]
        ang_count = joint_dof_dim[j, 1]
        qd_start = joint_qd_start[j]
        q_wp_rot = wp.transform_get_rotation(X_wp)
        P_lin, P_ang = build_joint_projectors(jt, joint_axis, qd_start, lin_count, ang_count, q_wp_rot)

        # Linear violation: measure projected error
        x_p = wp.transform_get_translation(X_wp)
        x_c = wp.transform_get_translation(X_wc)
        C_vec = x_c - x_p
        if lin_count < 3:
            C_lin = wp.length(P_lin * C_vec)
        else:
            C_lin = 0.0
        k_lin = joint_penalty_k[i_lin]
        joint_penalty_k[i_lin] = wp.min(k_lin + beta * C_lin, joint_penalty_k_max[i_lin])

        # Angular violation: measure projected kappa
        q_wc = wp.transform_get_rotation(X_wc)
        q_wp_rest = wp.transform_get_rotation(X_wp_rest)
        q_wc_rest = wp.transform_get_rotation(X_wc_rest)
        kappa = cable_get_kappa(q_wp_rot, q_wc, q_wp_rest, q_wc_rest)
        if ang_count < 3:
            C_ang = wp.length(P_ang * kappa)
        else:
            C_ang = 0.0
        k_ang = joint_penalty_k[i_ang]
        joint_penalty_k[i_ang] = wp.min(k_ang + beta * C_ang, joint_penalty_k_max[i_ang])

        # Drive/limit dual update for D6 free DOFs
        # Per free linear DOF
        for li in range(3):
            if li < lin_count:
                dof_idx = qd_start + li
                model_drive_ke = joint_target_ke[dof_idx]
                model_limit_ke = joint_limit_ke[dof_idx]
                lim_lower = joint_limit_lower[dof_idx]
                lim_upper = joint_limit_upper[dof_idx]
                has_drive = model_drive_ke > 0.0
                has_limits = model_limit_ke > 0.0 and (lim_lower > -MAXVAL or lim_upper < MAXVAL)

                if has_drive or has_limits:
                    axis_w_dl = wp.normalize(wp.quat_rotate(q_wp_rot, joint_axis[dof_idx]))
                    d_along = wp.dot(C_vec, axis_w_dl)
                    target_pos_dl = joint_target_pos[dof_idx]
                    mode, err_pos = resolve_drive_limit_mode(
                        d_along, target_pos_dl, lim_lower, lim_upper, has_drive, has_limits
                    )
                    i_dl = c_start + 2 + li
                    k_dl = joint_penalty_k[i_dl]
                    C_dl = wp.abs(err_pos)
                    cap = joint_penalty_k_max[i_dl]
                    if mode == _DRIVE_LIMIT_MODE_LIMIT_LOWER or mode == _DRIVE_LIMIT_MODE_LIMIT_UPPER:
                        cap = model_limit_ke
                    elif mode == _DRIVE_LIMIT_MODE_DRIVE:
                        cap = model_drive_ke
                    joint_penalty_k[i_dl] = wp.min(k_dl + beta * C_dl, cap)

        # Per free angular DOF
        for ai in range(3):
            if ai < ang_count:
                dof_idx = qd_start + lin_count + ai
                model_drive_ke = joint_target_ke[dof_idx]
                model_limit_ke = joint_limit_ke[dof_idx]
                lim_lower = joint_limit_lower[dof_idx]
                lim_upper = joint_limit_upper[dof_idx]
                has_drive = model_drive_ke > 0.0
                has_limits = model_limit_ke > 0.0 and (lim_lower > -MAXVAL or lim_upper < MAXVAL)

                if has_drive or has_limits:
                    a_dl = wp.normalize(joint_axis[dof_idx])
                    theta = wp.dot(kappa, a_dl)
                    theta_abs = theta + joint_rest_angle[dof_idx]
                    target_pos_dl = joint_target_pos[dof_idx]
                    mode, err_pos = resolve_drive_limit_mode(
                        theta_abs, target_pos_dl, lim_lower, lim_upper, has_drive, has_limits
                    )
                    i_dl = c_start + 2 + lin_count + ai
                    k_dl = joint_penalty_k[i_dl]
                    C_dl = wp.abs(err_pos)
                    cap = joint_penalty_k_max[i_dl]
                    if mode == _DRIVE_LIMIT_MODE_LIMIT_LOWER or mode == _DRIVE_LIMIT_MODE_LIMIT_UPPER:
                        cap = model_limit_ke
                    elif mode == _DRIVE_LIMIT_MODE_DRIVE:
                        cap = model_drive_ke
                    joint_penalty_k[i_dl] = wp.min(k_dl + beta * C_dl, cap)
        return


@wp.kernel
def update_duals_body_body_contacts(
    rigid_contact_count: wp.array(dtype=int),
    rigid_contact_shape0: wp.array(dtype=int),
    rigid_contact_shape1: wp.array(dtype=int),
    rigid_contact_point0: wp.array(dtype=wp.vec3),
    rigid_contact_point1: wp.array(dtype=wp.vec3),
    rigid_contact_normal: wp.array(dtype=wp.vec3),
    rigid_contact_margin0: wp.array(dtype=float),
    rigid_contact_margin1: wp.array(dtype=float),
    shape_body: wp.array(dtype=int),
    body_q: wp.array(dtype=wp.transform),
    contact_material_ke: wp.array(dtype=float),
    beta: float,
    contact_penalty_k: wp.array(dtype=float),  # input/output
):
    """
    Update AVBD penalty parameters for contact constraints (per-iteration).

    Increases each contact's penalty by beta * penetration and clamps to the
    per-contact material stiffness.

    Args:
        rigid_contact_count: Number of active contacts
        rigid_contact_shape0/1: Shape ids for each contact pair
        rigid_contact_point0/1: Contact points in local shape frames
        rigid_contact_normal: Contact normals (pointing from shape0 to shape1)
        rigid_contact_margin0/1: Per-shape margin (for SDF/capsule padding)
        shape_body: Map from shape id to body id (-1 if kinematic/ground)
        body_q: Current body transforms
        contact_material_ke: Per-contact target stiffness
        beta: Adaptation rate
        contact_penalty_k: In/out per-contact adaptive penalties
    """
    idx = wp.tid()
    if idx >= rigid_contact_count[0]:
        return

    # Read contact geometry
    shape_id_0 = rigid_contact_shape0[idx]
    shape_id_1 = rigid_contact_shape1[idx]
    body_id_0 = shape_body[shape_id_0]
    body_id_1 = shape_body[shape_id_1]

    # Skip invalid contacts (both bodies kinematic/ground)
    if body_id_0 < 0 and body_id_1 < 0:
        return

    # Read cached material stiffness
    stiffness = contact_material_ke[idx]

    # Transform contact points to world space
    if body_id_0 >= 0:
        p0_world = wp.transform_point(body_q[body_id_0], rigid_contact_point0[idx])
    else:
        p0_world = rigid_contact_point0[idx]

    if body_id_1 >= 0:
        p1_world = wp.transform_point(body_q[body_id_1], rigid_contact_point1[idx])
    else:
        p1_world = rigid_contact_point1[idx]

    # Compute penetration depth (constraint violation)
    # Distance along the A-to-B normal; positive implies separation
    d = p1_world - p0_world
    dist = wp.dot(rigid_contact_normal[idx], d)
    thickness_total = rigid_contact_margin0[idx] + rigid_contact_margin1[idx]
    penetration = wp.max(0.0, thickness_total - dist)

    # Update penalty: k_new = min(k + beta * |C|, stiffness)
    k = contact_penalty_k[idx]
    k_new = wp.min(k + beta * penetration, stiffness)
    contact_penalty_k[idx] = k_new


@wp.kernel
def update_duals_body_particle_contacts(
    body_particle_contact_count: wp.array(dtype=int),
    body_particle_contact_particle: wp.array(dtype=int),
    body_particle_contact_shape: wp.array(dtype=int),
    body_particle_contact_body_pos: wp.array(dtype=wp.vec3),
    body_particle_contact_normal: wp.array(dtype=wp.vec3),
    particle_q: wp.array(dtype=wp.vec3),
    particle_radius: wp.array(dtype=float),
    shape_body: wp.array(dtype=int),
    body_q: wp.array(dtype=wp.transform),
    body_particle_contact_material_ke: wp.array(dtype=float),
    beta: float,
    body_particle_contact_penalty_k: wp.array(dtype=float),  # input/output
):
    """
    Update AVBD penalty parameters for soft contact constraints (per-iteration).

    Increases each soft contact's penalty by beta * penetration and clamps to the
    per-contact material stiffness.

    Args:
        body_particle_contact_count: Number of active body-particle soft contacts
        body_particle_contact_particle: Particle index for each body-particle soft contact
        body_particle_contact_shape: Shape index for each body-particle soft contact
        body_particle_contact_body_pos: Contact points in local shape frames
        body_particle_contact_normal: Contact normals (pointing from rigid to particle)
        particle_q: Current particle positions
        particle_radius: Particle radii
        shape_body: Map from shape id to body id (-1 if kinematic/ground)
        body_q: Current body transforms
        body_particle_contact_material_ke: Per-contact target stiffness (averaged)
        beta: Adaptation rate
        body_particle_contact_penalty_k: In/out per-contact adaptive penalties
    """
    idx = wp.tid()
    if idx >= body_particle_contact_count[0]:
        return

    # Read contact data
    particle_idx = body_particle_contact_particle[idx]
    shape_idx = body_particle_contact_shape[idx]
    body_idx = shape_body[shape_idx] if shape_idx >= 0 else -1

    # Read cached material stiffness
    stiffness = body_particle_contact_material_ke[idx]

    # Transform contact point to world space
    # For rigid bodies (body_idx >= 0), transform from body-local to world space
    X_wb = wp.transform_identity()
    if body_idx >= 0:
        X_wb = body_q[body_idx]

    cp_local = body_particle_contact_body_pos[idx]
    cp_world = wp.transform_point(X_wb, cp_local)

    # Get particle data
    particle_pos = particle_q[particle_idx]
    radius = particle_radius[particle_idx]
    n = body_particle_contact_normal[idx]

    # Compute penetration depth (constraint violation)
    penetration = -(wp.dot(n, particle_pos - cp_world) - radius)
    penetration = wp.max(0.0, penetration)

    # Update penalty: k_new = min(k + beta * |C|, stiffness)
    k = body_particle_contact_penalty_k[idx]
    k_new = wp.min(k + beta * penetration, stiffness)
    body_particle_contact_penalty_k[idx] = k_new


# -----------------------------
# Post-iteration kernels (after all iterations)
# -----------------------------
@wp.kernel
def compute_joint_drive_torque(
    dt: float,
    joint_type: wp.array(dtype=int),
    joint_enabled: wp.array(dtype=bool),
    joint_parent: wp.array(dtype=int),
    joint_child: wp.array(dtype=int),
    joint_X_p: wp.array(dtype=wp.transform),
    joint_X_c: wp.array(dtype=wp.transform),
    joint_axis: wp.array(dtype=wp.vec3),
    joint_qd_start: wp.array(dtype=int),
    joint_constraint_start: wp.array(dtype=int),
    joint_penalty_k: wp.array(dtype=float),
    body_q: wp.array(dtype=wp.transform),
    body_q_prev: wp.array(dtype=wp.transform),
    body_q_rest: wp.array(dtype=wp.transform),
    joint_dof_dim: wp.array(dtype=int, ndim=2),
    joint_rest_angle: wp.array(dtype=float),
    joint_target_ke: wp.array(dtype=float),
    joint_target_kd: wp.array(dtype=float),
    joint_target_pos: wp.array(dtype=float),
    joint_target_vel: wp.array(dtype=float),
    joint_limit_lower: wp.array(dtype=float),
    joint_limit_upper: wp.array(dtype=float),
    joint_limit_ke: wp.array(dtype=float),
    joint_limit_kd: wp.array(dtype=float),
    joint_drive_tau: wp.array(dtype=float),
):
    """Estimate per-DOF drive/limit generalized effort using the same AVBD drive formulas.

    The output is the scalar effort applied along each free DOF axis:
      - revolute / angular DOF: N*m
      - prismatic / linear DOF: N

    Only joints with explicit drive/limit terms (REVOLUTE, PRISMATIC, D6) write values.
    Other joint types leave their entries untouched (caller should zero the buffer first).
    """
    j = wp.tid()

    if not joint_enabled[j]:
        return

    jt = joint_type[j]
    if jt != JointType.REVOLUTE and jt != JointType.PRISMATIC and jt != JointType.D6:
        return

    child = joint_child[j]
    if child < 0:
        return

    parent = joint_parent[j]

    X_pj = joint_X_p[j]
    X_cj = joint_X_c[j]

    if parent >= 0:
        parent_pose = body_q[parent]
        parent_pose_prev = body_q_prev[parent]
        parent_pose_rest = body_q_rest[parent]
    else:
        parent_pose = wp.transform(wp.vec3(0.0), wp.quat_identity())
        parent_pose_prev = parent_pose
        parent_pose_rest = parent_pose

    child_pose = body_q[child]
    child_pose_prev = body_q_prev[child]
    child_pose_rest = body_q_rest[child]

    X_wp = parent_pose * X_pj
    X_wc = child_pose * X_cj
    X_wp_prev = parent_pose_prev * X_pj
    X_wc_prev = child_pose_prev * X_cj
    X_wp_rest = parent_pose_rest * X_pj
    X_wc_rest = child_pose_rest * X_cj

    q_wp = wp.transform_get_rotation(X_wp)
    q_wc = wp.transform_get_rotation(X_wc)
    q_wp_prev = wp.transform_get_rotation(X_wp_prev)
    q_wc_prev = wp.transform_get_rotation(X_wc_prev)
    q_wp_rest = wp.transform_get_rotation(X_wp_rest)
    q_wc_rest = wp.transform_get_rotation(X_wc_rest)

    x_wp = wp.transform_get_translation(X_wp)
    x_wc = wp.transform_get_translation(X_wc)
    x_wp_prev = wp.transform_get_translation(X_wp_prev)
    x_wc_prev = wp.transform_get_translation(X_wc_prev)

    qd_start = joint_qd_start[j]
    c_start = joint_constraint_start[j]
    inv_dt = 1.0 / dt

    if jt == JointType.REVOLUTE:
        dof_idx = qd_start
        avbd_ke = joint_penalty_k[c_start + 2]

        model_drive_ke = joint_target_ke[dof_idx]
        drive_kd = joint_target_kd[dof_idx]
        target_pos = joint_target_pos[dof_idx]
        target_vel = joint_target_vel[dof_idx]
        lim_lower = joint_limit_lower[dof_idx]
        lim_upper = joint_limit_upper[dof_idx]
        model_limit_ke = joint_limit_ke[dof_idx]
        lim_kd = joint_limit_kd[dof_idx]

        has_drive = model_drive_ke > 0.0 or drive_kd > 0.0
        has_limits = model_limit_ke > 0.0 and (lim_lower > -MAXVAL or lim_upper < MAXVAL)
        if not (has_drive or has_limits):
            return

        drive_ke = wp.min(avbd_ke, model_drive_ke)
        lim_ke = wp.min(avbd_ke, model_limit_ke)

        kappa, _J_world = compute_kappa_and_jacobian(q_wp, q_wc, q_wp_rest, q_wc_rest)
        omega_p = quat_velocity(q_wp, q_wp_prev, dt)
        omega_c = quat_velocity(q_wc, q_wc_prev, dt)
        dkappa_dt = compute_kappa_dot_analytic(q_wp, q_wc, q_wp_rest, q_wc_rest, omega_p, omega_c, kappa)

        a = wp.normalize(joint_axis[dof_idx])
        theta = wp.dot(kappa, a)
        theta_abs = theta + joint_rest_angle[dof_idx]
        dtheta_dt = wp.dot(dkappa_dt, a)

        mode, err_pos = resolve_drive_limit_mode(theta_abs, target_pos, lim_lower, lim_upper, has_drive, has_limits)

        effort = float(0.0)
        if mode == _DRIVE_LIMIT_MODE_LIMIT_LOWER or mode == _DRIVE_LIMIT_MODE_LIMIT_UPPER:
            lim_d = lim_kd * lim_ke
            effort = lim_ke * err_pos + lim_d * dtheta_dt
        elif mode == _DRIVE_LIMIT_MODE_DRIVE:
            drive_d = drive_kd * drive_ke
            vel_err = dtheta_dt - target_vel
            effort = drive_ke * err_pos + drive_d * vel_err

        joint_drive_tau[dof_idx] = effort
        return

    if jt == JointType.PRISMATIC:
        dof_idx = qd_start
        avbd_ke = joint_penalty_k[c_start + 2]

        model_drive_ke = joint_target_ke[dof_idx]
        drive_kd = joint_target_kd[dof_idx]
        target_pos = joint_target_pos[dof_idx]
        target_vel = joint_target_vel[dof_idx]
        lim_lower = joint_limit_lower[dof_idx]
        lim_upper = joint_limit_upper[dof_idx]
        model_limit_ke = joint_limit_ke[dof_idx]
        lim_kd = joint_limit_kd[dof_idx]

        has_drive = model_drive_ke > 0.0 or drive_kd > 0.0
        has_limits = model_limit_ke > 0.0 and (lim_lower > -MAXVAL or lim_upper < MAXVAL)
        if not (has_drive or has_limits):
            return

        drive_ke = wp.min(avbd_ke, model_drive_ke)
        lim_ke = wp.min(avbd_ke, model_limit_ke)

        axis_w = wp.normalize(wp.quat_rotate(q_wp, joint_axis[dof_idx]))
        d_along = wp.dot(x_wc - x_wp, axis_w)
        d_along_prev = wp.dot(x_wc_prev - x_wp_prev, axis_w)
        dd_dt = (d_along - d_along_prev) * inv_dt

        mode, err_pos = resolve_drive_limit_mode(d_along, target_pos, lim_lower, lim_upper, has_drive, has_limits)

        effort = float(0.0)
        if mode == _DRIVE_LIMIT_MODE_LIMIT_LOWER or mode == _DRIVE_LIMIT_MODE_LIMIT_UPPER:
            lim_d = lim_kd * lim_ke
            effort = lim_ke * err_pos + lim_d * dd_dt
        elif mode == _DRIVE_LIMIT_MODE_DRIVE:
            drive_d = drive_kd * drive_ke
            vel_err = dd_dt - target_vel
            effort = drive_ke * err_pos + drive_d * vel_err

        joint_drive_tau[dof_idx] = effort
        return

    # D6: free linear and angular DOFs each have a shared drive/limit scalar slot.
    lin_count = joint_dof_dim[j, 0]
    ang_count = joint_dof_dim[j, 1]

    if lin_count > 0:
        for ai in range(3):
            if ai < lin_count:
                dof_idx = qd_start + ai
                avbd_ke = joint_penalty_k[c_start + 2 + ai]

                model_drive_ke = joint_target_ke[dof_idx]
                drive_kd = joint_target_kd[dof_idx]
                target_pos = joint_target_pos[dof_idx]
                target_vel = joint_target_vel[dof_idx]
                lim_lower = joint_limit_lower[dof_idx]
                lim_upper = joint_limit_upper[dof_idx]
                model_limit_ke = joint_limit_ke[dof_idx]
                lim_kd = joint_limit_kd[dof_idx]

                has_drive = model_drive_ke > 0.0 or drive_kd > 0.0
                has_limits = model_limit_ke > 0.0 and (lim_lower > -MAXVAL or lim_upper < MAXVAL)
                if has_drive or has_limits:
                    drive_ke = wp.min(avbd_ke, model_drive_ke)
                    lim_ke = wp.min(avbd_ke, model_limit_ke)

                    axis_w = wp.normalize(wp.quat_rotate(q_wp, joint_axis[dof_idx]))
                    d_along = wp.dot(x_wc - x_wp, axis_w)
                    d_along_prev = wp.dot(x_wc_prev - x_wp_prev, axis_w)
                    dd_dt = (d_along - d_along_prev) * inv_dt

                    mode, err_pos = resolve_drive_limit_mode(
                        d_along, target_pos, lim_lower, lim_upper, has_drive, has_limits
                    )

                    effort = float(0.0)
                    if mode == _DRIVE_LIMIT_MODE_LIMIT_LOWER or mode == _DRIVE_LIMIT_MODE_LIMIT_UPPER:
                        lim_d = lim_kd * lim_ke
                        effort = lim_ke * err_pos + lim_d * dd_dt
                    elif mode == _DRIVE_LIMIT_MODE_DRIVE:
                        drive_d = drive_kd * drive_ke
                        vel_err = dd_dt - target_vel
                        effort = drive_ke * err_pos + drive_d * vel_err

                    joint_drive_tau[dof_idx] = effort

    if ang_count > 0:
        kappa, _J_world = compute_kappa_and_jacobian(q_wp, q_wc, q_wp_rest, q_wc_rest)
        omega_p = quat_velocity(q_wp, q_wp_prev, dt)
        omega_c = quat_velocity(q_wc, q_wc_prev, dt)
        dkappa_dt = compute_kappa_dot_analytic(q_wp, q_wc, q_wp_rest, q_wc_rest, omega_p, omega_c, kappa)

        for ai in range(3):
            if ai < ang_count:
                dof_idx = qd_start + lin_count + ai
                avbd_ke = joint_penalty_k[c_start + 2 + lin_count + ai]

                model_drive_ke = joint_target_ke[dof_idx]
                drive_kd = joint_target_kd[dof_idx]
                target_pos = joint_target_pos[dof_idx]
                target_vel = joint_target_vel[dof_idx]
                lim_lower = joint_limit_lower[dof_idx]
                lim_upper = joint_limit_upper[dof_idx]
                model_limit_ke = joint_limit_ke[dof_idx]
                lim_kd = joint_limit_kd[dof_idx]

                has_drive = model_drive_ke > 0.0 or drive_kd > 0.0
                has_limits = model_limit_ke > 0.0 and (lim_lower > -MAXVAL or lim_upper < MAXVAL)
                if has_drive or has_limits:
                    drive_ke = wp.min(avbd_ke, model_drive_ke)
                    lim_ke = wp.min(avbd_ke, model_limit_ke)

                    a = wp.normalize(joint_axis[dof_idx])
                    theta = wp.dot(kappa, a)
                    theta_abs = theta + joint_rest_angle[dof_idx]
                    dtheta_dt = wp.dot(dkappa_dt, a)

                    mode, err_pos = resolve_drive_limit_mode(
                        theta_abs, target_pos, lim_lower, lim_upper, has_drive, has_limits
                    )

                    effort = float(0.0)
                    if mode == _DRIVE_LIMIT_MODE_LIMIT_LOWER or mode == _DRIVE_LIMIT_MODE_LIMIT_UPPER:
                        lim_d = lim_kd * lim_ke
                        effort = lim_ke * err_pos + lim_d * dtheta_dt
                    elif mode == _DRIVE_LIMIT_MODE_DRIVE:
                        drive_d = drive_kd * drive_ke
                        vel_err = dtheta_dt - target_vel
                        effort = drive_ke * err_pos + drive_d * vel_err

                    joint_drive_tau[dof_idx] = effort


@wp.kernel
def update_body_velocity(
    dt: float,
    body_q: wp.array(dtype=wp.transform),
    body_com: wp.array(dtype=wp.vec3),
    body_q_prev: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
):
    """
    Update body velocities from position changes (world frame).

    Computes linear and angular velocities using finite differences.

    Linear: v = (com_current - com_prev) / dt
    Angular: omega from quaternion difference dq = q * q_prev^-1

    Args:
        dt: Time step.
        body_q: Current body transforms (world).
        body_com: Center of mass offsets (local frame).
        body_q_prev: Previous body transforms (input/output, advanced to current pose for next step).
        body_qd: Output body velocities (spatial vectors, world frame).
    """
    tid = wp.tid()

    # Read transforms
    pose = body_q[tid]
    pose_prev = body_q_prev[tid]

    x = wp.transform_get_translation(pose)
    x_prev = wp.transform_get_translation(pose_prev)
    q = wp.transform_get_rotation(pose)
    q_prev = wp.transform_get_rotation(pose_prev)

    # Compute COM positions
    com_local = body_com[tid]
    x_com = x + wp.quat_rotate(q, com_local)
    x_com_prev = x_prev + wp.quat_rotate(q_prev, com_local)

    # Linear velocity
    v = (x_com - x_com_prev) / dt

    # Angular velocity
    omega = quat_velocity(q, q_prev, dt)

    body_qd[tid] = wp.spatial_vector(v, omega)

    # Advance body_q_prev for next step (for kinematic bodies this is the only write).
    body_q_prev[tid] = pose


@wp.kernel
def update_cable_yield_state(
    joint_type: wp.array(dtype=int),
    joint_parent: wp.array(dtype=int),
    joint_child: wp.array(dtype=int),
    joint_X_p: wp.array(dtype=wp.transform),
    joint_X_c: wp.array(dtype=wp.transform),
    body_q: wp.array(dtype=wp.transform),
    body_q_rest: wp.array(dtype=wp.transform),
    joint_kappa_plastic_prev: wp.array(dtype=wp.vec3),
    joint_yield_bend: wp.array(dtype=float),
    joint_yield_bend_bend1: wp.array(dtype=float),
    joint_yield_bend_bend2: wp.array(dtype=float),
    joint_plastic_flow_rate: wp.array(dtype=float),
    joint_yield_bend_hardening: wp.array(dtype=float),
    joint_yield_bend_hardening_bend1: wp.array(dtype=float),
    joint_yield_bend_hardening_bend2: wp.array(dtype=float),
    joint_bending_plastic_measure_prev: wp.array(dtype=float),
    joint_bending_plastic_measure_bend1_prev: wp.array(dtype=float),
    joint_bending_plastic_measure_bend2_prev: wp.array(dtype=float),
    joint_kappa_plastic_next: wp.array(dtype=wp.vec3),  # output
    joint_bending_plastic_measure_next: wp.array(dtype=float),  # output
    joint_bending_plastic_measure_bend1_next: wp.array(dtype=float),  # output
    joint_bending_plastic_measure_bend2_next: wp.array(dtype=float),  # output
    joint_kappa_elastic_effective: wp.array(dtype=wp.vec3),  # output
):
    """Update plastic curvature via trial-state return mapping after convergence.

    The current rope model follows the paper's trial elastic state + return mapping
    pattern, specialized to the two bending curvature components. The trial elastic
    bend vector is projected back to the active bending yield surface while
    preserving its direction. By default this surface is the isotropic circle
    defined by ``yield_bend``; if per-axis bend thresholds are provided it becomes
    an ellipse. Hardening can grow that surface through both the isotropic scalar
    measure and the bend-axis-specific measures. The plastic curvature is then the
    residual required to reconstruct the total curvature.
    """
    j = wp.tid()

    if joint_type[j] != JointType.CABLE:
        joint_kappa_plastic_next[j] = joint_kappa_plastic_prev[j]
        joint_bending_plastic_measure_next[j] = joint_bending_plastic_measure_prev[j]
        joint_bending_plastic_measure_bend1_next[j] = joint_bending_plastic_measure_bend1_prev[j]
        joint_bending_plastic_measure_bend2_next[j] = joint_bending_plastic_measure_bend2_prev[j]
        joint_kappa_elastic_effective[j] = wp.vec3(0.0)
        return

    parent = joint_parent[j]
    child = joint_child[j]
    if child < 0:
        joint_kappa_plastic_next[j] = joint_kappa_plastic_prev[j]
        joint_bending_plastic_measure_next[j] = joint_bending_plastic_measure_prev[j]
        joint_bending_plastic_measure_bend1_next[j] = joint_bending_plastic_measure_bend1_prev[j]
        joint_bending_plastic_measure_bend2_next[j] = joint_bending_plastic_measure_bend2_prev[j]
        joint_kappa_elastic_effective[j] = wp.vec3(0.0)
        return

    if parent >= 0:
        X_wp = body_q[parent] * joint_X_p[j]
        X_wp_rest = body_q_rest[parent] * joint_X_p[j]
    else:
        X_wp = joint_X_p[j]
        X_wp_rest = joint_X_p[j]
    X_wc = body_q[child] * joint_X_c[j]
    X_wc_rest = body_q_rest[child] * joint_X_c[j]

    q_wp = wp.transform_get_rotation(X_wp)
    q_wc = wp.transform_get_rotation(X_wc)
    q_wp_rest = wp.transform_get_rotation(X_wp_rest)
    q_wc_rest = wp.transform_get_rotation(X_wc_rest)

    kappa_total_final = cable_get_kappa(q_wp, q_wc, q_wp_rest, q_wc_rest)
    kappa_plastic_old = joint_kappa_plastic_prev[j]
    kappa_elastic_final = kappa_total_final - kappa_plastic_old

    yield_bend = joint_yield_bend[j]
    yield_bend_bend1 = joint_yield_bend_bend1[j]
    yield_bend_bend2 = joint_yield_bend_bend2[j]
    plastic_flow_rate = joint_plastic_flow_rate[j]
    yield_hardening = joint_yield_bend_hardening[j]
    yield_hardening_bend1 = joint_yield_bend_hardening_bend1[j]
    yield_hardening_bend2 = joint_yield_bend_hardening_bend2[j]
    plastic_measure_prev = joint_bending_plastic_measure_prev[j]
    plastic_measure_bend1_prev = joint_bending_plastic_measure_bend1_prev[j]
    plastic_measure_bend2_prev = joint_bending_plastic_measure_bend2_prev[j]
    mapping = compute_cable_bending_return_mapping_anisotropic(
        kappa_elastic_final,
        yield_bend,
        yield_bend_bend1,
        yield_bend_bend2,
        plastic_flow_rate,
        yield_hardening,
        yield_hardening_bend1,
        yield_hardening_bend2,
        plastic_measure_prev,
        plastic_measure_bend1_prev,
        plastic_measure_bend2_prev,
    )
    kappa_elastic_projected = wp.vec3(mapping[0], mapping[1], mapping[2])
    plastic_increment_mag = mapping[3]
    plastic_increment_bend1 = wp.abs(kappa_elastic_final[0] - kappa_elastic_projected[0])
    plastic_increment_bend2 = wp.abs(kappa_elastic_final[1] - kappa_elastic_projected[1])
    joint_kappa_plastic_next[j] = kappa_total_final - kappa_elastic_projected
    joint_bending_plastic_measure_next[j] = plastic_measure_prev + plastic_increment_mag
    joint_bending_plastic_measure_bend1_next[j] = plastic_measure_bend1_prev + plastic_increment_bend1
    joint_bending_plastic_measure_bend2_next[j] = plastic_measure_bend2_prev + plastic_increment_bend2
    joint_kappa_elastic_effective[j] = kappa_elastic_projected


@wp.kernel
def update_cable_dahl_state(
    joint_type: wp.array(dtype=int),
    joint_enabled: wp.array(dtype=bool),
    joint_constraint_start: wp.array(dtype=int),
    joint_penalty_k_max: wp.array(dtype=float),
    joint_kappa_elastic_effective: wp.array(dtype=wp.vec3),
    joint_eps_max: wp.array(dtype=float),
    joint_tau: wp.array(dtype=float),
    joint_sigma_prev: wp.array(dtype=wp.vec3),  # input/output
    joint_kappa_prev: wp.array(dtype=wp.vec3),  # input/output
    joint_dkappa_prev: wp.array(dtype=wp.vec3),  # input/output (stores Delta kappa)
):
    """Post-iteration kernel: update Dahl hysteresis memory from elastic cable curvature."""
    j = wp.tid()

    if joint_type[j] != JointType.CABLE:
        return

    kappa_elastic_final = joint_kappa_elastic_effective[j]

    if not joint_enabled[j]:
        # Refresh Dahl state to current configuration with zero preload so that
        # re-enabling the joint does not see a stale kappa delta.
        joint_kappa_prev[j] = kappa_elastic_final
        joint_sigma_prev[j] = wp.vec3(0.0)
        joint_dkappa_prev[j] = wp.vec3(0.0)
        return

    # Read stored Dahl state (component-wise vectors)
    kappa_old = joint_kappa_prev[j]  # stored elastic curvature
    d_kappa_old = joint_dkappa_prev[j]  # stored Delta kappa
    sigma_old = joint_sigma_prev[j]  # stored friction stress

    # Read per-joint Dahl parameters (isotropic)
    eps_max = joint_eps_max[j]  # Maximum persistent strain [rad]
    tau = joint_tau[j]  # Memory decay length [rad]

    # Bend stiffness target (cap) is stored in cable bend slots.
    # Cable slot layout: [stretch, shear1, shear2, bend1, bend2, twist]
    c_start = joint_constraint_start[j]
    k_bend_target = 0.5 * (joint_penalty_k_max[c_start + 3] + joint_penalty_k_max[c_start + 4])  # [N*m]

    # Friction envelope: sigma_max = k_bend_target * eps_max.
    sigma_max = k_bend_target * eps_max  # [N*m]

    # Early-out: disable friction if envelope is zero/invalid
    if sigma_max <= 0.0 or tau <= 0.0:
        joint_sigma_prev[j] = wp.vec3(0.0)
        joint_kappa_prev[j] = kappa_elastic_final
        joint_dkappa_prev[j] = kappa_elastic_final - kappa_old  # store Delta kappa
        return

    # Update bend components independently (2 separate hysteresis loops: x/y).
    sigma_final_out = wp.vec3(0.0)
    d_kappa_out = wp.vec3(0.0)

    for axis in range(2):
        # Get component values
        kappa_i_final = kappa_elastic_final[axis]
        kappa_i_prev = kappa_old[axis]
        d_kappa_i_prev = d_kappa_old[axis]
        sigma_i_prev = sigma_old[axis]

        # Curvature change for this component
        d_kappa_i = kappa_i_final - kappa_i_prev

        # Direction flag (same logic as pre-iteration kernel), in kappa-space
        s_i = 1.0
        if d_kappa_i > _DAHL_KAPPADOT_DEADBAND:
            s_i = 1.0
        elif d_kappa_i < -_DAHL_KAPPADOT_DEADBAND:
            s_i = -1.0
        else:
            # Within deadband: maintain previous direction
            s_i = 1.0 if d_kappa_i_prev >= 0.0 else -1.0

        # sigma_i_next = s_i*sigma_max * [1 - exp(-s_i*d_kappa_i/tau)] + sigma_i_prev * exp(-s_i*d_kappa_i/tau)
        exp_term = wp.exp(-s_i * d_kappa_i / tau)
        sigma_i_next = s_i * sigma_max * (1.0 - exp_term) + sigma_i_prev * exp_term

        # Store component results
        sigma_final_out[axis] = sigma_i_next
        d_kappa_out[axis] = d_kappa_i

    # Store final vector state for next timestep
    joint_sigma_prev[j] = sigma_final_out
    joint_kappa_prev[j] = kappa_elastic_final
    joint_dkappa_prev[j] = d_kappa_out


# ---------------------------------
# Utility kernels
# ---------------------------------


@wp.kernel
def set_joint_kappa_plastic_kernel(
    joint_kappa_plastic: wp.array(dtype=wp.vec3),
    joint_index: int,
    kappa_value: wp.vec3,
):
    """Set plastic curvature for a single joint."""
    i = wp.tid()
    if i == joint_index:
        joint_kappa_plastic[i] = kappa_value


@wp.kernel
def copy_float_array_kernel(
    src: wp.array(dtype=float),
    dst: wp.array(dtype=float),
):
    i = wp.tid()
    dst[i] = src[i]


@wp.kernel
def copy_vec3_array_kernel(
    src: wp.array(dtype=wp.vec3),
    dst: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    dst[i] = src[i]


@wp.kernel
def clear_float_array_kernel(
    dst: wp.array(dtype=float),
):
    i = wp.tid()
    dst[i] = 0.0


@wp.kernel
def build_cable_plastic_regularization_active_mask(
    flat_joint_indices: wp.array(dtype=int),
    flat_group_ids: wp.array(dtype=int),
    flat_local_indices: wp.array(dtype=int),
    group_offsets: wp.array(dtype=int),
    group_lengths: wp.array(dtype=int),
    joint_kappa_plastic_prev: wp.array(dtype=wp.vec3),
    joint_kappa_plastic_next: wp.array(dtype=wp.vec3),
    active_mask: wp.array(dtype=int),
    active_region: int,
    support_threshold: float,
    support_dilation: int,
):
    """Build a dilated active mask for cable plastic regularization.

    active_region:
      0: all
      1: plastic support
      2: increment support
      3: yielded support fallback, currently increment support
    """
    tid = wp.tid()
    j = flat_joint_indices[tid]
    group = flat_group_ids[tid]
    local = flat_local_indices[tid]
    offset = group_offsets[group]
    length = group_lengths[group]

    active = int(0)
    if active_region == 0:
        active = int(1)
    else:
        dilation = int(support_dilation)
        if dilation < 0:
            dilation = int(0)
        d = int(-dilation)
        while d <= dilation:
            nlocal = local + d
            if nlocal >= 0 and nlocal < length:
                nj = flat_joint_indices[offset + nlocal]
                old_v = joint_kappa_plastic_prev[nj]
                raw_v = joint_kappa_plastic_next[nj]
                measure = float(0.0)
                if active_region == 1:
                    measure = wp.max(wp.abs(raw_v[0]), wp.abs(raw_v[1]))
                else:
                    dx = raw_v[0] - old_v[0]
                    dy = raw_v[1] - old_v[1]
                    measure = wp.max(wp.abs(dx), wp.abs(dy))
                if measure > support_threshold:
                    active = int(1)
            d += 1
    active_mask[j] = active


@wp.kernel
def init_cable_plastic_regularization_profile_kernel(
    flat_joint_indices: wp.array(dtype=int),
    joint_kappa_plastic_next: wp.array(dtype=wp.vec3),
    tmp_a: wp.array(dtype=wp.vec3),
    tmp_b: wp.array(dtype=wp.vec3),
    freeze_z: int,
):
    tid = wp.tid()
    j = flat_joint_indices[tid]
    v = joint_kappa_plastic_next[j]
    if freeze_z != 0:
        v = wp.vec3(v[0], v[1], 0.0)
    tmp_a[j] = v
    tmp_b[j] = v


@wp.kernel
def gaussian_plastic_regularization_kernel(
    flat_joint_indices: wp.array(dtype=int),
    flat_group_ids: wp.array(dtype=int),
    flat_local_indices: wp.array(dtype=int),
    group_offsets: wp.array(dtype=int),
    group_lengths: wp.array(dtype=int),
    joint_kappa_plastic_prev: wp.array(dtype=wp.vec3),
    joint_kappa_plastic_next: wp.array(dtype=wp.vec3),
    active_mask: wp.array(dtype=int),
    regularized_profile: wp.array(dtype=wp.vec3),
    mode: int,
    radius: int,
    sigma: float,
    strength: float,
    freeze_z: int,
):
    """Apply one-pass Gaussian profile/increment smoothing inside cable groups.

    mode 1: gaussian-profile
    mode 2: gaussian-increment
    """
    tid = wp.tid()
    j = flat_joint_indices[tid]
    raw_v = joint_kappa_plastic_next[j]
    if active_mask[j] == 0:
        if freeze_z != 0:
            raw_v = wp.vec3(raw_v[0], raw_v[1], 0.0)
        regularized_profile[j] = raw_v
        return

    group = flat_group_ids[tid]
    local = flat_local_indices[tid]
    offset = group_offsets[group]
    length = group_lengths[group]
    radius_i = int(radius)
    if radius_i < 0:
        radius_i = int(0)
    sigma_f = float(sigma)
    if sigma_f <= 1.0e-12:
        sigma_f = 1.0e-12
    strength_f = wp.clamp(strength, 0.0, 1.0)

    sum_x = float(0.0)
    sum_y = float(0.0)
    weight_sum = float(0.0)
    d = int(-radius_i)
    while d <= radius_i:
        nlocal = local + d
        if nlocal >= 0 and nlocal < length:
            nj = flat_joint_indices[offset + nlocal]
            if active_mask[nj] != 0:
                dist = float(d)
                w = wp.exp(-0.5 * (dist / sigma_f) * (dist / sigma_f))
                if mode == 2:
                    old_n = joint_kappa_plastic_prev[nj]
                    raw_n = joint_kappa_plastic_next[nj]
                    sum_x += w * (raw_n[0] - old_n[0])
                    sum_y += w * (raw_n[1] - old_n[1])
                else:
                    raw_n = joint_kappa_plastic_next[nj]
                    sum_x += w * raw_n[0]
                    sum_y += w * raw_n[1]
                weight_sum += w
        d += 1

    out_v = raw_v
    if weight_sum > 0.0:
        if mode == 2:
            old_v = joint_kappa_plastic_prev[j]
            dx = raw_v[0] - old_v[0]
            dy = raw_v[1] - old_v[1]
            smooth_dx = sum_x / weight_sum
            smooth_dy = sum_y / weight_sum
            out_v = wp.vec3(
                old_v[0] + (1.0 - strength_f) * dx + strength_f * smooth_dx,
                old_v[1] + (1.0 - strength_f) * dy + strength_f * smooth_dy,
                raw_v[2],
            )
        else:
            smooth_x = sum_x / weight_sum
            smooth_y = sum_y / weight_sum
            out_v = wp.vec3(
                (1.0 - strength_f) * raw_v[0] + strength_f * smooth_x,
                (1.0 - strength_f) * raw_v[1] + strength_f * smooth_y,
                raw_v[2],
            )
    if freeze_z != 0:
        out_v = wp.vec3(out_v[0], out_v[1], 0.0)
    regularized_profile[j] = out_v


@wp.kernel
def proximal_laplacian_plastic_regularization_iteration_kernel(
    flat_joint_indices: wp.array(dtype=int),
    flat_group_ids: wp.array(dtype=int),
    flat_local_indices: wp.array(dtype=int),
    group_offsets: wp.array(dtype=int),
    group_lengths: wp.array(dtype=int),
    joint_kappa_plastic_next: wp.array(dtype=wp.vec3),
    active_mask: wp.array(dtype=int),
    src_profile: wp.array(dtype=wp.vec3),
    dst_profile: wp.array(dtype=wp.vec3),
    lambda_reg: float,
    freeze_z: int,
):
    """One Jacobi iteration for first-difference proximal smoothing."""
    tid = wp.tid()
    j = flat_joint_indices[tid]
    raw_v = joint_kappa_plastic_next[j]
    if active_mask[j] == 0 or lambda_reg <= 0.0:
        if freeze_z != 0:
            raw_v = wp.vec3(raw_v[0], raw_v[1], 0.0)
        dst_profile[j] = raw_v
        return

    group = flat_group_ids[tid]
    local = flat_local_indices[tid]
    offset = group_offsets[group]
    length = group_lengths[group]
    sum_x = float(0.0)
    sum_y = float(0.0)
    count = float(0.0)

    if local > 0:
        left_j = flat_joint_indices[offset + local - 1]
        if active_mask[left_j] != 0:
            left_v = src_profile[left_j]
            sum_x += left_v[0]
            sum_y += left_v[1]
            count += 1.0
    if local + 1 < length:
        right_j = flat_joint_indices[offset + local + 1]
        if active_mask[right_j] != 0:
            right_v = src_profile[right_j]
            sum_x += right_v[0]
            sum_y += right_v[1]
            count += 1.0

    denom = 1.0 + lambda_reg * count
    out_v = wp.vec3((raw_v[0] + lambda_reg * sum_x) / denom, (raw_v[1] + lambda_reg * sum_y) / denom, raw_v[2])
    if freeze_z != 0:
        out_v = wp.vec3(out_v[0], out_v[1], 0.0)
    dst_profile[j] = out_v


@wp.kernel
def accumulate_plastic_regularization_sums_kernel(
    flat_joint_indices: wp.array(dtype=int),
    flat_group_ids: wp.array(dtype=int),
    joint_kappa_plastic_next: wp.array(dtype=wp.vec3),
    regularized_profile: wp.array(dtype=wp.vec3),
    active_mask: wp.array(dtype=int),
    group_active_count: wp.array(dtype=float),
    raw_sum_x: wp.array(dtype=float),
    raw_sum_y: wp.array(dtype=float),
    reg_sum_x: wp.array(dtype=float),
    reg_sum_y: wp.array(dtype=float),
    raw_pos_x: wp.array(dtype=float),
    raw_neg_x: wp.array(dtype=float),
    raw_pos_y: wp.array(dtype=float),
    raw_neg_y: wp.array(dtype=float),
    reg_pos_x: wp.array(dtype=float),
    reg_neg_x: wp.array(dtype=float),
    reg_pos_y: wp.array(dtype=float),
    reg_neg_y: wp.array(dtype=float),
    lobe_aware: int,
):
    tid = wp.tid()
    j = flat_joint_indices[tid]
    if active_mask[j] == 0:
        return
    group = flat_group_ids[tid]
    raw_v = joint_kappa_plastic_next[j]
    reg_v = regularized_profile[j]
    wp.atomic_add(group_active_count, group, 1.0)
    wp.atomic_add(raw_sum_x, group, raw_v[0])
    wp.atomic_add(raw_sum_y, group, raw_v[1])
    wp.atomic_add(reg_sum_x, group, reg_v[0])
    wp.atomic_add(reg_sum_y, group, reg_v[1])
    if lobe_aware != 0:
        if raw_v[0] > 1.0e-12:
            wp.atomic_add(raw_pos_x, group, raw_v[0])
            wp.atomic_add(reg_pos_x, group, reg_v[0])
        elif raw_v[0] < -1.0e-12:
            wp.atomic_add(raw_neg_x, group, raw_v[0])
            wp.atomic_add(reg_neg_x, group, reg_v[0])
        if raw_v[1] > 1.0e-12:
            wp.atomic_add(raw_pos_y, group, raw_v[1])
            wp.atomic_add(reg_pos_y, group, reg_v[1])
        elif raw_v[1] < -1.0e-12:
            wp.atomic_add(raw_neg_y, group, raw_v[1])
            wp.atomic_add(reg_neg_y, group, reg_v[1])


@wp.kernel
def finalize_plastic_regularization_kernel(
    flat_joint_indices: wp.array(dtype=int),
    flat_group_ids: wp.array(dtype=int),
    joint_kappa_plastic_next: wp.array(dtype=wp.vec3),
    regularized_profile: wp.array(dtype=wp.vec3),
    active_mask: wp.array(dtype=int),
    group_active_count: wp.array(dtype=float),
    raw_sum_x: wp.array(dtype=float),
    raw_sum_y: wp.array(dtype=float),
    reg_sum_x: wp.array(dtype=float),
    reg_sum_y: wp.array(dtype=float),
    raw_pos_x: wp.array(dtype=float),
    raw_neg_x: wp.array(dtype=float),
    raw_pos_y: wp.array(dtype=float),
    raw_neg_y: wp.array(dtype=float),
    reg_pos_x: wp.array(dtype=float),
    reg_neg_x: wp.array(dtype=float),
    reg_pos_y: wp.array(dtype=float),
    reg_neg_y: wp.array(dtype=float),
    preserve_integral: int,
    lobe_aware: int,
    freeze_z: int,
):
    tid = wp.tid()
    j = flat_joint_indices[tid]
    group = flat_group_ids[tid]
    raw_v = joint_kappa_plastic_next[j]
    out_v = raw_v
    if active_mask[j] != 0:
        out_v = regularized_profile[j]
        if preserve_integral != 0:
            eps = 1.0e-12
            count = group_active_count[group]
            if lobe_aware == 0:
                rsx = raw_sum_x[group]
                rsy = raw_sum_y[group]
                gsx = reg_sum_x[group]
                gsy = reg_sum_y[group]
                x = out_v[0]
                y = out_v[1]
                if wp.abs(rsx) > eps and wp.abs(gsx) > eps:
                    x = x * (rsx / gsx)
                elif wp.abs(rsx) <= eps and count > 0.0:
                    x = x - gsx / count
                if wp.abs(rsy) > eps and wp.abs(gsy) > eps:
                    y = y * (rsy / gsy)
                elif wp.abs(rsy) <= eps and count > 0.0:
                    y = y - gsy / count
                out_v = wp.vec3(x, y, out_v[2])
            else:
                x = out_v[0]
                y = out_v[1]
                if raw_v[0] > eps and wp.abs(reg_pos_x[group]) > eps:
                    x = x * (raw_pos_x[group] / reg_pos_x[group])
                elif raw_v[0] < -eps and wp.abs(reg_neg_x[group]) > eps:
                    x = x * (raw_neg_x[group] / reg_neg_x[group])
                if raw_v[1] > eps and wp.abs(reg_pos_y[group]) > eps:
                    y = y * (raw_pos_y[group] / reg_pos_y[group])
                elif raw_v[1] < -eps and wp.abs(reg_neg_y[group]) > eps:
                    y = y * (raw_neg_y[group] / reg_neg_y[group])
                out_v = wp.vec3(x, y, out_v[2])
    if freeze_z != 0:
        out_v = wp.vec3(out_v[0], out_v[1], 0.0)
    joint_kappa_plastic_next[j] = out_v
