# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

from ...core.types import override
from ...sim import (
    BodyFlags,
    Contacts,
    Control,
    JointType,
    Model,
    ModelBuilder,
    State,
    eval_fk,
)
from ...utils.cus_plastic_regularization import regularize_plastic_profile
from ..flags import SolverNotifyFlags
from ..solver import SolverBase
from ..xpbd.kernels import apply_joint_forces
from .particle_vbd_kernels import (
    NUM_THREADS_PER_COLLISION_PRIMITIVE,
    TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE,
    ParticleForceElementAdjacencyInfo,
    # Adjacency building kernels
    _count_num_adjacent_edges,
    _count_num_adjacent_faces,
    _count_num_adjacent_springs,
    _count_num_adjacent_tets,
    _fill_adjacent_edges,
    _fill_adjacent_faces,
    _fill_adjacent_springs,
    _fill_adjacent_tets,
    # Topological filtering helper functions
    accumulate_particle_body_contact_force_and_hessian,
    accumulate_self_contact_force_and_hessian,
    accumulate_spring_force_and_hessian,
    # Planar DAT (Divide and Truncate) kernels
    apply_planar_truncation_parallel_by_collision,
    apply_truncation_ts,
    build_edge_n_ring_edge_collision_filter,
    build_vertex_n_ring_tris_collision_filter,
    # Solver kernels (particle VBD)
    forward_step,
    set_to_csr,
    solve_elasticity,
    solve_elasticity_tile,
    update_velocity,
)
from .rigid_vbd_kernels import (
    _NUM_CONTACT_THREADS_PER_BODY,
    RigidForceElementAdjacencyInfo,
    # Adjacency building kernels
    _count_num_adjacent_joints,
    _fill_adjacent_joints,
    # Iteration kernels
    accumulate_body_body_contacts_per_body,  # Body-body (rigid-rigid) contacts (Gauss-Seidel mode)
    accumulate_body_particle_contacts_per_body,  # Body-particle soft contacts (two-way coupling)
    # Utility kernels
    accumulate_plastic_regularization_sums_kernel,
    apply_rigid_body_differentiable_updates,
    build_body_body_contact_lists,  # Body-body (rigid-rigid) contact adjacency
    build_body_particle_contact_lists,  # Body-particle (rigid-particle) soft-contact adjacency
    build_cable_plastic_regularization_active_mask,
    clear_float_array_kernel,
    combine_rigid_body_transforms_dense_differentiable,
    compute_cable_dahl_parameters,  # Cable bending plasticity
    compute_joint_drive_torque,  # Per-DOF drive/limit effort estimation
    compute_rigid_body_differentiable_increments,
    compute_rigid_body_differentiable_wrenches_dense_color,
    compute_rigid_contact_forces,
    copy_float_array_kernel,
    copy_rigid_body_transforms_back,
    copy_rigid_body_transforms_dense_differentiable,
    copy_vec3_array_kernel,
    # Pre-iteration kernels (rigid AVBD)
    finalize_plastic_regularization_kernel,
    forward_step_rigid_bodies,
    forward_step_rigid_bodies_differentiable,
    gaussian_plastic_regularization_kernel,
    init_cable_plastic_regularization_profile_kernel,
    proximal_laplacian_plastic_regularization_iteration_kernel,
    set_joint_kappa_plastic_kernel,  # Set plastic curvature for a joint
    solve_rigid_body,
    update_body_velocity,
    update_cable_dahl_state,
    update_cable_yield_state,
    update_duals_body_body_contacts,  # Body-body (rigid-rigid) contacts (AVBD penalty update)
    update_duals_body_particle_contacts,  # Body-particle soft contacts (AVBD penalty update)
    update_duals_joint,  # Cable joints (AVBD penalty update)
    warmstart_body_body_contacts,  # Body-body (rigid-rigid) contacts (penalty warmstart)
    warmstart_body_particle_contacts,  # Body-particle soft contacts (penalty warmstart)
    warmstart_joints,  # Cable joints (stretch/shear/bend/twist)
)
from .tri_mesh_collision import (
    TriMeshCollisionDetector,
    TriMeshCollisionInfo,
)

# Export accumulate_contact_force_and_hessian for legacy collision_legacy.py compatibility
__all__ = ["SolverVBD", "collect_cable_joint_groups", "collect_cable_joint_indices"]


def _model_array_numpy(array) -> np.ndarray:
    """Return a CPU NumPy copy for a Warp model array."""
    return np.asarray(array.numpy())


def collect_cable_joint_indices(model: Model) -> np.ndarray:
    """Collect all cable joint indices from a model."""
    if model.joint_count == 0 or model.joint_type is None:
        return np.zeros(0, dtype=np.int32)
    joint_type = _model_array_numpy(model.joint_type).astype(np.int32, copy=False)
    return np.flatnonzero(joint_type == int(JointType.CABLE)).astype(np.int32)


def collect_cable_joint_groups(model: Model) -> list[np.ndarray]:
    """Collect path-ordered cable joint groups for non-branching cable components.

    Connected components whose cable-body graph has nodes with degree greater
    than two, or closed loops with no endpoints, are skipped to avoid smoothing
    across ambiguous branches.
    """
    cable_joints = collect_cable_joint_indices(model)
    if cable_joints.size == 0:
        return []
    joint_parent = _model_array_numpy(model.joint_parent).astype(np.int32, copy=False)
    joint_child = _model_array_numpy(model.joint_child).astype(np.int32, copy=False)
    adjacency: dict[int, list[tuple[int, int]]] = {}
    for joint in cable_joints:
        parent = int(joint_parent[int(joint)])
        child = int(joint_child[int(joint)])
        adjacency.setdefault(parent, []).append((child, int(joint)))
        adjacency.setdefault(child, []).append((parent, int(joint)))

    groups: list[np.ndarray] = []
    visited_nodes: set[int] = set()
    for start_node in sorted(adjacency):
        if start_node in visited_nodes:
            continue
        stack = [start_node]
        component_nodes: set[int] = set()
        component_joints: set[int] = set()
        while stack:
            node = stack.pop()
            if node in component_nodes:
                continue
            component_nodes.add(node)
            for neighbor, joint in adjacency.get(node, []):
                component_joints.add(joint)
                if neighbor not in component_nodes:
                    stack.append(neighbor)
        visited_nodes.update(component_nodes)
        if not component_joints:
            continue
        degrees = {node: len(adjacency.get(node, [])) for node in component_nodes}
        if any(degree > 2 for degree in degrees.values()):
            continue
        endpoints = sorted(node for node, degree in degrees.items() if degree <= 1)
        if not endpoints:
            continue
        ordered_joints: list[int] = []
        previous_node: int | None = None
        current_node = endpoints[0]
        visited_joints: set[int] = set()
        while True:
            next_edges = [
                (neighbor, joint)
                for neighbor, joint in adjacency.get(current_node, [])
                if joint in component_joints and joint not in visited_joints and neighbor != previous_node
            ]
            if not next_edges:
                break
            next_edges.sort(key=lambda item: item[1])
            neighbor, joint = next_edges[0]
            ordered_joints.append(joint)
            visited_joints.add(joint)
            previous_node, current_node = current_node, neighbor
        if len(ordered_joints) == len(component_joints):
            groups.append(np.asarray(ordered_joints, dtype=np.int32))
    return groups


@wp.kernel
def _copy_dynamic_body_state(
    body_inv_mass: wp.array(dtype=float),
    body_q_src: wp.array(dtype=wp.transform),
    body_qd_src: wp.array(dtype=wp.spatial_vector),
    body_q_dst: wp.array(dtype=wp.transform),
    body_qd_dst: wp.array(dtype=wp.spatial_vector),
):
    """Copy integrated state for dynamic bodies while preserving external kinematic poses."""
    i = wp.tid()
    if body_inv_mass[i] > 0.0:
        body_q_dst[i] = body_q_src[i]
        body_qd_dst[i] = body_qd_src[i]


@wp.kernel
def _copy_kinematic_body_state(
    body_inv_mass: wp.array(dtype=float),
    body_q_src: wp.array(dtype=wp.transform),
    body_qd_src: wp.array(dtype=wp.spatial_vector),
    body_q_dst: wp.array(dtype=wp.transform),
    body_qd_dst: wp.array(dtype=wp.spatial_vector),
):
    """Copy externally-authored kinematic body states."""
    i = wp.tid()
    if body_inv_mass[i] == 0.0:
        body_q_dst[i] = body_q_src[i]
        body_qd_dst[i] = body_qd_src[i]


@wp.kernel
def _update_effective_inv_mass_inertia_from_body_mass(
    body_flags: wp.array(dtype=int),
    body_mass: wp.array(dtype=float),
    body_mass_reference: wp.array(dtype=float),
    body_inertia_reference: wp.array(dtype=wp.mat33),
    body_inv_inertia_reference: wp.array(dtype=wp.mat33),
    eff_inv_mass: wp.array(dtype=float),
    eff_inertia: wp.array(dtype=wp.mat33),
    eff_inv_inertia: wp.array(dtype=wp.mat33),
):
    """Refresh effective mass and inertia from differentiable body masses.

    Assumes rigid-body geometry stays fixed so inertia scales linearly with mass.
    """
    i = wp.tid()
    if (body_flags[i] & BodyFlags.KINEMATIC) != 0:
        eff_inv_mass[i] = 0.0
        eff_inertia[i] = body_inertia_reference[i]
        eff_inv_inertia[i] = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return

    mass = body_mass[i]
    ref_mass = body_mass_reference[i]
    mass_ratio = 1.0
    inv_mass_ratio = 1.0
    if ref_mass > 0.0 and mass > 0.0:
        mass_ratio = mass / ref_mass
        inv_mass_ratio = ref_mass / mass

    eff_inertia[i] = body_inertia_reference[i] * mass_ratio
    if mass > 0.0:
        eff_inv_mass[i] = 1.0 / mass
        eff_inv_inertia[i] = body_inv_inertia_reference[i] * inv_mass_ratio
    else:
        eff_inv_mass[i] = 0.0
        eff_inertia[i] = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        eff_inv_inertia[i] = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.kernel
def _refresh_joint_penalty_parameters(
    joint_type: wp.array(dtype=int),
    joint_qd_start: wp.array(dtype=int),
    joint_dof_dim: wp.array(dtype=int, ndim=2),
    joint_constraint_start: wp.array(dtype=int),
    joint_target_ke: wp.array(dtype=float),
    joint_target_kd: wp.array(dtype=float),
    joint_limit_ke: wp.array(dtype=float),
    k_start_joint_linear: float,
    k_start_joint_angular: float,
    rigid_joint_linear_ke: float,
    rigid_joint_angular_ke: float,
    rigid_joint_linear_kd: float,
    rigid_joint_angular_kd: float,
    joint_penalty_k: wp.array(dtype=float),
    joint_penalty_k_min: wp.array(dtype=float),
    joint_penalty_k_max: wp.array(dtype=float),
    joint_penalty_kd: wp.array(dtype=float),
    reset_penalty_to_cap: int,
):
    """Refresh solver-owned joint penalty bounds from current model parameters."""
    j = wp.tid()
    jt = joint_type[j]

    stretch_k = wp.max(k_start_joint_linear, 0.0)
    bend_k = wp.max(k_start_joint_angular, 0.0)

    if jt == JointType.CABLE:
        c0 = joint_constraint_start[j]
        dof0 = joint_qd_start[j]
        for i in range(6):
            slot = c0 + i
            cap = wp.max(joint_target_ke[dof0 + i], 0.0)
            floor = stretch_k if i < 3 else bend_k
            k_min = wp.min(floor, cap)
            joint_penalty_k_min[slot] = k_min
            joint_penalty_k_max[slot] = cap
            joint_penalty_kd[slot] = joint_target_kd[dof0 + i]
            if reset_penalty_to_cap != 0:
                joint_penalty_k[slot] = cap
            else:
                joint_penalty_k[slot] = wp.clamp(joint_penalty_k[slot], k_min, cap)
        return

    c0 = joint_constraint_start[j]

    if jt == JointType.BALL:
        cap = rigid_joint_linear_ke
        k_min = wp.min(stretch_k, cap)
        joint_penalty_k_min[c0] = k_min
        joint_penalty_k_max[c0] = cap
        joint_penalty_kd[c0] = rigid_joint_linear_kd
        if reset_penalty_to_cap != 0:
            joint_penalty_k[c0] = cap
        else:
            joint_penalty_k[c0] = wp.clamp(joint_penalty_k[c0], k_min, cap)
        return

    if jt == JointType.FIXED:
        cap_lin = rigid_joint_linear_ke
        k_min_lin = wp.min(stretch_k, cap_lin)
        joint_penalty_k_min[c0 + 0] = k_min_lin
        joint_penalty_k_max[c0 + 0] = cap_lin
        joint_penalty_kd[c0 + 0] = rigid_joint_linear_kd
        if reset_penalty_to_cap != 0:
            joint_penalty_k[c0 + 0] = cap_lin
        else:
            joint_penalty_k[c0 + 0] = wp.clamp(joint_penalty_k[c0 + 0], k_min_lin, cap_lin)

        cap_ang = rigid_joint_angular_ke
        k_min_ang = wp.min(bend_k, cap_ang)
        joint_penalty_k_min[c0 + 1] = k_min_ang
        joint_penalty_k_max[c0 + 1] = cap_ang
        joint_penalty_kd[c0 + 1] = rigid_joint_angular_kd
        if reset_penalty_to_cap != 0:
            joint_penalty_k[c0 + 1] = cap_ang
        else:
            joint_penalty_k[c0 + 1] = wp.clamp(joint_penalty_k[c0 + 1], k_min_ang, cap_ang)
        return

    if jt == JointType.REVOLUTE:
        cap_lin = rigid_joint_linear_ke
        k_min_lin = wp.min(stretch_k, cap_lin)
        joint_penalty_k_min[c0 + 0] = k_min_lin
        joint_penalty_k_max[c0 + 0] = cap_lin
        joint_penalty_kd[c0 + 0] = rigid_joint_linear_kd
        if reset_penalty_to_cap != 0:
            joint_penalty_k[c0 + 0] = cap_lin
        else:
            joint_penalty_k[c0 + 0] = wp.clamp(joint_penalty_k[c0 + 0], k_min_lin, cap_lin)

        cap_ang = rigid_joint_angular_ke
        k_min_ang = wp.min(bend_k, cap_ang)
        joint_penalty_k_min[c0 + 1] = k_min_ang
        joint_penalty_k_max[c0 + 1] = cap_ang
        joint_penalty_kd[c0 + 1] = rigid_joint_angular_kd
        if reset_penalty_to_cap != 0:
            joint_penalty_k[c0 + 1] = cap_ang
        else:
            joint_penalty_k[c0 + 1] = wp.clamp(joint_penalty_k[c0 + 1], k_min_ang, cap_ang)

        dof0 = joint_qd_start[j]
        cap_dl = wp.max(wp.max(joint_target_ke[dof0], 0.0), wp.max(joint_limit_ke[dof0], 0.0))
        k_min_dl = wp.min(bend_k, cap_dl)
        joint_penalty_k_min[c0 + 2] = k_min_dl
        joint_penalty_k_max[c0 + 2] = cap_dl
        joint_penalty_kd[c0 + 2] = 0.0
        if reset_penalty_to_cap != 0:
            joint_penalty_k[c0 + 2] = cap_dl
        else:
            joint_penalty_k[c0 + 2] = wp.clamp(joint_penalty_k[c0 + 2], k_min_dl, cap_dl)
        return

    if jt == JointType.PRISMATIC:
        cap_lin = rigid_joint_linear_ke
        k_min_lin = wp.min(stretch_k, cap_lin)
        joint_penalty_k_min[c0 + 0] = k_min_lin
        joint_penalty_k_max[c0 + 0] = cap_lin
        joint_penalty_kd[c0 + 0] = rigid_joint_linear_kd
        if reset_penalty_to_cap != 0:
            joint_penalty_k[c0 + 0] = cap_lin
        else:
            joint_penalty_k[c0 + 0] = wp.clamp(joint_penalty_k[c0 + 0], k_min_lin, cap_lin)

        cap_ang = rigid_joint_angular_ke
        k_min_ang = wp.min(bend_k, cap_ang)
        joint_penalty_k_min[c0 + 1] = k_min_ang
        joint_penalty_k_max[c0 + 1] = cap_ang
        joint_penalty_kd[c0 + 1] = rigid_joint_angular_kd
        if reset_penalty_to_cap != 0:
            joint_penalty_k[c0 + 1] = cap_ang
        else:
            joint_penalty_k[c0 + 1] = wp.clamp(joint_penalty_k[c0 + 1], k_min_ang, cap_ang)

        dof0 = joint_qd_start[j]
        cap_dl = wp.max(wp.max(joint_target_ke[dof0], 0.0), wp.max(joint_limit_ke[dof0], 0.0))
        k_min_dl = wp.min(stretch_k, cap_dl)
        joint_penalty_k_min[c0 + 2] = k_min_dl
        joint_penalty_k_max[c0 + 2] = cap_dl
        joint_penalty_kd[c0 + 2] = 0.0
        if reset_penalty_to_cap != 0:
            joint_penalty_k[c0 + 2] = cap_dl
        else:
            joint_penalty_k[c0 + 2] = wp.clamp(joint_penalty_k[c0 + 2], k_min_dl, cap_dl)
        return

    if jt == JointType.D6:
        lc = joint_dof_dim[j, 0]
        ac = joint_dof_dim[j, 1]
        dof0 = joint_qd_start[j]

        cap_lin = rigid_joint_linear_ke
        k_min_lin = wp.min(stretch_k, cap_lin)
        joint_penalty_k_min[c0 + 0] = k_min_lin
        joint_penalty_k_max[c0 + 0] = cap_lin
        joint_penalty_kd[c0 + 0] = rigid_joint_linear_kd
        if reset_penalty_to_cap != 0:
            joint_penalty_k[c0 + 0] = cap_lin
        else:
            joint_penalty_k[c0 + 0] = wp.clamp(joint_penalty_k[c0 + 0], k_min_lin, cap_lin)

        cap_ang = rigid_joint_angular_ke
        k_min_ang = wp.min(bend_k, cap_ang)
        joint_penalty_k_min[c0 + 1] = k_min_ang
        joint_penalty_k_max[c0 + 1] = cap_ang
        joint_penalty_kd[c0 + 1] = rigid_joint_angular_kd
        if reset_penalty_to_cap != 0:
            joint_penalty_k[c0 + 1] = cap_ang
        else:
            joint_penalty_k[c0 + 1] = wp.clamp(joint_penalty_k[c0 + 1], k_min_ang, cap_ang)

        for li in range(lc):
            dof_idx = dof0 + li
            slot = c0 + 2 + li
            cap_dl = wp.max(wp.max(joint_target_ke[dof_idx], 0.0), wp.max(joint_limit_ke[dof_idx], 0.0))
            k_min_dl = wp.min(stretch_k, cap_dl)
            joint_penalty_k_min[slot] = k_min_dl
            joint_penalty_k_max[slot] = cap_dl
            joint_penalty_kd[slot] = 0.0
            if reset_penalty_to_cap != 0:
                joint_penalty_k[slot] = cap_dl
            else:
                joint_penalty_k[slot] = wp.clamp(joint_penalty_k[slot], k_min_dl, cap_dl)

        for ai in range(ac):
            dof_idx = dof0 + lc + ai
            slot = c0 + 2 + lc + ai
            cap_dl = wp.max(wp.max(joint_target_ke[dof_idx], 0.0), wp.max(joint_limit_ke[dof_idx], 0.0))
            k_min_dl = wp.min(bend_k, cap_dl)
            joint_penalty_k_min[slot] = k_min_dl
            joint_penalty_k_max[slot] = cap_dl
            joint_penalty_kd[slot] = 0.0
            if reset_penalty_to_cap != 0:
                joint_penalty_k[slot] = cap_dl
            else:
                joint_penalty_k[slot] = wp.clamp(joint_penalty_k[slot], k_min_dl, cap_dl)

class SolverVBD(SolverBase):
    """An implicit solver using Vertex Block Descent (VBD) for particles and Augmented VBD (AVBD) for rigid bodies.

    This unified solver supports:
        - Particle simulation (cloth, soft bodies) using the VBD algorithm
        - Rigid body simulation (joints, contacts) using the AVBD algorithm
        - Coupled particle-rigid body systems

    For rigid bodies, the AVBD algorithm uses **soft constraints** with adaptive penalty parameters
    for joints and contacts. Hard constraints are not currently enforced.

    Joint limitations:
        - Supported joint types: BALL, FIXED, FREE, REVOLUTE, PRISMATIC, D6, CABLE.
          DISTANCE joints are not supported.
        - :attr:`~newton.Model.joint_enabled` is supported for all joint types.
        - :attr:`~newton.Model.joint_target_ke`/:attr:`~newton.Model.joint_target_kd` are supported
          for REVOLUTE, PRISMATIC, D6 (as drives), and CABLE (as stretch/shear/bend/twist stiffness and damping).
          VBD interprets ``kd`` as a dimensionless Rayleigh coefficient (``D = kd * ke``).
        - :attr:`~newton.Model.joint_limit_lower`/:attr:`~newton.Model.joint_limit_upper` and
          :attr:`~newton.Model.joint_limit_ke`/:attr:`~newton.Model.joint_limit_kd` are supported
          for REVOLUTE, PRISMATIC, and D6 joints. The default ``limit_kd`` in
          :class:`~newton.ModelBuilder.JointDofConfig` is ``1e1``, which under VBD's Rayleigh
          convention (``D = kd * ke``) can produce excessive damping. When using joint limits
          with VBD, explicitly set ``limit_kd`` to a small value.
        - :attr:`~newton.Control.joint_f` (feedforward forces) is supported.
        - Not supported: :attr:`~newton.Model.joint_armature`, :attr:`~newton.Model.joint_friction`,
          :attr:`~newton.Model.joint_target_mode`, equality constraints, mimic constraints.

        See :ref:`Joint feature support` for the full comparison across solvers.

    References:
        - Anka He Chen, Ziheng Liu, Yin Yang, and Cem Yuksel. 2024. Vertex Block Descent. ACM Trans. Graph. 43, 4, Article 116 (July 2024), 16 pages.
          https://doi.org/10.1145/3658179
    Note:
        `SolverVBD` requires coloring information for both particles and rigid bodies:

        - Particle coloring: :attr:`newton.Model.particle_color_groups` (required if particles are present)
        - Rigid body coloring: :attr:`newton.Model.body_color_groups` (required if rigid bodies are present)

        Call :meth:`newton.ModelBuilder.color` to automatically color both particles and rigid bodies.

        VBD derives an FK-consistent structural rest pose from
        ``model.joint_q``/``model.joint_qd`` and uses it for joint
        constraint linearization and drive/limit rest-angle offsets.

    Example
    -------

    .. code-block:: python

        # Automatically color both particles and rigid bodies
        builder.color()

        model = builder.finalize()

        solver = newton.solvers.SolverVBD(model)

        # Initialize states and contacts
        state_in = model.state()
        state_out = model.state()
        control = model.control()
        contacts = model.contacts()

        # Simulation loop
        for i in range(100):
            model.collide(state_in, contacts)  # Update contacts
            solver.step(state_in, state_out, control, contacts, dt)
            state_in, state_out = state_out, state_in
    """

    def __init__(
        self,
        model: Model,
        # Common parameters
        iterations: int = 10,
        friction_epsilon: float = 1e-2,
        integrate_with_external_rigid_solver: bool = False,
        # Particle parameters
        particle_enable_self_contact: bool = False,
        particle_self_contact_radius: float = 0.2,
        particle_self_contact_margin: float = 0.2,
        particle_conservative_bound_relaxation: float = 0.85,
        particle_vertex_contact_buffer_size: int = 32,
        particle_edge_contact_buffer_size: int = 64,
        particle_collision_detection_interval: int = 0,
        particle_edge_parallel_epsilon: float = 1e-5,
        particle_enable_tile_solve: bool = True,
        particle_topological_contact_filter_threshold: int = 2,
        particle_rest_shape_contact_exclusion_radius: float = 0.0,
        particle_external_vertex_contact_filtering_map: dict | None = None,
        particle_external_edge_contact_filtering_map: dict | None = None,
        # Rigid body parameters
        rigid_avbd_beta: float = 1.0e5,
        rigid_avbd_gamma: float = 0.99,
        rigid_contact_k_start: float = 1.0e2,  # AVBD: initial stiffness for all body contacts (body-body + body-particle)
        rigid_joint_linear_k_start: float = 1.0e4,  # AVBD: initial stiffness seed for linear joint constraints
        rigid_joint_angular_k_start: float = 1.0e1,  # AVBD: initial stiffness seed for angular joint constraints
        rigid_joint_linear_ke: float = 1.0e9,  # AVBD: stiffness cap for non-cable linear joint constraints (BALL/FIXED/REVOLUTE/PRISMATIC/D6)
        rigid_joint_angular_ke: float = 1.0e9,  # AVBD: stiffness cap for non-cable angular joint constraints (FIXED/REVOLUTE/PRISMATIC/D6)
        rigid_joint_linear_kd: float = 1.0e-2,  # AVBD: Rayleigh damping coefficient for non-cable linear joint constraints
        rigid_joint_angular_kd: float = 0.0,  # AVBD: Rayleigh damping coefficient for non-cable angular joint constraints
        rigid_body_contact_buffer_size: int = 64,
        rigid_body_particle_contact_buffer_size: int = 256,
        rigid_enable_dahl_friction: bool = False,  # Cable bending plasticity/hysteresis
        rigid_enable_yield_plasticity: bool = False,  # Cable bending yield surface plasticity
        rigid_enable_plastic_regularization: bool = False,
        rigid_plastic_regularization_backend: str = "warp",
        rigid_plastic_regularization_mode: str = "proximal-laplacian",
        rigid_plastic_regularization_radius: int = 5,
        rigid_plastic_regularization_sigma: float = 1.5,
        rigid_plastic_regularization_strength: float = 0.5,
        rigid_plastic_regularization_lambda: float = 1.0,
        rigid_plastic_regularization_iterations: int = 4,
        rigid_plastic_regularization_preserve_integral: bool = True,
        rigid_plastic_regularization_lobe_aware: bool = False,
        rigid_plastic_regularization_freeze_z: bool = True,
        rigid_plastic_regularization_active_region: str = "increment-support",
        rigid_plastic_regularization_grouping: str = "auto",
        rigid_plastic_regularization_min_profile_norm: float = 1.0e-12,
        rigid_plastic_regularization_support_threshold: float = 1.0e-10,
        rigid_plastic_regularization_support_dilation: int = 5,
    ):
        """
        Args:
            model: The `Model` object used to initialize the integrator. Must be identical to the `Model` object passed
                to the `step` function.

            Common parameters:

            iterations: Number of VBD iterations per step.
            friction_epsilon: Threshold to smooth small relative velocities in friction computation (used for both particle
                and rigid body contacts).

            Particle parameters:

            particle_enable_self_contact: Whether to enable self-contact detection for particles.
            particle_self_contact_radius: The radius used for self-contact detection. This is the distance at which
                vertex-triangle pairs and edge-edge pairs will start to interact with each other.
            particle_self_contact_margin: The margin used for self-contact detection. This is the distance at which
                vertex-triangle pairs and edge-edge will be considered in contact generation. It should be larger than
                `particle_self_contact_radius` to avoid missing contacts.
            integrate_with_external_rigid_solver: Indicator for coupled rigid body-cloth simulation. When set to `True`,
                the solver assumes rigid bodies are integrated by an external solver (one-way coupling).
            particle_conservative_bound_relaxation: Relaxation factor for conservative penetration-free projection.
            particle_vertex_contact_buffer_size: Preallocation size for each vertex's vertex-triangle collision buffer.
            particle_edge_contact_buffer_size: Preallocation size for edge's edge-edge collision buffer.
            particle_collision_detection_interval: Controls how frequently particle self-contact detection is applied
                during the simulation. If set to a value < 0, collision detection is only performed once before the
                initialization step. If set to 0, collision detection is applied twice: once before and once immediately
                after initialization. If set to a value `n` >= 1, collision detection is applied before every `n` VBD
                iterations.
            particle_edge_parallel_epsilon: Threshold to detect near-parallel edges in edge-edge collision handling.
            particle_enable_tile_solve: Whether to accelerate the particle solver using tile API.
            particle_topological_contact_filter_threshold: Maximum topological distance (measured in rings) under which candidate
                self-contacts are discarded. Set to a higher value to tolerate contacts between more closely connected mesh
                elements. Only used when `particle_enable_self_contact` is `True`. Note that setting this to a value larger than 3 will
                result in a significant increase in computation time.
            particle_rest_shape_contact_exclusion_radius: Additional world-space distance threshold for filtering topologically close
                primitives. Candidate contacts with a rest separation shorter than this value are ignored. The distance is
                evaluated in the rest configuration conveyed by `model.particle_q`. Only used when `particle_enable_self_contact` is `True`.
            particle_external_vertex_contact_filtering_map: Optional dictionary used to exclude additional vertex-triangle pairs during
                contact generation. Keys must be vertex primitive ids (integers), and each value must be a `list` or
                `set` containing the triangle primitives to be filtered out. Only used when `particle_enable_self_contact` is `True`.
            particle_external_edge_contact_filtering_map: Optional dictionary used to exclude additional edge-edge pairs during contact
                generation. Keys must be edge primitive ids (integers), and each value must be a `list` or `set`
                containing the edges to be filtered out. Only used when `particle_enable_self_contact` is `True`.

            Rigid body parameters:

            rigid_avbd_beta: Penalty ramp rate for rigid body constraints (how fast k grows with constraint violation).
            rigid_avbd_gamma: Warmstart decay for penalty k (cross-step decay factor for rigid body constraints).
            rigid_contact_k_start: Initial penalty stiffness for all body contact constraints, including both body-body (rigid-rigid)
                and body-particle (rigid-particle) contacts (AVBD).
            rigid_joint_linear_k_start: Initial penalty seed for linear joint constraints (e.g., cable stretch, BALL linear).
                Used to seed the per-constraint adaptive penalties for all linear joint constraints.
            rigid_joint_angular_k_start: Initial penalty seed for angular joint constraints (e.g., cable bend, FIXED angular).
                Used to seed the per-constraint adaptive penalties for all angular joint constraints.
            rigid_joint_linear_ke: Stiffness cap used by AVBD for **non-cable** linear joint constraint scalars
                (BALL, FIXED, REVOLUTE, PRISMATIC, and D6 projected linear slots). Cable joints use the
                per-joint caps in ``model.joint_target_ke`` instead (cable interprets ``joint_target_ke/kd`` as
                constraint tuning).
            rigid_joint_angular_ke: Stiffness cap used by AVBD for **non-cable** angular joint constraint scalars
                (FIXED, REVOLUTE, PRISMATIC, and D6 projected angular slots).
            rigid_joint_linear_kd: Rayleigh damping coefficient for non-cable linear joint constraints (paired with
                ``rigid_joint_linear_ke``).
            rigid_joint_angular_kd: Rayleigh damping coefficient for non-cable angular joint constraints (paired with
                ``rigid_joint_angular_ke``).
            rigid_body_contact_buffer_size: Max body-body (rigid-rigid) contacts per rigid body for per-body contact lists (tune based on expected body-body contact density).
            rigid_body_particle_contact_buffer_size: Max body-particle (rigid-particle) contacts per rigid body for per-body soft-contact lists (tune based on expected body-particle contact density).
            rigid_enable_dahl_friction: Enable Dahl hysteresis friction model for cable bending (default: False).
                Configure per-joint Dahl parameters via the solver-registered custom model attributes
                ``model.vbd.dahl_eps_max`` and ``model.vbd.dahl_tau``.
            rigid_enable_yield_plasticity: Enable yield surface plasticity for cable bending (default: False).
                When enabled, plastic deformation accumulates when bending exceeds the yield threshold
                specified by ``model.vbd.yield_bend``. Requires ``rigid_enable_dahl_friction=True`` for
                proper hysteresis behavior. Use with ``integrate_with_external_rigid_solver=True`` for
                hybrid solver setups.
            rigid_enable_plastic_regularization: Enable nonlocal smoothing of cable bending plastic curvature
                after the local yield return mapping and before the next-to-prev plastic state copy.
                Disabled by default to preserve existing behavior.
            rigid_plastic_regularization_backend: Regularization implementation backend. Use ``"warp"`` for
                Newton-native device kernels, ``"cpu"`` for the debug NumPy prototype, or ``"none"`` to disable.

        Note:
            - The `integrate_with_external_rigid_solver` argument enables one-way coupling between rigid body and soft body
              solvers. If set to True, the rigid states should be integrated externally, with `state_in` passed to `step`
              representing the previous rigid state and `state_out` representing the current one. Frictional forces are
              computed accordingly.
            - `particle_vertex_contact_buffer_size`, `particle_edge_contact_buffer_size`, `rigid_body_contact_buffer_size`,
              and `rigid_body_particle_contact_buffer_size` are fixed and will not be dynamically resized during runtime.
              Setting them too small may result in undetected collisions (particles) or contact overflow (rigid body
              contacts).
              Setting them excessively large may increase memory usage and degrade performance.

        """
        super().__init__(model)

        # Common parameters
        self.iterations = iterations
        self.friction_epsilon = friction_epsilon

        # Rigid integration mode: when True, rigid bodies are integrated by an external
        # solver (one-way coupling). SolverVBD will not move rigid bodies, but can still
        # participate in particle-rigid interaction on the particle side.
        self.integrate_with_external_rigid_solver = integrate_with_external_rigid_solver

        # Initialize particle system
        self._init_particle_system(
            model,
            particle_enable_self_contact,
            particle_self_contact_radius,
            particle_self_contact_margin,
            particle_conservative_bound_relaxation,
            particle_vertex_contact_buffer_size,
            particle_edge_contact_buffer_size,
            particle_collision_detection_interval,
            particle_edge_parallel_epsilon,
            particle_enable_tile_solve,
            particle_topological_contact_filter_threshold,
            particle_rest_shape_contact_exclusion_radius,
            particle_external_vertex_contact_filtering_map,
            particle_external_edge_contact_filtering_map,
        )

        # Initialize rigid body system and rigid-particle (body-particle) interaction state
        self._init_rigid_system(
            model,
            rigid_avbd_beta,
            rigid_avbd_gamma,
            rigid_contact_k_start,
            rigid_joint_linear_k_start,
            rigid_joint_angular_k_start,
            rigid_joint_linear_ke,
            rigid_joint_angular_ke,
            rigid_joint_linear_kd,
            rigid_joint_angular_kd,
            rigid_body_contact_buffer_size,
            rigid_body_particle_contact_buffer_size,
            rigid_enable_dahl_friction,
            rigid_enable_yield_plasticity,
        )
        self._init_plastic_regularization(
            rigid_enable_plastic_regularization,
            rigid_plastic_regularization_backend,
            rigid_plastic_regularization_mode,
            rigid_plastic_regularization_radius,
            rigid_plastic_regularization_sigma,
            rigid_plastic_regularization_strength,
            rigid_plastic_regularization_lambda,
            rigid_plastic_regularization_iterations,
            rigid_plastic_regularization_preserve_integral,
            rigid_plastic_regularization_lobe_aware,
            rigid_plastic_regularization_freeze_z,
            rigid_plastic_regularization_active_region,
            rigid_plastic_regularization_grouping,
            rigid_plastic_regularization_min_profile_norm,
            rigid_plastic_regularization_support_threshold,
            rigid_plastic_regularization_support_dilation,
        )

        # Rigid-only flag to control whether to update cross-step history
        # (rigid warmstart state such as contact/joint history).
        # Defaults to True. This setting applies only to the next call to :meth:`step` and is then
        # reset to ``True``. This is useful for substepping, where history update frequency might
        # differ from the simulation step frequency (e.g. updating only on the first substep).
        # This flag is automatically reset to True after each step().
        # Rigid warmstart update flag (contacts/joints).
        self.update_rigid_history = True

        # Cached empty arrays for kernels that require wp.array arguments even when counts are zero.
        self._empty_body_q = wp.empty(0, dtype=wp.transform, device=self.device)
        self.joint_drive_tau = wp.zeros(model.joint_dof_count, dtype=wp.float32, device=self.device)

    def _init_plastic_regularization(
        self,
        enabled: bool,
        backend: str,
        mode: str,
        radius: int,
        sigma: float,
        strength: float,
        lambda_reg: float,
        iterations: int,
        preserve_integral: bool,
        lobe_aware: bool,
        freeze_z: bool,
        active_region: str,
        grouping: str,
        min_profile_norm: float,
        support_threshold: float,
        support_dilation: int,
    ) -> None:
        """Initialize optional cable plastic curvature regularization settings."""
        self.enable_plastic_regularization = bool(enabled)
        self.plastic_regularization_backend = str(backend).strip().lower()
        self.plastic_regularization_mode = str(mode)
        self.plastic_regularization_radius = max(0, int(radius))
        self.plastic_regularization_sigma = float(sigma)
        self.plastic_regularization_strength = float(strength)
        self.plastic_regularization_lambda = float(lambda_reg)
        self.plastic_regularization_iterations = max(1, int(iterations))
        self.plastic_regularization_preserve_integral = bool(preserve_integral)
        self.plastic_regularization_lobe_aware = bool(lobe_aware)
        self.plastic_regularization_freeze_z = bool(freeze_z)
        self.plastic_regularization_active_region = str(active_region)
        self.plastic_regularization_grouping = str(grouping)
        self.plastic_regularization_min_profile_norm = max(0.0, float(min_profile_norm))
        self.plastic_regularization_support_threshold = max(0.0, float(support_threshold))
        self.plastic_regularization_support_dilation = max(0, int(support_dilation))
        self.plastic_regularization_joint_groups: list[np.ndarray] = []
        self.plastic_regularization_warnings: list[str] = []
        self.last_plastic_regularization_metrics: list[dict[str, Any]] = []
        self.last_plastic_regularization_applied = False
        self.plastic_regularization_flat_count = 0
        self.plastic_regularization_group_count = 0
        self._plastic_reg_group_joint_indices = None
        self._plastic_reg_group_ids = None
        self._plastic_reg_group_local_indices = None
        self._plastic_reg_group_offsets = None
        self._plastic_reg_group_lengths = None
        self._plastic_reg_active_mask = None
        self._plastic_reg_tmp_a = None
        self._plastic_reg_tmp_b = None
        self._plastic_reg_group_active_count = None
        self._plastic_reg_raw_sum_x = None
        self._plastic_reg_raw_sum_y = None
        self._plastic_reg_reg_sum_x = None
        self._plastic_reg_reg_sum_y = None
        self._plastic_reg_raw_pos_x = None
        self._plastic_reg_raw_neg_x = None
        self._plastic_reg_raw_pos_y = None
        self._plastic_reg_raw_neg_y = None
        self._plastic_reg_reg_pos_x = None
        self._plastic_reg_reg_neg_x = None
        self._plastic_reg_reg_pos_y = None
        self._plastic_reg_reg_neg_y = None
        if not self.enable_plastic_regularization:
            return
        backend_norm = self.plastic_regularization_backend
        if backend_norm not in {"none", "cpu", "warp"}:
            raise ValueError("rigid_plastic_regularization_backend must be 'none', 'cpu', or 'warp'")
        if backend_norm == "none":
            self.enable_plastic_regularization = False
            return
        mode_norm = self.plastic_regularization_mode.strip().lower()
        supported = {"none", "gaussian-profile", "gaussian-increment", "proximal-laplacian", "proximal-biharmonic"}
        if mode_norm not in supported:
            raise ValueError(f"unsupported rigid_plastic_regularization_mode {self.plastic_regularization_mode!r}")
        if mode_norm == "none":
            self.enable_plastic_regularization = False
            return
        if backend_norm == "warp" and mode_norm == "proximal-biharmonic":
            self.plastic_regularization_warnings.append(
                "proximal-biharmonic is CPU-only in this prototype; falling back to CPU backend"
            )
            backend_norm = "cpu"
            self.plastic_regularization_backend = backend_norm
        if not self.enable_yield_plasticity:
            self.enable_plastic_regularization = False
            self.plastic_regularization_warnings.append("yield plasticity is disabled; plastic regularization disabled")
            return
        if self._differentiable_runtime_parameter_mode:
            self.enable_plastic_regularization = False
            self.plastic_regularization_warnings.append(
                "plastic regularization is disabled for differentiable runtime mode"
            )
            return
        grouping_norm = self.plastic_regularization_grouping.strip().lower()
        if grouping_norm not in {"auto", "contiguous"}:
            raise ValueError("rigid_plastic_regularization_grouping must be 'auto' or 'contiguous'")
        groups = collect_cable_joint_groups(self.model) if grouping_norm == "auto" else []
        if grouping_norm == "contiguous":
            cable_joints = collect_cable_joint_indices(self.model)
            if cable_joints.size:
                groups = [cable_joints]
        if not groups:
            self.enable_plastic_regularization = False
            self.plastic_regularization_warnings.append("no non-branching cable joint groups found; disabled")
            return
        self.plastic_regularization_joint_groups = groups
        if backend_norm == "warp":
            self._init_plastic_regularization_warp_buffers(groups)

    def _init_particle_system(
        self,
        model: Model,
        particle_enable_self_contact: bool,
        particle_self_contact_radius: float,
        particle_self_contact_margin: float,
        particle_conservative_bound_relaxation: float,
        particle_vertex_contact_buffer_size: int,
        particle_edge_contact_buffer_size: int,
        particle_collision_detection_interval: int,
        particle_edge_parallel_epsilon: float,
        particle_enable_tile_solve: bool,
        particle_topological_contact_filter_threshold: int,
        particle_rest_shape_contact_exclusion_radius: float,
        particle_external_vertex_contact_filtering_map: dict | None,
        particle_external_edge_contact_filtering_map: dict | None,
    ):
        """Initialize particle-specific data structures and settings."""
        # Early exit if no particles
        if model.particle_count == 0:
            return

        self.particle_collision_detection_interval = particle_collision_detection_interval
        self.particle_topological_contact_filter_threshold = particle_topological_contact_filter_threshold
        self.particle_rest_shape_contact_exclusion_radius = particle_rest_shape_contact_exclusion_radius

        # Particle state storage
        self.particle_q_prev = wp.zeros_like(
            model.particle_q, device=self.device
        )  # per-substep previous q (for velocity)
        self.inertia = wp.zeros_like(model.particle_q, device=self.device)  # inertial target positions

        # Particle adjacency info
        self.particle_adjacency = self._compute_particle_force_element_adjacency().to(self.device)

        # Self-contact settings
        self.particle_enable_self_contact = particle_enable_self_contact
        self.particle_self_contact_radius = particle_self_contact_radius
        self.particle_self_contact_margin = particle_self_contact_margin
        self.particle_q_rest = model.particle_q

        # Tile solve settings
        if model.device.is_cpu and particle_enable_tile_solve and wp.config.verbose:
            print("Info: Tiled solve requires model.device='cuda'. Tiled solve is disabled.")

        self.use_particle_tile_solve = particle_enable_tile_solve and model.device.is_cuda

        if particle_enable_self_contact:
            if particle_self_contact_margin < particle_self_contact_radius:
                raise ValueError(
                    "particle_self_contact_margin is smaller than particle_self_contact_radius, this will result in missing contacts and cause instability.\n"
                    "It is advisable to make particle_self_contact_margin 1.5-2 times larger than particle_self_contact_radius."
                )

            self.particle_conservative_bound_relaxation = particle_conservative_bound_relaxation
            self.particle_conservative_bounds = wp.zeros((model.particle_count,), dtype=float, device=self.device)

            self.trimesh_collision_detector = TriMeshCollisionDetector(
                self.model,
                vertex_collision_buffer_pre_alloc=particle_vertex_contact_buffer_size,
                edge_collision_buffer_pre_alloc=particle_edge_contact_buffer_size,
                edge_edge_parallel_epsilon=particle_edge_parallel_epsilon,
            )

            self._compute_particle_contact_filtering_list(
                particle_external_vertex_contact_filtering_map, particle_external_edge_contact_filtering_map
            )

            self.trimesh_collision_detector.set_collision_filter_list(
                self.particle_vertex_triangle_contact_filtering_list,
                self.particle_vertex_triangle_contact_filtering_list_offsets,
                self.particle_edge_edge_contact_filtering_list,
                self.particle_edge_edge_contact_filtering_list_offsets,
            )

            self.trimesh_collision_info = wp.array(
                [self.trimesh_collision_detector.collision_info], dtype=TriMeshCollisionInfo, device=self.device
            )

            self.particle_self_contact_evaluation_kernel_launch_size = max(
                self.model.particle_count * NUM_THREADS_PER_COLLISION_PRIMITIVE,
                self.model.edge_count * NUM_THREADS_PER_COLLISION_PRIMITIVE,
            )
        else:
            self.particle_self_contact_evaluation_kernel_launch_size = None

        # Particle force and hessian storage
        self.particle_forces = wp.zeros(self.model.particle_count, dtype=wp.vec3, device=self.device)
        self.particle_hessians = wp.zeros(self.model.particle_count, dtype=wp.mat33, device=self.device)

        # Validation
        if len(self.model.particle_color_groups) == 0:
            raise ValueError(
                "model.particle_color_groups is empty! When using the SolverVBD you must call ModelBuilder.color() "
                "or ModelBuilder.set_coloring() before calling ModelBuilder.finalize()."
            )

        self.pos_prev_collision_detection = wp.zeros_like(model.particle_q, device=self.device)
        self.particle_displacements = wp.zeros(self.model.particle_count, dtype=wp.vec3, device=self.device)
        self.truncation_ts = wp.zeros(self.model.particle_count, dtype=float, device=self.device)

    def _init_rigid_system(
        self,
        model: Model,
        rigid_avbd_beta: float,
        rigid_avbd_gamma: float,
        rigid_contact_k_start: float,
        rigid_joint_linear_k_start: float,
        rigid_joint_angular_k_start: float,
        rigid_joint_linear_ke: float,
        rigid_joint_angular_ke: float,
        rigid_joint_linear_kd: float,
        rigid_joint_angular_kd: float,
        rigid_body_contact_buffer_size: int,
        rigid_body_particle_contact_buffer_size: int,
        rigid_enable_dahl_friction: bool,
        rigid_enable_yield_plasticity: bool,
    ):
        """Initialize rigid body-specific AVBD data structures and settings.

        This includes:
          - Rigid-only AVBD state (joints, body-body contacts, Dahl friction)
          - Shared interaction state for body-particle (rigid-particle) soft contacts
        """
        # Keep feature flags defined regardless of initialization path so step()
        # can branch safely in all rigid/external configurations.
        self.enable_dahl_friction = False
        self.enable_yield_plasticity = False
        self.external_rigid_solver_enable_cable_joint_solve = False
        self._enable_internal_rigid_solve = not self.integrate_with_external_rigid_solver
        self._differentiable_runtime_parameter_mode = bool(model.requires_grad)

        # AVBD penalty parameters
        self.avbd_beta = rigid_avbd_beta
        self.avbd_gamma = rigid_avbd_gamma

        # Common initial penalty seed / lower bound for body contacts (clamped to non-negative)
        self.k_start_body_contact = max(0.0, rigid_contact_k_start)
        self.rigid_joint_linear_k_start = max(0.0, rigid_joint_linear_k_start)
        self.rigid_joint_angular_k_start = max(0.0, rigid_joint_angular_k_start)

        # Joint constraint caps and damping for non-cable joints (constraint enforcement, not drives)
        self.rigid_joint_linear_ke = max(0.0, rigid_joint_linear_ke)
        self.rigid_joint_angular_ke = max(0.0, rigid_joint_angular_ke)
        self.rigid_joint_linear_kd = max(0.0, rigid_joint_linear_kd)
        self.rigid_joint_angular_kd = max(0.0, rigid_joint_angular_kd)

        # -------------------------------------------------------------
        # Rigid-only AVBD state (used when SolverVBD integrates bodies)
        # -------------------------------------------------------------
        self.body_q_joint_rest = self._init_joint_rest_body_q()

        if model.body_count > 0:
            # State storage (needed for both internal and external rigid solver modes)
            # Initialize to the current poses for the first step to avoid spurious finite-difference
            # velocities/friction impulses.
            self.body_q_prev = wp.clone(self.body_q_joint_rest).to(self.device)
            self.body_inertia_q = wp.zeros_like(
                model.body_q, device=self.device, requires_grad=model.requires_grad
            )  # inertial target poses for AVBD
            self.body_q_forward = wp.zeros_like(model.body_q, device=self.device, requires_grad=model.requires_grad)
            self.body_linear_delta = wp.zeros(
                self.model.body_count, dtype=wp.vec3, device=self.device, requires_grad=model.requires_grad
            )
            self.body_angular_delta = wp.zeros(
                self.model.body_count, dtype=wp.vec3, device=self.device, requires_grad=model.requires_grad
            )
            self.body_force_total = wp.zeros(
                self.model.body_count, dtype=wp.vec3, device=self.device, requires_grad=model.requires_grad
            )
            self.body_torque_total = wp.zeros(
                self.model.body_count, dtype=wp.vec3, device=self.device, requires_grad=model.requires_grad
            )
            self.body_q_tmp = wp.zeros_like(model.body_q, device=self.device, requires_grad=model.requires_grad)
            self.body_q_final = wp.zeros_like(model.body_q, device=self.device, requires_grad=model.requires_grad)
            self.body_mass_reference = wp.clone(model.body_mass).to(self.device)
            self.body_inertia_reference = wp.clone(model.body_inertia).to(self.device)
            self.body_inv_inertia_reference = wp.clone(model.body_inv_inertia).to(self.device)
            self.body_inertia_effective = wp.empty_like(model.body_inertia, requires_grad=model.requires_grad)

        # Kinematic body support: create effective inv_mass / inv_inertia arrays
        # with kinematic bodies zeroed out.
        self._init_kinematic_state()
        has_dynamic_rigid_bodies = False
        if model.body_count > 0:
            has_dynamic_rigid_bodies = bool(np.any(self.body_inv_mass_effective.numpy() > 0.0))

        # In external-rigid mode, still enable internal AVBD rigid solve when
        # dynamic bodies exist (e.g., rope), while preserving externally-authored
        # kinematic bodies.
        self._enable_internal_rigid_solve = (not self.integrate_with_external_rigid_solver) or has_dynamic_rigid_bodies
        self.external_rigid_solver_enable_cable_joint_solve = (
            self.integrate_with_external_rigid_solver and has_dynamic_rigid_bodies and model.joint_count > 0
        )

        if self._enable_internal_rigid_solve and model.body_count > 0:
            # Adjacency and dimensions
            self.rigid_adjacency = self._compute_rigid_force_element_adjacency(model).to(self.device)

            # Force accumulation arrays
            self.body_torques = wp.zeros(
                self.model.body_count, dtype=wp.vec3, device=self.device, requires_grad=model.requires_grad
            )
            self.body_forces = wp.zeros(
                self.model.body_count, dtype=wp.vec3, device=self.device, requires_grad=model.requires_grad
            )

            # Hessian blocks (6x6 block structure: angular-angular, angular-linear, linear-linear)
            self.body_hessian_aa = wp.zeros(
                self.model.body_count, dtype=wp.mat33, device=self.device, requires_grad=model.requires_grad
            )
            self.body_hessian_al = wp.zeros(
                self.model.body_count, dtype=wp.mat33, device=self.device, requires_grad=model.requires_grad
            )
            self.body_hessian_ll = wp.zeros(
                self.model.body_count, dtype=wp.mat33, device=self.device, requires_grad=model.requires_grad
            )

            # Per-body contact lists
            # Body-body (rigid-rigid) contact adjacency (CSR-like: per-body counts and flat index array)
            self.body_body_contact_buffer_pre_alloc = rigid_body_contact_buffer_size
            self.body_body_contact_counts = wp.zeros(self.model.body_count, dtype=wp.int32, device=self.device)
            self.body_body_contact_indices = wp.zeros(
                self.model.body_count * self.body_body_contact_buffer_pre_alloc, dtype=wp.int32, device=self.device
            )

            # Body-particle (rigid-particle) contact adjacency (CSR-like: per-body counts and flat index array)
            self.body_particle_contact_buffer_pre_alloc = rigid_body_particle_contact_buffer_size
            self.body_particle_contact_counts = wp.zeros(self.model.body_count, dtype=wp.int32, device=self.device)
            self.body_particle_contact_indices = wp.zeros(
                self.model.body_count * self.body_particle_contact_buffer_pre_alloc,
                dtype=wp.int32,
                device=self.device,
            )

            # AVBD constraint penalties
            # Joint constraint layout + penalties (solver constraint scalars)
            self._init_joint_constraint_layout()
            self.joint_penalty_k = self._init_joint_penalty_k(
                self.rigid_joint_linear_k_start, self.rigid_joint_angular_k_start
            )
            self.joint_rest_angle = self._init_joint_rest_angle()

            # Contact penalties (adaptive penalties for body-body contacts)
            if model.shape_count > 0:
                max_contacts = getattr(model, "rigid_contact_max", 0) or 0
                if max_contacts <= 0:
                    # Estimate from shape contact pairs (same heuristic previously in finalize())
                    pair_count = model.shape_contact_pair_count if hasattr(model, "shape_contact_pair_count") else 0
                    max_contacts = max(10000, pair_count * 20)
                # Per-contact AVBD penalty for body-body contacts
                self.body_body_contact_penalty_k = wp.full(
                    (max_contacts,), self.k_start_body_contact, dtype=float, device=self.device
                )

                # Pre-computed averaged body-body contact material properties (computed once per step in warmstart)
                self.body_body_contact_material_ke = wp.zeros(
                    max_contacts, dtype=float, device=self.device, requires_grad=model.requires_grad
                )
                self.body_body_contact_material_kd = wp.zeros(
                    max_contacts, dtype=float, device=self.device, requires_grad=model.requires_grad
                )
                self.body_body_contact_material_mu = wp.zeros(
                    max_contacts, dtype=float, device=self.device, requires_grad=model.requires_grad
                )

            # Dahl friction model (cable bending plasticity)
            # State variables for Dahl hysteresis (persistent across timesteps)
            self.joint_sigma_prev = wp.zeros(
                model.joint_count, dtype=wp.vec3, device=self.device, requires_grad=model.requires_grad
            )
            self.joint_kappa_prev = wp.zeros(
                model.joint_count, dtype=wp.vec3, device=self.device, requires_grad=model.requires_grad
            )
            self.joint_dkappa_prev = wp.zeros(
                model.joint_count, dtype=wp.vec3, device=self.device, requires_grad=model.requires_grad
            )

            # Pre-computed Dahl parameters (frozen during iterations, updated per timestep)
            self.joint_sigma_start = wp.zeros(
                model.joint_count, dtype=wp.vec3, device=self.device, requires_grad=model.requires_grad
            )
            self.joint_C_fric = wp.zeros(
                model.joint_count, dtype=wp.vec3, device=self.device, requires_grad=model.requires_grad
            )

            # Dahl model configuration
            self.enable_dahl_friction = rigid_enable_dahl_friction
            self.joint_dahl_eps_max = wp.zeros(model.joint_count, dtype=float, device=self.device)
            self.joint_dahl_tau = wp.zeros(model.joint_count, dtype=float, device=self.device)

            if rigid_enable_dahl_friction:
                if model.joint_count == 0:
                    self.enable_dahl_friction = False
                else:
                    # Read per-joint Dahl parameters from model.vbd if present; otherwise use defaults (eps_max=0.5, tau=1.0).
                    # Recommended: call SolverVBD.register_custom_attributes(builder) before finalize() to allocate these arrays.
                    vbd_attrs: Any = getattr(model, "vbd", None)
                    if vbd_attrs is not None and hasattr(vbd_attrs, "dahl_eps_max") and hasattr(vbd_attrs, "dahl_tau"):
                        self.joint_dahl_eps_max = vbd_attrs.dahl_eps_max
                        self.joint_dahl_tau = vbd_attrs.dahl_tau
                    else:
                        self._init_dahl_params(0.5, 1.0, model)

        # -------------------------------------------------------------
        # Cable joint plasticity state (Dahl friction and yield surface plasticity)
        # This state is needed even in external rigid solver mode for cable plasticity.
        # -------------------------------------------------------------
        if model.joint_count > 0:
            # Allocate cable plasticity buffers for all jointed models so rigid AVBD
            # kernels can always receive valid arrays; feature flags control updates.
            # Initialize Dahl and plasticity state if not already initialized above
            if not hasattr(self, "joint_sigma_prev"):
                # Dahl friction model (cable bending plasticity)
                # State variables for Dahl hysteresis (persistent across timesteps)
                self.joint_sigma_prev = wp.zeros(
                    model.joint_count, dtype=wp.vec3, device=self.device, requires_grad=model.requires_grad
                )
                self.joint_kappa_prev = wp.zeros(
                    model.joint_count, dtype=wp.vec3, device=self.device, requires_grad=model.requires_grad
                )
                self.joint_dkappa_prev = wp.zeros(
                    model.joint_count, dtype=wp.vec3, device=self.device, requires_grad=model.requires_grad
                )

                # Pre-computed Dahl parameters (frozen during iterations, updated per timestep)
                self.joint_sigma_start = wp.zeros(
                    model.joint_count, dtype=wp.vec3, device=self.device, requires_grad=model.requires_grad
                )
                self.joint_C_fric = wp.zeros(
                    model.joint_count, dtype=wp.vec3, device=self.device, requires_grad=model.requires_grad
                )

                # Dahl model configuration
                self.enable_dahl_friction = rigid_enable_dahl_friction
                self.joint_dahl_eps_max = wp.zeros(model.joint_count, dtype=float, device=self.device)
                self.joint_dahl_tau = wp.zeros(model.joint_count, dtype=float, device=self.device)

                if rigid_enable_dahl_friction:
                    # Read per-joint Dahl parameters from model.vbd if present; otherwise use defaults (eps_max=0.5, tau=1.0).
                    # Recommended: call SolverVBD.register_custom_attributes(builder) before finalize() to allocate these arrays.
                    vbd_attrs: Any = getattr(model, "vbd", None)
                    if vbd_attrs is not None and hasattr(vbd_attrs, "dahl_eps_max") and hasattr(vbd_attrs, "dahl_tau"):
                        self.joint_dahl_eps_max = vbd_attrs.dahl_eps_max
                        self.joint_dahl_tau = vbd_attrs.dahl_tau
                    else:
                        self._init_dahl_params(0.5, 1.0, model)

            # Yield surface plasticity state (plastic curvature)
            self.joint_kappa_plastic_prev = wp.zeros(
                model.joint_count, dtype=wp.vec3, device=self.device, requires_grad=model.requires_grad
            )
            self.joint_kappa_plastic_next = wp.zeros(
                model.joint_count, dtype=wp.vec3, device=self.device, requires_grad=model.requires_grad
            )
            self.joint_bending_plastic_measure_prev = wp.zeros(
                model.joint_count, dtype=float, device=self.device, requires_grad=model.requires_grad
            )
            self.joint_bending_plastic_measure_next = wp.zeros(
                model.joint_count, dtype=float, device=self.device, requires_grad=model.requires_grad
            )
            self.joint_bending_plastic_measure_bend1_prev = wp.zeros(
                model.joint_count, dtype=float, device=self.device, requires_grad=model.requires_grad
            )
            self.joint_bending_plastic_measure_bend1_next = wp.zeros(
                model.joint_count, dtype=float, device=self.device, requires_grad=model.requires_grad
            )
            self.joint_bending_plastic_measure_bend2_prev = wp.zeros(
                model.joint_count, dtype=float, device=self.device, requires_grad=model.requires_grad
            )
            self.joint_bending_plastic_measure_bend2_next = wp.zeros(
                model.joint_count, dtype=float, device=self.device, requires_grad=model.requires_grad
            )
            self.joint_kappa_elastic_effective = wp.zeros(
                model.joint_count, dtype=wp.vec3, device=self.device, requires_grad=model.requires_grad
            )
            self.enable_yield_plasticity = rigid_enable_yield_plasticity
            self.joint_yield_bend = wp.zeros(
                model.joint_count, dtype=float, device=self.device, requires_grad=model.requires_grad
            )
            self.joint_yield_bend_bend1 = wp.zeros(
                model.joint_count, dtype=float, device=self.device, requires_grad=model.requires_grad
            )
            self.joint_yield_bend_bend2 = wp.zeros(
                model.joint_count, dtype=float, device=self.device, requires_grad=model.requires_grad
            )
            self.joint_plastic_flow_rate = wp.full(
                model.joint_count, 1.0, dtype=float, device=self.device, requires_grad=model.requires_grad
            )
            self.joint_yield_bend_hardening = wp.zeros(
                model.joint_count, dtype=float, device=self.device, requires_grad=model.requires_grad
            )
            self.joint_yield_bend_hardening_bend1 = wp.zeros(
                model.joint_count, dtype=float, device=self.device, requires_grad=model.requires_grad
            )
            self.joint_yield_bend_hardening_bend2 = wp.zeros(
                model.joint_count, dtype=float, device=self.device, requires_grad=model.requires_grad
            )

            if rigid_enable_yield_plasticity:
                # Read per-joint yield thresholds from model.vbd if present
                vbd_attrs: Any = getattr(model, "vbd", None)
                if vbd_attrs is not None and hasattr(vbd_attrs, "yield_bend"):
                    self.joint_yield_bend = vbd_attrs.yield_bend
                else:
                    # Default: no yield (infinite threshold)
                    self.joint_yield_bend.fill_(0.0)
                if vbd_attrs is not None and hasattr(vbd_attrs, "yield_bend_bend1"):
                    self.joint_yield_bend_bend1 = vbd_attrs.yield_bend_bend1
                if vbd_attrs is not None and hasattr(vbd_attrs, "yield_bend_bend2"):
                    self.joint_yield_bend_bend2 = vbd_attrs.yield_bend_bend2
                if vbd_attrs is not None and hasattr(vbd_attrs, "plastic_flow_rate"):
                    self.joint_plastic_flow_rate = vbd_attrs.plastic_flow_rate
                if vbd_attrs is not None and hasattr(vbd_attrs, "yield_bend_hardening"):
                    self.joint_yield_bend_hardening = vbd_attrs.yield_bend_hardening
                if vbd_attrs is not None and hasattr(vbd_attrs, "yield_bend_hardening_bend1"):
                    self.joint_yield_bend_hardening_bend1 = vbd_attrs.yield_bend_hardening_bend1
                if vbd_attrs is not None and hasattr(vbd_attrs, "yield_bend_hardening_bend2"):
                    self.joint_yield_bend_hardening_bend2 = vbd_attrs.yield_bend_hardening_bend2

        # -------------------------------------------------------------
        # Body-particle interaction - shared state
        # -------------------------------------------------------------
        # Soft contact penalties (adaptive penalties for body-particle contacts)
        # Use same initial penalty as body-body contacts
        max_soft_contacts = model.shape_count * model.particle_count
        # Per-contact AVBD penalty for body-particle soft contacts (same initial seed as body-body)
        self.body_particle_contact_penalty_k = wp.full(
            (max_soft_contacts,), self.k_start_body_contact, dtype=float, device=self.device
        )

        # Pre-computed averaged body-particle soft contact material properties (computed once per step in warmstart)
        # These correspond to body-particle soft contacts and are averaged between model.soft_contact_*
        # and shape material properties.
        self.body_particle_contact_material_ke = wp.zeros(
            max_soft_contacts, dtype=float, device=self.device, requires_grad=model.requires_grad
        )
        self.body_particle_contact_material_kd = wp.zeros(
            max_soft_contacts, dtype=float, device=self.device, requires_grad=model.requires_grad
        )
        self.body_particle_contact_material_mu = wp.zeros(
            max_soft_contacts, dtype=float, device=self.device, requires_grad=model.requires_grad
        )

        # Validation
        has_bodies = self.model.body_count > 0
        has_body_coloring = len(self.model.body_color_groups) > 0

        if has_bodies and not has_body_coloring:
            raise ValueError(
                "model.body_color_groups is empty but rigid bodies are present! When using the SolverVBD you must call ModelBuilder.color() "
                "or ModelBuilder.set_coloring() before calling ModelBuilder.finalize()."
            )

    @override
    def notify_model_changed(self, flags: int):
        if flags & (SolverNotifyFlags.BODY_PROPERTIES | SolverNotifyFlags.BODY_INERTIAL_PROPERTIES):
            self._refresh_kinematic_state()
        if flags & SolverNotifyFlags.JOINT_DOF_PROPERTIES:
            self._refresh_joint_penalty_state()

    @override
    def _refresh_kinematic_state(self):
        model = self.model
        if model.body_count == 0:
            return

        wp.launch(
            kernel=_update_effective_inv_mass_inertia_from_body_mass,
            dim=model.body_count,
            inputs=[
                model.body_flags,
                model.body_mass,
                self.body_mass_reference,
                self.body_inertia_reference,
                self.body_inv_inertia_reference,
            ],
            outputs=[
                self.body_inv_mass_effective,
                self.body_inertia_effective,
                self.body_inv_inertia_effective,
            ],
            device=model.device,
        )

    def _refresh_joint_penalty_state(self) -> None:
        if self.model.joint_count == 0 or not hasattr(self, "joint_penalty_k"):
            return

        wp.launch(
            kernel=_refresh_joint_penalty_parameters,
            dim=self.model.joint_count,
            inputs=[
                self.model.joint_type,
                self.model.joint_qd_start,
                self.model.joint_dof_dim,
                self.joint_constraint_start,
                self.model.joint_target_ke,
                self.model.joint_target_kd,
                self.model.joint_limit_ke,
                self.rigid_joint_linear_k_start,
                self.rigid_joint_angular_k_start,
                self.rigid_joint_linear_ke,
                self.rigid_joint_angular_ke,
                self.rigid_joint_linear_kd,
                self.rigid_joint_angular_kd,
                self.joint_penalty_k,
                self.joint_penalty_k_min,
                self.joint_penalty_k_max,
                self.joint_penalty_kd,
                int(self.model.requires_grad),
            ],
            device=self.device,
        )

    def _init_plastic_regularization_warp_buffers(self, groups: list[np.ndarray]) -> None:
        """Allocate flattened cable group metadata and temporary buffers for the Warp backend."""
        flat_joints: list[int] = []
        flat_group_ids: list[int] = []
        flat_local_indices: list[int] = []
        group_offsets: list[int] = []
        group_lengths: list[int] = []
        offset = 0
        for group_index, group in enumerate(groups):
            group_indices = np.asarray(group, dtype=np.int32)
            if group_indices.size == 0:
                continue
            group_offsets.append(offset)
            group_lengths.append(int(group_indices.size))
            for local_index, joint_index in enumerate(group_indices):
                flat_joints.append(int(joint_index))
                flat_group_ids.append(group_index)
                flat_local_indices.append(local_index)
            offset += int(group_indices.size)
        if not flat_joints:
            self.enable_plastic_regularization = False
            self.plastic_regularization_warnings.append("no cable joints in regularization groups; disabled")
            return
        self.plastic_regularization_flat_count = len(flat_joints)
        self.plastic_regularization_group_count = len(group_lengths)
        self._plastic_reg_group_joint_indices = wp.array(flat_joints, dtype=int, device=self.device)
        self._plastic_reg_group_ids = wp.array(flat_group_ids, dtype=int, device=self.device)
        self._plastic_reg_group_local_indices = wp.array(flat_local_indices, dtype=int, device=self.device)
        self._plastic_reg_group_offsets = wp.array(group_offsets, dtype=int, device=self.device)
        self._plastic_reg_group_lengths = wp.array(group_lengths, dtype=int, device=self.device)
        self._plastic_reg_active_mask = wp.zeros(self.model.joint_count, dtype=int, device=self.device)
        self._plastic_reg_tmp_a = wp.zeros(self.model.joint_count, dtype=wp.vec3, device=self.device)
        self._plastic_reg_tmp_b = wp.zeros(self.model.joint_count, dtype=wp.vec3, device=self.device)
        group_count = self.plastic_regularization_group_count
        self._plastic_reg_group_active_count = wp.zeros(group_count, dtype=float, device=self.device)
        self._plastic_reg_raw_sum_x = wp.zeros(group_count, dtype=float, device=self.device)
        self._plastic_reg_raw_sum_y = wp.zeros(group_count, dtype=float, device=self.device)
        self._plastic_reg_reg_sum_x = wp.zeros(group_count, dtype=float, device=self.device)
        self._plastic_reg_reg_sum_y = wp.zeros(group_count, dtype=float, device=self.device)
        self._plastic_reg_raw_pos_x = wp.zeros(group_count, dtype=float, device=self.device)
        self._plastic_reg_raw_neg_x = wp.zeros(group_count, dtype=float, device=self.device)
        self._plastic_reg_raw_pos_y = wp.zeros(group_count, dtype=float, device=self.device)
        self._plastic_reg_raw_neg_y = wp.zeros(group_count, dtype=float, device=self.device)
        self._plastic_reg_reg_pos_x = wp.zeros(group_count, dtype=float, device=self.device)
        self._plastic_reg_reg_neg_x = wp.zeros(group_count, dtype=float, device=self.device)
        self._plastic_reg_reg_pos_y = wp.zeros(group_count, dtype=float, device=self.device)
        self._plastic_reg_reg_neg_y = wp.zeros(group_count, dtype=float, device=self.device)

    def _plastic_regularization_active_mask(self, old_profile: np.ndarray, raw_profile: np.ndarray) -> np.ndarray:
        """Build the active joint mask for one cable plastic regularization group."""
        count = int(raw_profile.shape[0])
        region = self.plastic_regularization_active_region.strip().lower()
        if region == "all":
            return np.ones(count, dtype=bool)
        if region == "plastic-support":
            values = np.linalg.norm(raw_profile[:, :2], axis=1)
        elif region in {"increment-support", "yielded-support-if-available"}:
            values = np.linalg.norm(raw_profile[:, :2] - old_profile[:, :2], axis=1)
        else:
            raise ValueError(
                "rigid_plastic_regularization_active_region must be one of "
                "'all', 'plastic-support', 'increment-support', or 'yielded-support-if-available'"
            )
        active = values > self.plastic_regularization_support_threshold
        if not np.any(active):
            return active
        dilation = self.plastic_regularization_support_dilation
        if dilation <= 0:
            return active
        dilated = active.copy()
        for idx in np.flatnonzero(active):
            lo = max(0, int(idx) - dilation)
            hi = min(count, int(idx) + dilation + 1)
            dilated[lo:hi] = True
        return dilated

    def _preserve_bending_integrals(
        self,
        raw_profile: np.ndarray,
        regularized_profile: np.ndarray,
        active: np.ndarray,
    ) -> np.ndarray:
        """Preserve active-region bend integrals for both bending components."""
        out = np.array(regularized_profile, dtype=np.float64, copy=True)
        if not np.any(active):
            return out
        eps = 1.0e-12
        for axis in (0, 1):
            raw_axis = raw_profile[:, axis]
            reg_axis = out[:, axis]
            if self.plastic_regularization_lobe_aware:
                for positive in (True, False):
                    if positive:
                        raw_mask = active & (raw_axis > eps)
                        reg_mask = active & (reg_axis > eps)
                    else:
                        raw_mask = active & (raw_axis < -eps)
                        reg_mask = active & (reg_axis < -eps)
                    raw_sum = float(np.sum(raw_axis[raw_mask]))
                    reg_sum = float(np.sum(reg_axis[reg_mask]))
                    if abs(raw_sum) > eps and abs(reg_sum) > eps:
                        out[reg_mask, axis] *= raw_sum / reg_sum
            else:
                raw_sum = float(np.sum(raw_axis[active]))
                reg_sum = float(np.sum(reg_axis[active]))
                if abs(raw_sum) > eps and abs(reg_sum) > eps:
                    out[active, axis] *= raw_sum / reg_sum
                elif abs(raw_sum) <= eps:
                    out[active, axis] -= float(np.mean(out[active, axis]))
        return out

    def _write_joint_kappa_plastic_next_numpy(self, profile: np.ndarray) -> None:
        """Copy a full NumPy plastic profile into the next plastic curvature buffer."""
        clean = np.asarray(profile, dtype=np.float32).copy()
        if clean.ndim != 2 or clean.shape[1] != 3:
            raise ValueError("plastic profile must have shape (joint_count, 3)")
        if self.plastic_regularization_freeze_z:
            clean[:, 2] = 0.0
        tmp = wp.array(clean, dtype=wp.vec3, device=self.device)
        wp.launch(
            kernel=copy_vec3_array_kernel,
            inputs=[tmp],
            outputs=[self.joint_kappa_plastic_next],
            dim=self.model.joint_count,
            device=self.device,
        )
        wp.synchronize_stream(self.device)

    def _regularize_cable_plastic_curvature(self) -> None:
        """Regularize cable plastic curvature after local return mapping."""
        self.last_plastic_regularization_applied = False
        self.last_plastic_regularization_metrics = []
        if not self.enable_plastic_regularization or not self.enable_yield_plasticity:
            return
        if not self.plastic_regularization_joint_groups:
            return
        if self.plastic_regularization_backend == "warp":
            self._regularize_cable_plastic_curvature_warp()
            return

        old_full = np.asarray(self.joint_kappa_plastic_prev.numpy(), dtype=np.float64)
        raw_full = np.asarray(self.joint_kappa_plastic_next.numpy(), dtype=np.float64)
        regularized_full = raw_full.copy()
        any_applied = False
        for group_index, group in enumerate(self.plastic_regularization_joint_groups):
            group_indices = np.asarray(group, dtype=np.int32)
            old_group = old_full[group_indices]
            raw_group = raw_full[group_indices]
            if np.linalg.norm(raw_group[:, :2]) <= self.plastic_regularization_min_profile_norm:
                continue
            active = self._plastic_regularization_active_mask(old_group, raw_group)
            if not np.any(active):
                continue
            reg_group, metrics = regularize_plastic_profile(
                old_group,
                raw_group,
                mode=self.plastic_regularization_mode,
                bend_axis="y",
                radius=self.plastic_regularization_radius,
                sigma=self.plastic_regularization_sigma,
                strength=self.plastic_regularization_strength,
                lambda_reg=self.plastic_regularization_lambda,
                iterations=self.plastic_regularization_iterations,
                preserve_integral=False,
                lobe_aware=self.plastic_regularization_lobe_aware,
                active_mask=active,
            )
            if self.plastic_regularization_preserve_integral:
                reg_group = self._preserve_bending_integrals(raw_group, reg_group, active)
            if self.plastic_regularization_freeze_z:
                reg_group[:, 2] = 0.0
            regularized_full[group_indices] = reg_group
            delta = reg_group - raw_group
            self.last_plastic_regularization_metrics.append(
                {
                    "group_index": group_index,
                    "joint_count": int(group_indices.size),
                    "active_count": int(np.count_nonzero(active)),
                    "raw_norm": float(np.linalg.norm(raw_group[:, :2])),
                    "regularized_norm": float(np.linalg.norm(reg_group[:, :2])),
                    "delta_norm": float(np.linalg.norm(delta[:, :2])),
                    "delta_max": float(np.max(np.abs(delta[:, :2]))) if delta.size else 0.0,
                    "integral_change_x": float(np.sum(reg_group[:, 0] - raw_group[:, 0])),
                    "integral_change_y": float(np.sum(reg_group[:, 1] - raw_group[:, 1])),
                    "kappa_z_max": float(np.max(np.abs(reg_group[:, 2]))) if reg_group.size else 0.0,
                    "utility_integral_change": float(metrics.get("integral_change", 0.0)),
                }
            )
            any_applied = True
        if not any_applied:
            return
        if self.plastic_regularization_freeze_z:
            regularized_full[:, 2] = 0.0
        self._write_joint_kappa_plastic_next_numpy(regularized_full)
        self.last_plastic_regularization_applied = True

    def _plastic_regularization_active_region_code(self) -> int:
        region = self.plastic_regularization_active_region.strip().lower()
        if region == "all":
            return 0
        if region == "plastic-support":
            return 1
        if region == "increment-support":
            return 2
        if region == "yielded-support-if-available":
            return 3
        raise ValueError(
            "rigid_plastic_regularization_active_region must be one of "
            "'all', 'plastic-support', 'increment-support', or 'yielded-support-if-available'"
        )

    def _plastic_regularization_mode_code(self) -> int:
        mode = self.plastic_regularization_mode.strip().lower()
        if mode == "gaussian-profile":
            return 1
        if mode == "gaussian-increment":
            return 2
        if mode == "proximal-laplacian":
            return 3
        raise ValueError(f"mode {self.plastic_regularization_mode!r} is not supported by the Warp backend")

    def _clear_plastic_regularization_group_sums(self) -> None:
        arrays = [
            self._plastic_reg_group_active_count,
            self._plastic_reg_raw_sum_x,
            self._plastic_reg_raw_sum_y,
            self._plastic_reg_reg_sum_x,
            self._plastic_reg_reg_sum_y,
            self._plastic_reg_raw_pos_x,
            self._plastic_reg_raw_neg_x,
            self._plastic_reg_raw_pos_y,
            self._plastic_reg_raw_neg_y,
            self._plastic_reg_reg_pos_x,
            self._plastic_reg_reg_neg_x,
            self._plastic_reg_reg_pos_y,
            self._plastic_reg_reg_neg_y,
        ]
        for array in arrays:
            wp.launch(
                kernel=clear_float_array_kernel,
                outputs=[array],
                dim=self.plastic_regularization_group_count,
                device=self.device,
            )

    def _regularize_cable_plastic_curvature_warp(self) -> None:
        """Regularize cable plastic curvature with device-side Warp kernels."""
        if self.plastic_regularization_flat_count <= 0:
            return
        mode_code = self._plastic_regularization_mode_code()
        flat_dim = self.plastic_regularization_flat_count
        freeze_z = int(self.plastic_regularization_freeze_z)
        wp.launch(
            kernel=build_cable_plastic_regularization_active_mask,
            inputs=[
                self._plastic_reg_group_joint_indices,
                self._plastic_reg_group_ids,
                self._plastic_reg_group_local_indices,
                self._plastic_reg_group_offsets,
                self._plastic_reg_group_lengths,
                self.joint_kappa_plastic_prev,
                self.joint_kappa_plastic_next,
                self._plastic_reg_active_mask,
                self._plastic_regularization_active_region_code(),
                self.plastic_regularization_support_threshold,
                self.plastic_regularization_support_dilation,
            ],
            dim=flat_dim,
            device=self.device,
        )
        wp.launch(
            kernel=init_cable_plastic_regularization_profile_kernel,
            inputs=[
                self._plastic_reg_group_joint_indices,
                self.joint_kappa_plastic_next,
                self._plastic_reg_tmp_a,
                self._plastic_reg_tmp_b,
                freeze_z,
            ],
            dim=flat_dim,
            device=self.device,
        )

        source_profile = self._plastic_reg_tmp_a
        if mode_code in (1, 2):
            wp.launch(
                kernel=gaussian_plastic_regularization_kernel,
                inputs=[
                    self._plastic_reg_group_joint_indices,
                    self._plastic_reg_group_ids,
                    self._plastic_reg_group_local_indices,
                    self._plastic_reg_group_offsets,
                    self._plastic_reg_group_lengths,
                    self.joint_kappa_plastic_prev,
                    self.joint_kappa_plastic_next,
                    self._plastic_reg_active_mask,
                    self._plastic_reg_tmp_a,
                    mode_code,
                    self.plastic_regularization_radius,
                    self.plastic_regularization_sigma,
                    self.plastic_regularization_strength,
                    freeze_z,
                ],
                dim=flat_dim,
                device=self.device,
            )
            source_profile = self._plastic_reg_tmp_a
        elif mode_code == 3:
            src = self._plastic_reg_tmp_a
            dst = self._plastic_reg_tmp_b
            for _ in range(self.plastic_regularization_iterations):
                wp.launch(
                    kernel=proximal_laplacian_plastic_regularization_iteration_kernel,
                    inputs=[
                        self._plastic_reg_group_joint_indices,
                        self._plastic_reg_group_ids,
                        self._plastic_reg_group_local_indices,
                        self._plastic_reg_group_offsets,
                        self._plastic_reg_group_lengths,
                        self.joint_kappa_plastic_next,
                        self._plastic_reg_active_mask,
                        src,
                        dst,
                        self.plastic_regularization_lambda,
                        freeze_z,
                    ],
                    dim=flat_dim,
                    device=self.device,
                )
                src, dst = dst, src
            source_profile = src

        self._clear_plastic_regularization_group_sums()
        wp.launch(
            kernel=accumulate_plastic_regularization_sums_kernel,
            inputs=[
                self._plastic_reg_group_joint_indices,
                self._plastic_reg_group_ids,
                self.joint_kappa_plastic_next,
                source_profile,
                self._plastic_reg_active_mask,
                self._plastic_reg_group_active_count,
                self._plastic_reg_raw_sum_x,
                self._plastic_reg_raw_sum_y,
                self._plastic_reg_reg_sum_x,
                self._plastic_reg_reg_sum_y,
                self._plastic_reg_raw_pos_x,
                self._plastic_reg_raw_neg_x,
                self._plastic_reg_raw_pos_y,
                self._plastic_reg_raw_neg_y,
                self._plastic_reg_reg_pos_x,
                self._plastic_reg_reg_neg_x,
                self._plastic_reg_reg_pos_y,
                self._plastic_reg_reg_neg_y,
                int(self.plastic_regularization_lobe_aware),
            ],
            dim=flat_dim,
            device=self.device,
        )
        wp.launch(
            kernel=finalize_plastic_regularization_kernel,
            inputs=[
                self._plastic_reg_group_joint_indices,
                self._plastic_reg_group_ids,
                self.joint_kappa_plastic_next,
                source_profile,
                self._plastic_reg_active_mask,
                self._plastic_reg_group_active_count,
                self._plastic_reg_raw_sum_x,
                self._plastic_reg_raw_sum_y,
                self._plastic_reg_reg_sum_x,
                self._plastic_reg_reg_sum_y,
                self._plastic_reg_raw_pos_x,
                self._plastic_reg_raw_neg_x,
                self._plastic_reg_raw_pos_y,
                self._plastic_reg_raw_neg_y,
                self._plastic_reg_reg_pos_x,
                self._plastic_reg_reg_neg_x,
                self._plastic_reg_reg_pos_y,
                self._plastic_reg_reg_neg_y,
                int(self.plastic_regularization_preserve_integral),
                int(self.plastic_regularization_lobe_aware),
                freeze_z,
            ],
            dim=flat_dim,
            device=self.device,
        )
        self.last_plastic_regularization_applied = True
        self.last_plastic_regularization_metrics = [
            {
                "backend": "warp",
                "mode": self.plastic_regularization_mode,
                "group_count": self.plastic_regularization_group_count,
                "flat_joint_count": self.plastic_regularization_flat_count,
            }
        ]

    def _refresh_runtime_parameter_state(self) -> None:
        self._refresh_kinematic_state()
        self._refresh_joint_penalty_state()

    # =====================================================
    # Initialization Helper Methods
    # =====================================================

    def _init_joint_constraint_layout(self) -> None:
        """Initialize VBD-owned joint constraint indexing.

        VBD stores and adapts penalty stiffness values for *scalar constraint components*:
          - ``JointType.CABLE``: 6 scalars (stretch, shear1, shear2, bend1, bend2, twist)
          - ``JointType.BALL``: 1 scalar (isotropic linear anchor-coincidence)
          - ``JointType.FIXED``: 2 scalars (isotropic linear anchor-coincidence + isotropic angular)
          - ``JointType.REVOLUTE``: 3 scalars (isotropic linear + 2-DOF perpendicular angular + angular drive/limit)
          - ``JointType.PRISMATIC``: 3 scalars (2-DOF perpendicular linear + isotropic angular + linear drive/limit)
          - ``JointType.D6``: 2 + lin_count + ang_count scalars (projected linear + projected angular + per-DOF drive/limit)
          - ``JointType.FREE``: 0 scalars (not a constraint)

        Ordering (must match kernel indexing via ``joint_constraint_start``):
          - ``JointType.CABLE``: [stretch, shear1, shear2, bend1, bend2, twist]
          - ``JointType.BALL``: [linear]
          - ``JointType.FIXED``: [linear, angular]
          - ``JointType.REVOLUTE``: [linear, angular, ang_drive_limit]
          - ``JointType.PRISMATIC``: [linear, angular, lin_drive_limit]
          - ``JointType.D6``: [linear, angular, lin_dl_0, ..., ang_dl_0, ...]

        Drive and limit for each free DOF share one AVBD slot (mutually exclusive at runtime).

        Any other joint type will raise ``NotImplementedError``.
        """
        n_j = self.model.joint_count
        with wp.ScopedDevice("cpu"):
            jt_cpu = self.model.joint_type.to("cpu")
            jt = jt_cpu.numpy() if hasattr(jt_cpu, "numpy") else np.asarray(jt_cpu, dtype=int)
            jdof_dim_cpu = self.model.joint_dof_dim.to("cpu")
            jdof_dim = jdof_dim_cpu.numpy() if hasattr(jdof_dim_cpu, "numpy") else np.asarray(jdof_dim_cpu, dtype=int)

            dim_np = np.zeros((n_j,), dtype=np.int32)
            for j in range(n_j):
                if jt[j] == JointType.CABLE:
                    if int(jdof_dim[j, 0]) != 3 or int(jdof_dim[j, 1]) != 3:
                        raise ValueError(
                            "SolverVBD _init_joint_constraint_layout: JointType.CABLE requires 3 linear + 3 angular DOFs, "
                            f"got {int(jdof_dim[j, 0])} linear and {int(jdof_dim[j, 1])} angular DOFs for joint {j}."
                        )
                    dim_np[j] = 6  # [stretch, shear1, shear2, bend1, bend2, twist]
                elif jt[j] == JointType.BALL:
                    dim_np[j] = 1
                elif jt[j] == JointType.FIXED:
                    dim_np[j] = 2
                elif jt[j] == JointType.REVOLUTE:
                    dim_np[j] = 3  # [linear, angular, ang_drive_limit]
                elif jt[j] == JointType.PRISMATIC:
                    dim_np[j] = 3  # [linear, angular, lin_drive_limit]
                elif jt[j] == JointType.D6:
                    dim_np[j] = 2 + int(jdof_dim[j, 0]) + int(jdof_dim[j, 1])  # [linear, angular, per-DOF drive/limit]
                else:
                    if jt[j] != JointType.FREE:
                        raise NotImplementedError(
                            f"SolverVBD rigid joints: JointType.{JointType(jt[j]).name} is not implemented yet "
                            "(only CABLE, BALL, FIXED, REVOLUTE, PRISMATIC, and D6 are supported)."
                        )
                    dim_np[j] = 0

            start_np = np.zeros((n_j,), dtype=np.int32)
            c = 0
            for j in range(n_j):
                start_np[j] = np.int32(c)
                c += int(dim_np[j])

            self.joint_constraint_count = int(c)
            self.joint_constraint_dim = wp.array(dim_np, dtype=wp.int32, device=self.device)
            self.joint_constraint_start = wp.array(start_np, dtype=wp.int32, device=self.device)

    def _init_joint_penalty_k(self, k_start_joint_linear: float, k_start_joint_angular: float):
        """
        Build initial joint penalty state on CPU and upload to solver device.

        This initializes the solver-owned joint constraint parameter arrays used by VBD.
        The arrays are sized by ``self.joint_constraint_count`` and indexed using
        ``self.joint_constraint_start`` (solver constraint indexing), not by model DOF indexing.

        Arrays:
          - ``k0``: initial penalty stiffness for each solver constraint scalar (stored as ``self.joint_penalty_k``)
          - ``k_min``: warmstart floor for each solver constraint scalar (stored as ``self.joint_penalty_k_min``)
          - ``k_max``: stiffness cap for each solver constraint scalar (stored as ``self.joint_penalty_k_max``)
          - ``kd``: damping coefficient for each solver constraint scalar (stored as ``self.joint_penalty_kd``)

        Supported rigid joint constraint types in SolverVBD:
          - ``JointType.CABLE`` (6 scalars: stretch + 2 shear + 2 bend + twist)
          - ``JointType.BALL`` (1 scalar: isotropic linear anchor-coincidence)
          - ``JointType.FIXED`` (2 scalars: isotropic linear + isotropic angular)
          - ``JointType.REVOLUTE`` (3 scalars: isotropic linear + 2-DOF perpendicular angular + angular drive/limit)
          - ``JointType.PRISMATIC`` (3 scalars: 2-DOF perpendicular linear + isotropic angular + linear drive/limit)
          - ``JointType.D6`` (2 + lin_count + ang_count scalars: projected linear + projected angular + per-DOF drive/limit)

        Drive/limit slots use AVBD with per-mode clamping in the primal (``wp.min(avbd_ke, model_ke)``).
        Drive and limit share one slot per free DOF (mutually exclusive at runtime).

        ``JointType.FREE`` joints (created by :meth:`ModelBuilder.add_body`) are not constraints and are ignored.
        """
        if (
            not hasattr(self, "joint_constraint_start")
            or not hasattr(self, "joint_constraint_dim")
            or not hasattr(self, "joint_constraint_count")
        ):
            raise RuntimeError(
                "SolverVBD joint constraint layout is not initialized. "
                "Call SolverVBD._init_joint_constraint_layout() before _init_joint_penalty_k()."
            )

        if self.joint_constraint_count < 0:
            raise RuntimeError(
                f"SolverVBD joint constraint layout is invalid: joint_constraint_count={self.joint_constraint_count!r}"
            )

        constraint_count = self.joint_constraint_count
        with wp.ScopedDevice("cpu"):
            # Per-constraint AVBD penalty state:
            # - k0: initial penalty stiffness for this scalar constraint
            # - k_min: warmstart floor (so k doesn't decay below this across steps)
            # - k_max: stiffness cap (so k never exceeds the chosen target for this constraint)
            #
            # We start from solver-level seeds (k_start_*), but clamp to the per-constraint cap (k_max) so we always
            # satisfy k_min <= k0 <= k_max.
            stretch_k = max(0.0, k_start_joint_linear)
            bend_k = max(0.0, k_start_joint_angular)
            joint_k_min_np = np.zeros((constraint_count,), dtype=float)
            joint_k0_np = np.zeros((constraint_count,), dtype=float)
            # Per-constraint stiffness caps used for AVBD warmstart clamping and penalty growth limiting.
            # - Cable constraints: use model.joint_target_ke (cable material/constraint tuning; still model-DOF indexed)
            # - Rigid constraints (BALL/FIXED/REVOLUTE/PRISMATIC/D6): use solver-level caps (rigid_joint_linear_ke/angular_ke)
            # Start from zeros and explicitly fill per joint/constraint-slot below for clarity.
            joint_k_max_np = np.zeros((constraint_count,), dtype=float)
            joint_kd_np = np.zeros((constraint_count,), dtype=float)

            jt_cpu = self.model.joint_type.to("cpu")
            jdofs_cpu = self.model.joint_qd_start.to("cpu")
            jtarget_ke_cpu = self.model.joint_target_ke.to("cpu")
            jtarget_kd_cpu = self.model.joint_target_kd.to("cpu")
            jlimit_ke_cpu = self.model.joint_limit_ke.to("cpu")
            jdof_dim_cpu = self.model.joint_dof_dim.to("cpu")
            jc_start_cpu = self.joint_constraint_start.to("cpu")

            jt = jt_cpu.numpy() if hasattr(jt_cpu, "numpy") else np.asarray(jt_cpu, dtype=int)
            jdofs = jdofs_cpu.numpy() if hasattr(jdofs_cpu, "numpy") else np.asarray(jdofs_cpu, dtype=int)
            jc_start = (
                jc_start_cpu.numpy() if hasattr(jc_start_cpu, "numpy") else np.asarray(jc_start_cpu, dtype=np.int32)
            )
            jtarget_ke = (
                jtarget_ke_cpu.numpy() if hasattr(jtarget_ke_cpu, "numpy") else np.asarray(jtarget_ke_cpu, dtype=float)
            )
            jtarget_kd = (
                jtarget_kd_cpu.numpy() if hasattr(jtarget_kd_cpu, "numpy") else np.asarray(jtarget_kd_cpu, dtype=float)
            )
            jlimit_ke = (
                jlimit_ke_cpu.numpy() if hasattr(jlimit_ke_cpu, "numpy") else np.asarray(jlimit_ke_cpu, dtype=float)
            )
            jdof_dim = jdof_dim_cpu.numpy() if hasattr(jdof_dim_cpu, "numpy") else np.asarray(jdof_dim_cpu, dtype=int)

            n_j = self.model.joint_count
            for j in range(n_j):
                if jt[j] == JointType.CABLE:
                    c0 = int(jc_start[j])
                    dof0 = int(jdofs[j])
                    dof_dim_lin = int(jdof_dim[j, 0])
                    dof_dim_ang = int(jdof_dim[j, 1])
                    if dof_dim_lin != 3 or dof_dim_ang != 3:
                        raise ValueError(
                            "SolverVBD _init_joint_penalty_k: JointType.CABLE requires 3 linear + 3 angular DOFs, "
                            f"got {dof_dim_lin} linear and {dof_dim_ang} angular DOFs for joint {j}."
                        )
                    # CABLE requires 6 DOF entries in model.joint_target_ke/kd starting at joint_qd_start[j].
                    if dof0 < 0 or (dof0 + 5) >= len(jtarget_ke) or (dof0 + 5) >= len(jtarget_kd):
                        raise RuntimeError(
                            "SolverVBD _init_joint_penalty_k: JointType.CABLE requires 6 DOF entries in "
                            "model.joint_target_ke/kd starting at joint_qd_start[j]. "
                            f"Got joint_index={j}, joint_qd_start={dof0}, "
                            f"len(joint_target_ke)={len(jtarget_ke)}, len(joint_target_kd)={len(jtarget_kd)}."
                        )
                    # Constraint slots: [stretch, shear1, shear2, bend1, bend2, twist]
                    # Caps come from model.joint_target_ke (still model DOF indexed for cable material tuning).
                    for i in range(6):
                        joint_k_max_np[c0 + i] = jtarget_ke[dof0 + i]
                        # Per-slot warmstart lower bounds:
                        # - Linear slots (0,1,2): use stretch_k
                        # - Angular slots (3,4,5): use bend_k
                        k_floor = stretch_k if i < 3 else bend_k
                        joint_k_min_np[c0 + i] = min(k_floor, joint_k_max_np[c0 + i])
                        # Initial seed: clamp to cap so k0 <= k_max
                        joint_k0_np[c0 + i] = min(k_floor, joint_k_max_np[c0 + i])
                        # Damping comes from model.joint_target_kd (still model DOF indexed for cable tuning).
                        joint_kd_np[c0 + i] = jtarget_kd[dof0 + i]
                elif jt[j] == JointType.BALL:
                    # BALL joints: isotropic linear anchor-coincidence constraint stored as a single scalar.
                    c0 = int(jc_start[j])
                    joint_k_max_np[c0] = self.rigid_joint_linear_ke
                    k_floor = min(stretch_k, self.rigid_joint_linear_ke)
                    joint_k_min_np[c0] = k_floor
                    joint_k0_np[c0] = k_floor
                    joint_kd_np[c0] = self.rigid_joint_linear_kd
                elif jt[j] == JointType.FIXED:
                    # FIXED joints are enforced as:
                    #   - 1 isotropic linear anchor-coincidence constraint (vector error, scalar penalty)
                    #   - 1 isotropic angular constraint (rotation-vector error, scalar penalty)
                    c0 = int(jc_start[j])

                    # Linear cap + floor (isotropic)
                    joint_k_max_np[c0 + 0] = self.rigid_joint_linear_ke
                    k_lin_floor = min(stretch_k, self.rigid_joint_linear_ke)
                    joint_k_min_np[c0 + 0] = k_lin_floor
                    joint_k0_np[c0 + 0] = k_lin_floor
                    joint_kd_np[c0 + 0] = self.rigid_joint_linear_kd

                    # Angular cap + floor (isotropic)
                    joint_k_max_np[c0 + 1] = self.rigid_joint_angular_ke
                    k_ang_floor = min(bend_k, self.rigid_joint_angular_ke)
                    joint_k_min_np[c0 + 1] = k_ang_floor
                    joint_k0_np[c0 + 1] = k_ang_floor
                    joint_kd_np[c0 + 1] = self.rigid_joint_angular_kd
                elif jt[j] == JointType.REVOLUTE:
                    # REVOLUTE joints: isotropic linear + 2-DOF perpendicular angular + angular drive/limit
                    c0 = int(jc_start[j])

                    joint_k_max_np[c0 + 0] = self.rigid_joint_linear_ke
                    k_lin_floor = min(stretch_k, self.rigid_joint_linear_ke)
                    joint_k_min_np[c0 + 0] = k_lin_floor
                    joint_k0_np[c0 + 0] = k_lin_floor
                    joint_kd_np[c0 + 0] = self.rigid_joint_linear_kd

                    joint_k_max_np[c0 + 1] = self.rigid_joint_angular_ke
                    k_ang_floor = min(bend_k, self.rigid_joint_angular_ke)
                    joint_k_min_np[c0 + 1] = k_ang_floor
                    joint_k0_np[c0 + 1] = k_ang_floor
                    joint_kd_np[c0 + 1] = self.rigid_joint_angular_kd

                    # Drive/limit slot for free angular DOF (slot c0 + 2).
                    # Drive and limit share one AVBD slot (mutually exclusive at runtime).
                    # Per-mode clamping in the primal prevents branch-switch overshoot.
                    dof0 = int(jdofs[j])
                    dl_k_max = max(float(jtarget_ke[dof0]), float(jlimit_ke[dof0]))
                    dl_seed = min(bend_k, dl_k_max)  # angular DOF -> bend_k seed
                    joint_k_max_np[c0 + 2] = dl_k_max
                    joint_k_min_np[c0 + 2] = dl_seed
                    joint_k0_np[c0 + 2] = dl_seed
                    joint_kd_np[c0 + 2] = 0.0  # damping is non-adaptive, read from model in primal
                elif jt[j] == JointType.PRISMATIC:
                    # PRISMATIC joints: 2-DOF perpendicular linear + isotropic angular + linear drive/limit
                    c0 = int(jc_start[j])

                    joint_k_max_np[c0 + 0] = self.rigid_joint_linear_ke
                    k_lin_floor = min(stretch_k, self.rigid_joint_linear_ke)
                    joint_k_min_np[c0 + 0] = k_lin_floor
                    joint_k0_np[c0 + 0] = k_lin_floor
                    joint_kd_np[c0 + 0] = self.rigid_joint_linear_kd

                    joint_k_max_np[c0 + 1] = self.rigid_joint_angular_ke
                    k_ang_floor = min(bend_k, self.rigid_joint_angular_ke)
                    joint_k_min_np[c0 + 1] = k_ang_floor
                    joint_k0_np[c0 + 1] = k_ang_floor
                    joint_kd_np[c0 + 1] = self.rigid_joint_angular_kd

                    # Drive/limit slot for free linear DOF (slot c0 + 2).
                    dof0 = int(jdofs[j])
                    dl_k_max = max(float(jtarget_ke[dof0]), float(jlimit_ke[dof0]))
                    dl_seed = min(stretch_k, dl_k_max)  # linear DOF -> stretch_k seed
                    joint_k_max_np[c0 + 2] = dl_k_max
                    joint_k_min_np[c0 + 2] = dl_seed
                    joint_k0_np[c0 + 2] = dl_seed
                    joint_kd_np[c0 + 2] = 0.0
                elif jt[j] == JointType.D6:
                    # D6 joints: projected linear + projected angular + per-DOF drive/limit
                    c0 = int(jc_start[j])
                    dof0 = int(jdofs[j])
                    lc = int(jdof_dim[j, 0])  # free linear DOF count
                    ac = int(jdof_dim[j, 1])  # free angular DOF count

                    joint_k_max_np[c0 + 0] = self.rigid_joint_linear_ke
                    k_lin_floor = min(stretch_k, self.rigid_joint_linear_ke)
                    joint_k_min_np[c0 + 0] = k_lin_floor
                    joint_k0_np[c0 + 0] = k_lin_floor
                    joint_kd_np[c0 + 0] = self.rigid_joint_linear_kd

                    joint_k_max_np[c0 + 1] = self.rigid_joint_angular_ke
                    k_ang_floor = min(bend_k, self.rigid_joint_angular_ke)
                    joint_k_min_np[c0 + 1] = k_ang_floor
                    joint_k0_np[c0 + 1] = k_ang_floor
                    joint_kd_np[c0 + 1] = self.rigid_joint_angular_kd

                    # Per free linear DOF drive/limit slots
                    for li in range(lc):
                        dof_idx = dof0 + li
                        slot = c0 + 2 + li
                        dl_k_max = max(float(jtarget_ke[dof_idx]), float(jlimit_ke[dof_idx]))
                        dl_seed = min(stretch_k, dl_k_max)
                        joint_k_max_np[slot] = dl_k_max
                        joint_k_min_np[slot] = dl_seed
                        joint_k0_np[slot] = dl_seed
                        joint_kd_np[slot] = 0.0

                    # Per free angular DOF drive/limit slots
                    for ai in range(ac):
                        dof_idx = dof0 + lc + ai
                        slot = c0 + 2 + lc + ai
                        dl_k_max = max(float(jtarget_ke[dof_idx]), float(jlimit_ke[dof_idx]))
                        dl_seed = min(bend_k, dl_k_max)
                        joint_k_max_np[slot] = dl_k_max
                        joint_k_min_np[slot] = dl_seed
                        joint_k0_np[slot] = dl_seed
                        joint_kd_np[slot] = 0.0
                else:
                    # Layout builder already validated supported types; nothing to do for FREE.
                    pass

            # Upload to device: initial penalties, per-constraint caps, damping, and warmstart floors.
            requires_grad = self.model.requires_grad
            self.joint_penalty_k_min = wp.array(
                joint_k_min_np, dtype=float, device=self.device, requires_grad=requires_grad
            )
            self.joint_penalty_k_max = wp.array(
                joint_k_max_np, dtype=float, device=self.device, requires_grad=requires_grad
            )
            self.joint_penalty_kd = wp.array(joint_kd_np, dtype=float, device=self.device, requires_grad=requires_grad)
            return wp.array(joint_k0_np, dtype=float, device=self.device, requires_grad=requires_grad)

    def _init_joint_rest_angle(self):
        """Compute per-DOF rest-pose joint angles from ``model.joint_q``.

        VBD computes angular joint angles via ``kappa`` (rotation vector relative to
        the rest pose stored in ``self.body_q_joint_rest``).
        After ``eval_fk(model, ..., state)``,
        the rest pose encodes the initial joint configuration, so ``kappa = 0`` at the
        initial angles. Drive targets and limits, however, are specified in absolute
        joint coordinates. This array stores the rest-pose angle offset per DOF so that
        ``theta_abs = theta + joint_rest_angle[dof_idx]`` converts rest-relative
        ``theta`` back to absolute coordinates for drive/limit comparison.

        Only angular DOFs of REVOLUTE and D6 joints need nonzero entries. Linear DOFs
        (PRISMATIC, D6 linear) use absolute geometric measurements (``d_along``) and
        are unaffected — their entries are left at 0.
        """
        dof_count = self.model.joint_dof_count
        rest_angle_np = np.zeros(dof_count, dtype=float)

        with wp.ScopedDevice("cpu"):
            jt_cpu = self.model.joint_type.to("cpu")
            jq_cpu = self.model.joint_q.to("cpu")
            jq_start_cpu = self.model.joint_q_start.to("cpu")
            jqd_start_cpu = self.model.joint_qd_start.to("cpu")
            jdof_dim_cpu = self.model.joint_dof_dim.to("cpu")

            jt = jt_cpu.numpy() if hasattr(jt_cpu, "numpy") else np.asarray(jt_cpu, dtype=int)
            jq = jq_cpu.numpy() if hasattr(jq_cpu, "numpy") else np.asarray(jq_cpu, dtype=float)
            jq_start = jq_start_cpu.numpy() if hasattr(jq_start_cpu, "numpy") else np.asarray(jq_start_cpu, dtype=int)
            jqd_start = (
                jqd_start_cpu.numpy() if hasattr(jqd_start_cpu, "numpy") else np.asarray(jqd_start_cpu, dtype=int)
            )
            jdof_dim = jdof_dim_cpu.numpy() if hasattr(jdof_dim_cpu, "numpy") else np.asarray(jdof_dim_cpu, dtype=int)

            for j in range(self.model.joint_count):
                if jt[j] == JointType.REVOLUTE:
                    q_start = int(jq_start[j])
                    qd_start = int(jqd_start[j])
                    rest_angle_np[qd_start] = float(jq[q_start])
                elif jt[j] == JointType.D6:
                    q_start = int(jq_start[j])
                    qd_start = int(jqd_start[j])
                    lin_count = int(jdof_dim[j, 0])
                    ang_count = int(jdof_dim[j, 1])
                    for ai in range(ang_count):
                        rest_angle_np[qd_start + lin_count + ai] = float(jq[q_start + lin_count + ai])

        return wp.array(rest_angle_np, dtype=float, device=self.device)

    def _init_joint_rest_body_q(self) -> wp.array:
        """Build FK-consistent body rest transforms for joint constraints.

        Imported articulations can have ``model.body_q`` values that are not
        kinematically consistent with ``model.joint_q`` until FK is evaluated.
        AVBD joint kernels use rest body transforms for angular residuals, so
        this method computes and stores a consistent rest pose once at solver
        initialization.
        """
        if self.model.body_count == 0:
            return wp.empty(shape=(0,), dtype=wp.transform, device=self.device)

        if self.model.joint_count == 0:
            return wp.clone(self.model.body_q).to(self.device)

        rest_state = self.model.state(requires_grad=False)
        eval_fk(self.model, rest_state.joint_q, rest_state.joint_qd, rest_state)
        return wp.clone(rest_state.body_q).to(self.device)

    def _init_dahl_params(self, eps_max_input, tau_input, model):
        """
        Initialize per-joint Dahl friction parameters.

        Args:
            eps_max_input: float or array-like. Maximum strain (curvature) [rad].
                - Scalar: broadcast to all joints
                - Array-like (length = model.joint_count): per-joint values
                - Per-joint disable: set value to 0 for that joint
            tau_input: float or array-like. Memory decay length [rad].
                - Scalar: broadcast to all joints
                - Array-like (length = model.joint_count): per-joint values
                - Per-joint disable: set value to 0 for that joint
            model: Model object

        Notes:
            - This function validates shapes and converts to device arrays; it does not clamp or validate ranges.
              Kernels perform any necessary early-outs based on zero values.
            - To disable Dahl friction:
                - Globally: pass enable_dahl_friction=False to the constructor
                - Per-joint: set dahl_eps_max=0 or dahl_tau=0 for those joints
        """
        n = model.joint_count

        # eps_max
        if isinstance(eps_max_input, (int, float)):
            self.joint_dahl_eps_max = wp.full(n, eps_max_input, dtype=float, device=self.device)
        else:
            # Convert to numpy first
            x = eps_max_input.to("cpu") if hasattr(eps_max_input, "to") else eps_max_input
            eps_np = x.numpy() if hasattr(x, "numpy") else np.asarray(x, dtype=float)
            if eps_np.shape[0] != n:
                raise ValueError(f"dahl_eps_max length {eps_np.shape[0]} != joint_count {n}")
            # Direct host-to-device copy
            self.joint_dahl_eps_max = wp.array(eps_np, dtype=float, device=self.device)

        # tau
        if isinstance(tau_input, (int, float)):
            self.joint_dahl_tau = wp.full(n, tau_input, dtype=float, device=self.device)
        else:
            # Convert to numpy first
            x = tau_input.to("cpu") if hasattr(tau_input, "to") else tau_input
            tau_np = x.numpy() if hasattr(x, "numpy") else np.asarray(x, dtype=float)
            if tau_np.shape[0] != n:
                raise ValueError(f"dahl_tau length {tau_np.shape[0]} != joint_count {n}")
            # Direct host-to-device copy
            self.joint_dahl_tau = wp.array(tau_np, dtype=float, device=self.device)

    @override
    @classmethod
    def register_custom_attributes(cls, builder: ModelBuilder) -> None:
        """Register solver-specific custom Model attributes for SolverVBD.

        Currently used for cable bending plasticity/hysteresis (Dahl friction model)
        and yield surface plasticity.

        Attributes are declared in the ``vbd`` namespace so they can be authored in scenes
        and in USD as ``newton:vbd:<attr>``.
        """
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="dahl_eps_max",
                frequency=Model.AttributeFrequency.JOINT,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.5,
                namespace="vbd",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="dahl_tau",
                frequency=Model.AttributeFrequency.JOINT,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=1.0,
                namespace="vbd",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="yield_bend",
                frequency=Model.AttributeFrequency.JOINT,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="vbd",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="plastic_flow_rate",
                frequency=Model.AttributeFrequency.JOINT,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=1.0,
                namespace="vbd",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="yield_bend_hardening",
                frequency=Model.AttributeFrequency.JOINT,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="vbd",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="yield_bend_hardening_bend1",
                frequency=Model.AttributeFrequency.JOINT,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="vbd",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="yield_bend_hardening_bend2",
                frequency=Model.AttributeFrequency.JOINT,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="vbd",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="yield_bend_bend1",
                frequency=Model.AttributeFrequency.JOINT,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="vbd",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="yield_bend_bend2",
                frequency=Model.AttributeFrequency.JOINT,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="vbd",
            )
        )

    def _set_joint_scalar_parameter(
        self,
        target: wp.array,
        values: float | list[float] | dict[int, float],
        model: Model,
        joint_indices: list[int] | None,
        parameter_name: str,
    ) -> None:
        if model.joint_count == 0:
            raise ValueError("Model has no joints")

        if isinstance(values, dict):
            for joint_idx, value in values.items():
                if 0 <= joint_idx < model.joint_count:
                    target[joint_idx] = float(value)
                else:
                    raise ValueError(f"Joint index {joint_idx} out of range [0, {model.joint_count})")
            return

        if isinstance(values, list):
            if joint_indices is None:
                raise ValueError(f"joint_indices must be provided when {parameter_name} is a list")
            if len(values) != len(joint_indices):
                raise ValueError(
                    f"{parameter_name} list length ({len(values)}) must match joint_indices length ({len(joint_indices)})"
                )
            for idx, joint_idx in enumerate(joint_indices):
                if 0 <= joint_idx < model.joint_count:
                    target[joint_idx] = float(values[idx])
                else:
                    raise ValueError(f"Joint index {joint_idx} out of range [0, {model.joint_count})")
            return

        if isinstance(values, (int, float)):
            scalar = float(values)
            if joint_indices is None:
                target.fill_(scalar)
            else:
                for joint_idx in joint_indices:
                    if 0 <= joint_idx < model.joint_count:
                        target[joint_idx] = scalar
                    else:
                        raise ValueError(f"Joint index {joint_idx} out of range [0, {model.joint_count})")
            return

        raise TypeError(f"{parameter_name} must be float, list, or dict, got {type(values)}")

    def set_cable_yield_plasticity_parameters(
        self, yield_bend: float | list[float] | dict[int, float], model: Model, joint_indices: list[int] | None = None
    ) -> None:
        """Set yield surface plasticity threshold for cable bending.

        This method sets yield thresholds for cable joints. Plastic deformation accumulates
        when the bending curvature exceeds this threshold.

        Args:
            yield_bend: Yield surface plasticity threshold [rad]. Can be:
                - float: uniform threshold for all joints (or specified joints)
                - list[float]: per-joint thresholds (length must match joint_indices length)
                - dict[int, float]: per-joint thresholds keyed by joint index
            model: The Model object (used to verify joint count).
            joint_indices: Optional list of joint indices to apply the threshold to.
                If None and yield_bend is a float, applies to all joints.
                If None and yield_bend is a dict, applies to keys in the dict.
                Required when yield_bend is a list.

        Examples:
            Set uniform threshold for all joints:
                >>> solver.set_cable_yield_plasticity_parameters(0.5, model)

            Set uniform threshold for specific joints:
                >>> solver.set_cable_yield_plasticity_parameters(0.5, model, joint_indices=[10, 11])

            Set per-joint thresholds:
                >>> solver.set_cable_yield_plasticity_parameters({10: 0.5, 11: 0.3}, model)

        Note:
            For advanced usage, you can also set ``model.vbd.yield_bend[joint_index]`` directly
            after calling :meth:`finalize` on the ModelBuilder.
        """
        if not self.enable_yield_plasticity or not hasattr(self, "joint_yield_bend"):
            raise RuntimeError(
                "Yield plasticity is not enabled. Initialize SolverVBD with "
                "rigid_enable_yield_plasticity=True and ensure the model has joints."
            )
        self._set_joint_scalar_parameter(self.joint_yield_bend, yield_bend, model, joint_indices, "yield_bend")
        if hasattr(self, "joint_yield_bend_bend1"):
            self._set_joint_scalar_parameter(self.joint_yield_bend_bend1, 0.0, model, joint_indices, "yield_bend_bend1")
        if hasattr(self, "joint_yield_bend_bend2"):
            self._set_joint_scalar_parameter(self.joint_yield_bend_bend2, 0.0, model, joint_indices, "yield_bend_bend2")

    def set_cable_plastic_flow_rate(
        self,
        plastic_flow_rate: float | list[float] | dict[int, float],
        model: Model,
        joint_indices: list[int] | None = None,
    ) -> None:
        """Set per-joint plastic flow-rate for cable bending plasticity."""
        if not self.enable_yield_plasticity or not hasattr(self, "joint_plastic_flow_rate"):
            raise RuntimeError(
                "Yield plasticity is not enabled. Initialize SolverVBD with "
                "rigid_enable_yield_plasticity=True and ensure the model has joints."
            )
        self._set_joint_scalar_parameter(
            self.joint_plastic_flow_rate,
            plastic_flow_rate,
            model,
            joint_indices,
            "plastic_flow_rate",
        )

    def set_cable_yield_bend_hardening(
        self,
        yield_bend_hardening: float | list[float] | dict[int, float],
        model: Model,
        joint_indices: list[int] | None = None,
    ) -> None:
        """Set per-joint isotropic hardening factor for cable bending plasticity."""
        if not self.enable_yield_plasticity or not hasattr(self, "joint_yield_bend_hardening"):
            raise RuntimeError(
                "Yield plasticity is not enabled. Initialize SolverVBD with "
                "rigid_enable_yield_plasticity=True and ensure the model has joints."
            )
        self._set_joint_scalar_parameter(
            self.joint_yield_bend_hardening,
            yield_bend_hardening,
            model,
            joint_indices,
            "yield_bend_hardening",
        )
        if hasattr(self, "joint_yield_bend_hardening_bend1"):
            self._set_joint_scalar_parameter(
                self.joint_yield_bend_hardening_bend1,
                0.0,
                model,
                joint_indices,
                "yield_bend_hardening_bend1",
            )
        if hasattr(self, "joint_yield_bend_hardening_bend2"):
            self._set_joint_scalar_parameter(
                self.joint_yield_bend_hardening_bend2,
                0.0,
                model,
                joint_indices,
                "yield_bend_hardening_bend2",
            )

    def set_cable_anisotropic_yield_bend_hardening(
        self,
        yield_bend_hardening_bend1: float | list[float] | dict[int, float],
        yield_bend_hardening_bend2: float | list[float] | dict[int, float],
        model: Model,
        joint_indices: list[int] | None = None,
    ) -> None:
        """Set directional hardening factors for cable-local bend1 and bend2.

        These per-axis factors add on top of the scalar ``yield_bend_hardening`` term.
        """
        if not self.enable_yield_plasticity or not hasattr(self, "joint_yield_bend_hardening_bend1"):
            raise RuntimeError(
                "Yield plasticity is not enabled. Initialize SolverVBD with "
                "rigid_enable_yield_plasticity=True and ensure the model has joints."
            )
        self._set_joint_scalar_parameter(
            self.joint_yield_bend_hardening_bend1,
            yield_bend_hardening_bend1,
            model,
            joint_indices,
            "yield_bend_hardening_bend1",
        )
        self._set_joint_scalar_parameter(
            self.joint_yield_bend_hardening_bend2,
            yield_bend_hardening_bend2,
            model,
            joint_indices,
            "yield_bend_hardening_bend2",
        )

    def set_cable_anisotropic_yield_plasticity_parameters(
        self,
        yield_bend_bend1: float | list[float] | dict[int, float],
        yield_bend_bend2: float | list[float] | dict[int, float],
        model: Model,
        joint_indices: list[int] | None = None,
    ) -> None:
        """Set an anisotropic elliptical yield surface for cable bending.

        The thresholds apply to the cable-local bend1 and bend2 components. When either
        array is positive, the yield surface becomes an ellipse instead of the default
        isotropic circle controlled by ``yield_bend``.
        """
        if not self.enable_yield_plasticity or not hasattr(self, "joint_yield_bend_bend1"):
            raise RuntimeError(
                "Yield plasticity is not enabled. Initialize SolverVBD with "
                "rigid_enable_yield_plasticity=True and ensure the model has joints."
            )
        self._set_joint_scalar_parameter(
            self.joint_yield_bend_bend1,
            yield_bend_bend1,
            model,
            joint_indices,
            "yield_bend_bend1",
        )
        self._set_joint_scalar_parameter(
            self.joint_yield_bend_bend2,
            yield_bend_bend2,
            model,
            joint_indices,
            "yield_bend_bend2",
        )

    def set_joint_plastic_curvature(self, joint_index: int, kappa_plastic: tuple[float, float, float] | wp.vec3) -> None:
        """Set the plastic curvature for a specific joint.

        This directly sets the plastic deformation state for a joint, which creates
        a permanent bend at that joint location.

        Args:
            joint_index: Index of the joint to modify.
            kappa_plastic: Plastic curvature vector as (kx, ky, kz) [rad].
                For example, (0.0, 0.0, np.pi/2) creates a 90-degree bend around the Z-axis.

        Example:
            Create a 90-degree bend around Z-axis at joint 10:
                >>> solver.set_joint_plastic_curvature(10, (0.0, 0.0, np.pi/2))
        """
        if not self.enable_yield_plasticity or not hasattr(self, "joint_kappa_plastic_prev"):
            raise RuntimeError(
                "Plasticity is not enabled. Initialize SolverVBD with "
                "rigid_enable_yield_plasticity=True and ensure the model has joints."
            )

        if not (0 <= joint_index < self.model.joint_count):
            raise ValueError(f"Joint index {joint_index} out of range [0, {self.model.joint_count})")

        if isinstance(kappa_plastic, (tuple, list)):
            kappa_vec = wp.vec3(float(kappa_plastic[0]), float(kappa_plastic[1]), float(kappa_plastic[2]))
        elif isinstance(kappa_plastic, wp.vec3):
            kappa_vec = kappa_plastic
        else:
            raise TypeError(f"kappa_plastic must be tuple/list/vec3, got {type(kappa_plastic)}")

        # Launch kernel to set the plastic curvature
        wp.launch(
            kernel=set_joint_kappa_plastic_kernel,
            inputs=[self.joint_kappa_plastic_prev, joint_index, kappa_vec],
            dim=self.model.joint_count,
            device=self.device,
        )
        if hasattr(self, "joint_kappa_plastic_next"):
            wp.launch(
                kernel=set_joint_kappa_plastic_kernel,
                inputs=[self.joint_kappa_plastic_next, joint_index, kappa_vec],
                dim=self.model.joint_count,
                device=self.device,
            )
        wp.synchronize_stream(self.device)

    # =====================================================
    # Adjacency Building Methods
    # =====================================================

    def _compute_particle_force_element_adjacency(self):
        particle_adjacency = ParticleForceElementAdjacencyInfo()

        with wp.ScopedDevice("cpu"):
            if self.model.edge_indices:
                edges_array = self.model.edge_indices.to("cpu")
                # build vertex-edge particle_adjacency data
                num_vertex_adjacent_edges = wp.zeros(shape=(self.model.particle_count,), dtype=wp.int32)

                wp.launch(
                    kernel=_count_num_adjacent_edges,
                    inputs=[edges_array, num_vertex_adjacent_edges],
                    dim=1,
                    device="cpu",
                )

                num_vertex_adjacent_edges = num_vertex_adjacent_edges.numpy()
                vertex_adjacent_edges_offsets = np.empty(shape=(self.model.particle_count + 1,), dtype=wp.int32)
                vertex_adjacent_edges_offsets[1:] = np.cumsum(2 * num_vertex_adjacent_edges)[:]
                vertex_adjacent_edges_offsets[0] = 0
                particle_adjacency.v_adj_edges_offsets = wp.array(vertex_adjacent_edges_offsets, dtype=wp.int32)

                # temporal variables to record how much adjacent edges has been filled to each vertex
                vertex_adjacent_edges_fill_count = wp.zeros(shape=(self.model.particle_count,), dtype=wp.int32)

                edge_particle_adjacency_array_size = 2 * num_vertex_adjacent_edges.sum()
                # vertex order: o0: 0, o1: 1, v0: 2, v1: 3,
                particle_adjacency.v_adj_edges = wp.empty(shape=(edge_particle_adjacency_array_size,), dtype=wp.int32)

                wp.launch(
                    kernel=_fill_adjacent_edges,
                    inputs=[
                        edges_array,
                        particle_adjacency.v_adj_edges_offsets,
                        vertex_adjacent_edges_fill_count,
                        particle_adjacency.v_adj_edges,
                    ],
                    dim=1,
                    device="cpu",
                )
            else:
                particle_adjacency.v_adj_edges_offsets = wp.empty(shape=(0,), dtype=wp.int32)
                particle_adjacency.v_adj_edges = wp.empty(shape=(0,), dtype=wp.int32)

            if self.model.tri_indices:
                face_indices = self.model.tri_indices.to("cpu")
                # compute adjacent triangles
                # count number of adjacent faces for each vertex
                num_vertex_adjacent_faces = wp.zeros(shape=(self.model.particle_count,), dtype=wp.int32, device="cpu")
                wp.launch(
                    kernel=_count_num_adjacent_faces,
                    inputs=[face_indices, num_vertex_adjacent_faces],
                    dim=1,
                    device="cpu",
                )

                # preallocate memory based on counting results
                num_vertex_adjacent_faces = num_vertex_adjacent_faces.numpy()
                vertex_adjacent_faces_offsets = np.empty(shape=(self.model.particle_count + 1,), dtype=wp.int32)
                vertex_adjacent_faces_offsets[1:] = np.cumsum(2 * num_vertex_adjacent_faces)[:]
                vertex_adjacent_faces_offsets[0] = 0
                particle_adjacency.v_adj_faces_offsets = wp.array(vertex_adjacent_faces_offsets, dtype=wp.int32)

                vertex_adjacent_faces_fill_count = wp.zeros(shape=(self.model.particle_count,), dtype=wp.int32)

                face_particle_adjacency_array_size = 2 * num_vertex_adjacent_faces.sum()
                # (face, vertex_order) * num_adj_faces * num_particles
                # vertex order: v0: 0, v1: 1, o0: 2, v2: 3
                particle_adjacency.v_adj_faces = wp.empty(shape=(face_particle_adjacency_array_size,), dtype=wp.int32)

                wp.launch(
                    kernel=_fill_adjacent_faces,
                    inputs=[
                        face_indices,
                        particle_adjacency.v_adj_faces_offsets,
                        vertex_adjacent_faces_fill_count,
                        particle_adjacency.v_adj_faces,
                    ],
                    dim=1,
                    device="cpu",
                )
            else:
                particle_adjacency.v_adj_faces_offsets = wp.empty(shape=(0,), dtype=wp.int32)
                particle_adjacency.v_adj_faces = wp.empty(shape=(0,), dtype=wp.int32)

            if self.model.tet_indices:
                tet_indices = self.model.tet_indices.to("cpu")
                num_vertex_adjacent_tets = wp.zeros(shape=(self.model.particle_count,), dtype=wp.int32)

                wp.launch(
                    kernel=_count_num_adjacent_tets,
                    inputs=[tet_indices, num_vertex_adjacent_tets],
                    dim=1,
                    device="cpu",
                )

                num_vertex_adjacent_tets = num_vertex_adjacent_tets.numpy()
                vertex_adjacent_tets_offsets = np.empty(shape=(self.model.particle_count + 1,), dtype=wp.int32)
                vertex_adjacent_tets_offsets[1:] = np.cumsum(2 * num_vertex_adjacent_tets)[:]
                vertex_adjacent_tets_offsets[0] = 0
                particle_adjacency.v_adj_tets_offsets = wp.array(vertex_adjacent_tets_offsets, dtype=wp.int32)

                vertex_adjacent_tets_fill_count = wp.zeros(shape=(self.model.particle_count,), dtype=wp.int32)

                tet_particle_adjacency_array_size = 2 * num_vertex_adjacent_tets.sum()
                particle_adjacency.v_adj_tets = wp.empty(shape=(tet_particle_adjacency_array_size,), dtype=wp.int32)

                wp.launch(
                    kernel=_fill_adjacent_tets,
                    inputs=[
                        tet_indices,
                        particle_adjacency.v_adj_tets_offsets,
                        vertex_adjacent_tets_fill_count,
                        particle_adjacency.v_adj_tets,
                    ],
                    dim=1,
                    device="cpu",
                )
            else:
                particle_adjacency.v_adj_tets_offsets = wp.empty(shape=(0,), dtype=wp.int32)
                particle_adjacency.v_adj_tets = wp.empty(shape=(0,), dtype=wp.int32)

            if self.model.spring_indices:
                spring_array = self.model.spring_indices.to("cpu")
                # build vertex-springs particle_adjacency data
                num_vertex_adjacent_spring = wp.zeros(shape=(self.model.particle_count,), dtype=wp.int32)

                wp.launch(
                    kernel=_count_num_adjacent_springs,
                    inputs=[spring_array, num_vertex_adjacent_spring],
                    dim=1,
                    device="cpu",
                )

                num_vertex_adjacent_spring = num_vertex_adjacent_spring.numpy()
                vertex_adjacent_springs_offsets = np.empty(shape=(self.model.particle_count + 1,), dtype=wp.int32)
                vertex_adjacent_springs_offsets[1:] = np.cumsum(num_vertex_adjacent_spring)[:]
                vertex_adjacent_springs_offsets[0] = 0
                particle_adjacency.v_adj_springs_offsets = wp.array(vertex_adjacent_springs_offsets, dtype=wp.int32)

                # temporal variables to record how much adjacent springs has been filled to each vertex
                vertex_adjacent_springs_fill_count = wp.zeros(shape=(self.model.particle_count,), dtype=wp.int32)
                particle_adjacency.v_adj_springs = wp.empty(shape=(num_vertex_adjacent_spring.sum(),), dtype=wp.int32)

                wp.launch(
                    kernel=_fill_adjacent_springs,
                    inputs=[
                        spring_array,
                        particle_adjacency.v_adj_springs_offsets,
                        vertex_adjacent_springs_fill_count,
                        particle_adjacency.v_adj_springs,
                    ],
                    dim=1,
                    device="cpu",
                )

            else:
                particle_adjacency.v_adj_springs_offsets = wp.empty(shape=(0,), dtype=wp.int32)
                particle_adjacency.v_adj_springs = wp.empty(shape=(0,), dtype=wp.int32)

        return particle_adjacency

    def _compute_particle_contact_filtering_list(
        self, external_vertex_contact_filtering_map, external_edge_contact_filtering_map
    ):
        if self.model.tri_count:
            v_tri_filter_sets = None
            edge_edge_filter_sets = None
            if self.particle_topological_contact_filter_threshold >= 2:
                if self.particle_adjacency.v_adj_faces_offsets.size > 0:
                    v_tri_filter_sets = build_vertex_n_ring_tris_collision_filter(
                        self.particle_topological_contact_filter_threshold,
                        self.model.particle_count,
                        self.model.edge_indices.numpy(),
                        self.particle_adjacency.v_adj_edges.numpy(),
                        self.particle_adjacency.v_adj_edges_offsets.numpy(),
                        self.particle_adjacency.v_adj_faces.numpy(),
                        self.particle_adjacency.v_adj_faces_offsets.numpy(),
                    )
                if self.particle_adjacency.v_adj_edges_offsets.size > 0:
                    edge_edge_filter_sets = build_edge_n_ring_edge_collision_filter(
                        self.particle_topological_contact_filter_threshold,
                        self.model.edge_indices.numpy(),
                        self.particle_adjacency.v_adj_edges.numpy(),
                        self.particle_adjacency.v_adj_edges_offsets.numpy(),
                    )

            if external_vertex_contact_filtering_map is not None:
                if v_tri_filter_sets is None:
                    v_tri_filter_sets = [set() for _ in range(self.model.particle_count)]
                for vertex_id, filter_set in external_vertex_contact_filtering_map.items():
                    v_tri_filter_sets[vertex_id].update(filter_set)

            if external_edge_contact_filtering_map is not None:
                if edge_edge_filter_sets is None:
                    edge_edge_filter_sets = [set() for _ in range(self.model.edge_indices.shape[0])]
                for edge_id, filter_set in external_edge_contact_filtering_map.items():
                    edge_edge_filter_sets[edge_id].update(filter_set)

            if v_tri_filter_sets is None:
                self.particle_vertex_triangle_contact_filtering_list = None
                self.particle_vertex_triangle_contact_filtering_list_offsets = None
            else:
                (
                    self.particle_vertex_triangle_contact_filtering_list,
                    self.particle_vertex_triangle_contact_filtering_list_offsets,
                ) = set_to_csr(v_tri_filter_sets)
                self.particle_vertex_triangle_contact_filtering_list = wp.array(
                    self.particle_vertex_triangle_contact_filtering_list, dtype=int, device=self.device
                )
                self.particle_vertex_triangle_contact_filtering_list_offsets = wp.array(
                    self.particle_vertex_triangle_contact_filtering_list_offsets, dtype=int, device=self.device
                )

            if edge_edge_filter_sets is None:
                self.particle_edge_edge_contact_filtering_list = None
                self.particle_edge_edge_contact_filtering_list_offsets = None
            else:
                (
                    self.particle_edge_edge_contact_filtering_list,
                    self.particle_edge_edge_contact_filtering_list_offsets,
                ) = set_to_csr(edge_edge_filter_sets)
                self.particle_edge_edge_contact_filtering_list = wp.array(
                    self.particle_edge_edge_contact_filtering_list, dtype=int, device=self.device
                )
                self.particle_edge_edge_contact_filtering_list_offsets = wp.array(
                    self.particle_edge_edge_contact_filtering_list_offsets, dtype=int, device=self.device
                )

    def _compute_rigid_force_element_adjacency(self, model):
        """
        Build CSR adjacency between rigid bodies and joints.

        Returns an instance of RigidForceElementAdjacencyInfo with:
          - body_adj_joints: flattened joint ids
          - body_adj_joints_offsets: CSR offsets of size body_count + 1

        Notes:
            - Runs on CPU to avoid GPU atomics; kernels iterate serially over joints (dim=1).
            - When there are no joints, offsets are an all-zero array of length body_count + 1.
        """
        adjacency = RigidForceElementAdjacencyInfo()

        with wp.ScopedDevice("cpu"):
            # Build body-joint adjacency data (rigid-only)
            if model.joint_count > 0:
                joint_parent_cpu = model.joint_parent.to("cpu")
                joint_child_cpu = model.joint_child.to("cpu")

                num_body_adjacent_joints = wp.zeros(shape=(model.body_count,), dtype=wp.int32)
                wp.launch(
                    kernel=_count_num_adjacent_joints,
                    inputs=[joint_parent_cpu, joint_child_cpu, num_body_adjacent_joints],
                    dim=1,
                    device="cpu",
                )

                num_body_adjacent_joints = num_body_adjacent_joints.numpy()
                body_adjacent_joints_offsets = np.empty(shape=(model.body_count + 1,), dtype=wp.int32)
                body_adjacent_joints_offsets[1:] = np.cumsum(num_body_adjacent_joints)[:]
                body_adjacent_joints_offsets[0] = 0
                adjacency.body_adj_joints_offsets = wp.array(body_adjacent_joints_offsets, dtype=wp.int32)

                body_adjacent_joints_fill_count = wp.zeros(shape=(model.body_count,), dtype=wp.int32)
                adjacency.body_adj_joints = wp.empty(shape=(num_body_adjacent_joints.sum(),), dtype=wp.int32)

                wp.launch(
                    kernel=_fill_adjacent_joints,
                    inputs=[
                        joint_parent_cpu,
                        joint_child_cpu,
                        adjacency.body_adj_joints_offsets,
                        body_adjacent_joints_fill_count,
                        adjacency.body_adj_joints,
                    ],
                    dim=1,
                    device="cpu",
                )
            else:
                # No joints: create offset array of zeros (size body_count + 1) so indexing works
                adjacency.body_adj_joints_offsets = wp.zeros(shape=(model.body_count + 1,), dtype=wp.int32)
                adjacency.body_adj_joints = wp.empty(shape=(0,), dtype=wp.int32)

        return adjacency

    # =====================================================
    # Main Solver Methods
    # =====================================================

    def set_rigid_history_update(self, update: bool):
        """Set whether the next step() should update rigid solver history (warmstarts).

        This setting applies only to the next call to :meth:`step` and is then reset to ``True``.
        This is useful for substepping, where history update frequency might differ from the
        simulation step frequency (e.g. updating only on the first substep).

        Args:
            update: If True, update rigid warmstart state. If False, reuse previous.
        """
        self.update_rigid_history = update

    def get_joint_drive_tau(self) -> wp.array:
        """Returns per-DOF drive/limit generalized effort estimated from AVBD drive terms."""
        return self.joint_drive_tau

    @override
    def step(
        self,
        state_in: State,
        state_out: State,
        control: Control,
        contacts: Contacts | None,
        dt: float,
    ) -> None:
        """Execute one simulation timestep using VBD (particles) and AVBD (rigid bodies).

        The solver follows a 3-phase structure:
        1. Initialize: Forward integrate particles and rigid bodies, detect collisions, warmstart penalties
        2. Iterate: Interleave particle VBD iterations and rigid body AVBD iterations
        3. Finalize: Update velocities and persistent state (Dahl friction)

        To control rigid substepping behavior (warmstart history), call
        :meth:`set_rigid_history_update`
        before calling this method. It defaults to ``True`` and is reset to ``True`` after each call.

        Args:
            state_in: Input state.
            state_out: Output state.
            control: Control inputs.
            contacts: Contact data produced by :meth:`Model.collide` (rigid-rigid and rigid-particle contacts).
                If None, rigid contact handling is skipped. Note that particle self-contact (if enabled) does not
                depend on this argument.
            dt: Time step size.
        """
        # Use and reset the rigid history update flag (warmstarts).
        update_rigid_history = self.update_rigid_history
        self.update_rigid_history = True

        if control is None:
            control = self.model.control(clone_variables=False)

        self._refresh_runtime_parameter_state()
        self._initialize_rigid_bodies(state_in, state_out, control, contacts, dt, update_rigid_history)
        self._initialize_particles(state_in, state_out, dt)

        for iter_num in range(self.iterations):
            self._solve_rigid_body_iteration(state_in, state_out, control, contacts, dt)
            self._solve_particle_iteration(state_in, state_out, contacts, dt, iter_num)

        self._finalize_rigid_bodies(state_out, control, dt)
        self._finalize_particles(state_out, dt)

        if self._differentiable_runtime_parameter_mode and self.model.body_count > 0:
            # Preserve the translation path coming out of the regular rigid finalize stage,
            # but take the solved rotation from the fresh differentiable buffer. Rewriting the
            # full transform back into ``state_out.body_q`` was corrupting large-angle bend
            # gradients, while using a fully fresh output buffer for both translation and
            # rotation regressed the runtime mass sensitivity tests.
            wp.launch(
                kernel=combine_rigid_body_transforms_dense_differentiable,
                inputs=[state_out.body_q, self.body_q_tmp],
                outputs=[self.body_q_final],
                dim=self.model.body_count,
                device=self.device,
            )
            state_out.body_q = self.body_q_final

    def _penetration_free_truncation(self, particle_q_out=None):
        """
        Modify displacements_in in-place, also modify particle_q if its not None

        """
        if not self.particle_enable_self_contact:
            self.truncation_ts.fill_(1.0)
            wp.launch(
                kernel=apply_truncation_ts,
                dim=self.model.particle_count,
                inputs=[
                    self.pos_prev_collision_detection,  # pos: wp.array(dtype=wp.vec3),
                    self.particle_displacements,  # displacement_in: wp.array(dtype=wp.vec3),
                    self.truncation_ts,  # truncation_ts: wp.array(dtype=float),
                    wp.inf,  # max_displacement: float (input threshold)
                ],
                outputs=[
                    self.particle_displacements,  # displacement_out: wp.array(dtype=wp.vec3),
                    particle_q_out,  # pos_out: wp.array(dtype=wp.vec3),
                ],
                device=self.device,
            )

        else:
            ##  parallel by collision and atomic operation
            self.truncation_ts.fill_(1.0)
            wp.launch(
                kernel=apply_planar_truncation_parallel_by_collision,
                inputs=[
                    self.pos_prev_collision_detection,  # pos_prev_collision_detection: wp.array(dtype=wp.vec3),
                    self.particle_displacements,  # particle_displacements: wp.array(dtype=wp.vec3),
                    self.model.tri_indices,
                    self.model.edge_indices,
                    self.trimesh_collision_info,
                    self.trimesh_collision_detector.edge_edge_parallel_epsilon,
                    self.particle_conservative_bound_relaxation,
                ],
                outputs=[
                    self.truncation_ts,
                ],
                dim=self.particle_self_contact_evaluation_kernel_launch_size,
                device=self.device,
            )

            wp.launch(
                kernel=apply_truncation_ts,
                dim=self.model.particle_count,
                inputs=[
                    self.pos_prev_collision_detection,
                    self.particle_displacements,
                    self.truncation_ts,
                    self.particle_self_contact_margin
                    * self.particle_conservative_bound_relaxation
                    * 0.5,  # max_displacement: degenerate to isotropic truncation
                ],
                outputs=[
                    self.particle_displacements,
                    particle_q_out,
                ],
                device=self.device,
            )

    def _initialize_particles(self, state_in: State, state_out: State, dt: float):
        """Initialize particle positions for the VBD iteration."""
        model = self.model

        # Early exit if no particles
        if model.particle_count == 0:
            return

        # Collision detection before initialization to compute conservative bounds
        if self.particle_enable_self_contact:
            self._collision_detection_penetration_free(state_in)
        else:
            self.pos_prev_collision_detection.assign(state_in.particle_q)
            self.particle_displacements.zero_()

        model = self.model

        wp.launch(
            kernel=forward_step,
            inputs=[
                dt,
                model.gravity,
                self.particle_q_prev,
                state_in.particle_q,
                state_in.particle_qd,
                self.model.particle_inv_mass,
                state_in.particle_f,
                self.model.particle_flags,
            ],
            outputs=[
                self.inertia,
                self.particle_displacements,
            ],
            dim=self.model.particle_count,
            device=self.device,
        )

        self._penetration_free_truncation(state_in.particle_q)

    def _initialize_rigid_bodies(
        self,
        state_in: State,
        state_out: State,
        control: Control,
        contacts: Contacts | None,
        dt: float,
        update_rigid_history: bool,
    ):
        """Initialize rigid body states for AVBD solver (pre-iteration phase).

        Performs forward integration and initializes contact-related AVBD state when contacts are provided.

        If ``contacts`` is None, rigid contact-related work is skipped:
        no per-body contact adjacency is built, and no contact penalties are warmstarted.

        If ``control`` provides ``joint_f``, per-DOF joint forces are mapped to body spatial
        wrenches and included in the forward integration (shifting the inertial target).
        """
        model = self.model

        # ---------------------------
        # Rigid-only initialization
        # ---------------------------
        # Enable forward integration for DYNAMIC bodies (rope) even in external_rigid mode.
        # The forward_step_rigid_bodies kernel correctly skips KINEMATIC bodies (robot)
        # and only integrates DYNAMIC bodies with gravity.
        if model.body_count > 0:
            # Accumulate per-DOF joint forces (joint_f) into body spatial wrenches.
            # Clone body_f to avoid mutating user state; the clone is used only for integration.
            body_f_for_integration = state_in.body_f
            if model.joint_count > 0 and control is not None and control.joint_f is not None:
                body_f_for_integration = wp.clone(state_in.body_f)
                wp.launch(
                    kernel=apply_joint_forces,
                    dim=model.joint_count,
                    inputs=[
                        state_in.body_q,
                        model.body_com,
                        model.joint_type,
                        model.joint_enabled,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_X_p,
                        model.joint_X_c,
                        model.joint_qd_start,
                        model.joint_dof_dim,
                        model.joint_axis,
                        control.joint_f,
                    ],
                    outputs=[
                        body_f_for_integration,
                    ],
                    device=self.device,
                )

            # Forward integrate rigid bodies (snapshots body_q_prev for dynamic bodies only)
            if self._differentiable_runtime_parameter_mode:
                wp.launch(
                    kernel=forward_step_rigid_bodies_differentiable,
                    inputs=[
                        dt,
                        model.gravity,
                        model.body_world,
                        body_f_for_integration,
                        model.body_com,
                        self.body_inertia_effective,
                        self.body_inv_mass_effective,
                        self.body_inv_inertia_effective,
                        state_in.body_q,
                        state_in.body_qd,
                    ],
                    outputs=[
                        self.body_inertia_q,
                        self.body_q_prev,
                        self.body_q_forward,
                    ],
                    dim=model.body_count,
                    device=self.device,
                )
                wp.launch(
                    kernel=copy_rigid_body_transforms_dense_differentiable,
                    inputs=[self.body_q_forward],
                    outputs=[state_out.body_q],
                    dim=model.body_count,
                    device=self.device,
                )
            else:
                wp.launch(
                    kernel=forward_step_rigid_bodies,
                    inputs=[
                        dt,
                        model.gravity,
                        model.body_world,
                        body_f_for_integration,
                        model.body_com,
                        self.body_inertia_effective,
                        self.body_inv_mass_effective,
                        self.body_inv_inertia_effective,
                        state_in.body_q,  # input/output
                        state_in.body_qd,  # input/output
                    ],
                    outputs=[
                        self.body_inertia_q,
                        self.body_q_prev,
                    ],
                    dim=model.body_count,
                    device=self.device,
                )

            # In external-rigid mode, callers provide current kinematic body poses in
            # state_out. Forward integration above updates dynamic bodies in state_in
            # only, so copy just the dynamic subset to state_out to keep output state
            # consistent while preserving externally-authored kinematics.
            if self.integrate_with_external_rigid_solver:
                wp.launch(
                    kernel=_copy_dynamic_body_state,
                    dim=model.body_count,
                    inputs=[
                        self.body_inv_mass_effective,
                        state_in.body_q,
                        state_in.body_qd,
                    ],
                    outputs=[
                        state_out.body_q,
                        state_out.body_qd,
                    ],
                    device=self.device,
                )
                # Keep externally-integrated kinematic bodies in state_in so the
                # AVBD iteration reads current external poses instead of stale ones.
                wp.launch(
                    kernel=_copy_kinematic_body_state,
                    dim=model.body_count,
                    inputs=[
                        self.body_inv_mass_effective,
                        state_out.body_q,
                        state_out.body_qd,
                    ],
                    outputs=[
                        state_in.body_q,
                        state_in.body_qd,
                    ],
                    device=self.device,
                )

            if update_rigid_history:
                # Contact warmstarts / adjacency are optional: skip completely if contacts=None.
                if contacts is not None:
                    # Build body-body contact adjacency only when this solver
                    # owns rigid AVBD iterations.
                    if self._enable_internal_rigid_solve:
                        # Use the Contacts buffer capacity as launch dimension
                        contact_launch_dim = contacts.rigid_contact_max

                        # Build per-body contact lists once per step
                        # Build body-body (rigid-rigid) contact lists
                        self.body_body_contact_counts.zero_()
                        wp.launch(
                            kernel=build_body_body_contact_lists,
                            dim=contact_launch_dim,
                            inputs=[
                                contacts.rigid_contact_count,
                                contacts.rigid_contact_shape0,
                                contacts.rigid_contact_shape1,
                                model.shape_body,
                                self.body_body_contact_buffer_pre_alloc,
                            ],
                            outputs=[
                                self.body_body_contact_counts,
                                self.body_body_contact_indices,
                            ],
                            device=self.device,
                        )

                    # Warmstart AVBD body-body contact penalties and pre-compute material properties
                    # Only do this if body-body contact arrays are initialized (not in external rigid solver mode)
                    if hasattr(self, "body_body_contact_penalty_k"):
                        wp.launch(
                            kernel=warmstart_body_body_contacts,
                            inputs=[
                                contacts.rigid_contact_count,
                                contacts.rigid_contact_shape0,
                                contacts.rigid_contact_shape1,
                                model.shape_material_ke,
                                model.shape_material_kd,
                                model.shape_material_mu,
                                self.k_start_body_contact,
                            ],
                            outputs=[
                                self.body_body_contact_penalty_k,
                                self.body_body_contact_material_ke,
                                self.body_body_contact_material_kd,
                                self.body_body_contact_material_mu,
                            ],
                            dim=contact_launch_dim,
                            device=self.device,
                        )

                # Warmstart AVBD penalty parameters for joints using the same cadence
                # as rigid history updates. Only do this if joint penalties are initialized.
                if (
                    model.joint_count > 0
                    and hasattr(self, "joint_penalty_k")
                    and not self._differentiable_runtime_parameter_mode
                ):
                    wp.launch(
                        kernel=warmstart_joints,
                        inputs=[
                            self.joint_penalty_k_max,
                            self.joint_penalty_k_min,
                            self.avbd_gamma,
                            self.joint_penalty_k,  # input/output
                        ],
                        dim=self.joint_constraint_count,
                        device=self.device,
                    )

        # Compute Dahl hysteresis parameters for cable bending (once per timestep, frozen during iterations).
        # This is needed for cable plasticity even in external rigid solver mode.
        # The forward_step_rigid_bodies kernel above creates body_q_prev for dynamic bodies.
        if model.body_count > 0 and self.enable_dahl_friction and model.joint_count > 0:
            # Ensure joint constraint layout is initialized for external solver mode
            if not hasattr(self, "joint_constraint_start"):
                self._init_joint_constraint_layout()
                self.joint_penalty_k = self._init_joint_penalty_k(
                    self.rigid_joint_linear_k_start, self.rigid_joint_angular_k_start
                )

            wp.launch(
                kernel=compute_cable_dahl_parameters,
                inputs=[
                    model.joint_type,
                    model.joint_enabled,
                    model.joint_parent,
                    model.joint_child,
                    model.joint_X_p,
                    model.joint_X_c,
                    self.joint_constraint_start,
                    self.joint_penalty_k_max,
                    self.body_q_prev,  # Use previous body transforms (start of step) for linearization
                    self.body_q_joint_rest,  # rest body transforms
                    self.joint_kappa_plastic_prev,
                    self.joint_sigma_prev,
                    self.joint_kappa_prev,
                    self.joint_dkappa_prev,
                    self.joint_dahl_eps_max,
                    self.joint_dahl_tau,
                ],
                outputs=[
                    self.joint_sigma_start,
                    self.joint_C_fric,
                ],
                dim=model.joint_count,
                device=self.device,
            )

        # ---------------------------
        # Body-particle interaction
        # ---------------------------
        if model.particle_count > 0 and update_rigid_history and contacts is not None:
            # Build body-particle (rigid-particle) contact lists only when this
            # solver owns rigid AVBD iterations. Also skip if there are no rigid
            # bodies in the model.
            if self._enable_internal_rigid_solve and model.body_count > 0:
                self.body_particle_contact_counts.zero_()
                wp.launch(
                    kernel=build_body_particle_contact_lists,
                    dim=contacts.soft_contact_max,
                    inputs=[
                        contacts.soft_contact_count,
                        contacts.soft_contact_shape,
                        model.shape_body,
                        self.body_particle_contact_buffer_pre_alloc,
                    ],
                    outputs=[
                        self.body_particle_contact_counts,
                        self.body_particle_contact_indices,
                    ],
                    device=self.device,
                )

            # Warmstart AVBD body-particle contact penalties and pre-compute material properties.
            # This is useful both when SolverVBD integrates rigid bodies and when an external
            # rigid solver is used, since cloth-rigid soft contacts still rely on these penalties.
            soft_contact_launch_dim = contacts.soft_contact_max
            wp.launch(
                kernel=warmstart_body_particle_contacts,
                inputs=[
                    contacts.soft_contact_count,
                    contacts.soft_contact_shape,
                    model.soft_contact_ke,
                    model.soft_contact_kd,
                    model.soft_contact_mu,
                    model.shape_material_ke,
                    model.shape_material_kd,
                    model.shape_material_mu,
                    self.k_start_body_contact,
                ],
                outputs=[
                    self.body_particle_contact_penalty_k,
                    self.body_particle_contact_material_ke,
                    self.body_particle_contact_material_kd,
                    self.body_particle_contact_material_mu,
                ],
                dim=soft_contact_launch_dim,
                device=self.device,
            )

    def _solve_particle_iteration(
        self, state_in: State, state_out: State, contacts: Contacts | None, dt: float, iter_num: int
    ):
        """Solve one VBD iteration for particles."""
        model = self.model

        # Select rigid-body poses for particle-rigid contact evaluation
        if self.integrate_with_external_rigid_solver:
            body_q_for_particles = state_out.body_q
            body_q_prev_for_particles = state_in.body_q
            body_qd_for_particles = state_out.body_qd
        else:
            body_q_for_particles = state_in.body_q
            if model.body_count > 0:
                body_q_prev_for_particles = self.body_q_prev
            else:
                body_q_prev_for_particles = None
            body_qd_for_particles = state_in.body_qd

        # Early exit if no particles
        if model.particle_count == 0:
            return

        # Update collision detection if needed (penetration-free mode only)
        if self.particle_enable_self_contact:
            if (self.particle_collision_detection_interval == 0 and iter_num == 0) or (
                self.particle_collision_detection_interval >= 1
                and iter_num % self.particle_collision_detection_interval == 0
            ):
                self._collision_detection_penetration_free(state_in)

        # Zero out forces and hessians
        self.particle_forces.zero_()
        self.particle_hessians.zero_()

        # Iterate over color groups
        for color in range(len(self.model.particle_color_groups)):
            if contacts is not None:
                wp.launch(
                    kernel=accumulate_particle_body_contact_force_and_hessian,
                    dim=contacts.soft_contact_max,
                    inputs=[
                        dt,
                        color,
                        self.particle_q_prev,
                        state_in.particle_q,
                        model.particle_colors,
                        # body-particle contact
                        self.friction_epsilon,
                        model.particle_radius,
                        contacts.soft_contact_particle,
                        contacts.soft_contact_count,
                        contacts.soft_contact_max,
                        self.body_particle_contact_penalty_k,
                        self.body_particle_contact_material_kd,
                        self.body_particle_contact_material_mu,
                        model.shape_material_mu,
                        model.shape_body,
                        body_q_for_particles,
                        body_q_prev_for_particles,
                        body_qd_for_particles,
                        model.body_com,
                        contacts.soft_contact_shape,
                        contacts.soft_contact_body_pos,
                        contacts.soft_contact_body_vel,
                        contacts.soft_contact_normal,
                    ],
                    outputs=[
                        self.particle_forces,
                        self.particle_hessians,
                    ],
                    device=self.device,
                )

            if model.spring_count:
                wp.launch(
                    kernel=accumulate_spring_force_and_hessian,
                    inputs=[
                        dt,
                        color,
                        self.particle_q_prev,
                        state_in.particle_q,
                        self.model.particle_colors,
                        model.spring_count,
                        self.model.spring_indices,
                        self.model.spring_rest_length,
                        self.model.spring_stiffness,
                        self.model.spring_damping,
                    ],
                    outputs=[self.particle_forces, self.particle_hessians],
                    dim=model.spring_count,
                    device=self.device,
                )

            if self.particle_enable_self_contact:
                wp.launch(
                    kernel=accumulate_self_contact_force_and_hessian,
                    dim=self.particle_self_contact_evaluation_kernel_launch_size,
                    inputs=[
                        dt,
                        color,
                        self.particle_q_prev,
                        state_in.particle_q,
                        self.model.particle_colors,
                        self.model.tri_indices,
                        self.model.edge_indices,
                        # self-contact
                        self.trimesh_collision_info,
                        self.particle_self_contact_radius,
                        self.model.soft_contact_ke,
                        self.model.soft_contact_kd,
                        self.model.soft_contact_mu,
                        self.friction_epsilon,
                        self.trimesh_collision_detector.edge_edge_parallel_epsilon,
                    ],
                    outputs=[self.particle_forces, self.particle_hessians],
                    device=self.device,
                    max_blocks=self.model.device.sm_count,
                )
            if self.use_particle_tile_solve:
                wp.launch(
                    kernel=solve_elasticity_tile,
                    dim=self.model.particle_color_groups[color].size * TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE,
                    block_dim=TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE,
                    inputs=[
                        dt,
                        self.model.particle_color_groups[color],
                        self.particle_q_prev,
                        state_in.particle_q,
                        self.model.particle_mass,
                        self.inertia,
                        self.model.particle_flags,
                        self.model.tri_indices,
                        self.model.tri_poses,
                        self.model.tri_materials,
                        self.model.tri_areas,
                        self.model.edge_indices,
                        self.model.edge_rest_angle,
                        self.model.edge_rest_length,
                        self.model.edge_bending_properties,
                        self.model.tet_indices,
                        self.model.tet_poses,
                        self.model.tet_materials,
                        self.particle_adjacency,
                        self.particle_forces,
                        self.particle_hessians,
                    ],
                    outputs=[
                        self.particle_displacements,
                    ],
                    device=self.device,
                )
            else:
                wp.launch(
                    kernel=solve_elasticity,
                    dim=self.model.particle_color_groups[color].size,
                    inputs=[
                        dt,
                        self.model.particle_color_groups[color],
                        self.particle_q_prev,
                        state_in.particle_q,
                        self.model.particle_mass,
                        self.inertia,
                        self.model.particle_flags,
                        self.model.tri_indices,
                        self.model.tri_poses,
                        self.model.tri_materials,
                        self.model.tri_areas,
                        self.model.edge_indices,
                        self.model.edge_rest_angle,
                        self.model.edge_rest_length,
                        self.model.edge_bending_properties,
                        self.model.tet_indices,
                        self.model.tet_poses,
                        self.model.tet_materials,
                        self.particle_adjacency,
                        self.particle_forces,
                        self.particle_hessians,
                    ],
                    outputs=[
                        self.particle_displacements,
                    ],
                    device=self.device,
                )
            self._penetration_free_truncation(state_in.particle_q)

        wp.copy(state_out.particle_q, state_in.particle_q)

    def _solve_rigid_body_iteration(
        self, state_in: State, state_out: State, control: Control, contacts: Contacts | None, dt: float
    ):
        """Solve one AVBD iteration for rigid bodies (per-iteration phase).

        Accumulates contact and joint forces/hessians, solves 6x6 rigid body systems per color,
        and updates AVBD penalty parameters (dual update).
        """
        model = self.model

        # Early-return path:
        # - If this solver does not own rigid AVBD iterations (pure external-rigid
        #   mode with no dynamic rigid bodies), skip rigid solve but still update
        #   body-particle soft-contact penalties for particle-shape interaction.
        # - If there are no rigid bodies at all (body_count == 0), likewise skip.
        skip_rigid_solve = (not self._enable_internal_rigid_solve) or model.body_count == 0
        if skip_rigid_solve:
            if model.particle_count > 0 and contacts is not None:
                # Use external rigid poses when enabled; otherwise use the current VBD poses.
                body_q = state_out.body_q if self.integrate_with_external_rigid_solver else state_in.body_q

                # Model.state() leaves State.body_q as None when body_count == 0. Warp kernels still
                # require a wp.array argument; for static shapes (shape_body == -1) the kernel never
                # indexes this array, so an empty placeholder is sufficient.
                if body_q is None:
                    body_q = self._empty_body_q

                wp.launch(
                    kernel=update_duals_body_particle_contacts,
                    dim=contacts.soft_contact_max,
                    inputs=[
                        contacts.soft_contact_count,
                        contacts.soft_contact_particle,
                        contacts.soft_contact_shape,
                        contacts.soft_contact_body_pos,
                        contacts.soft_contact_normal,
                        state_in.particle_q,
                        model.particle_radius,
                        model.shape_body,
                        body_q,
                        self.body_particle_contact_material_ke,
                        self.avbd_beta,
                        self.body_particle_contact_penalty_k,  # input/output
                    ],
                    device=self.device,
                )
            return

        # Zero out forces and hessians
        self.body_torques.zero_()
        self.body_forces.zero_()
        self.body_hessian_aa.zero_()
        self.body_hessian_al.zero_()
        self.body_hessian_ll.zero_()

        body_color_groups = model.body_color_groups

        # Gauss-Seidel-style per-color updates
        for color in range(len(body_color_groups)):
            color_group = body_color_groups[color]

            # Gauss-Seidel contact accumulation: evaluate contacts for bodies in this color
            # Accumulate body-particle forces and Hessians on bodies (per-body, per-color)
            if model.particle_count > 0 and contacts is not None:
                wp.launch(
                    kernel=accumulate_body_particle_contacts_per_body,
                    dim=color_group.size * _NUM_CONTACT_THREADS_PER_BODY,
                    inputs=[
                        dt,
                        color_group,
                        # particle state
                        state_in.particle_q,
                        self.particle_q_prev,
                        model.particle_radius,
                        # rigid body state
                        self.body_q_prev,
                        state_in.body_q,
                        state_in.body_qd,
                        model.body_com,
                        self.body_inv_mass_effective,
                        # AVBD body-particle soft contact penalties and material properties
                        self.friction_epsilon,
                        self.body_particle_contact_penalty_k,
                        self.body_particle_contact_material_kd,
                        self.body_particle_contact_material_mu,
                        # soft contact data (body-particle contacts)
                        contacts.soft_contact_count,
                        contacts.soft_contact_particle,
                        contacts.soft_contact_shape,
                        contacts.soft_contact_body_pos,
                        contacts.soft_contact_body_vel,
                        contacts.soft_contact_normal,
                        # shape/material data
                        model.shape_material_mu,
                        model.shape_body,
                        # per-body adjacency (body-particle contacts)
                        self.body_particle_contact_buffer_pre_alloc,
                        self.body_particle_contact_counts,
                        self.body_particle_contact_indices,
                    ],
                    outputs=[
                        self.body_forces,
                        self.body_torques,
                        self.body_hessian_ll,
                        self.body_hessian_al,
                        self.body_hessian_aa,
                    ],
                    device=self.device,
                )

            # Accumulate body-body (rigid-rigid) contact forces and Hessians on bodies (per-body, per-color)
            if contacts is not None:
                wp.launch(
                    kernel=accumulate_body_body_contacts_per_body,
                    dim=color_group.size * _NUM_CONTACT_THREADS_PER_BODY,
                    inputs=[
                        dt,
                        color_group,
                        self.body_q_prev,
                        state_in.body_q,
                        model.body_com,
                        self.body_inv_mass_effective,
                        self.friction_epsilon,
                        self.body_body_contact_penalty_k,
                        self.body_body_contact_material_kd,
                        self.body_body_contact_material_mu,
                        contacts.rigid_contact_count,
                        contacts.rigid_contact_shape0,
                        contacts.rigid_contact_shape1,
                        contacts.rigid_contact_point0,
                        contacts.rigid_contact_point1,
                        contacts.rigid_contact_normal,
                        contacts.rigid_contact_margin0,
                        contacts.rigid_contact_margin1,
                        model.shape_body,
                        self.body_body_contact_buffer_pre_alloc,
                        self.body_body_contact_counts,
                        self.body_body_contact_indices,
                    ],
                    outputs=[
                        self.body_forces,
                        self.body_torques,
                        self.body_hessian_ll,
                        self.body_hessian_al,
                        self.body_hessian_aa,
                    ],
                    device=self.device,
                )

            if self._differentiable_runtime_parameter_mode:
                wp.launch(
                    kernel=compute_rigid_body_differentiable_wrenches_dense_color,
                    inputs=[
                        dt,
                        color,
                        model.body_colors,
                        state_out.body_q,
                        self.body_q_prev,
                        self.body_q_joint_rest,
                        self.body_inv_mass_effective,
                        model.body_com,
                        self.rigid_adjacency,
                        model.joint_type,
                        model.joint_enabled,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_X_p,
                        model.joint_X_c,
                        model.joint_axis,
                        model.joint_qd_start,
                        self.joint_constraint_start,
                        self.joint_penalty_k,
                        self.joint_penalty_kd,
                        self.joint_kappa_plastic_prev,
                        self.joint_sigma_start,
                        self.joint_C_fric,
                        model.joint_target_ke,
                        model.joint_target_kd,
                        control.joint_target_pos,
                        control.joint_target_vel,
                        model.joint_limit_lower,
                        model.joint_limit_upper,
                        model.joint_limit_ke,
                        model.joint_limit_kd,
                        model.joint_dof_dim,
                        self.joint_rest_angle,
                        self.body_forces,
                        self.body_torques,
                    ],
                    outputs=[self.body_force_total, self.body_torque_total],
                    dim=model.body_count,
                    device=self.device,
                )
                wp.launch(
                    kernel=compute_rigid_body_differentiable_increments,
                    inputs=[
                        dt,
                        state_out.body_q,
                        self.body_inv_mass_effective,
                        self.body_inv_inertia_effective,
                        self.body_force_total,
                        self.body_torque_total,
                    ],
                    outputs=[self.body_linear_delta, self.body_angular_delta],
                    dim=model.body_count,
                    device=self.device,
                )
                wp.launch(
                    kernel=apply_rigid_body_differentiable_updates,
                    inputs=[
                        state_out.body_q,
                        model.body_com,
                        self.body_linear_delta,
                        self.body_angular_delta,
                    ],
                    outputs=[self.body_q_tmp],
                    dim=model.body_count,
                    device=self.device,
                )
            else:
                wp.launch(
                    kernel=solve_rigid_body,
                    inputs=[
                        dt,
                        color_group,
                        state_in.body_q,
                        self.body_q_prev,
                        self.body_q_joint_rest,
                        model.body_mass,
                        self.body_inv_mass_effective,
                        self.body_inertia_effective,
                        self.body_inertia_q,
                        model.body_com,
                        self.rigid_adjacency,
                        model.joint_type,
                        model.joint_enabled,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_X_p,
                        model.joint_X_c,
                        model.joint_axis,
                        model.joint_qd_start,
                        self.joint_constraint_start,
                        self.joint_penalty_k,
                        self.joint_penalty_kd,
                        self.joint_kappa_plastic_prev,
                        self.joint_sigma_start,
                        self.joint_C_fric,
                        model.joint_target_ke,
                        model.joint_target_kd,
                        control.joint_target_pos,
                        control.joint_target_vel,
                        model.joint_limit_lower,
                        model.joint_limit_upper,
                        model.joint_limit_ke,
                        model.joint_limit_kd,
                        model.joint_dof_dim,
                        self.joint_rest_angle,
                        self.body_forces,
                        self.body_torques,
                        self.body_hessian_ll,
                        self.body_hessian_al,
                        self.body_hessian_aa,
                    ],
                    outputs=[state_out.body_q],
                    dim=color_group.size,
                    device=self.device,
                )

            if not self._differentiable_runtime_parameter_mode:
                wp.launch(
                    kernel=copy_rigid_body_transforms_back,
                    inputs=[color_group, state_out.body_q],
                    outputs=[state_in.body_q],
                    dim=color_group.size,
                    device=self.device,
                )

        if contacts is not None and not self._differentiable_runtime_parameter_mode:
            # AVBD dual update: update adaptive penalties based on constraint violation
            # Update body-body (rigid-rigid) contact penalties
            contact_launch_dim = contacts.rigid_contact_max
            wp.launch(
                kernel=update_duals_body_body_contacts,
                dim=contact_launch_dim,
                inputs=[
                    contacts.rigid_contact_count,
                    contacts.rigid_contact_shape0,
                    contacts.rigid_contact_shape1,
                    contacts.rigid_contact_point0,
                    contacts.rigid_contact_point1,
                    contacts.rigid_contact_normal,
                    contacts.rigid_contact_margin0,
                    contacts.rigid_contact_margin1,
                    model.shape_body,
                    state_out.body_q,
                    self.body_body_contact_material_ke,
                    self.avbd_beta,
                    self.body_body_contact_penalty_k,  # input/output
                ],
                device=self.device,
            )

            # Update body-particle contact penalties
            if model.particle_count > 0:
                soft_contact_launch_dim = contacts.soft_contact_max
                wp.launch(
                    kernel=update_duals_body_particle_contacts,
                    dim=soft_contact_launch_dim,
                    inputs=[
                        contacts.soft_contact_count,
                        contacts.soft_contact_particle,
                        contacts.soft_contact_shape,
                        contacts.soft_contact_body_pos,
                        contacts.soft_contact_normal,
                        state_in.particle_q,
                        model.particle_radius,
                        model.shape_body,
                        # Rigid poses come from SolverVBD itself when
                        # integrate_with_external_rigid_solver=False
                        state_in.body_q,
                        self.body_particle_contact_material_ke,
                        self.avbd_beta,
                        self.body_particle_contact_penalty_k,  # input/output
                    ],
                    device=self.device,
                )

        # Update joint penalties at new positions
        if model.joint_count > 0 and not self._differentiable_runtime_parameter_mode:
            wp.launch(
                kernel=update_duals_joint,
                dim=model.joint_count,
                inputs=[
                    model.joint_type,
                    model.joint_enabled,
                    model.joint_parent,
                    model.joint_child,
                    model.joint_X_p,
                    model.joint_X_c,
                    model.joint_axis,
                    model.joint_qd_start,
                    self.joint_constraint_start,
                    self.joint_penalty_k_max,
                    self.joint_kappa_plastic_prev,
                    state_out.body_q,
                    self.body_q_joint_rest,
                    self.avbd_beta,
                    self.joint_penalty_k,  # input/output
                    model.joint_dof_dim,
                    self.joint_rest_angle,
                    # Drive/limit parameters for adaptive drive/limit penalty growth
                    model.joint_target_ke,
                    control.joint_target_pos,
                    model.joint_limit_lower,
                    model.joint_limit_upper,
                    model.joint_limit_ke,
                ],
                device=self.device,
            )

    def collect_rigid_contact_forces(
        self, state: State, contacts: Contacts | None, dt: float
    ) -> tuple[wp.array, wp.array, wp.array, wp.array, wp.array, wp.array]:
        """Collect per-contact rigid contact forces and world-space application points.

        This produces a **contact-specific** buffer that coupling code can filter (e.g., proxy contacts only).

        Args:
            state (State): Simulation state containing rigid body transforms/velocities
                used for contact-force evaluation.
            contacts (Optional[Contacts]): Contact data buffers containing rigid
                contact geometry/material references. If None, the function
                returns default zero/sentinel outputs.
            dt (float): Time step size [s].

        Returns:
            tuple[
                wp.array(dtype=wp.int32),
                wp.array(dtype=wp.int32),
                wp.array(dtype=wp.vec3),
                wp.array(dtype=wp.vec3),
                wp.array(dtype=wp.vec3),
                wp.array(dtype=wp.int32),
            ]: Tuple of per-contact outputs:
                - body0: Body index for shape0, int32.
                - body1: Body index for shape1, int32.
                - point0_world: World-space contact point on body0, wp.vec3 [m].
                - point1_world: World-space contact point on body1, wp.vec3 [m].
                - force_on_body1: Contact force applied to body1 in world frame, wp.vec3 [N].
                - rigid_contact_count: Length-1 active rigid-contact count, int32.
        """
        # Allocate/resize persistent buffers to match contact capacity.
        max_contacts = int(contacts.rigid_contact_shape0.shape[0]) if contacts is not None else 0
        if not hasattr(self, "_rigid_contact_body0") or self._rigid_contact_body0 is None:
            self._rigid_contact_body0 = None

        if self._rigid_contact_body0 is None or int(self._rigid_contact_body0.shape[0]) != max_contacts:
            self._rigid_contact_body0 = wp.full(max_contacts, -1, dtype=wp.int32, device=self.device)
            self._rigid_contact_body1 = wp.full(max_contacts, -1, dtype=wp.int32, device=self.device)
            self._rigid_contact_point0_world = wp.zeros(max_contacts, dtype=wp.vec3, device=self.device)
            self._rigid_contact_point1_world = wp.zeros(max_contacts, dtype=wp.vec3, device=self.device)

        missing_rigid_state = any(
            arr is None
            for arr in (
                getattr(self, "body_q_prev", None),
                getattr(self, "body_body_contact_penalty_k", None),
                getattr(self, "body_body_contact_material_kd", None),
                getattr(self, "body_body_contact_material_mu", None),
            )
        )
        no_active_contacts = contacts is None or max_contacts == 0

        if contacts is not None and contacts.rigid_contact_force is not None:
            contacts.rigid_contact_force.zero_()

        if no_active_contacts or missing_rigid_state:
            # Keep outputs in a known default state for coupling paths where rigid AVBD
            # internal buffers are not initialized (e.g., external rigid solver mode).
            self._rigid_contact_body0 = wp.full(max_contacts, -1, dtype=wp.int32, device=self.device)
            self._rigid_contact_body1 = wp.full(max_contacts, -1, dtype=wp.int32, device=self.device)
            self._rigid_contact_point0_world = wp.zeros(max_contacts, dtype=wp.vec3, device=self.device)
            self._rigid_contact_point1_world = wp.zeros(max_contacts, dtype=wp.vec3, device=self.device)

            rigid_contact_count = (
                contacts.rigid_contact_count
                if contacts is not None and contacts.rigid_contact_count is not None
                else wp.zeros(1, dtype=wp.int32, device=self.device)
            )
            return (
                self._rigid_contact_body0,
                self._rigid_contact_body1,
                self._rigid_contact_point0_world,
                self._rigid_contact_point1_world,
                contacts.rigid_contact_force
                if contacts is not None
                else wp.zeros(0, dtype=wp.vec3, device=self.device),
                rigid_contact_count,
            )

        # Type narrowing: remaining path requires a valid Contacts instance.
        assert contacts is not None

        # Reuse the existing per-contact force buffer in Contacts (allocated by default).
        # Force convention: force is applied to body1, and -force is applied to body0.
        wp.launch(
            kernel=compute_rigid_contact_forces,
            dim=max_contacts,
            inputs=[
                float(dt),
                contacts.rigid_contact_count,
                contacts.rigid_contact_shape0,
                contacts.rigid_contact_shape1,
                contacts.rigid_contact_point0,
                contacts.rigid_contact_point1,
                contacts.rigid_contact_normal,
                contacts.rigid_contact_margin0,
                contacts.rigid_contact_margin1,
                self.model.shape_body,
                state.body_q,
                self.body_q_prev,
                self.model.body_com,
                self.body_body_contact_penalty_k,
                self.body_body_contact_material_kd,
                self.body_body_contact_material_mu,
                float(self.friction_epsilon),
            ],
            outputs=[
                self._rigid_contact_body0,
                self._rigid_contact_body1,
                self._rigid_contact_point0_world,
                self._rigid_contact_point1_world,
                contacts.rigid_contact_force,
            ],
            device=self.device,
        )

        return (
            self._rigid_contact_body0,
            self._rigid_contact_body1,
            self._rigid_contact_point0_world,
            self._rigid_contact_point1_world,
            contacts.rigid_contact_force,
            contacts.rigid_contact_count,
        )

    def _finalize_particles(self, state_out: State, dt: float):
        """Finalize particle velocities after VBD iterations."""
        # Early exit if no particles
        if self.model.particle_count == 0:
            return

        wp.launch(
            kernel=update_velocity,
            inputs=[dt, self.particle_q_prev, state_out.particle_q, state_out.particle_qd],
            dim=self.model.particle_count,
            device=self.device,
        )

    def _finalize_rigid_bodies(self, state_out: State, control: Control, dt: float):
        """Finalize rigid body velocities and Dahl friction state after AVBD iterations (post-iteration phase).

        Updates rigid body velocities using BDF1 and updates Dahl hysteresis state for cable bending.
        """
        model = self.model

        # Early exit if no rigid bodies
        if model.body_count == 0:
            return

        if model.joint_dof_count > 0 and not self._differentiable_runtime_parameter_mode:
            self.joint_drive_tau.zero_()
            if model.joint_count > 0 and hasattr(self, "joint_constraint_start") and hasattr(self, "joint_penalty_k"):
                wp.launch(
                    kernel=compute_joint_drive_torque,
                    dim=model.joint_count,
                    inputs=[
                        dt,
                        model.joint_type,
                        model.joint_enabled,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_X_p,
                        model.joint_X_c,
                        model.joint_axis,
                        model.joint_qd_start,
                        self.joint_constraint_start,
                        self.joint_penalty_k,
                        state_out.body_q,
                        self.body_q_prev,
                        self.body_q_joint_rest,
                        model.joint_dof_dim,
                        self.joint_rest_angle,
                        model.joint_target_ke,
                        model.joint_target_kd,
                        control.joint_target_pos,
                        control.joint_target_vel,
                        model.joint_limit_lower,
                        model.joint_limit_upper,
                        model.joint_limit_ke,
                        model.joint_limit_kd,
                    ],
                    outputs=[self.joint_drive_tau],
                    device=self.device,
                )

        # Velocity update (BDF1) after all iterations - only when this solver
        # owns rigid AVBD iterations.
        if self._enable_internal_rigid_solve and not self._differentiable_runtime_parameter_mode:
            wp.launch(
                kernel=update_body_velocity,
                inputs=[
                    dt,
                    state_out.body_q,
                    model.body_com,
                ],
                outputs=[self.body_q_prev, state_out.body_qd],
                dim=model.body_count,
                device=self.device,
            )

        # Update Dahl hysteresis state after solver convergence (for next timestep's memory).
        # This is needed for cable plasticity even in external rigid solver mode.
        if (self.enable_dahl_friction or self.enable_yield_plasticity) and model.joint_count > 0:
            wp.launch(
                kernel=update_cable_yield_state,
                inputs=[
                    model.joint_type,
                    model.joint_parent,
                    model.joint_child,
                    model.joint_X_p,
                    model.joint_X_c,
                    state_out.body_q,
                    self.body_q_joint_rest,
                    self.joint_kappa_plastic_prev,
                    self.joint_yield_bend,
                    self.joint_yield_bend_bend1,
                    self.joint_yield_bend_bend2,
                    self.joint_plastic_flow_rate,
                    self.joint_yield_bend_hardening,
                    self.joint_yield_bend_hardening_bend1,
                    self.joint_yield_bend_hardening_bend2,
                    self.joint_bending_plastic_measure_prev,
                    self.joint_bending_plastic_measure_bend1_prev,
                    self.joint_bending_plastic_measure_bend2_prev,
                    self.joint_kappa_plastic_next,
                    self.joint_bending_plastic_measure_next,
                    self.joint_bending_plastic_measure_bend1_next,
                    self.joint_bending_plastic_measure_bend2_next,
                    self.joint_kappa_elastic_effective,
                ],
                dim=model.joint_count,
                device=self.device,
            )
            if not self._differentiable_runtime_parameter_mode:
                wp.launch(
                    kernel=update_cable_dahl_state,
                    inputs=[
                        model.joint_type,
                        model.joint_enabled,
                        self.joint_constraint_start,
                        self.joint_penalty_k_max,
                        self.joint_kappa_elastic_effective,
                        self.joint_dahl_eps_max,
                        self.joint_dahl_tau,
                        self.joint_sigma_prev,  # input/output
                        self.joint_kappa_prev,  # input/output
                        self.joint_dkappa_prev,  # input/output
                    ],
                    dim=model.joint_count,
                    device=self.device,
                )
            if not self._differentiable_runtime_parameter_mode:
                self._regularize_cable_plastic_curvature()
                wp.launch(
                    kernel=copy_vec3_array_kernel,
                    inputs=[self.joint_kappa_plastic_next],
                    outputs=[self.joint_kappa_plastic_prev],
                    dim=model.joint_count,
                    device=self.device,
                )
                wp.launch(
                    kernel=copy_float_array_kernel,
                    inputs=[self.joint_bending_plastic_measure_next],
                    outputs=[self.joint_bending_plastic_measure_prev],
                    dim=model.joint_count,
                    device=self.device,
                )
                wp.launch(
                    kernel=copy_float_array_kernel,
                    inputs=[self.joint_bending_plastic_measure_bend1_next],
                    outputs=[self.joint_bending_plastic_measure_bend1_prev],
                    dim=model.joint_count,
                    device=self.device,
                )
                wp.launch(
                    kernel=copy_float_array_kernel,
                    inputs=[self.joint_bending_plastic_measure_bend2_next],
                    outputs=[self.joint_bending_plastic_measure_bend2_prev],
                    dim=model.joint_count,
                    device=self.device,
                )

    def _collision_detection_penetration_free(self, current_state: State):
        # particle_displacements is based on pos_prev_collision_detection
        # so reset them every time we do collision detection
        self.pos_prev_collision_detection.assign(current_state.particle_q)
        self.particle_displacements.zero_()

        self.trimesh_collision_detector.refit(current_state.particle_q)
        self.trimesh_collision_detector.vertex_triangle_collision_detection(
            self.particle_self_contact_margin,
            min_query_radius=self.particle_rest_shape_contact_exclusion_radius,
            min_distance_filtering_ref_pos=self.particle_q_rest,
        )
        self.trimesh_collision_detector.edge_edge_collision_detection(
            self.particle_self_contact_margin,
            min_query_radius=self.particle_rest_shape_contact_exclusion_radius,
            min_distance_filtering_ref_pos=self.particle_q_rest,
        )

    def rebuild_bvh(self, state: State):
        """This function will rebuild the BVHs used for detecting self-contacts using the input `state`.

        When the simulated object deforms significantly, simply refitting the BVH can lead to deterioration of the BVH's
        quality. In these cases, rebuilding the entire tree is necessary to achieve better querying efficiency.

        Args:
            state (newton.State):  The state whose particle positions (:attr:`State.particle_q`) will be used for rebuilding the BVHs.
        """
        if self.particle_enable_self_contact:
            self.trimesh_collision_detector.rebuild(state.particle_q)
