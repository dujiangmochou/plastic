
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

###########################################################################
# Franka Rope Plasticity Demo
#
# Demonstrates a Franka robot picking up and placing a rope with permanent
# L-shaped deformation caused by plasticity at the 11th joint.
#
# Features:
# - 30-capsule rope using VBD (AVBD) cable joints
# - Yield surface plasticity for permanent L-shape deformation
# - The 11th joint (index 10) has a 90-degree bend around Z-axis
# - Robot picks up from the free end of the rope
# - Unified closed-loop coupling: VBD solves robot + rope together
#
# The simulation uses meter scale for consistency with the Franka URDF.
#
# Command: python -m newton.examples.cable.example_dual_franka_rope_bending
#
###########################################################################

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp

import newton
import newton.examples
import newton.utils
from newton import JointTargetMode, ModelBuilder, State, eval_fk, eval_ik
from newton.math import transform_twist
from newton.solvers import SolverVBD


@wp.kernel
def compute_ee_position_delta(
    body_q: wp.array(dtype=wp.transform),
    offset: wp.transform,
    body_id: int,
    target_pos: wp.vec3,
    ee_delta: wp.array(dtype=wp.vec3),
):
    tf = body_q[body_id] * offset
    pos = wp.transform_get_translation(tf)
    ee_delta[0] = target_pos - pos


@dataclass
class ArmSpec:
    articulation_id: int
    dof_start: int
    dof_count: int
    coord_start: int
    coord_count: int
    endeffector_id: int
    endeffector_offset: wp.transform
    key_pose_times: np.ndarray
    targets: np.ndarray
    ee_delta: wp.array


class Example:
    def __init__(self, viewer, args=None):
        # Simulation parameters (meter scale)
        self.add_rod = True
        self.add_robot = True
        self.sim_substeps = 10
        # Mixed rigid/rope mode is sensitive to stale contact/history data.
        # Keep this at 1 so contact geometry and AVBD warmstart state are refreshed
        # every substep.
        self.update_step_interval = 1
        self.iterations = 8
        self.fps = 30
        self.frame_dt = 1 / self.fps
        self.sim_dt = self.frame_dt / self.sim_substeps
        # Rope parameters (40 capsules, meter scale)
        self.num_segments = 40
        self.segment_length = 0.01
        self.rope_radius = 0.004
        self.rope_mass = 0.001
        self.rope_visual_color = (0.0, 0.0, 0.0)
        self.arm_joint_target_ke = 6000.0
        self.arm_joint_target_damping = 240.0
        self.gripper_joint_target_ke = 1800.0
        self.gripper_joint_target_damping = 90.0

        # Elasticity parameters
        self.stretch_stiffness = 1.0e1
        self.stretch_damping = 1.0e-2
        self.bend_stiffness = 0.05
        self.bend_damping = 1.0e-3

        # Plasticity parameters for L-shape at joint 10
        self.enable_plasticity = True
        self.plastic_joint_local_index = 10
        self.yield_bend = 0.5
        self.plastic_flow_rate = 1.0
        self.yield_bend_hardening = 0.0
        self.enable_plastic_regularization = True
        self.plastic_regularization_mode = "gaussian-profile"
        self.plastic_regularization_radius = 2
        self.plastic_regularization_sigma = 1.0
        self.plastic_regularization_strength = 0.5

        # Contact parameters
        self.rope_body_contact_margin = 0.003
        self.soft_contact_ke = 100
        self.soft_contact_kd = 2e-3
        self.robot_friction = 2.0
        self.finger_friction = 20.0
        self.table_friction = 0.5
        self.rope_friction = 3.0
        self.env_contact_ke = 2.0e4
        self.robot_contact_ke = 1.0e5
        self.finger_contact_ke = 6.0e5
        self.rope_contact_ke = 2.0e5
        self.rigid_contact_kd = 1.0e-2
        self.finger_contact_margin = 1.2e-3
        self.rope_contact_margin_extra = 1.0e-3
        self.add_ground = True

        self.scene = ModelBuilder(gravity=-9.81)
        self.viewer = viewer
        self.robot_body_count = 0
        self.robot_joint_coord_count = 0
        self.robot_articulation_indices_np = np.zeros(0, dtype=np.int32)
        self.robot_articulation_indices_wp = None
        self.arm_specs: list[ArmSpec] = []

        if self.add_robot:
            self.arm_layouts = [
                {
                    "name": "left",
                    "base_pos": wp.vec3(-0.7, -0.5, -0.1),
                    "base_quat": wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.0 * np.pi),
                },
                {
                    "name": "right",
                    "base_pos": wp.vec3(0.7, -0.5, -0.1),
                    "base_quat": wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), np.pi),
                },
            ]

            for arm_layout in self.arm_layouts:
                arm_spec = self._add_robot_world(self.scene, **arm_layout)
                self.arm_specs.append(arm_spec)

            self.robot_body_count = self.scene.body_count
            self.robot_joint_coord_count = self.scene.joint_coord_count
            self.robot_articulation_indices_np = np.asarray(
                [arm_spec.articulation_id for arm_spec in self.arm_specs], dtype=np.int32
            )

        # Register VBD custom joint attributes before authoring cable-specific
        # fields such as `yield_bend` in add_rod().
        if self.add_rod and self.enable_plasticity:
            SolverVBD.register_custom_attributes(self.scene)

        # Add table (meter scale)
        self.scene.add_shape_box(
            -1,
            wp.transform(
                wp.vec3(0.0, -0.5, 0.2),
                wp.quat_identity(),
            ),
            hx=0.15,
            hy=0.4,
            hz=0.1,
        )

        # Add rope using VBD
        if self.add_rod:
            self.create_rope(self.scene)

        self.scene.color()

        if self.add_ground:
            self.scene.add_ground_plane()

        # Finalize model
        self.model = self.scene.finalize(requires_grad=False)

        # Contact parameters
        self.model.soft_contact_ke = self.soft_contact_ke
        self.model.soft_contact_kd = self.soft_contact_kd
        self.model.soft_contact_mu = 0.5
        self.model.soft_contact_kf = 1.0e3
        self._configure_rigid_contact_materials()
        self.rope_shape_ids = np.zeros(0, dtype=np.int32)
        if self.add_rod and len(self.rope_bodies) > 0:
            shape_body = self.model.shape_body.numpy()
            rope_body_ids = np.asarray(self.rope_bodies, dtype=np.int32)
            self.rope_shape_ids = np.flatnonzero(np.isin(shape_body, rope_body_ids)).astype(np.int32, copy=False)

        if self.robot_articulation_indices_np.size > 0:
            self.robot_articulation_indices_wp = wp.array(
                self.robot_articulation_indices_np, dtype=wp.int32, device=self.model.device
            )

        self.state_0 = self.model.state()
        self.control = self.model.control()
        self.target_joint_pos = None
        self.target_joint_force = None
        self.joint_limit_lower_np = self.model.joint_limit_lower.numpy().copy()
        self.joint_limit_upper_np = self.model.joint_limit_upper.numpy().copy()

        # Materialize initial articulated poses into body_q/body_qd so the first
        # rendered frame reflects base transforms and initial joint coordinates.
        eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)

        # Explicit collision pipeline for rope-body contacts with custom margin
        self.collision_pipeline = newton.CollisionPipeline(
            self.model,
            soft_contact_margin=self.rope_body_contact_margin,
        )
        self.contacts = self.collision_pipeline.contacts()

        self.sim_time = 0.0
        self.graph = None
        self.enable_state_monitor = True
        self.monitor_step_index = 0
        self.monitor_path = "particle_state_log.txt"
        self.rope_body_mask = np.zeros(self.model.body_count, dtype=bool)
        self.rope_body_mask[np.asarray(self.rope_bodies, dtype=np.int32)] = True
        self.monitor_file = open(self.monitor_path, "w", encoding="utf-8", buffering=1)
        self.monitor_prev_linear_vel = None
        self.monitor_file.write(
            "# type,step,sim_time_s,substep,particle_local_id,body_id,px,py,pz,vx,vy,vz,wx,wy,wz,speed,accel,"
            "contacts,robot_rope_contacts,rope_rope_contacts,rope_env_contacts,max_body_contacts,"
            "overflow_body_count,max_contact_penalty_k,max_normal_force_n,max_tangential_force_n,"
            "max_robot_rope_normal_force_n,max_robot_rope_tangential_force_n\n"
        )

        if self.add_robot:
            self.target_joint_pos = wp.zeros_like(self.control.joint_target_pos)
            self.target_joint_force = wp.zeros_like(self.control.joint_f)
            self.control.joint_target_pos.assign(self.state_0.joint_q)
            self.control.joint_f.zero_()
            self.set_up_control()

        self.torque_monitor_file = None
        self.torque_monitor_step_index = 0
        self.torque_monitor_path = "robot_joint_torque_log.txt"
        if self.add_robot and len(self.arm_specs) >= 2:
            self.torque_monitor_file = open(self.torque_monitor_path, "w", encoding="utf-8", buffering=1)
            left_cols = ",".join(f"left_tau_{i}" for i in range(self.arm_specs[0].dof_count))
            right_cols = ",".join(f"right_tau_{i}" for i in range(self.arm_specs[1].dof_count))
            self.torque_monitor_file.write(
                f"# step,sim_time_s,substep,left_tau_l2,right_tau_l2,{left_cols},{right_cols}\n"
            )

        # Unified rigid+rope solve in one AVBD/VBD closed loop.
        self.rope_solver = SolverVBD(
            self.model,
            iterations=self.iterations,
            friction_epsilon=5.0e-4,
            integrate_with_external_rigid_solver=False,
            rigid_contact_k_start=1.8e5,
            rigid_avbd_beta=2.0e5,
            rigid_body_contact_buffer_size=1024,
            rigid_body_particle_contact_buffer_size=2048,
            rigid_enable_yield_plasticity=self.enable_plasticity,
            rigid_enable_plastic_regularization=self.enable_plasticity and self.enable_plastic_regularization,
            rigid_plastic_regularization_backend="warp",
            rigid_plastic_regularization_mode=self.plastic_regularization_mode,
            rigid_plastic_regularization_radius=self.plastic_regularization_radius,
            rigid_plastic_regularization_sigma=self.plastic_regularization_sigma,
            rigid_plastic_regularization_strength=self.plastic_regularization_strength,
            rigid_plastic_regularization_preserve_integral=True,
            rigid_plastic_regularization_active_region="increment-support",
            rigid_plastic_regularization_grouping="auto",
        )

        if self.enable_plasticity:
            self.configure_rope_plasticity()

        # Attach model to viewer
        self.viewer.set_model(self.model)
        if self.rope_shape_ids.size > 0:
            self.viewer.update_shape_colors(
                {int(shape_id): self.rope_visual_color for shape_id in self.rope_shape_ids.tolist()}
            )

        # CUDA graph capture
        if wp.get_device().is_cuda and not self.enable_state_monitor:
            self.capture()

    def create_rope(self, scene: ModelBuilder):
        """Create a rope using VBD (rigid bodies connected by cable joints)."""
        rope_length = self.num_segments * self.segment_length
        start_pos = wp.vec3(-0.2, -0.4, 0.304)
        direction = wp.vec3(1.0, 0.0, 0.0)

        points, quats = newton.utils.create_straight_cable_points_and_quaternions(
            start=start_pos,
            direction=direction,
            length=rope_length,
            num_segments=self.num_segments,
        )

        self.rope_bodies, self.rope_joints = scene.add_rod(
            positions=points,
            quaternions=quats,
            radius=self.rope_radius,
            cfg=None,
            stretch_stiffness=self.stretch_stiffness,
            stretch_damping=self.stretch_damping,
            bend_stiffness=self.bend_stiffness,
            bend_damping=self.bend_damping,
            label="rope",
            wrap_in_articulation=True,
        )

        rope_body_set = set(self.rope_bodies)
        rope_shape_ids = [shape_id for shape_id, body_id in enumerate(scene.shape_body) if body_id in rope_body_set]

        for i, shape_i in enumerate(rope_shape_ids):
            for shape_j in rope_shape_ids[i + 1 :]:
                scene.add_shape_collision_filter_pair(shape_i, shape_j)

        # Set body properties
        for body_id in self.rope_bodies:
            scene.body_mass[body_id] = self.rope_mass
            r = self.rope_radius
            L = self.segment_length
            I_xx = I_yy = self.rope_mass * (3.0 * r**2 + L**2) / 12.0
            I_zz = self.rope_mass * r**2 / 2.0
            scene.body_inertia[body_id] = wp.mat33(I_xx, 0.0, 0.0, 0.0, I_yy, 0.0, 0.0, 0.0, I_zz)

        print(f"Created rope with {len(self.rope_bodies)} bodies and {len(self.rope_joints)} joints")

    def configure_rope_plasticity(self):
        if not self.rope_joints:
            return
        if not (0 <= self.plastic_joint_local_index < len(self.rope_joints)):
            raise ValueError(
                f"plastic_joint_local_index {self.plastic_joint_local_index} out of range "
                f"[0, {len(self.rope_joints)})"
            )

        plastic_joint = int(self.rope_joints[self.plastic_joint_local_index])
        self.plastic_joint_index = plastic_joint
        self.rope_solver.set_cable_yield_plasticity_parameters({plastic_joint: self.yield_bend}, self.model)
        self.rope_solver.set_cable_plastic_flow_rate({plastic_joint: self.plastic_flow_rate}, self.model)
        self.rope_solver.set_cable_yield_bend_hardening({plastic_joint: self.yield_bend_hardening}, self.model)

    def _build_left_key_poses(self) -> np.ndarray:
        clamp_open = 0.08
        clamp_close = 0.00
        grasp_x = -0.18
        grasp_y = -0.40
        grasp_z = 0.30
        lift_z = 0.44
        return np.array(
            [
                [2.0, grasp_x, grasp_y, grasp_z + 0.15, clamp_open],
                [1.0, grasp_x, grasp_y, grasp_z , clamp_open],
                [1.2, grasp_x, grasp_y, grasp_z, clamp_close],
                [0.8, grasp_x, grasp_y, grasp_z, clamp_close],
                [2.0, grasp_x, grasp_y, lift_z, clamp_close],
                [2.0, grasp_x + 0.05, grasp_y, lift_z, clamp_close],
            ],
            dtype=np.float32,
        )

    def _build_right_key_poses(self) -> np.ndarray:
        clamp_open = 0.08
        clamp_close = 0.00
        grasp_x = 0.18
        grasp_y = -0.40
        grasp_z = 0.30
        lift_z = 0.44
        return np.array(
            [
                [2.0, grasp_x, grasp_y, grasp_z + 0.15, clamp_open],
                [1.0, grasp_x, grasp_y, grasp_z, clamp_open],
                [1.2, grasp_x, grasp_y, grasp_z, clamp_close],
                [0.8, grasp_x, grasp_y, grasp_z, clamp_close],
                [2.0, grasp_x, grasp_y, lift_z, clamp_close],
                [2.0, grasp_x - 0.05, grasp_y, lift_z, clamp_close],
            ],
            dtype=np.float32,
        )

    def _build_left_initial_joint_q(self) -> list[float]:
        return [0.0, -0.4, 0.0, -1.8, 0.0, 2.4, 0.75]

    def _build_right_initial_joint_q(self) -> list[float]:
        return [0.0, -0.4, 0.0, -1.8, 0.0, 2.4, 0.75]

    def _add_robot_world(
        self,
        scene: ModelBuilder,
        name: str,
        base_pos: wp.vec3,
        base_quat: wp.quat,
    ) -> ArmSpec:
        robot_builder = ModelBuilder()
        asset_path = newton.utils.download_asset("franka_emika_panda")

        if name == "left":
            initial_joint_q = self._build_left_initial_joint_q()
            key_poses = self._build_left_key_poses()
        elif name == "right":
            initial_joint_q = self._build_right_initial_joint_q()
            key_poses = self._build_right_key_poses()
        else:
            raise ValueError(f"Unsupported arm name: {name}")

        robot_builder.add_urdf(
            str(asset_path / "urdf" / "fr3_franka_hand.urdf"),
            xform=wp.transform(base_pos, base_quat),
            floating=False,
            scale=1.0,
            enable_self_collisions=False,
            collapse_fixed_joints=True,
            force_show_colliders=False,
        )
        robot_builder.joint_q[:7] = initial_joint_q
        if robot_builder.joint_coord_count > 8:
            robot_builder.joint_q[7] = 0.04
            robot_builder.joint_q[8] = 0.04

        robot_builder.joint_target_pos[: robot_builder.joint_coord_count] = robot_builder.joint_q[
            : robot_builder.joint_coord_count
        ]
        for dof_idx in range(robot_builder.joint_dof_count):
            is_gripper = dof_idx >= 7
            # Featherstone uses `kd` directly as damping; VBD uses Rayleigh form `D = kd * ke`.
            # Map legacy Featherstone-like gains to VBD-compatible kd to avoid over-damped instability.
            target_ke = self.gripper_joint_target_ke if is_gripper else self.arm_joint_target_ke
            target_kd_featherstone = (
                self.gripper_joint_target_damping if is_gripper else self.arm_joint_target_damping
            )
            target_kd_vbd = target_kd_featherstone / max(target_ke, 1.0e-6)
            robot_builder.joint_target_ke[dof_idx] = target_ke
            robot_builder.joint_target_kd[dof_idx] = target_kd_vbd
            # VBD treats limit_kd as Rayleigh coefficient as well; keep it small for stability.
            if dof_idx < len(robot_builder.joint_limit_kd):
                robot_builder.joint_limit_kd[dof_idx] = min(float(robot_builder.joint_limit_kd[dof_idx]), 1.0e-3)
            robot_builder.joint_target_mode[dof_idx] = int(JointTargetMode.POSITION)

        ee_local_id = robot_builder.body_count - 3
        body_start = scene.body_count
        dof_start = scene.joint_dof_count
        coord_start = scene.joint_coord_count
        articulation_start = scene.articulation_count

        # Keep both robots in the same physics world so visual pose matches
        # contact geometry with the rope/table.
        scene.add_builder(robot_builder, label_prefix=f"{name}_arm")

        dof_count = robot_builder.joint_dof_count
        coord_count = robot_builder.joint_coord_count
        ee_global_id = body_start + ee_local_id

        return ArmSpec(
            articulation_id=articulation_start,
            dof_start=dof_start,
            dof_count=dof_count,
            coord_start=coord_start,
            coord_count=coord_count,
            endeffector_id=ee_global_id,
            endeffector_offset=wp.transform(wp.vec3(0.0, 0.0, 0.22), wp.quat_identity()),
            key_pose_times=np.cumsum(key_poses[:, 0]),
            targets=key_poses[:, 1:],
            ee_delta=wp.empty(1, dtype=wp.vec3),
        )

    def _configure_rigid_contact_materials(self):
        """Configure per-shape rigid contact material parameters for grasping."""
        shape_body = self.model.shape_body.numpy()
        shape_mu = self.model.shape_material_mu.numpy()
        shape_ke = self.model.shape_material_ke.numpy()
        shape_kd = self.model.shape_material_kd.numpy()
        shape_kf = self.model.shape_material_kf.numpy()
        shape_margin = self.model.shape_margin.numpy()
        shape_gap = self.model.shape_gap.numpy()

        robot_shape_mask = (shape_body >= 0) & (shape_body < self.robot_body_count)
        rope_body_ids = np.asarray(self.rope_bodies, dtype=np.int32) if self.add_rod else np.zeros(0, dtype=np.int32)
        rope_shape_mask = np.isin(shape_body, rope_body_ids)
        static_shape_mask = shape_body < 0

        finger_shape_mask = np.zeros_like(robot_shape_mask)
        if self.add_robot and self.robot_body_count > 0:
            finger_body_ids = np.asarray(
                [
                    body_id
                    for body_id, body_label in enumerate(self.model.body_label[: self.robot_body_count])
                    if body_label.endswith("leftfinger") or body_label.endswith("rightfinger")
                ],
                dtype=np.int32,
            )
            if finger_body_ids.size > 0:
                finger_shape_mask = np.isin(shape_body, finger_body_ids)

        # Baseline environment contact.
        shape_mu.fill(self.table_friction)
        shape_ke.fill(self.env_contact_ke)
        shape_kd.fill(self.rigid_contact_kd)
        shape_kf.fill(1.0e3)
        shape_margin.fill(0.0)

        # Robot links and rope.
        shape_mu[robot_shape_mask] = self.robot_friction
        shape_ke[robot_shape_mask] = self.robot_contact_ke

        shape_mu[rope_shape_mask] = self.rope_friction
        shape_ke[rope_shape_mask] = self.rope_contact_ke
        shape_margin[rope_shape_mask] = self.rope_contact_margin_extra

        # Finger pads: highest friction/stiffness + extra contact shell.
        shape_mu[finger_shape_mask] = self.finger_friction
        shape_ke[finger_shape_mask] = self.finger_contact_ke
        shape_margin[finger_shape_mask] = self.finger_contact_margin

        # Keep narrow-phase candidate distance tight around interacting geometry.
        interaction_mask = robot_shape_mask | rope_shape_mask
        shape_gap[interaction_mask] = self.rope_body_contact_margin
        shape_gap[static_shape_mask] = np.maximum(shape_gap[static_shape_mask], self.rope_body_contact_margin)

        self.model.shape_material_mu.assign(shape_mu)
        self.model.shape_material_ke.assign(shape_ke)
        self.model.shape_material_kd.assign(shape_kd)
        self.model.shape_material_kf.assign(shape_kf)
        self.model.shape_margin.assign(shape_margin)
        self.model.shape_gap.assign(shape_gap)

    def set_up_control(self):
        out_dim = 6
        in_dim = self.model.joint_dof_count

        def onehot(i, out_dim):
            x = np.zeros(out_dim, dtype=np.float32)
            x[i] = 1.0
            return wp.array(x, dtype=float)

        self.Jacobian_one_hots = [onehot(i, out_dim) for i in range(out_dim)]

        @wp.kernel
        def compute_body_out(
            body_qd: wp.array(dtype=wp.spatial_vector),
            body_id: int,
            body_offset: wp.transform,
            body_out: wp.array(dtype=float),
        ):
            mv = transform_twist(body_offset, body_qd[body_id])
            for i in range(6):
                body_out[i] = mv[i]

        self.compute_body_out_kernel = compute_body_out
        self.temp_state_for_jacobian = self.model.state(requires_grad=True)

        self.body_out = wp.empty(out_dim, dtype=float, requires_grad=True)

        self.J_flat = wp.empty(out_dim * in_dim, dtype=float)
        self.initial_pose = self.model.joint_q.numpy()[: self.robot_joint_coord_count].copy()
        # Damped-Jacobian update used to produce per-frame PD position targets.
        self.ik_target_pos_gain = 0.34
        self.max_ik_step = 0.070
        # Keep enough authority in grasp transport to avoid post-grasp stalling.
        self.ik_target_pos_gain_grasp = 0.42
        self.max_ik_step_grasp = 0.100
        # Additional gripper feedforward force to accelerate closing under load.
        self.gripper_close_threshold = 0.02
        self.gripper_force_gain = 45.0
        self.gripper_force_limit = 12.0
        self.gripper_force_deadband = 0.0035

    def _sync_robot_joint_state_from_bodies(self, state: State):
        if not self.add_robot or self.robot_articulation_indices_wp is None:
            return
        eval_ik(
            self.model,
            state,
            state.joint_q,
            state.joint_qd,
            indices=self.robot_articulation_indices_wp,
        )

    def capture(self):
        if self.enable_state_monitor:
            self.graph = None
            return
        with wp.ScopedCapture() as capture:
            self.simulate()
        self.graph = capture.graph

    def compute_body_jacobian(
        self,
        joint_q: wp.array,
        joint_qd: wp.array,
        body_id: int,
        offset: wp.transform,
    ) -> np.ndarray:
        joint_q.requires_grad = True
        joint_qd.requires_grad = True

        in_dim = self.model.joint_dof_count
        out_dim = 3

        tape = wp.Tape()
        with tape:
            eval_fk(self.model, joint_q, joint_qd, self.temp_state_for_jacobian)
            wp.launch(
                self.compute_body_out_kernel,
                1,
                inputs=[self.temp_state_for_jacobian.body_qd, body_id, offset],
                outputs=[self.body_out],
            )

        for i in range(out_dim):
            tape.backward(grads={self.body_out: self.Jacobian_one_hots[i]})
            wp.copy(self.J_flat[i * in_dim : (i + 1) * in_dim], joint_qd.grad)
            tape.zero()

        jacobian = self.J_flat.numpy().reshape(6, in_dim)
        return jacobian[:3, :].astype(np.float32, copy=True)

    def _compute_arm_joint_target_pos(
        self,
        arm: ArmSpec,
        state_in: State,
        out_target_pos: np.ndarray,
        out_target_force: np.ndarray,
    ):
        if self.sim_time >= arm.key_pose_times[-1]:
            target = arm.targets[-1].astype(np.float32, copy=False)
            interval = len(arm.targets) - 1
        else:
            interval = int(np.searchsorted(arm.key_pose_times, self.sim_time, side="left"))
            seg_end = float(arm.key_pose_times[interval])
            seg_start = float(arm.key_pose_times[interval - 1]) if interval > 0 else 0.0
            seg_denom = max(seg_end - seg_start, 1.0e-6)
            alpha = np.clip((self.sim_time - seg_start) / seg_denom, 0.0, 1.0)
            seg_start_target = arm.targets[interval - 1] if interval > 0 else arm.targets[interval]
            seg_end_target = arm.targets[interval]
            target = ((1.0 - alpha) * seg_start_target + alpha * seg_end_target).astype(np.float32, copy=False)

        target_pos = wp.vec3(float(target[0]), float(target[1]), float(target[2]))
        gripper_target = float(target[3])

        wp.launch(
            compute_ee_position_delta,
            dim=1,
            inputs=[state_in.body_q, arm.endeffector_offset, arm.endeffector_id, target_pos],
            outputs=[arm.ee_delta],
        )

        jacobian_full = self.compute_body_jacobian(
            state_in.joint_q,
            state_in.joint_qd,
            arm.endeffector_id,
            arm.endeffector_offset,
        )

        dof_slice = slice(arm.dof_start, arm.dof_start + arm.dof_count)
        coord_slice = slice(arm.coord_start, arm.coord_start + arm.coord_count)
        jacobian = jacobian_full[:, dof_slice]
        delta_target = arm.ee_delta.numpy()[0]

        damping = 0.045
        j_t = jacobian.T
        jj_t = jacobian @ j_t + damping * np.eye(3, dtype=np.float32)
        j_inv = j_t @ np.linalg.inv(jj_t)

        q_all = state_in.joint_q.numpy()
        q = q_all[coord_slice]
        delta_q = j_inv @ delta_target

        identity = np.eye(arm.dof_count, dtype=np.float32)
        null_proj = identity - j_inv @ jacobian
        if arm.dof_count == arm.coord_count:
            q_init = self.initial_pose[coord_slice]
            # Keep mild posture regularization without overpowering Cartesian tracking.
            delta_q += null_proj @ (0.08 * (q_init - q))

        in_grasp_transport = interval >= 2 and gripper_target <= self.gripper_close_threshold
        ik_gain = self.ik_target_pos_gain_grasp if in_grasp_transport else self.ik_target_pos_gain
        ik_step_limit = self.max_ik_step_grasp if in_grasp_transport else self.max_ik_step

        delta_q = np.clip(delta_q, -ik_step_limit, ik_step_limit)
        q_target = q + ik_gain * delta_q
        q_target[-2] = gripper_target * 0.5
        q_target[-1] = gripper_target * 0.5

        q_lower = self.joint_limit_lower_np[coord_slice]
        q_upper = self.joint_limit_upper_np[coord_slice]
        finite_limits = np.isfinite(q_lower) & np.isfinite(q_upper) & (q_upper > q_lower)
        q_target[finite_limits] = np.clip(q_target[finite_limits], q_lower[finite_limits], q_upper[finite_limits])
        out_target_pos[coord_slice] = q_target

        # Feedforward closing effort for gripper DOFs while grasping/lifting.
        out_target_force[dof_slice.stop - 2 : dof_slice.stop] = 0.0
        if gripper_target <= self.gripper_close_threshold:
            grip_err = np.array(
                [q_target[-2] - q[-2], q_target[-1] - q[-1]],
                dtype=np.float32,
            )
            # Ignore tiny error around contact equilibrium.
            grip_err[np.abs(grip_err) < self.gripper_force_deadband] = 0.0
            grip_force = np.clip(
                self.gripper_force_gain * grip_err,
                -self.gripper_force_limit,
                self.gripper_force_limit,
            )
            out_target_force[dof_slice.stop - 2 : dof_slice.stop] = grip_force

    def generate_control_joint_targets(
        self,
        state_in: State,
    ):
        target_joint_pos = state_in.joint_q.numpy().astype(np.float32, copy=True)
        target_joint_force = np.zeros(self.model.joint_dof_count, dtype=np.float32)

        if len(self.arm_specs) >= 1:
            self._compute_arm_joint_target_pos(
                self.arm_specs[0],
                state_in,
                target_joint_pos,
                target_joint_force,
            )

        if len(self.arm_specs) >= 2:
            self._compute_arm_joint_target_pos(
                self.arm_specs[1],
                state_in,
                target_joint_pos,
                target_joint_force,
            )

        self.target_joint_pos.assign(target_joint_pos)
        self.control.joint_target_pos.assign(self.target_joint_pos)
        if self.target_joint_force is not None:
            self.target_joint_force.assign(target_joint_force)
            self.control.joint_f.assign(self.target_joint_force)

    def step(self):
        if self.add_robot:
            self._sync_robot_joint_state_from_bodies(self.state_0)
            self.generate_control_joint_targets(self.state_0)
        if self.graph is not None:
            wp.capture_launch(self.graph)
        else:
            self.simulate()

    def simulate(self):
        for substep in range(self.sim_substeps):
            self.state_0.clear_forces()

            # apply forces to the model for picking, wind, etc
            self.viewer.apply_forces(self.state_0)

            # Refresh rigid history (used by AVBD friction/plasticity terms) and
            # contact manifold on a configurable cadence to avoid stale-history spikes.
            update_step_history = (substep % self.update_step_interval) == 0
            if update_step_history:
                self.collision_pipeline.collide(self.state_0, self.contacts)

            if self.add_rod:
                self.rope_solver.set_rigid_history_update(update_step_history)
                # Single-state unified solve: update state_0 in-place.
                self.rope_solver.step(self.state_0, self.state_0, self.control, self.contacts, self.sim_dt)
                self._sync_robot_joint_state_from_bodies(self.state_0)
                self.log_robot_joint_torque(substep)
                self.log_rope_particle_state(self.state_0, substep)

            self.sim_time += self.sim_dt

    def log_robot_joint_torque(self, substep: int):
        if self.torque_monitor_file is None or not self.add_robot or len(self.arm_specs) < 2:
            return
        if not hasattr(self.rope_solver, "joint_drive_tau"):
            return

        tau_all = self.rope_solver.joint_drive_tau.numpy()

        left_arm = self.arm_specs[0]
        right_arm = self.arm_specs[1]
        left_slice = slice(left_arm.dof_start, left_arm.dof_start + left_arm.dof_count)
        right_slice = slice(right_arm.dof_start, right_arm.dof_start + right_arm.dof_count)

        left_tau = tau_all[left_slice].astype(np.float32, copy=True)
        right_tau = tau_all[right_slice].astype(np.float32, copy=True)
        left_tau_l2 = float(np.linalg.norm(left_tau))
        right_tau_l2 = float(np.linalg.norm(right_tau))

        left_cols = ",".join(f"{float(v):.9f}" for v in left_tau.tolist())
        right_cols = ",".join(f"{float(v):.9f}" for v in right_tau.tolist())
        self.torque_monitor_file.write(
            f"{self.torque_monitor_step_index},{self.sim_time:.9f},{substep},"
            f"{left_tau_l2:.9f},{right_tau_l2:.9f},{left_cols},{right_cols}\n"
        )
        self.torque_monitor_step_index += 1

    def log_rope_particle_state(self, state: State, substep: int):
        """Log rope segment positions and velocities to a text file for spike diagnosis."""
        if self.monitor_file is None or not self.add_rod:
            return

        body_q_np = state.body_q.numpy()
        body_qd_np = state.body_qd.numpy()
        rope_body_ids = np.asarray(self.rope_bodies, dtype=np.int32)

        rope_pos = body_q_np[rope_body_ids, :3]
        rope_ang_vel = body_qd_np[rope_body_ids, :3]
        rope_lin_vel = body_qd_np[rope_body_ids, 3:6]
        rope_speed = np.linalg.norm(rope_lin_vel, axis=1)

        if self.monitor_prev_linear_vel is None:
            rope_accel = np.zeros_like(rope_lin_vel)
        else:
            rope_accel = (rope_lin_vel - self.monitor_prev_linear_vel) / self.sim_dt
        self.monitor_prev_linear_vel = rope_lin_vel.copy()
        rope_accel_norm = np.linalg.norm(rope_accel, axis=1)

        contact_count = 0
        robot_rope_contacts = 0
        rope_rope_contacts = 0
        rope_env_contacts = 0
        robot_rope_mask = np.zeros(0, dtype=bool)
        if self.contacts is not None and self.contacts.rigid_contact_count is not None:
            contact_count = int(self.contacts.rigid_contact_count.numpy()[0])
            if contact_count > 0:
                shape0 = self.contacts.rigid_contact_shape0.numpy()[:contact_count]
                shape1 = self.contacts.rigid_contact_shape1.numpy()[:contact_count]
                shape_body = self.model.shape_body.numpy()
                body0 = shape_body[shape0]
                body1 = shape_body[shape1]

                b0_valid = body0 >= 0
                b1_valid = body1 >= 0
                b0_rope = np.zeros(contact_count, dtype=bool)
                b1_rope = np.zeros(contact_count, dtype=bool)
                b0_robot = np.zeros(contact_count, dtype=bool)
                b1_robot = np.zeros(contact_count, dtype=bool)
                b0_rope[b0_valid] = self.rope_body_mask[body0[b0_valid]]
                b1_rope[b1_valid] = self.rope_body_mask[body1[b1_valid]]
                if self.robot_body_count > 0:
                    b0_robot = b0_valid & (body0 < self.robot_body_count)
                    b1_robot = b1_valid & (body1 < self.robot_body_count)

                robot_rope_mask = (b0_robot & b1_rope) | (b1_robot & b0_rope)
                robot_rope_contacts = int(np.count_nonzero(robot_rope_mask))
                rope_rope_contacts = int(np.count_nonzero(b0_rope & b1_rope))
                rope_env_contacts = int(np.count_nonzero((b0_rope & ~b1_valid) | (b1_rope & ~b0_valid)))

        max_body_contacts = 0
        overflow_body_count = 0
        max_contact_penalty_k = 0.0
        if getattr(self.rope_solver, "body_body_contact_counts", None) is not None:
            body_contact_counts = self.rope_solver.body_body_contact_counts.numpy()
            max_body_contacts = int(np.max(body_contact_counts))
            contact_capacity = int(self.rope_solver.body_body_contact_buffer_pre_alloc)
            overflow_body_count = int(np.count_nonzero(body_contact_counts > contact_capacity))

        if contact_count > 0 and getattr(self.rope_solver, "body_body_contact_penalty_k", None) is not None:
            contact_penalty = self.rope_solver.body_body_contact_penalty_k.numpy()[:contact_count]
            max_contact_penalty_k = float(np.max(contact_penalty))

        max_normal_force = 0.0
        max_tangential_force = 0.0
        max_robot_rope_normal_force = 0.0
        max_robot_rope_tangential_force = 0.0
        if contact_count > 0:
            self.rope_solver.collect_rigid_contact_forces(state, self.contacts, self.sim_dt)
            contact_force = self.contacts.rigid_contact_force.numpy()[:contact_count]
            contact_normal = self.contacts.rigid_contact_normal.numpy()[:contact_count]

            contact_normal_norm = np.linalg.norm(contact_normal, axis=1, keepdims=True)
            contact_normal_unit = contact_normal / np.maximum(contact_normal_norm, 1.0e-12)
            normal_force = np.sum(contact_force * contact_normal_unit, axis=1)
            tangential_force = contact_force - normal_force[:, None] * contact_normal_unit
            normal_force_abs = np.abs(normal_force)
            tangential_force_norm = np.linalg.norm(tangential_force, axis=1)

            max_normal_force = float(np.max(normal_force_abs))
            max_tangential_force = float(np.max(tangential_force_norm))

            if robot_rope_mask.size == contact_count and np.any(robot_rope_mask):
                max_robot_rope_normal_force = float(np.max(normal_force_abs[robot_rope_mask]))
                max_robot_rope_tangential_force = float(np.max(tangential_force_norm[robot_rope_mask]))

        max_speed_idx = int(np.argmax(rope_speed))
        max_accel_idx = int(np.argmax(rope_accel_norm))
        self.monitor_file.write(
            "SUMMARY,"
            f"{self.monitor_step_index},"
            f"{self.sim_time:.9f},"
            f"{substep},"
            f"{max_speed_idx},"
            f"{int(rope_body_ids[max_speed_idx])},"
            "0,0,0,0,0,0,0,0,0,"
            f"{float(rope_speed[max_speed_idx]):.9f},"
            f"{float(rope_accel_norm[max_accel_idx]):.9f},"
            f"{contact_count},"
            f"{robot_rope_contacts},"
            f"{rope_rope_contacts},"
            f"{rope_env_contacts},"
            f"{max_body_contacts},"
            f"{overflow_body_count},"
            f"{max_contact_penalty_k:.9f},"
            f"{max_normal_force:.9f},"
            f"{max_tangential_force:.9f},"
            f"{max_robot_rope_normal_force:.9f},"
            f"{max_robot_rope_tangential_force:.9f}\n"
        )

        for local_idx, body_id in enumerate(rope_body_ids):
            pos = rope_pos[local_idx]
            lin_vel = rope_lin_vel[local_idx]
            ang_vel = rope_ang_vel[local_idx]
            self.monitor_file.write(
                "PARTICLE,"
                f"{self.monitor_step_index},"
                f"{self.sim_time:.9f},"
                f"{substep},"
                f"{local_idx},"
                f"{int(body_id)},"
                f"{float(pos[0]):.9f},"
                f"{float(pos[1]):.9f},"
                f"{float(pos[2]):.9f},"
                f"{float(lin_vel[0]):.9f},"
                f"{float(lin_vel[1]):.9f},"
                f"{float(lin_vel[2]):.9f},"
                f"{float(ang_vel[0]):.9f},"
                f"{float(ang_vel[1]):.9f},"
                f"{float(ang_vel[2]):.9f},"
                f"{float(rope_speed[local_idx]):.9f},"
                f"{float(rope_accel_norm[local_idx]):.9f},"
                f"{contact_count},"
                f"{robot_rope_contacts},"
                f"{rope_rope_contacts},"
                f"{rope_env_contacts},"
                f"{max_body_contacts},"
                f"{overflow_body_count},"
                f"{max_contact_penalty_k:.9f},"
                f"{max_normal_force:.9f},"
                f"{max_tangential_force:.9f},"
                f"{max_robot_rope_normal_force:.9f},"
                f"{max_robot_rope_tangential_force:.9f}\n"
            )

        self.monitor_step_index += 1

    def render(self):
        if self.viewer is None:
            return

        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()


if __name__ == "__main__":
    # Run with the Newton example harness
    viewer, args = newton.examples.init()
    example = Example(viewer, args)
    newton.examples.run(example, args)
