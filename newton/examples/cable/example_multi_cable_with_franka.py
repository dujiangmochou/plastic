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
# - Hybrid solver coupling: Featherstone for robot, VBD for rope
#
# The simulation uses meter scale for consistency with the Franka URDF.
#
# Command: python -m newton.examples.cable.example_multi_cable_with_franka
#
###########################################################################

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp

import newton
import newton.examples
import newton.utils
from newton import ModelBuilder, State, eval_fk
from newton.math import transform_twist
from newton.solvers import SolverFeatherstone, SolverVBD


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
        self.iterations = 12
        self.fps = 30
        self.frame_dt = 1 / self.fps
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0

        # Rope parameters (30 capsules, meter scale)
        self.num_segments = 30
        self.segment_length = 0.01
        self.rope_radius = 0.004
        self.additional_rope_count = 29
        self.total_rope_count = 1 + self.additional_rope_count
        self.rope_spawn_rng = np.random.default_rng()
        self.rope_pile_layers = 4
        self.rope_pile_xy_std = 0.05
        self.rope_pile_layer_gap = 4.0 * self.rope_radius
        self.rope_pile_spawn_height = 0.1

        # Table geometry [m]
        self.table_center_x = 0.0
        self.table_center_y = -0.5
        self.table_center_z = 0.2
        self.table_half_x = 0.4
        self.table_half_y = 0.4
        self.table_half_z = 0.1

        # Elasticity parameters
        self.stretch_stiffness = 1.0e6
        self.stretch_damping = 5.0e-2
        self.bend_stiffness = 0.5
        self.bend_damping = 5.0e-3

        # Plasticity parameters for L-shape at joint 10
        self.enable_plasticity = True
        self.yield_bend = 0.5

        # Contact parameters
        # Align rigid contact gap/envelope strategy with example_cable_pile.
        self.contact_gap = 0.05
        self.soft_contact_ke = 100
        self.soft_contact_kd = 2e-3
        self.robot_friction = 2.0
        self.finger_friction = 20.0
        self.table_friction = 0.5
        self.rope_friction = 3.0
        self.env_contact_ke = 8.0e3
        self.robot_contact_ke = 1.0e5
        self.finger_contact_ke = 2.0e6
        self.rope_contact_ke = 6.0e4
        self.rigid_contact_kd = 5.0e-2
        self.add_ground = True
        # Keep friction regularization aligned with example_cable_pile for
        # stable dense rope-ground contact in stacked configurations.
        self.vbd_friction_epsilon = 0.1

        self.scene = ModelBuilder(gravity=-9.81)
        self.scene.rigid_gap = self.contact_gap
        self.viewer = viewer
        self.args = args
        self.robot_body_count = 0
        self.robot_joint_count = 0
        self.robot_joint_coord_count = 0
        self.robot_joint_dof_count = 0
        self.robot_articulation_count = 0
        self.arm_specs: list[ArmSpec] = []

        if self.add_robot:
            self.arm_layouts = [
                {
                    "name": "left",
                    "base_pos": wp.vec3(-0.7, -0.5, -0.1),
                    "base_quat": wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0),  0.0 * np.pi ),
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
            self.robot_joint_count = self.scene.joint_count
            self.robot_joint_coord_count = self.scene.joint_coord_count
            self.robot_joint_dof_count = self.scene.joint_dof_count
            self.robot_articulation_count = self.scene.articulation_count

        # Register VBD custom joint attributes before authoring cable-specific
        # fields such as `yield_bend` in add_rod().
        if self.add_rod and self.enable_plasticity:
            SolverVBD.register_custom_attributes(self.scene)

        # Add table (meter scale)
        self.scene.add_shape_box(
            -1,
            wp.transform(
                wp.vec3(self.table_center_x, self.table_center_y, self.table_center_z),
                wp.quat_identity(),
            ),
            hx=self.table_half_x,
            hy=self.table_half_y,
            hz=self.table_half_z,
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
        self.model.soft_contact_radius = 0.002
        self.model.soft_contact_margin = self.contact_gap
        self._configure_rigid_contact_materials()

        # Cache full model dimensions; robot solve temporarily narrows these ranges
        # to the robot articulation so Featherstone never sees CABLE joints.
        self.full_body_count = self.model.body_count
        self.full_joint_count = self.model.joint_count
        self.full_joint_coord_count = self.model.joint_coord_count
        self.full_joint_dof_count = self.model.joint_dof_count
        self.full_articulation_count = self.model.articulation_count
        # With cable_pile-style gap envelopes the narrow phase can produce many
        # more candidate contacts; reserve extra pair capacity up front.
        self.model.shape_contact_pair_count = int(self.model.shape_contact_pair_count * 3)
        self.full_shape_contact_pair_count = self.model.shape_contact_pair_count

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.target_joint_qd = None

        # Materialize initial articulated poses into body_q/body_qd so the first
        # rendered frame reflects base transforms and initial joint coordinates.
        eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        self.state_1.body_q.assign(self.state_0.body_q)
        self.state_1.body_qd.assign(self.state_0.body_qd)
        self.state_1.joint_q.assign(self.state_0.joint_q)
        self.state_1.joint_qd.assign(self.state_0.joint_qd)

        # Explicit collision pipeline for rope-body contacts with custom margin.
        # Cable-pile-style envelopes increase candidate contacts significantly,
        # so allocate a larger rigid contact buffer up front.
        self.rigid_contact_capacity = max(250_000, int(self.model.rigid_contact_max * 3))
        self.collision_pipeline = newton.CollisionPipeline(
            self.model,
            rigid_contact_max=self.rigid_contact_capacity,
            soft_contact_margin=self.contact_gap,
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

        self.robot_solver = None

        if self.add_robot:
            # Single-model dual-solver setup: Featherstone drives the robot
            # articulation directly on the coupled model.
            self.target_joint_qd = wp.zeros_like(self.state_0.joint_qd)
            self.robot_solver = SolverFeatherstone(self.model, update_mass_matrix_interval=self.sim_substeps)
            self.set_up_control()

        if self.add_robot and self.robot_body_count > 0:
            # Robot pose comes from Featherstone; keep robot bodies kinematic in VBD.
            body_flags = self.model.body_flags.numpy()
            body_flags[: self.robot_body_count] = body_flags[: self.robot_body_count] | int(newton.BodyFlags.KINEMATIC)
            self.model.body_flags.assign(body_flags)

        # Gravity arrays for switching between robot-only and rope-coupled passes.
        # gravity arrays for swapping during simulation
        self.gravity_zero = wp.zeros(1, dtype=wp.vec3)
        # gravity in m/s² (meter scale)
        self.gravity_earth = wp.array(wp.vec3(0.0, 0.0, -9.81), dtype=wp.vec3)

        # Create VBD solver for rope cable dynamics (robot bodies are kinematic)
        self.rope_solver = SolverVBD(
            self.model,
            iterations=self.iterations,
            friction_epsilon=self.vbd_friction_epsilon,
            integrate_with_external_rigid_solver=True,
            rigid_contact_k_start=8.0e4,
            rigid_avbd_beta=3.0e5,
            rigid_body_contact_buffer_size=1024,
            rigid_body_particle_contact_buffer_size=2048,
            rigid_enable_yield_plasticity=self.enable_plasticity,
        )

        # Set yield threshold
        if self.enable_plasticity:
            self.rope_solver.set_cable_yield_plasticity_parameters(self.yield_bend, self.model)

        # Apply initial plastic deformation to create L-shape at joint 10
        # self.apply_initial_plastic_bend()

        # Attach model to viewer
        self.viewer.set_model(self.model)

        # CUDA graph capture
        if wp.get_device().is_cuda and not self.enable_state_monitor:
            self.capture()

    def create_rope(self, scene: ModelBuilder):
        """Create a rope using VBD (rigid bodies connected by cable joints)."""
        rope_length = self.num_segments * self.segment_length
        table_top_z = self.table_center_z + self.table_half_z
        rope_spawn_margin = max(4.0 * self.rope_radius, 0.01)

        all_rope_bodies: list[int] = []
        all_rope_joints: list[int] = []

        for rope_idx in range(self.total_rope_count):
            theta = float(self.rope_spawn_rng.uniform(0.0, 2.0 * np.pi))
            dir_xy = np.array([np.cos(theta), np.sin(theta)], dtype=np.float32)
            half_extent = 0.5 * rope_length * np.abs(dir_xy)

            x_room = self.table_half_x - float(half_extent[0]) - rope_spawn_margin
            y_room = self.table_half_y - float(half_extent[1]) - rope_spawn_margin
            if x_room <= 0.0 or y_room <= 0.0:
                raise ValueError("Rope length is too large for random spawn inside table bounds.")

            # Random-overlap pile near table center: small XY spread + layered Z offsets.
            center_x = float(
                np.clip(
                    self.table_center_x + self.rope_spawn_rng.normal(0.0, self.rope_pile_xy_std),
                    self.table_center_x - x_room,
                    self.table_center_x + x_room,
                )
            )
            center_y = float(
                np.clip(
                    self.table_center_y + self.rope_spawn_rng.normal(0.0, self.rope_pile_xy_std),
                    self.table_center_y - y_room,
                    self.table_center_y + y_room,
                )
            )
            layer_idx = rope_idx % max(1, self.rope_pile_layers)
            z_jitter = float(self.rope_spawn_rng.uniform(-0.1, 0.1) * self.rope_pile_layer_gap)
            center_z = table_top_z + self.rope_pile_spawn_height + layer_idx * self.rope_pile_layer_gap + z_jitter

            start_pos = wp.vec3(
                center_x - 0.5 * rope_length * float(dir_xy[0]),
                center_y - 0.5 * rope_length * float(dir_xy[1]),
                center_z - 0.05,
            )
            direction = wp.vec3(float(dir_xy[0]), float(dir_xy[1]), 0.0)

            points, quats = newton.utils.create_straight_cable_points_and_quaternions(
                start=start_pos,
                direction=direction,
                length=rope_length,
                num_segments=self.num_segments,
            )

            # Create rope with per-joint plasticity at joint 10 (between bodies 10 and 11)
            # yield_bend_per_joint uses local joint indexing (0-based)
            if self.enable_plasticity:
                # Set high yield threshold (infinite) for all joints, then override for joint 10.
                rope_bodies, rope_joints = scene.add_rod(
                    positions=points,
                    quaternions=quats,
                    radius=self.rope_radius,
                    cfg=None,
                    stretch_stiffness=self.stretch_stiffness,
                    stretch_damping=self.stretch_damping,
                    bend_stiffness=self.bend_stiffness,
                    bend_damping=self.bend_damping,
                    yield_bend=0.0 if self.enable_plasticity else None,  # 0.0 = infinite threshold (no plasticity)
                    yield_bend_per_joint={10: self.yield_bend} if self.enable_plasticity else None,
                    label=f"rope_{rope_idx}",
                    wrap_in_articulation=True,
                )
            else:
                rope_bodies, rope_joints = scene.add_rod(
                    positions=points,
                    quaternions=quats,
                    radius=self.rope_radius,
                    cfg=None,
                    stretch_stiffness=self.stretch_stiffness,
                    stretch_damping=self.stretch_damping,
                    bend_stiffness=self.bend_stiffness,
                    bend_damping=self.bend_damping,
                    yield_bend=None,
                    label=f"rope_{rope_idx}",
                    wrap_in_articulation=True,
                )
            all_rope_bodies.extend(rope_bodies)
            all_rope_joints.extend(rope_joints)

            # Disable self-collision within each rope.
            rope_body_set = set(rope_bodies)
            rope_shape_ids = [shape_id for shape_id, body_id in enumerate(scene.shape_body) if body_id in rope_body_set]
            for i, shape_i in enumerate(rope_shape_ids):
                for shape_j in rope_shape_ids[i + 1 :]:
                    scene.add_shape_collision_filter_pair(shape_i, shape_j)

        self.rope_bodies = all_rope_bodies
        self.rope_joints = all_rope_joints
        print(
            f"Created {self.total_rope_count} ropes with "
            f"{len(self.rope_bodies)} bodies and {len(self.rope_joints)} joints"
        )

    def _build_left_key_poses(self) -> np.ndarray:
        clamp_open = 0.08
        clamp_close = 0.001
        grasp_x = -0.18
        grasp_y = -0.40
        grasp_z = 0.282
        lift_z = 0.44
        return np.array(
            [
                [2.0, grasp_x, grasp_y, grasp_z + 0.15, clamp_open],
                # [2.0, grasp_x, grasp_y, grasp_z + 0.03, clamp_open],
                # [1.0, grasp_x, grasp_y, grasp_z + 0.01, clamp_open],
                # [2.5, grasp_x, grasp_y, grasp_z + 0.01, clamp_close],
                # [1.0, grasp_x, grasp_y, grasp_z + 0.01, clamp_close],
                # [3.0, grasp_x, grasp_y, lift_z, clamp_close],
                # [3.0, grasp_x, grasp_y, lift_z, clamp_close],
            ],
            dtype=np.float32,
        )

    def _build_right_key_poses(self) -> np.ndarray:
        clamp_open = 0.08
        clamp_close = 0.001
        grasp_x = 0.18
        grasp_y = -0.40
        grasp_z = 0.282
        lift_z = 0.44
        return np.array(
            [
                [2.0, grasp_x, grasp_y, grasp_z + 0.15, clamp_open],
                # [2.0, grasp_x, grasp_y, grasp_z + 0.03, clamp_open],
                # [1.0, grasp_x, grasp_y, grasp_z + 0.01, clamp_open],
                # [2.5, grasp_x, grasp_y, grasp_z + 0.01, clamp_close],
                # [1.0, grasp_x, grasp_y, grasp_z + 0.01, clamp_close],
                # [3.0, grasp_x, grasp_y, lift_z, clamp_close],
                # [3.0, grasp_x, grasp_y, lift_z, clamp_close],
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

        ee_local_id = robot_builder.body_count - 3
        body_start = scene.body_count
        dof_start = scene.joint_dof_count
        coord_start = scene.joint_coord_count

        # Keep both robots in the same physics world so visual pose matches
        # contact geometry with the rope/table.
        scene.add_builder(robot_builder, label_prefix=f"{name}_arm")

        dof_count = robot_builder.joint_dof_count
        coord_count = robot_builder.joint_coord_count
        ee_global_id = body_start + ee_local_id

        return ArmSpec(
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

        robot_shape_mask = (shape_body >= 0) & (shape_body < self.robot_body_count)
        rope_body_ids = np.asarray(self.rope_bodies, dtype=np.int32) if self.add_rod else np.zeros(0, dtype=np.int32)
        rope_shape_mask = np.isin(shape_body, rope_body_ids)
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

        # Robot links and rope.
        shape_mu[robot_shape_mask] = self.robot_friction
        shape_ke[robot_shape_mask] = self.robot_contact_ke

        shape_mu[rope_shape_mask] = self.rope_friction
        shape_ke[rope_shape_mask] = self.rope_contact_ke
        # Finger pads: highest friction/stiffness.
        shape_mu[finger_shape_mask] = self.finger_friction
        shape_ke[finger_shape_mask] = self.finger_contact_ke

        self.model.shape_material_mu.assign(shape_mu)
        self.model.shape_material_ke.assign(shape_ke)
        self.model.shape_material_kd.assign(shape_kd)
        self.model.shape_material_kf.assign(shape_kf)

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

    def _compute_arm0_joint_qd(self, arm: ArmSpec, state_in: State, out_qd: np.ndarray):
        if self.sim_time >= arm.key_pose_times[-1]:
            target = arm.targets[-1]
        else:
            interval = int(np.searchsorted(arm.key_pose_times, self.sim_time))
            target = arm.targets[interval]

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

        damping = 0.03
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
            delta_q += null_proj @ (0.2 * (q_init - q))

        delta_q[-2] = gripper_target * 0.5 - q[-2]
        delta_q[-1] = gripper_target * 0.5 - q[-1]
        delta_q = np.clip(delta_q, -1.5, 1.5)

        out_qd[dof_slice] = delta_q

    def _compute_arm1_joint_qd(self, arm: ArmSpec, state_in: State, out_qd: np.ndarray):
        if self.sim_time >= arm.key_pose_times[-1]:
            target = arm.targets[-1]
        else:
            interval = int(np.searchsorted(arm.key_pose_times, self.sim_time))
            target = arm.targets[interval]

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

        damping = 0.03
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
            delta_q += null_proj @ (0.2 * (q_init - q))

        delta_q[-2] = gripper_target * 0.5 - q[-2]
        delta_q[-1] = gripper_target * 0.5 - q[-1]
        delta_q = np.clip(delta_q, -1.5, 1.5)

        out_qd[dof_slice] = delta_q

    def generate_control_joint_qd(
        self,
        state_in: State,
    ):
        target_joint_qd = np.zeros(self.model.joint_dof_count, dtype=np.float32)

        if len(self.arm_specs) >= 1:
            self._compute_arm0_joint_qd(self.arm_specs[0], state_in, target_joint_qd)

        if len(self.arm_specs) >= 2:
            self._compute_arm1_joint_qd(self.arm_specs[1], state_in, target_joint_qd)

        self.target_joint_qd.assign(target_joint_qd)

    def step(self):
        if self.add_robot:
            self.generate_control_joint_qd(self.state_0)
        if self.graph is not None:
            wp.capture_launch(self.graph)
        else:
            self.simulate()

    def simulate(self):
        for substep in range(self.sim_substeps):
            self.state_0.clear_forces()
            self.state_1.clear_forces()

            # Start from previous full state; state_1 will be updated to current
            # external-rigid snapshot before VBD.
            self.state_1.body_q.assign(self.state_0.body_q)
            self.state_1.body_qd.assign(self.state_0.body_qd)
            self.state_1.joint_q.assign(self.state_0.joint_q)
            self.state_1.joint_qd.assign(self.state_0.joint_qd)

            # apply forces to the model for picking, wind, etc
            self.viewer.apply_forces(self.state_0)

            if self.add_robot:
                # Featherstone does not support CABLE joints, so temporarily narrow
                # model dimensions to robot articulation ranges.
                self.model.gravity.assign(self.gravity_zero)
                self.model.shape_contact_pair_count = 0
                self.model.body_count = self.robot_body_count
                self.model.joint_count = self.robot_joint_count
                self.model.joint_coord_count = self.robot_joint_coord_count
                self.model.joint_dof_count = self.robot_joint_dof_count
                self.model.articulation_count = self.robot_articulation_count

                self.state_0.joint_qd.assign(self.target_joint_qd)
                try:
                    self.robot_solver.step(self.state_0, self.state_1, self.control, None, self.sim_dt)
                finally:
                    self.model.body_count = self.full_body_count
                    self.model.joint_count = self.full_joint_count
                    self.model.joint_coord_count = self.full_joint_coord_count
                    self.model.joint_dof_count = self.full_joint_dof_count
                    self.model.articulation_count = self.full_articulation_count
                    self.model.shape_contact_pair_count = self.full_shape_contact_pair_count
                    self.model.gravity.assign(self.gravity_earth)

            # Refresh rigid history (used by AVBD friction/plasticity terms) and
            # contact manifold on a configurable cadence to avoid stale-history spikes.
            update_step_history = (substep % self.update_step_interval) == 0
            if update_step_history:
                # Build contacts on the current external-rigid snapshot.
                self.collision_pipeline.collide(self.state_1, self.contacts)

            if self.add_rod:
                self.rope_solver.set_rigid_history_update(update_step_history)
                self.rope_solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
                self.log_rope_particle_state(self.state_1, substep)

            self.state_0, self.state_1 = self.state_1, self.state_0

            self.sim_time += self.sim_dt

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
                shape0_all = self.contacts.rigid_contact_shape0.numpy()
                shape1_all = self.contacts.rigid_contact_shape1.numpy()
                contact_capacity = min(shape0_all.shape[0], shape1_all.shape[0])
                if contact_count > contact_capacity:
                    contact_count = contact_capacity

                shape0 = shape0_all[:contact_count]
                shape1 = shape1_all[:contact_count]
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
            penalty_all = self.rope_solver.body_body_contact_penalty_k.numpy()
            contact_penalty = penalty_all[: min(contact_count, penalty_all.shape[0])]
            max_contact_penalty_k = float(np.max(contact_penalty))

        max_normal_force = 0.0
        max_tangential_force = 0.0
        max_robot_rope_normal_force = 0.0
        max_robot_rope_tangential_force = 0.0
        if contact_count > 0:
            self.rope_solver.collect_rigid_contact_forces(state, self.contacts, self.sim_dt)
            contact_force_all = self.contacts.rigid_contact_force.numpy()
            contact_normal_all = self.contacts.rigid_contact_normal.numpy()
            force_capacity = min(contact_force_all.shape[0], contact_normal_all.shape[0])
            contact_count = min(contact_count, force_capacity)
            contact_force = contact_force_all[:contact_count]
            contact_normal = contact_normal_all[:contact_count]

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
