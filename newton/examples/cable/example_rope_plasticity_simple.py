# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Rope Plasticity Example - Simple
#
# This example demonstrates how to use the per-joint yield plasticity
# feature to create a rope with a permanent bend at a specific joint.
#
# The rope has 20 segments, with plasticity enabled only at joint 10
# (between segments 10 and 11), creating a 90-degree bend around the Z-axis.
#
# Command: python -m newton.examples.cable.example_rope_plasticity_simple
#
###########################################################################

from __future__ import annotations

import numpy as np
import warp as wp

import newton
import newton.examples
from newton import Model, ModelBuilder

# @wp.kernel
def compute_initial_plastic_bend(
    joint_kappa_plastic: wp.array(dtype=wp.vec3),
    joint_index: int,
    kappa_value: wp.vec3,
):
    i = wp.tid()
    if i == joint_index:
        joint_kappa_plastic[i] = kappa_value


class Example:
    def __init__(self, viewer, args=None):
        # Simulation parameters
        self.num_segments = 20
        self.segment_length = 0.05
        self.rope_radius = 0.01
        self.rope_mass = 0.02

        # Elasticity parameters
        self.stretch_stiffness = 1.0e6
        self.stretch_damping = 1.0e-2
        self.bend_stiffness = 0.5
        self.bend_damping = 1.0e-3

        # Plasticity parameters
        # Yield threshold [rad] - bending beyond this causes plastic deformation
        self.yield_bend = 0.5

        # Plastic bend at joint 10: 90 degrees around Z-axis
        self.plastic_joint_index = 10  # Local joint index (0-based)
        self.plastic_kappa = np.array([0.0, 0.0, np.pi / 2], dtype=np.float32)

        # Initialize scene
        self.scene = ModelBuilder(gravity=-9.81)
        self.viewer = viewer
        self.args = args

        # Register VBD custom attributes before adding rod with plasticity
        newton.solvers.SolverVBD.register_custom_attributes(self.scene)

        # Create rope with per-joint plasticity
        self.create_rope()

        # Color the model before finalizing (required for SolverVBD)
        self.scene.color()
        self.model = self.scene.finalize(requires_grad=False)

        # Initialize solver with yield plasticity enabled
        self.solver = newton.solvers.SolverVBD(
            self.model,
            iterations=8,
            rigid_enable_yield_plasticity=True,
        )

        # Set yield threshold for all joints (or per-joint using model.vbd.yield_bend)
        self.solver.set_cable_yield_plasticity_parameters(
            yield_bend=0.5,
            model=self.model,
        )

        # Apply initial plastic deformation
        self.apply_initial_plastic_bend()

        # Attach model to viewer
        self.viewer.set_model(self.model)

        # Create control and contacts objects
        self.control = self.model.control()
        self.contacts = self.model.contacts()

    def create_rope(self):
        """Create a rod with per-joint plasticity at joint 10."""
        # Create straight line along X-axis
        rope_length = self.num_segments * self.segment_length
        start_pos = wp.vec3(0.0, 0.0, 0.0)
        direction = wp.vec3(1.0, 0.0, 0.0)

        points, quats = newton.utils.create_straight_cable_points_and_quaternions(
            start=start_pos,
            direction=direction,
            length=rope_length,
            num_segments=self.num_segments,
        )

        # Create rod with per-joint plasticity
        # yield_bend_per_joint uses LOCAL joint indexing (0-based)
        # Joint 10 is between body 10 and body 11
        self.rope_bodies, self.rope_joints = self.scene.add_rod(
            positions=points,
            quaternions=quats,
            radius=self.rope_radius,
            stretch_stiffness=self.stretch_stiffness,
            stretch_damping=self.stretch_damping,
            bend_stiffness=self.bend_stiffness,
            bend_damping=self.bend_damping,
            # 0.0 = infinite threshold (no plasticity) for all joints
            yield_bend=0.0,
            # Override with finite threshold only for joint 10
            yield_bend_per_joint={self.plastic_joint_index: self.yield_bend},
            label="rope",
            wrap_in_articulation=True,
        )

        # Set body properties
        for body_id in self.rope_bodies:
            self.scene.body_mass[body_id] = self.rope_mass
            r = self.rope_radius
            L = self.segment_length
            I_xx = I_yy = self.rope_mass * (3.0 * r**2 + L**2) / 12.0
            I_zz = self.rope_mass * r**2 / 2.0
            self.scene.body_inertia[body_id] = wp.mat33(I_xx, 0.0, 0.0, 0.0, I_yy, 0.0, 0.0, 0.0, I_zz)

        print(f"Created rope with {len(self.rope_bodies)} bodies and {len(self.rope_joints)} joints")
        print(f"Plasticity enabled at joint {self.plastic_joint_index} (local indexing)")

    def apply_initial_plastic_bend(self):
        """Apply initial plastic deformation to create a 90-degree bend at joint 10."""
        # Get the global joint index
        plastic_joint_global_idx = self.rope_joints[self.plastic_joint_index]

        # Set plastic curvature using the solver method
        self.solver.set_joint_plastic_curvature(
            joint_index=plastic_joint_global_idx,
            kappa_plastic=tuple(self.plastic_kappa),
        )

        print(
            f"Applied initial plastic bend: {np.pi / 2:.2f} rad (90 deg) around Z-axis "
            f"at joint {self.plastic_joint_index} (global {plastic_joint_global_idx})"
        )

        # Update body_q to reflect the plastic bend
        # This is optional but helps visualization
        l_shaped_rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), np.pi / 2)
        body_q_np = self.model.body_q.numpy()

        body_10_idx = self.rope_bodies[10]
        body_10_pos = body_q_np[body_10_idx][:3]

        # Rotate all bodies after joint 10
        for i in range(11, len(self.rope_bodies)):
            body_idx = self.rope_bodies[i]
            original_transform = body_q_np[body_idx]
            original_pos = original_transform[:3]
            original_rot = wp.quat(
                float(original_transform[3]),
                float(original_transform[4]),
                float(original_transform[5]),
                float(original_transform[6]),
            )

            rel_pos = original_pos - body_10_pos

            # Rotate relative position by 90 degrees around Z
            rotated_rel_x = -rel_pos[1]
            rotated_rel_y = rel_pos[0]
            rotated_rel_z = rel_pos[2]

            new_pos = np.array(
                [
                    body_10_pos[0] + rotated_rel_x,
                    body_10_pos[1] + rotated_rel_y,
                    body_10_pos[2] + rotated_rel_z,
                ],
                dtype=np.float32,
            )

            new_rot = wp.mul(l_shaped_rotation, original_rot)

            body_q_np[body_idx] = np.array(
                [
                    new_pos[0],
                    new_pos[1],
                    new_pos[2],
                    new_rot[0],
                    new_rot[1],
                    new_rot[2],
                    new_rot[3],
                ],
                dtype=np.float32,
            )

        self.model.body_q.assign(body_q_np)

        # Simulation state
        self.sim_dt = 1.0 / 60.0
        self.sim_time = 0.0
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()

    def step(self):
        # Run simulation step
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)

        # Swap states
        self.state_0, self.state_1 = self.state_1, self.state_0
        self.sim_time += self.sim_dt

    def render(self):
        if self.viewer is None:
            return

        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()


if __name__ == "__main__":
    viewer, args = newton.examples.init()
    example = Example(viewer, args)
    newton.examples.run(example, args)
