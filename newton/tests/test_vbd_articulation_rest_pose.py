# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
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

import unittest
from pathlib import Path

import numpy as np

import newton
from newton import eval_fk
from newton.tests.unittest_utils import add_function_test, get_test_devices


class TestVBDArticulationRestPose(unittest.TestCase):
    pass


def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    n = np.linalg.norm(q) + 1.0e-12
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _quat_mul(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = qa
    bx, by, bz, bw = qb
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )


def _compose_transform(pos_a: np.ndarray, quat_a: np.ndarray, pos_b: np.ndarray, quat_b: np.ndarray):
    pos = pos_a + _quat_to_matrix(quat_a) @ pos_b
    quat = _quat_mul(quat_a, quat_b)
    return pos, quat


def _max_joint_anchor_error(model: newton.Model, body_q: np.ndarray) -> float:
    joint_parent = model.joint_parent.numpy()
    joint_child = model.joint_child.numpy()
    joint_X_p = model.joint_X_p.numpy()
    joint_X_c = model.joint_X_c.numpy()

    max_err = 0.0
    for j in range(model.joint_count):
        parent = int(joint_parent[j])
        child = int(joint_child[j])

        if parent >= 0:
            x_p, _ = _compose_transform(
                body_q[parent, :3], body_q[parent, 3:], joint_X_p[j, :3], joint_X_p[j, 3:]
            )
        else:
            x_p = joint_X_p[j, :3]

        x_c, _ = _compose_transform(body_q[child, :3], body_q[child, 3:], joint_X_c[j, :3], joint_X_c[j, 3:])
        max_err = max(max_err, float(np.linalg.norm(x_c - x_p)))

    return max_err


def _build_humanoid_urdf_model(device):
    asset = Path(__file__).parent / "assets" / "humanoid.urdf"
    builder = newton.ModelBuilder(gravity=0.0)
    builder.add_urdf(str(asset.resolve()), floating=False)
    builder.color()
    return builder.finalize(device=device)


def _check_imported_urdf_needs_fk_for_anchor_consistency(test: unittest.TestCase, device):
    model = _build_humanoid_urdf_model(device)

    raw_err = _max_joint_anchor_error(model, model.body_q.numpy())

    state = model.state()
    eval_fk(model, state.joint_q, state.joint_qd, state)
    fk_err = _max_joint_anchor_error(model, state.body_q.numpy())

    test.assertGreater(raw_err, 1.0e-3)
    test.assertLess(fk_err, 1.0e-5)


def _check_vbd_internal_joint_rest_pose_is_fk_consistent(test: unittest.TestCase, device):
    model = _build_humanoid_urdf_model(device)
    solver = newton.solvers.SolverVBD(
        model,
        iterations=1,
        rigid_body_contact_buffer_size=8,
        rigid_body_particle_contact_buffer_size=8,
    )

    rest_err = _max_joint_anchor_error(model, solver.body_q_joint_rest.numpy())
    test.assertLess(rest_err, 1.0e-5)


def _check_vbd_step_preserves_imported_joint_closure(test: unittest.TestCase, device):
    model = _build_humanoid_urdf_model(device)
    state_0, state_1 = model.state(), model.state()
    control = model.control()

    # Start from a kinematically consistent articulated state.
    eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    state_1.body_q.assign(state_0.body_q)
    state_1.body_qd.assign(state_0.body_qd)

    solver = newton.solvers.SolverVBD(
        model,
        iterations=8,
        rigid_body_contact_buffer_size=8,
        rigid_body_particle_contact_buffer_size=8,
    )
    solver.step(state_0, state_1, control, None, 1.0 / 120.0)

    step_err = _max_joint_anchor_error(model, state_1.body_q.numpy())
    test.assertLess(step_err, 1.0e-4)


_devices = get_test_devices(mode="basic")

add_function_test(
    TestVBDArticulationRestPose,
    "test_imported_urdf_needs_fk_for_anchor_consistency",
    _check_imported_urdf_needs_fk_for_anchor_consistency,
    _devices,
)
add_function_test(
    TestVBDArticulationRestPose,
    "test_vbd_internal_joint_rest_pose_is_fk_consistent",
    _check_vbd_internal_joint_rest_pose_is_fk_consistent,
    _devices,
)
add_function_test(
    TestVBDArticulationRestPose,
    "test_vbd_step_preserves_imported_joint_closure",
    _check_vbd_step_preserves_imported_joint_closure,
    _devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
