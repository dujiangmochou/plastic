# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

from experiments.sim2sim.joint_five_sim2sim import JointFiveSim2SimConfig, run_experiment
from .unittest_utils import add_function_test


def _device_name(device) -> str:
    return device.alias if hasattr(device, "alias") else str(device)


def _joint_five_smoke_impl(test: unittest.TestCase, device):
    config = JointFiveSim2SimConfig(
        device=_device_name(device),
        num_iters=6,
        save_rollouts=False,
    )
    summary = run_experiment(config, output_dir=None)

    test.assertLess(summary["final_loss"]["total_loss"], summary["initial_loss"]["total_loss"])
    test.assertLess(summary["final_validation_loss"]["total_loss"], summary["initial_validation_loss"]["total_loss"])
    test.assertTrue(np.isfinite(summary["final_dlo_loss"]["total_loss"]))
    test.assertTrue(np.isfinite(summary["final_mu_loss"]["total_loss"]))

    improved = 0
    for name in config.params_to_optimize:
        initial_error = abs(summary["initial_parameters"][name] - summary["gt_parameters"][name])
        final_error = abs(summary["final_parameters"][name] - summary["gt_parameters"][name])
        if final_error < initial_error:
            improved += 1
    test.assertGreaterEqual(improved, 4)


class TestJointFiveSim2Sim(unittest.TestCase):
    pass


cpu_devices = [wp.get_device("cpu")] if wp.is_cpu_available() else []

add_function_test(
    TestJointFiveSim2Sim,
    "test_joint_five_smoke",
    _joint_five_smoke_impl,
    devices=cpu_devices,
    check_output=False,
)
