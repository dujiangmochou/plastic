# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

from experiments.sim2sim.contact_mu_sim2sim import ContactMuSim2SimConfig, run_experiment
from .unittest_utils import add_function_test


def _device_name(device) -> str:
    return device.alias if hasattr(device, "alias") else str(device)


def _contact_mu_joint_smoke_impl(test: unittest.TestCase, device):
    config = ContactMuSim2SimConfig(
        device=_device_name(device),
        num_iters=12,
        num_frames=8,
        settle_steps=6,
        save_plots=False,
        save_rollouts=False,
    )
    summary = run_experiment(config, output_dir=None)

    test.assertLess(summary["final_loss"]["total_loss"], summary["initial_loss"]["total_loss"])
    test.assertLess(summary["final_validation_loss"]["total_loss"], summary["initial_validation_loss"]["total_loss"])
    test.assertEqual(summary["train_dataset_names"], [dataset.name for dataset in config.train_datasets])
    test.assertEqual(summary["validation_dataset_names"], [dataset.name for dataset in config.validation_datasets])
    test.assertTrue(np.isfinite(summary["trajectory_metrics"]["mean_mse"]))
    test.assertTrue(np.isfinite(summary["validation_trajectory_metrics"]["mean_mse"]))

    initial_rope_error = abs(summary["initial_parameters"]["rope_shape_material_mu"] - summary["gt_parameters"]["rope_shape_material_mu"])
    final_rope_error = abs(summary["final_parameters"]["rope_shape_material_mu"] - summary["gt_parameters"]["rope_shape_material_mu"])
    initial_target_error = abs(summary["initial_parameters"]["target_surface_mu"] - summary["gt_parameters"]["target_surface_mu"])
    final_target_error = abs(summary["final_parameters"]["target_surface_mu"] - summary["gt_parameters"]["target_surface_mu"])
    test.assertLess(final_rope_error, initial_rope_error)
    test.assertLess(final_target_error, initial_target_error)


class TestContactMuSim2Sim(unittest.TestCase):
    pass


cpu_devices = [wp.get_device("cpu")] if wp.is_cpu_available() else []

add_function_test(
    TestContactMuSim2Sim,
    "test_contact_mu_joint_smoke",
    _contact_mu_joint_smoke_impl,
    devices=cpu_devices,
    check_output=False,
)
