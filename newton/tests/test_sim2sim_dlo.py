# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

from experiments.sim2sim.dlo_sim2sim import DLOSim2SimConfig, MotionSpec, run_experiment
from .unittest_utils import add_function_test


def _device_name(device) -> str:
    return device.alias if hasattr(device, "alias") else str(device)


def _joint_multimotion_smoke_impl(test: unittest.TestCase, device):
    config = DLOSim2SimConfig(
        device=_device_name(device),
        num_iters=4,
        num_frames=6,
        optimization_grad_source="finite_difference",
        params_to_optimize=("bend_stiffness", "stretch_stiffness", "yield_bend"),
        save_plots=False,
        save_rollouts=False,
    )
    summary = run_experiment(config, output_dir=None)
    best = summary["best_restart"]

    test.assertLess(best["final_loss"]["total_loss"], best["initial_loss"]["total_loss"])
    test.assertLess(best["final_validation_loss"]["total_loss"], best["initial_validation_loss"]["total_loss"])
    test.assertEqual(best["train_motion_names"], [motion.name for motion in config.train_motions])
    test.assertEqual(best["validation_motion_names"], [motion.name for motion in config.validation_motions])
    test.assertEqual(set(best["train_motion_metrics"].keys()), set(best["train_motion_names"]))
    test.assertEqual(set(best["validation_motion_metrics"].keys()), set(best["validation_motion_names"]))
    test.assertTrue(np.isfinite(best["trajectory_metrics"]["mean_mse"]))
    test.assertTrue(np.isfinite(best["validation_trajectory_metrics"]["mean_mse"]))
    test.assertAlmostEqual(best["final_parameters"]["body_mass"], best["gt_parameters"]["body_mass"])


def _multimotion_gradient_check_smoke_impl(test: unittest.TestCase, device):
    config = DLOSim2SimConfig(
        device=_device_name(device),
        num_iters=1,
        num_frames=6,
        optimization_grad_source="finite_difference",
        params_to_optimize=("bend_stiffness", "yield_bend"),
        save_plots=False,
        save_rollouts=False,
    )
    summary = run_experiment(config, output_dir=None)
    grad_check = summary["best_restart"]["gradient_check"]

    for name in config.params_to_optimize:
        test.assertIn(name, grad_check)
        test.assertIsNone(grad_check[name]["analytic"])
        test.assertTrue(np.isfinite(grad_check[name]["finite_difference"]))
        test.assertIn("note", grad_check[name])

    test.assertGreater(abs(grad_check["bend_stiffness"]["finite_difference"]), 1.0e-8)
    test.assertGreater(abs(grad_check["yield_bend"]["finite_difference"]), 1.0e-8)


def _staged_yield_multimotion_smoke_impl(test: unittest.TestCase, device):
    config = DLOSim2SimConfig(
        device=_device_name(device),
        num_iters=4,
        num_frames=6,
        optimization_schedule="staged_yield",
        optimization_grad_source="finite_difference",
        params_to_optimize=("bend_stiffness", "stretch_stiffness", "yield_bend"),
        save_plots=False,
        save_rollouts=False,
    )
    summary = run_experiment(config, output_dir=None)
    best = summary["best_restart"]
    stages = best["stage_results"]

    test.assertEqual(stages["stage1"]["config"]["params_to_optimize"], ["bend_stiffness", "stretch_stiffness"])
    test.assertEqual(
        stages["stage2"]["config"]["params_to_optimize"],
        ["bend_stiffness", "stretch_stiffness", "yield_bend"],
    )
    test.assertEqual(
        stages["stage1"]["final_parameters"]["yield_bend"],
        stages["stage2"]["initial_parameters"]["yield_bend"],
    )
    test.assertTrue(np.isfinite(best["final_validation_loss"]["total_loss"]))
    test.assertIn("staged_schedule", best)
    test.assertAlmostEqual(best["final_parameters"]["body_mass"], best["gt_parameters"]["body_mass"])


def _plastic_flow_and_hardening_smoke_impl(test: unittest.TestCase, device):
    motion = MotionSpec(name="bend_cycle", drive_type="bend_cycle", residual_start_ratio=0.70)
    config = DLOSim2SimConfig(
        device=_device_name(device),
        num_iters=2,
        num_frames=8,
        optimization_grad_source="finite_difference",
        params_to_optimize=("plastic_flow_rate", "yield_bend_hardening"),
        train_motions=(motion,),
        validation_motions=(motion,),
        velocity_loss_weight=0.0,
        residual_loss_weight=20.0,
        effective_bend_loss_weight=20.0,
        plastic_loss_weight=40.0,
        save_plots=False,
        save_rollouts=False,
    )
    config.gt.plastic_flow_rate = 0.35
    config.gt.yield_bend_hardening = 0.8
    config.init.plastic_flow_rate = 0.8
    config.init.yield_bend_hardening = 0.1
    config.drive.plastic_cycle_y = 0.08
    config.drive.plastic_cycle_rot_z = 1.45
    config.drive.plastic_cycle_active_ratio = 0.80

    summary = run_experiment(config, output_dir=None)
    best = summary["best_restart"]

    test.assertTrue(np.isfinite(best["final_loss"]["total_loss"]))
    test.assertTrue(np.isfinite(best["final_validation_loss"]["total_loss"]))
    test.assertIn("effective_bend_loss", best["final_loss"])
    test.assertIn("plastic_flow_rate", best["final_parameters"])
    test.assertIn("yield_bend_hardening", best["final_parameters"])


class TestDLOSim2Sim(unittest.TestCase):
    pass


cpu_devices = [wp.get_device("cpu")] if wp.is_cpu_available() else []

add_function_test(
    TestDLOSim2Sim,
    "test_joint_multimotion_smoke",
    _joint_multimotion_smoke_impl,
    devices=cpu_devices,
    check_output=False,
)
add_function_test(
    TestDLOSim2Sim,
    "test_multimotion_gradient_check_smoke",
    _multimotion_gradient_check_smoke_impl,
    devices=cpu_devices,
    check_output=False,
)
add_function_test(
    TestDLOSim2Sim,
    "test_staged_yield_multimotion_smoke",
    _staged_yield_multimotion_smoke_impl,
    devices=cpu_devices,
    check_output=False,
)
add_function_test(
    TestDLOSim2Sim,
    "test_plastic_flow_and_hardening_smoke",
    _plastic_flow_and_hardening_smoke_impl,
    devices=cpu_devices,
    check_output=False,
)
