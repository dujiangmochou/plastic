from __future__ import annotations

import tempfile
import unittest

import numpy as np
import warp as wp

from scripts.run_sim2sim_dlo_plasticity import main


class TestDLOPlasticitySim2Sim(unittest.TestCase):
    def test_three_stage_plasticity_smoke(self):
        if not wp.is_cpu_available():
            self.skipTest("CPU device unavailable")
        with tempfile.TemporaryDirectory(prefix="sim2sim_dlo_plasticity_") as tmpdir:
            summary = main(
                [
                    "--device",
                    "cpu",
                    "--num-iters-per-stage",
                    "1",
                    "--output-dir",
                    tmpdir,
                ]
            )

        final_result = summary["final_combined_result"]
        self.assertTrue(np.isfinite(final_result["final_loss"]["total_loss"]))
        self.assertTrue(np.isfinite(final_result["final_validation_loss"]["total_loss"]))
        for name in ("yield_bend", "plastic_flow_rate", "yield_bend_hardening"):
            self.assertIn(name, final_result["final_parameters"])
            self.assertIn(name, final_result["parameter_errors"]["relative"])


if __name__ == "__main__":
    unittest.main()
