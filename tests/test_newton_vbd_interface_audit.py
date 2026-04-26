from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_interface_inventory_script_outputs_json_and_csv(tmp_path: Path) -> None:
    output_dir = tmp_path / "audit"
    subprocess.run(
        [sys.executable, "experiments/audit_newton_interfaces.py", "--output-dir", str(output_dir)],
        check=True,
    )
    inventory_path = output_dir / "interface_inventory.json"
    classification_path = output_dir / "interface_classification.json"
    assert inventory_path.exists()
    assert (output_dir / "interface_inventory.csv").exists()
    assert classification_path.exists()
    rows = json.loads(inventory_path.read_text(encoding="utf-8"))
    assert any(row["interface_name"] == "newton.ModelBuilder.add_rod" for row in rows)
    assert any(row["interface_name"] == "SolverVBD.set_joint_plastic_curvature" for row in rows)
    classes = json.loads(classification_path.read_text(encoding="utf-8"))
    assert any(row["classification"] == "B_direct_forward_only_candidate" for row in classes)
