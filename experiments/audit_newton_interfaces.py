from __future__ import annotations

import argparse
import csv
import inspect
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit Newton/VBD/DLO interfaces relevant to the wrapper planner.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/newton_interface_audit"))
    return parser.parse_args()


def _signature(obj: Any) -> str:
    try:
        return str(inspect.signature(obj))
    except Exception as exc:
        return f"unavailable: {exc}"


def _source_file(obj: Any) -> str:
    try:
        return str(Path(inspect.getsourcefile(obj) or "").relative_to(ROOT))
    except Exception:
        try:
            return str(inspect.getsourcefile(obj) or "")
        except Exception:
            return ""


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _candidate(
    *,
    interface_name: str,
    obj: Any,
    purpose: str,
    inputs: str,
    outputs: str,
    supports_rod_or_cable: bool,
    supports_constraints: bool,
    supports_release_or_unconstrained_solve: bool,
    supports_plastic_rest_curvature: bool,
    supports_custom_rest_curvature: bool,
    supports_bending_stiffness: bool,
    supports_twisting_stiffness: bool,
    supports_stretching_stiffness: bool,
    requires_shear_stiffness: bool,
    differentiable_claimed_by_code: bool,
    differentiable_verified: bool,
    forward_only: bool,
    can_be_called_directly: bool,
    needs_adapter: bool,
    risks: str,
    recommended_role: str,
) -> dict:
    return {
        "interface_name": interface_name,
        "file_path": _source_file(obj),
        "function_or_class_name": getattr(obj, "__qualname__", getattr(obj, "__name__", interface_name)),
        "signature": _signature(obj),
        "purpose": purpose,
        "inputs": inputs,
        "outputs": outputs,
        "supports_rod_or_cable": supports_rod_or_cable,
        "supports_constraints": supports_constraints,
        "supports_release_or_unconstrained_solve": supports_release_or_unconstrained_solve,
        "supports_plastic_rest_curvature": supports_plastic_rest_curvature,
        "supports_custom_rest_curvature": supports_custom_rest_curvature,
        "supports_bending_stiffness": supports_bending_stiffness,
        "supports_twisting_stiffness": supports_twisting_stiffness,
        "supports_stretching_stiffness": supports_stretching_stiffness,
        "requires_shear_stiffness": requires_shear_stiffness,
        "differentiable_claimed_by_code": differentiable_claimed_by_code,
        "differentiable_verified": differentiable_verified,
        "forward_only": forward_only,
        "can_be_called_directly": can_be_called_directly,
        "needs_adapter": needs_adapter,
        "risks": risks,
        "recommended_role": recommended_role,
    }


def _classification(row: dict) -> str:
    if row["differentiable_verified"] and row["supports_plastic_rest_curvature"] and row["can_be_called_directly"]:
        return "A_direct_differentiable_candidate"
    if row["can_be_called_directly"] and row["forward_only"]:
        return "B_direct_forward_only_candidate"
    if row["needs_adapter"] and row["supports_rod_or_cable"]:
        return "C_adapter_needed_candidate"
    return "D_not_currently_usable"


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    import newton
    import warp as wp  # noqa: F401

    from sim.release_relaxation import simulate_release_relaxation
    from sim.vbd_dlo_wrapper import DifferentiableVBDDLOWrapper

    rows = [
        _candidate(
            interface_name="newton.ModelBuilder.add_rod",
            obj=newton.ModelBuilder.add_rod,
            purpose="Build capsule-body cable/rod chain with stretch, shear bridge, bending, twisting, and yield plasticity attributes.",
            inputs="positions [N+1 vec3], quaternions [N quat], stiffness/damping scalars, yield/plastic-flow scalars",
            outputs="body_indices, joint_indices",
            supports_rod_or_cable=True,
            supports_constraints=True,
            supports_release_or_unconstrained_solve=False,
            supports_plastic_rest_curvature=False,
            supports_custom_rest_curvature=False,
            supports_bending_stiffness=True,
            supports_twisting_stiffness=True,
            supports_stretching_stiffness=True,
            requires_shear_stiffness=True,
            differentiable_claimed_by_code=False,
            differentiable_verified=False,
            forward_only=False,
            can_be_called_directly=True,
            needs_adapter=True,
            risks="Public builder accepts rod material params but not wrapper DLOState directly; shear stiffness is an API bridge.",
            recommended_role="rollout_backend",
        ),
        _candidate(
            interface_name="newton.solvers.SolverVBD",
            obj=newton.solvers.SolverVBD,
            purpose="Advance VBD simulation state for rigid/soft/cable systems.",
            inputs="model, state_in, state_out, control, contacts, dt",
            outputs="updated Newton State",
            supports_rod_or_cable=True,
            supports_constraints=True,
            supports_release_or_unconstrained_solve=True,
            supports_plastic_rest_curvature=True,
            supports_custom_rest_curvature=True,
            supports_bending_stiffness=True,
            supports_twisting_stiffness=True,
            supports_stretching_stiffness=True,
            requires_shear_stiffness=True,
            differentiable_claimed_by_code=True,
            differentiable_verified=False,
            forward_only=True,
            can_be_called_directly=True,
            needs_adapter=True,
            risks="Warp/VBD can run under Tape in some workflows, but cable plastic curvature path was not verified differentiable here.",
            recommended_role="evaluation_backend",
        ),
        _candidate(
            interface_name="SolverVBD.set_joint_plastic_curvature",
            obj=newton.solvers.SolverVBD.set_joint_plastic_curvature,
            purpose="Set per-joint plastic curvature state in Newton VBD cable solver.",
            inputs="joint_index, kappa_plastic (kx, ky, kz) [rad]",
            outputs="mutates solver joint plastic curvature arrays",
            supports_rod_or_cable=True,
            supports_constraints=False,
            supports_release_or_unconstrained_solve=False,
            supports_plastic_rest_curvature=True,
            supports_custom_rest_curvature=True,
            supports_bending_stiffness=False,
            supports_twisting_stiffness=False,
            supports_stretching_stiffness=False,
            requires_shear_stiffness=False,
            differentiable_claimed_by_code=False,
            differentiable_verified=False,
            forward_only=True,
            can_be_called_directly=True,
            needs_adapter=True,
            risks="Setter launches Warp kernel and uses detached Python floats in current adapter; not differentiable to torch plastic_state.",
            recommended_role="evaluation_backend",
        ),
        _candidate(
            interface_name="newton.utils.create_straight_cable_points_and_quaternions",
            obj=newton.utils.create_straight_cable_points_and_quaternions,
            purpose="Create straight cable/rod rest points and segment quaternions.",
            inputs="start, direction, length, num_segments",
            outputs="points, quaternions",
            supports_rod_or_cable=True,
            supports_constraints=False,
            supports_release_or_unconstrained_solve=False,
            supports_plastic_rest_curvature=False,
            supports_custom_rest_curvature=False,
            supports_bending_stiffness=False,
            supports_twisting_stiffness=False,
            supports_stretching_stiffness=False,
            requires_shear_stiffness=False,
            differentiable_claimed_by_code=False,
            differentiable_verified=False,
            forward_only=True,
            can_be_called_directly=True,
            needs_adapter=False,
            risks="Utility only; no release/energy solve.",
            recommended_role="sanity_check_only",
        ),
        _candidate(
            interface_name="DifferentiableVBDDLOWrapper.simulate_newton_vbd_release_forward",
            obj=DifferentiableVBDDLOWrapper.simulate_newton_vbd_release_forward,
            purpose="Project wrapper DLOState/plastic_state into Newton VBD rod release and convert back.",
            inputs="DLOState, DLOMaterialParams, ReleaseRelaxationConfig",
            outputs="DLOState, info dict",
            supports_rod_or_cable=True,
            supports_constraints=True,
            supports_release_or_unconstrained_solve=True,
            supports_plastic_rest_curvature=True,
            supports_custom_rest_curvature=True,
            supports_bending_stiffness=True,
            supports_twisting_stiffness=True,
            supports_stretching_stiffness=True,
            requires_shear_stiffness=True,
            differentiable_claimed_by_code=False,
            differentiable_verified=False,
            forward_only=True,
            can_be_called_directly=True,
            needs_adapter=False,
            risks="Uses detach/numpy and Newton forward; suitable for sanity check, not torch autograd optimization.",
            recommended_role="sanity_check_only",
        ),
        _candidate(
            interface_name="simulate_release_relaxation",
            obj=simulate_release_relaxation,
            purpose="Select wrapper proxy/fallback/Newton forward release backend for planner-facing DLOState.",
            inputs="DLOState, material params, solver wrapper, ReleaseRelaxationConfig",
            outputs="DLOState or (DLOState, info)",
            supports_rod_or_cable=True,
            supports_constraints=False,
            supports_release_or_unconstrained_solve=True,
            supports_plastic_rest_curvature=True,
            supports_custom_rest_curvature=True,
            supports_bending_stiffness=True,
            supports_twisting_stiffness=True,
            supports_stretching_stiffness=True,
            requires_shear_stiffness=False,
            differentiable_claimed_by_code=True,
            differentiable_verified=True,
            forward_only=False,
            can_be_called_directly=True,
            needs_adapter=False,
            risks="Differentiable guarantee applies to wrapper proxy/fallback, not Newton/VBD forward branch.",
            recommended_role="release_solver",
        ),
    ]

    for row in rows:
        row["classification"] = _classification(row)

    classification_rows = []
    for row in rows:
        classification_rows.append(
            {
                "interface_name": row["interface_name"],
                "classification": row["classification"],
                "recommended_role": row["recommended_role"],
                "can_be_called_directly": row["can_be_called_directly"],
                "forward_only": row["forward_only"],
                "differentiable_verified": row["differentiable_verified"],
                "supports_plastic_rest_curvature": row["supports_plastic_rest_curvature"],
                "risks": row["risks"],
            }
        )

    (output_dir / "interface_inventory.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (output_dir / "interface_classification.json").write_text(json.dumps(classification_rows, indent=2), encoding="utf-8")
    _write_csv(output_dir / "interface_inventory.csv", rows)
    _write_csv(output_dir / "interface_classification.csv", classification_rows)
    print(json.dumps({"num_interfaces": len(rows), "output_dir": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()
