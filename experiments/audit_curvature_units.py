from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.logging_utils import ensure_dir
from analysis.metrics import polyline_length, signed_curvature_profile
from experiments.common import build_pipeline, get_target_kwargs, load_yaml_config
from sim.dlo_state import DLOState
from sim.dlo_strain import compute_dlo_strain
from targets.target_shapes import make_target_shape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit curvature units for bending-plastic residual shape targets.")
    parser.add_argument("--targets", nargs="+", default=["s_shape_piecewise_bend", "multi_bend_shape", "c_shape", "u_shape"])
    parser.add_argument("--config", type=Path, default=Path("experiments/configs/residual_shape_bending_plastic_sequential_v3.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/curvature_unit_audit"))
    return parser.parse_args()


def _region_angles(curvature: torch.Tensor, length: float, regions) -> tuple[dict, dict]:
    if curvature.numel() == 0 or not isinstance(regions, list):
        return {}, {}
    fractions = torch.linspace(0.0, 1.0, curvature.numel() + 2, device=curvature.device, dtype=curvature.dtype)[1:-1]
    physical_ds = float(length) / max(curvature.numel() + 1, 1)
    normalized_ds = 1.0 / max(curvature.numel() + 1, 1)
    physical = {}
    normalized = {}
    for index, region in enumerate(regions):
        name = str(region.get("name", f"region_{index}"))
        center = float(region.get("center_s", 0.5))
        width = float(region.get("width_s", 0.1))
        mask = torch.abs(fractions - center) <= 0.5 * width
        if bool(mask.any()):
            physical[name] = float(torch.sum(curvature[mask]).detach().cpu()) * physical_ds
            normalized[name] = float(torch.sum(curvature[mask]).detach().cpu()) * normalized_ds
    return physical, normalized


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)
    config = load_yaml_config(args.config)
    pipeline = build_pipeline(config)
    sim = pipeline["sim"]
    rows = []
    region_rows = []

    figure, axis = plt.subplots(figsize=(8, 4.8))
    for target_name in args.targets:
        target = make_target_shape(
            target_name,
            sim.num_points,
            sim.config.dlo_length,
            pipeline["device"],
            pipeline["dtype"],
            shape_kwargs=get_target_kwargs(config, target_name),
        )
        length = float(polyline_length(target.centerline).detach().cpu())
        signed = signed_curvature_profile(target.centerline)
        target_state = DLOState(
            positions=target.centerline,
            orientations=target.orientations,
            velocities=None,
            angular_velocities=None,
            plastic_strain=sim.initial_state.plastic_strain,
        )
        strain = compute_dlo_strain(target_state, sim.rest_lengths)
        regions = target.metadata.get("bend_regions")
        physical_angles, normalized_angles = _region_angles(signed, length, regions)
        if signed.numel() > 0:
            s = torch.linspace(0.0, 1.0, signed.numel()).detach().cpu()
            axis.plot(s, signed.detach().cpu(), label=target_name)

        row = {
            "target": target_name,
            "dlo_length": float(sim.config.dlo_length),
            "num_segments": int(sim.config.num_segments),
            "segment_rest_length": float(sim.rest_lengths[0].detach().cpu()),
            "target_centerline_length": length,
            "target_curvature_norm": float(torch.linalg.norm(signed).detach().cpu()) if signed.numel() else 0.0,
            "target_signed_curvature_norm": float(torch.linalg.norm(signed).detach().cpu()) if signed.numel() else None,
            "target_region_bend_angles": json.dumps(physical_angles),
            "target_region_bend_angles_using_physical_ds": json.dumps(physical_angles),
            "target_region_bend_angles_using_normalized_ds": json.dumps(normalized_angles),
            "max_abs_target_curvature": float(torch.max(torch.abs(signed)).detach().cpu()) if signed.numel() else 0.0,
            "mean_abs_target_curvature": float(torch.mean(torch.abs(signed)).detach().cpu()) if signed.numel() else 0.0,
            "target_strain_bending_norm": float(torch.linalg.norm(strain[:, :2]).detach().cpu()),
            "max_abs_target_strain_bending": float(torch.max(torch.abs(strain[:, :2])).detach().cpu()),
            "target_curvature_unit_assumption": "1/m using physical segment lengths",
            "physical_vs_normalized_ds_scale": float(sim.config.dlo_length),
            "warning": "normalized_ds bend angles are larger by approximately 1 / dlo_length; use physical ds for radians.",
        }
        rows.append(row)
        for region_name, physical_angle in physical_angles.items():
            region_rows.append(
                {
                    "target": target_name,
                    "region": region_name,
                    "physical_ds_bend_angle": physical_angle,
                    "normalized_ds_bend_angle": normalized_angles.get(region_name),
                    "normalized_over_physical": None
                    if abs(physical_angle) < 1.0e-8
                    else normalized_angles.get(region_name, 0.0) / physical_angle,
                }
            )

    axis.axhline(0.0, color="#808080", linewidth=1.0)
    axis.set_xlabel("Normalized arc position")
    axis.set_ylabel("Signed curvature [1/m]")
    axis.set_title("Target Signed Curvature Profiles")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "target_curvature_profiles.png", dpi=180)
    plt.close(figure)

    _write_csv(output_dir / "curvature_unit_audit.csv", rows)
    _write_csv(output_dir / "region_bend_angle_table.csv", region_rows)
    (output_dir / "curvature_unit_audit.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps({"num_targets": len(rows), "output_dir": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()
