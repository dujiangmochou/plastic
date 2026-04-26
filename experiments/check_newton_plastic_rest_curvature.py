from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.logging_utils import ensure_dir
from analysis.metrics import centerline_rmse, compute_shape_metrics, signed_curvature_profile
from experiments.common import build_pipeline, get_target_kwargs, load_yaml_config
from experiments.diagnose_direct_plastic_release import construct_plastic_strain, ensure_diagnostic_regions
from sim.release_relaxation import simulate_release_relaxation
from targets.target_shapes import make_target_shape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check whether Newton/VBD forward release responds to plastic rest curvature.")
    parser.add_argument("--target", default="c_shape")
    parser.add_argument("--plastic-scales", nargs="+", type=float, default=[0.0, 0.1, 0.2, 0.5, 1.0])
    parser.add_argument("--config", type=Path, default=Path("experiments/configs/residual_shape_bending_plastic_wrapper_v7.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/newton_plastic_rest_curvature_check"))
    return parser.parse_args()


def _write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_scale(rows: list[dict], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for backend in sorted({row["backend"] for row in rows}):
        subset = sorted((row for row in rows if row["backend"] == backend), key=lambda row: row["plastic_scale"])
        ax.plot(
            [float(row["plastic_scale"]) for row in subset],
            [float(row["released_curvature_norm"]) for row in subset],
            marker="o",
            label=backend,
        )
    ax.set_xlabel("plastic scale")
    ax.set_ylabel("released curvature norm")
    ax.set_title("Plastic Scale vs Released Curvature")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_overlays(overlays: dict[str, torch.Tensor], output_path: Path) -> None:
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    for label, positions in overlays.items():
        arr = positions.detach().cpu().numpy()
        ax.plot(arr[:, 0], arr[:, 1], arr[:, 2], label=label)
    ax.set_title("Plastic Rest Curvature Release Overlays")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)
    config = load_yaml_config(args.config)
    pipeline = build_pipeline(config)
    sim = pipeline["sim"]
    target = make_target_shape(
        args.target,
        sim.num_points,
        sim.config.dlo_length,
        pipeline["device"],
        pipeline["dtype"],
        shape_kwargs=get_target_kwargs(config, args.target),
    )
    ensure_diagnostic_regions(target)
    straight = sim.make_initial_state()
    rows = []
    overlays = {"straight": straight.positions, "target": target.centerline}
    for scale in args.plastic_scales:
        plastic = construct_plastic_strain(
            sim,
            target,
            pattern="target_like_plastic_curvature",
            plastic_scale=float(scale),
            component="convention",
        )
        state = straight.replace(plastic_strain=plastic)
        for backend in ["curvature_integration_proxy", "newton_vbd_forward"]:
            release_config = pipeline["release_config"]
            release_config.solver_name = backend
            start = time.perf_counter()
            try:
                released, info = simulate_release_relaxation(
                    state,
                    pipeline["material_params"],
                    sim,
                    release_config,
                    return_info=True,
                )
                runtime = time.perf_counter() - start
                metrics = compute_shape_metrics(
                    released,
                    target,
                    loaded_state=state,
                    material_params=pipeline["material_params"],
                    rest_lengths=sim.rest_lengths,
                )
                curve = signed_curvature_profile(released.positions)
                released_region_angle = None
                angles = metrics.get("released_region_bend_angles")
                if isinstance(angles, dict) and angles:
                    released_region_angle = sum(float(value) for value in angles.values())
                row = {
                    "plastic_scale": float(scale),
                    "backend": backend,
                    "released_centerline_rmse_to_straight": float(centerline_rmse(released.positions, straight.positions).detach().cpu()),
                    "released_centerline_rmse_to_target": metrics.get("centerline_rmse"),
                    "released_curvature_norm": float(torch.linalg.norm(curve).detach().cpu()) if curve.numel() else 0.0,
                    "released_region_bend_angle": released_region_angle,
                    "length_error": metrics.get("length_error"),
                    "no_nan": bool(torch.isfinite(released.positions).all()),
                    "plastic_state_used_by_backend": bool(
                        backend == "curvature_integration_proxy"
                        or info.get("plastic_state_used_by_newton_backend", False)
                    ),
                    "runtime_sec": runtime,
                    "notes": info.get("notes"),
                }
                if len(overlays) < 10:
                    overlays[f"{backend}/scale_{scale:g}"] = released.positions
            except Exception as exc:
                row = {
                    "plastic_scale": float(scale),
                    "backend": backend,
                    "released_centerline_rmse_to_straight": None,
                    "released_centerline_rmse_to_target": None,
                    "released_curvature_norm": None,
                    "released_region_bend_angle": None,
                    "length_error": None,
                    "no_nan": False,
                    "plastic_state_used_by_backend": False,
                    "runtime_sec": time.perf_counter() - start,
                    "notes": str(exc),
                }
            rows.append(row)
    _write_csv(output_dir / "results.csv", rows)
    (output_dir / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    _plot_scale(rows, output_dir / "plastic_scale_vs_released_curvature.png")
    _plot_overlays(overlays, output_dir / "release_overlays.png")
    print(json.dumps({"num_rows": len(rows), "output_dir": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()
