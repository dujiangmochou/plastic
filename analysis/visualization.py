from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from sim.dlo_state import DLOState
from targets.target_shapes import TargetShape


def _to_numpy(points) -> np.ndarray:
    if hasattr(points, "detach"):
        return points.detach().cpu().numpy()
    return np.asarray(points)


def _axis_limits(arrays: list[np.ndarray]) -> tuple[np.ndarray, float]:
    stacked = np.concatenate(arrays, axis=0)
    center = stacked.mean(axis=0)
    radius = float(np.max(np.ptp(stacked, axis=0))) * 0.6
    radius = max(radius, 1.0e-3)
    return center, radius


def _apply_equal_3d_axes(axis, arrays: list[np.ndarray]) -> None:
    center, radius = _axis_limits(arrays)
    axis.set_xlim(center[0] - radius, center[0] + radius)
    axis.set_ylim(center[1] - radius, center[1] + radius)
    axis.set_zlim(center[2] - radius, center[2] + radius)


def _plot_curve(axis, points: np.ndarray, *, label: str, color: str, linestyle: str = "-", linewidth: float = 2.0) -> None:
    axis.plot(points[:, 0], points[:, 1], points[:, 2], color=color, linestyle=linestyle, linewidth=linewidth, label=label)
    axis.scatter(points[[0, -1], 0], points[[0, -1], 1], points[[0, -1], 2], color=color, s=18)


def plot_final_shape_overlay(
    initial_state: DLOState,
    target_shape: TargetShape,
    release_state: DLOState,
    output_path: str | Path,
    *,
    loaded_state: DLOState | None = None,
) -> Path:
    """Save a 3D overlay plot for initial, target, and released shapes."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    initial = _to_numpy(initial_state.positions)
    target = _to_numpy(target_shape.centerline)
    release = _to_numpy(release_state.positions)
    arrays = [initial, target, release]
    if loaded_state is not None:
        arrays.append(_to_numpy(loaded_state.positions))

    figure = plt.figure(figsize=(7, 6))
    axis = figure.add_subplot(111, projection="3d")
    _plot_curve(axis, initial, label="Initial", color="#808080", linestyle="--", linewidth=1.8)
    _plot_curve(axis, target, label="Target", color="#1f77b4")
    if loaded_state is not None:
        _plot_curve(axis, _to_numpy(loaded_state.positions), label="Loaded", color="#ff7f0e", linestyle=":")
    _plot_curve(axis, release, label="Released", color="#2ca02c")

    _apply_equal_3d_axes(axis, arrays)
    axis.view_init(elev=24.0, azim=-60.0)
    axis.set_xlabel("x [m]")
    axis.set_ylabel("y [m]")
    axis.set_zlabel("z [m]")
    axis.set_title(f"Residual Shape Overlay: {target_shape.name}")
    axis.legend(loc="upper left")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def plot_target_shape(target_shape: TargetShape, output_path: str | Path) -> Path:
    """Save a standalone target-shape visualization."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    points = _to_numpy(target_shape.centerline)

    figure = plt.figure(figsize=(6, 5))
    axis = figure.add_subplot(111, projection="3d")
    _plot_curve(axis, points, label=target_shape.name, color="#1f77b4")
    _apply_equal_3d_axes(axis, [points])
    axis.view_init(elev=24.0, azim=-60.0)
    axis.set_title(f"Target Shape: {target_shape.name}")
    axis.legend(loc="upper left")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def plot_loss_curve(history: list[dict], output_path: str | Path) -> Path:
    """Save the optimization loss curves."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    if not history:
        raise ValueError("history must not be empty")

    iterations = [row["iteration"] for row in history]
    total = [row["total_loss"] for row in history]
    centerline = [row["centerline_loss"] for row in history]
    curvature = [row["curvature_loss"] for row in history]
    endpoint = [row["endpoint_loss"] for row in history]
    strain_penalty = [row.get("strain_penalty", 0.0) for row in history]
    action_smoothness = [row.get("action_smoothness_loss", 0.0) for row in history]
    orientation = [row.get("orientation_loss", 0.0) for row in history]
    signed_curvature = [row.get("signed_curvature_loss", 0.0) for row in history]
    bend_region = [row.get("bend_region_curvature_loss", 0.0) for row in history]

    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.plot(iterations, total, label="total_loss", color="#111111", linewidth=2.0)
    axis.plot(iterations, centerline, label="centerline_loss", color="#1f77b4")
    axis.plot(iterations, curvature, label="curvature_loss", color="#2ca02c")
    axis.plot(iterations, endpoint, label="endpoint_loss", color="#d62728")
    axis.plot(iterations, orientation, label="orientation_loss", color="#17becf")
    axis.plot(iterations, signed_curvature, label="signed_curvature_loss", color="#bcbd22")
    axis.plot(iterations, bend_region, label="bend_region_curvature_loss", color="#e377c2")
    axis.plot(iterations, strain_penalty, label="strain_penalty", color="#9467bd")
    axis.plot(iterations, action_smoothness, label="action_smoothness_loss", color="#8c564b")
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Loss")
    axis.set_title("Residual Shape Optimization Loss")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def plot_release_energy_curve(energy_curve: list[float], output_path: str | Path) -> Path:
    """Save release relaxation energy over steps."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.plot(np.arange(len(energy_curve)), energy_curve, color="#1f77b4", linewidth=2.0)
    axis.set_xlabel("Release Step")
    axis.set_ylabel("Energy")
    axis.set_title("Release Energy Curve")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def plot_release_convergence_diagnostics(release_info: dict, output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    energy = np.asarray(release_info.get("energy_curve", []), dtype=np.float64)
    grad = np.asarray(release_info.get("grad_norm_curve", []), dtype=np.float64)
    step = np.asarray(release_info.get("step_norm_curve", []), dtype=np.float64)
    figure, axes = plt.subplots(3, 1, figsize=(7, 7.5), sharex=True)
    axes[0].plot(np.arange(len(energy)), energy, color="#1f77b4")
    axes[0].set_ylabel("Energy")
    axes[0].grid(alpha=0.25)
    axes[1].plot(np.arange(len(grad)), grad, color="#d62728")
    axes[1].set_ylabel("Grad/target gap")
    axes[1].grid(alpha=0.25)
    axes[2].plot(np.arange(len(step)), step, color="#2ca02c")
    axes[2].set_ylabel("Step norm")
    axes[2].set_xlabel("Release step")
    axes[2].grid(alpha=0.25)
    axes[0].set_title("Release Convergence Diagnostics")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def plot_region_release_diagnostics(region_diagnostics: list[dict] | None, output_dir: str | Path) -> None:
    if not region_diagnostics:
        return
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    labels = [str(row.get("region_name", row.get("region_id", index))) for index, row in enumerate(region_diagnostics)]
    x = np.arange(len(labels))

    def _bar(values_key: str, filename: str, title: str, ylabel: str) -> None:
        values = [0.0 if row.get(values_key) is None else float(row[values_key]) for row in region_diagnostics]
        figure, axis = plt.subplots(figsize=(max(6.0, 0.8 * len(labels)), 4.2))
        axis.bar(x, values, color="#1f77b4")
        axis.set_xticks(x)
        axis.set_xticklabels(labels, rotation=25, ha="right")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        figure.tight_layout()
        figure.savefig(output / filename, dpi=180)
        plt.close(figure)

    _bar("region_release_efficiency", "region_release_efficiency_barplot.png", "Region Release Efficiency", "released / plastic")
    _bar("region_bend_angle_ratio", "region_bend_angle_ratio_barplot.png", "Region Bend Angle Ratio", "released / target")

    target = [0.0 if row.get("target_region_bend_angle") is None else float(row["target_region_bend_angle"]) for row in region_diagnostics]
    plastic = [
        0.0 if row.get("plastic_region_bend_angle_before_release") is None else float(row["plastic_region_bend_angle_before_release"])
        for row in region_diagnostics
    ]
    released = [
        0.0 if row.get("released_region_bend_angle") is None else float(row["released_region_bend_angle"])
        for row in region_diagnostics
    ]
    figure, axis = plt.subplots(figsize=(max(6.0, 0.8 * len(labels)), 4.2))
    width = 0.25
    axis.bar(x - width, target, width, label="target")
    axis.bar(x, plastic, width, label="plastic")
    axis.bar(x + width, released, width, label="released")
    axis.set_xticks(x)
    axis.set_xticklabels(labels, rotation=25, ha="right")
    axis.set_ylabel("Integrated signed curvature [rad]")
    axis.set_title("Region Plastic vs Released Angles")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "region_plastic_vs_released_angles.png", dpi=180)
    plt.close(figure)


def _trace_float(value, default: float = 0.0) -> float:
    if value is None:
        return default
    if hasattr(value, "detach"):
        array = value.detach().cpu().reshape(-1)
        return float(array[0]) if array.numel() else default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def plot_stage_region_traces(stage_region_traces: list[dict] | None, output_dir: str | Path) -> None:
    """Save stage-wise plastic curvature tracing plots."""

    if not stage_region_traces:
        return
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    region_names = []
    for trace in stage_region_traces:
        angles = trace.get("region_plastic_bend_angle_all_regions_after_stage")
        if isinstance(angles, dict):
            for name in angles:
                if name not in region_names:
                    region_names.append(str(name))
    if not region_names:
        return

    stage_ids = [int(_trace_float(trace.get("stage_id"), index)) for index, trace in enumerate(stage_region_traces)]
    x = np.arange(len(region_names))
    width = 0.8 / max(len(stage_region_traces), 1)
    figure, axis = plt.subplots(figsize=(max(7.0, 0.8 * len(region_names)), 4.5))
    for offset, trace in enumerate(stage_region_traces):
        angles = trace.get("region_plastic_bend_angle_all_regions_after_stage") or {}
        values = [_trace_float(angles.get(name)) for name in region_names]
        axis.bar(x - 0.4 + width * (offset + 0.5), values, width, label=f"stage {stage_ids[offset] + 1}")
    axis.axhline(0.0, color="#808080", linewidth=1.0)
    axis.set_xticks(x)
    axis.set_xticklabels(region_names, rotation=25, ha="right")
    axis.set_ylabel("Plastic bend angle after stage [rad]")
    axis.set_title("Stage-wise Region Plastic Angles")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "stage_region_plastic_angles.png", dpi=180)
    plt.close(figure)

    leakage = [_trace_float(trace.get("stage_cross_region_write_leakage")) for trace in stage_region_traces]
    figure, axis = plt.subplots(figsize=(6.5, 4.2))
    axis.bar([stage + 1 for stage in stage_ids], leakage, color="#d62728")
    axis.set_xlabel("Stage")
    axis.set_ylabel("Outside / inside plastic increment")
    axis.set_title("Stage Cross-region Write Leakage")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output / "stage_cross_region_leakage.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(max(7.0, 0.8 * len(region_names)), 4.5))
    for offset, trace in enumerate(stage_region_traces):
        norms = trace.get("region_plastic_curvature_norms_after_stage") or {}
        values = [_trace_float(norms.get(name)) for name in region_names]
        axis.plot(region_names, values, marker="o", label=f"stage {stage_ids[offset] + 1}")
    axis.set_ylabel("Integrated |plastic curvature| [rad]")
    axis.set_title("Stage-wise Plastic Curvature Profiles")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "stagewise_plastic_curvature_profiles.png", dpi=180)
    plt.close(figure)


def plot_region_retention_diagnostics(region_retention_diagnostics: list[dict] | None, output_dir: str | Path) -> None:
    if not region_retention_diagnostics:
        return
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    labels = [
        str(row.get("region_name", row.get("region_id", index)))
        for index, row in enumerate(region_retention_diagnostics)
    ]
    values = [_trace_float(row.get("region_retention_after_later_stages")) for row in region_retention_diagnostics]
    signed = [_trace_float(row.get("signed_region_retention")) for row in region_retention_diagnostics]
    x = np.arange(len(labels))
    figure, axis = plt.subplots(figsize=(max(6.0, 0.8 * len(labels)), 4.2))
    axis.bar(x - 0.18, values, 0.36, label="absolute retention")
    axis.bar(x + 0.18, signed, 0.36, label="signed retention")
    axis.axhline(1.0, color="#808080", linestyle="--", linewidth=1.0)
    axis.set_xticks(x)
    axis.set_xticklabels(labels, rotation=25, ha="right")
    axis.set_ylabel("Retention")
    axis.set_title("Region Plastic Curvature Retention")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "region_retention_barplot.png", dpi=180)
    plt.close(figure)

    after_target = [
        _trace_float(row.get("plastic_region_bend_angle_after_target_stage"))
        for row in region_retention_diagnostics
    ]
    before_release = [
        _trace_float(row.get("plastic_region_bend_angle_before_release"))
        for row in region_retention_diagnostics
    ]
    figure, axis = plt.subplots(figsize=(max(6.0, 0.8 * len(labels)), 4.2))
    axis.plot(labels, after_target, marker="o", label="after target stage")
    axis.plot(labels, before_release, marker="o", label="before release")
    axis.axhline(0.0, color="#808080", linewidth=1.0)
    axis.set_ylabel("Integrated plastic bend angle [rad]")
    axis.set_title("Stagewise Region Angle Trace")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "stagewise_region_angle_trace.png", dpi=180)
    plt.close(figure)


def plot_plastic_update_mask_profiles(rollout_info: dict, output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    profiles = rollout_info.get("plastic_update_mask_profiles")
    figure, axis = plt.subplots(figsize=(8, 4.5))
    if profiles is not None:
        values = _to_numpy(profiles)
        s = np.linspace(0.0, 1.0, values.shape[1])
        for index, profile in enumerate(values):
            axis.plot(s, profile, label=f"stage {index + 1} mask")
    axis.set_xlabel("Normalized Segment Position")
    axis.set_ylabel("Active plastic update mask")
    axis.set_ylim(-0.05, 1.05)
    axis.set_title("Plastic Update Mask Profiles")
    axis.grid(alpha=0.25)
    if profiles is not None:
        axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def plot_loaded_vs_released_overlay(
    target_shape: TargetShape,
    loaded_state: DLOState,
    release_state: DLOState,
    output_path: str | Path,
    *,
    initial_state: DLOState | None = None,
) -> Path:
    """Save a 3D overlay for target, loaded, and released shapes."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    target = _to_numpy(target_shape.centerline)
    loaded = _to_numpy(loaded_state.positions)
    released = _to_numpy(release_state.positions)
    arrays = [target, loaded, released]
    if initial_state is not None:
        arrays.append(_to_numpy(initial_state.positions))

    figure = plt.figure(figsize=(7, 6))
    axis = figure.add_subplot(111, projection="3d")
    if initial_state is not None:
        _plot_curve(axis, _to_numpy(initial_state.positions), label="Initial", color="#808080", linestyle="--", linewidth=1.5)
    _plot_curve(axis, target, label="Target", color="#1f77b4")
    _plot_curve(axis, loaded, label="Grasped Final", color="#ff7f0e", linestyle=":")
    _plot_curve(axis, released, label="Released Final", color="#2ca02c")
    _apply_equal_3d_axes(axis, arrays)
    axis.view_init(elev=24.0, azim=-60.0)
    axis.set_xlabel("x [m]")
    axis.set_ylabel("y [m]")
    axis.set_zlabel("z [m]")
    axis.set_title(f"Loaded vs Released: {target_shape.name}")
    axis.legend(loc="upper left")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def _shade_bend_regions(axis, target_shape, y_min: float, y_max: float) -> None:
    if target_shape is None:
        return
    regions = target_shape.metadata.get("bend_regions")
    if not isinstance(regions, list):
        return
    for region in regions:
        center = float(region.get("center_s", 0.5))
        width = float(region.get("width_s", 0.1))
        sign = float(region.get("target_sign", 1.0))
        color = "#2ca02c" if sign >= 0 else "#d62728"
        axis.axvspan(center - 0.5 * width, center + 0.5 * width, color=color, alpha=0.12)
    axis.set_ylim(y_min, y_max)


def plot_plastic_strain_distribution(plastic_strain, output_path: str | Path, *, target_shape=None) -> Path:
    """Save per-segment bending plastic curvature."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    strain = _to_numpy(plastic_strain)
    segment_index = np.linspace(0.0, 1.0, strain.shape[0])
    bend1 = strain[:, 0]
    bend2 = strain[:, 1]
    curvature_norm = np.linalg.norm(strain[:, 0:2], axis=1)

    figure, axis = plt.subplots(figsize=(8, 4.5))
    y_min = float(min(np.min(bend1), np.min(bend2), np.min(curvature_norm), -1.0e-6))
    y_max = float(max(np.max(bend1), np.max(bend2), np.max(curvature_norm), 1.0e-6))
    _shade_bend_regions(axis, target_shape, y_min, y_max)
    axis.plot(segment_index, bend1, label="plastic bend1", color="#1f77b4")
    axis.plot(segment_index, bend2, label="plastic bend2", color="#ff7f0e")
    axis.plot(segment_index, curvature_norm, label="plastic curvature norm", color="#2ca02c")
    axis.set_xlabel("Normalized Segment Position")
    axis.set_ylabel("Plastic Curvature")
    axis.set_title("Bending Plastic Curvature Distribution")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def _signed_curvature_numpy(points: np.ndarray) -> np.ndarray:
    if points.shape[0] < 3:
        return np.zeros((0,), dtype=np.float64)
    prev_vec = points[1:-1] - points[:-2]
    next_vec = points[2:] - points[1:-1]
    prev_len = np.maximum(np.linalg.norm(prev_vec, axis=-1), 1.0e-8)
    next_len = np.maximum(np.linalg.norm(next_vec, axis=-1), 1.0e-8)
    prev_tangent = prev_vec / prev_len[:, None]
    next_tangent = next_vec / next_len[:, None]
    cross_z = np.cross(prev_tangent, next_tangent)[:, 2]
    dot = np.clip(np.sum(prev_tangent * next_tangent, axis=-1), -1.0 + 1.0e-8, 1.0 - 1.0e-8)
    return np.arctan2(cross_z, dot) / (0.5 * (prev_len + next_len))


def plot_released_curvature_profile(target_shape, released_state, output_path: str | Path, *, decoded_action: dict | None = None) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    target = _to_numpy(target_shape.centerline)
    released = _to_numpy(released_state.positions)
    target_curv = _signed_curvature_numpy(target)
    released_curv = _signed_curvature_numpy(released)
    count = min(target_curv.shape[0], released_curv.shape[0])
    s = np.linspace(0.0, 1.0, count)
    figure, axis = plt.subplots(figsize=(8, 4.5))
    y_values = np.concatenate((target_curv[:count], released_curv[:count])) if count else np.array([0.0])
    _shade_bend_regions(axis, target_shape, float(y_values.min()), float(y_values.max()))
    axis.plot(s, target_curv[:count], label="target signed curvature", color="#1f77b4")
    axis.plot(s, released_curv[:count], label="released signed curvature", color="#2ca02c")
    if decoded_action is not None and decoded_action.get("bend_centers_s") is not None:
        centers = _to_numpy(decoded_action["bend_centers_s"]).reshape(-1)
        widths = _to_numpy(decoded_action["bend_widths_s"]).reshape(-1)
        for index, center in enumerate(centers):
            axis.axvline(center, color="#111111", linestyle="--", linewidth=1.0)
            if index < len(widths):
                axis.axvspan(center - 0.5 * widths[index], center + 0.5 * widths[index], color="#111111", alpha=0.08)
    axis.axhline(0.0, color="#808080", linewidth=1.0)
    axis.set_xlabel("Normalized Arc Position")
    axis.set_ylabel("Signed Curvature")
    axis.set_title(f"Released Curvature Profile: {target_shape.name}")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def plot_bend_kernel_profiles(rollout_info: dict, output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    profiles = rollout_info.get("bend_kernel_profiles")
    figure, axis = plt.subplots(figsize=(8, 4.5))
    if profiles is not None:
        values = _to_numpy(profiles)
        s = np.linspace(0.0, 1.0, values.shape[1])
        for index, profile in enumerate(values):
            axis.plot(s, profile, label=f"kernel {index + 1}")
        if values.shape[0] > 1:
            axis.fill_between(s, 0.0, np.prod(values[:2], axis=0), alpha=0.18, color="#d62728", label="pair overlap")
    axis.set_xlabel("Normalized Segment Position")
    axis.set_ylabel("Kernel Weight")
    axis.set_title("Sequential Bend Kernel Profiles")
    axis.grid(alpha=0.25)
    if profiles is not None:
        axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def plot_sequential_stage_curvature_evolution(rollout_info: dict, output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage_plastic = rollout_info.get("sequential_stage_plastic")
    figure, axis = plt.subplots(figsize=(8, 4.5))
    if stage_plastic is not None:
        values = _to_numpy(stage_plastic)
        s = np.linspace(0.0, 1.0, values.shape[1])
        for index, plastic in enumerate(values):
            axis.plot(s, plastic[:, 0], label=f"stage {index + 1} plastic bend1")
        final_norm = np.linalg.norm(values[-1, :, :2], axis=-1)
        axis.plot(s, final_norm, label="final plastic curvature norm", color="#111111", linewidth=2.0)
    axis.set_xlabel("Normalized Segment Position")
    axis.set_ylabel("Plastic Curvature")
    axis.set_title("Sequential Stage Plastic Curvature Evolution")
    axis.grid(alpha=0.25)
    if stage_plastic is not None:
        axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def plot_release_gap_diagnostics(
    target_shape,
    loaded_state,
    released_state,
    output_path: str | Path,
    *,
    elastic_rebound_distance: float | None = None,
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    target = _to_numpy(target_shape.centerline)
    loaded = _to_numpy(loaded_state.positions)
    released = _to_numpy(released_state.positions)
    figure = plt.figure(figsize=(7, 5.5))
    axis = figure.add_subplot(111, projection="3d")
    _plot_curve(axis, target, label="Target", color="#1f77b4")
    _plot_curve(axis, loaded, label="Grasped Final", color="#ff7f0e", linestyle=":")
    _plot_curve(axis, released, label="Released Final", color="#2ca02c")
    for start, end in zip(loaded[:: max(1, len(loaded) // 8)], released[:: max(1, len(released) // 8)], strict=False):
        axis.plot([start[0], end[0]], [start[1], end[1]], [start[2], end[2]], color="#808080", alpha=0.45, linewidth=0.8)
    _apply_equal_3d_axes(axis, [target, loaded, released])
    title = "Release Gap Diagnostics"
    if elastic_rebound_distance is not None:
        title += f" (rebound RMSE={elastic_rebound_distance:.4f})"
    axis.set_title(title)
    axis.legend(loc="upper left")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def plot_sequential_bend_stage_overlay(target_shape, rollout_info: dict, released_state, output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage_positions = rollout_info.get("sequential_stage_positions")
    if stage_positions is None:
        return output
    stages = _to_numpy(stage_positions)
    target = _to_numpy(target_shape.centerline)
    released = _to_numpy(released_state.positions)
    figure = plt.figure(figsize=(7, 5.5))
    axis = figure.add_subplot(111, projection="3d")
    arrays = [target, released]
    _plot_curve(axis, target, label="Target", color="#1f77b4", linewidth=2.0)
    for index, stage in enumerate(stages):
        arrays.append(stage)
        color = ["#ff7f0e", "#9467bd", "#8c564b", "#e377c2"][index % 4]
        _plot_curve(axis, stage, label=f"Stage {index + 1}", color=color, linewidth=1.4, linestyle=":")
    _plot_curve(axis, released, label="Released", color="#2ca02c", linewidth=2.0)
    _apply_equal_3d_axes(axis, arrays)
    axis.set_title(f"Sequential Bend Stages: {target_shape.name}")
    axis.legend(loc="upper left")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def plot_objective_gap_comparison(
    labels: list[str],
    grasped_values: list[float],
    released_values: list[float],
    output_path: str | Path,
) -> Path:
    """Save a side-by-side bar plot comparing grasped and released RMSE."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    x = np.arange(len(labels))
    width = 0.36
    figure, axis = plt.subplots(figsize=(max(7.0, 1.6 * len(labels)), 4.5))
    axis.bar(x - width / 2.0, grasped_values, width, label="grasped_rmse", color="#ff7f0e")
    axis.bar(x + width / 2.0, released_values, width, label="released_rmse", color="#2ca02c")
    axis.set_xticks(x)
    axis.set_xticklabels(labels, rotation=20, ha="right")
    axis.set_ylabel("RMSE [m]")
    axis.set_title("Loaded vs Released Objective Gap")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def plot_metric_bars(
    labels: list[str],
    values: list[float],
    output_path: str | Path,
    *,
    title: str,
    ylabel: str,
) -> Path:
    """Save a simple bar plot for aggregated experiment metrics."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    width = max(7.0, 0.55 * len(labels))
    figure, axis = plt.subplots(figsize=(width, 4.5))
    x = np.arange(len(labels))
    axis.bar(x, values, color="#1f77b4")
    axis.set_xticks(x)
    axis.set_xticklabels(labels, rotation=35, ha="right")
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output
