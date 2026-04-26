from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from sim.dlo_state import DLOState
from targets.target_shapes import TargetShape

try:
    import imageio.v2 as imageio
except ImportError:  # pragma: no cover - runtime scripts require imageio
    imageio = None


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


def _render_frame(
    current: np.ndarray,
    initial: np.ndarray,
    target: np.ndarray,
    title: str,
    axis_limits: tuple[np.ndarray, float],
) -> np.ndarray:
    figure = plt.figure(figsize=(6, 6))
    axis = figure.add_subplot(111, projection="3d")
    axis.plot(initial[:, 0], initial[:, 1], initial[:, 2], color="#808080", linestyle="--", linewidth=1.5, label="Initial")
    axis.plot(target[:, 0], target[:, 1], target[:, 2], color="#1f77b4", linewidth=2.0, label="Target")
    axis.plot(current[:, 0], current[:, 1], current[:, 2], color="#ff7f0e", linewidth=2.4, label="Current")
    axis.scatter(current[[0, -1], 0], current[[0, -1], 1], current[[0, -1], 2], color="#ff7f0e", s=18)

    center, radius = axis_limits
    axis.set_xlim(center[0] - radius, center[0] + radius)
    axis.set_ylim(center[1] - radius, center[1] + radius)
    axis.set_zlim(center[2] - radius, center[2] + radius)
    axis.view_init(elev=24.0, azim=-60.0)
    axis.set_xlabel("x [m]")
    axis.set_ylabel("y [m]")
    axis.set_zlabel("z [m]")
    axis.set_title(title)
    axis.legend(loc="upper left")
    figure.tight_layout()
    figure.canvas.draw()
    buffer = np.frombuffer(figure.canvas.buffer_rgba(), dtype=np.uint8)
    frame = buffer.reshape(figure.canvas.get_width_height()[::-1] + (4,))[:, :, :3].copy()
    plt.close(figure)
    return frame


def _release_interpolation(loaded: np.ndarray, released: np.ndarray, frame_count: int) -> list[np.ndarray]:
    if frame_count <= 1:
        return [released]
    frames = []
    for alpha in np.linspace(0.0, 1.0, frame_count):
        frames.append((1.0 - alpha) * loaded + alpha * released)
    return frames


def save_rollout_video(
    initial_state: DLOState,
    target_shape: TargetShape,
    release_state: DLOState,
    rollout_info: dict,
    output_path: str | Path,
    *,
    loaded_state: DLOState | None = None,
    fps: int = 12,
    release_frame_count: int = 18,
) -> Path:
    """Save a rollout video. Falls back to GIF if MP4 encoding is unavailable."""

    if imageio is None:
        raise RuntimeError("imageio is required for rollout video export")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    initial = _to_numpy(initial_state.positions)
    target = _to_numpy(target_shape.centerline)
    released = _to_numpy(release_state.positions)
    manipulation_positions = rollout_info.get("manipulation_positions")
    if manipulation_positions is None:
        raise ValueError("rollout_info must contain manipulation_positions")
    manipulation_frames = _to_numpy(manipulation_positions)
    loaded = _to_numpy(loaded_state.positions) if loaded_state is not None else manipulation_frames[-1]

    arrays = [initial, target, released, loaded] + [frame for frame in manipulation_frames]
    axis_limits = _axis_limits(arrays)

    frames: list[np.ndarray] = []
    for index, current in enumerate(manipulation_frames):
        frames.append(_render_frame(current, initial, target, f"Manipulation Step {index}", axis_limits))
    for index, current in enumerate(_release_interpolation(loaded, released, release_frame_count)):
        frames.append(_render_frame(current, initial, target, f"Release Step {index}", axis_limits))
    for _ in range(max(fps // 2, 1)):
        frames.append(_render_frame(released, initial, target, "Released Residual Shape", axis_limits))

    try:
        imageio.mimsave(output, frames, fps=fps, macro_block_size=1)
        return output
    except Exception:
        gif_output = output.with_suffix(".gif")
        imageio.mimsave(gif_output, frames, fps=fps)
        return gif_output
