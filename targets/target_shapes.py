from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from sim.rotation import make_node_frames_from_tangents, rotation_matrix_from_rotvec

Tensor = torch.Tensor


@dataclass(slots=True)
class TargetShape:
    name: str
    centerline: Tensor
    tangents: Tensor | None = None
    orientations: Tensor | None = None
    metadata: dict = field(default_factory=dict)


def _polyline_length(points: Tensor) -> Tensor:
    return torch.linalg.norm(points[1:] - points[:-1], dim=-1).sum()


def _resample_polyline(points: Tensor, num_points: int) -> Tensor:
    segment_lengths = torch.linalg.norm(points[1:] - points[:-1], dim=-1)
    cumulative = torch.cat((points.new_zeros(1), torch.cumsum(segment_lengths, dim=0)), dim=0)
    total_length = cumulative[-1]
    samples = torch.linspace(0.0, float(total_length), num_points, device=points.device, dtype=points.dtype)
    indices = torch.searchsorted(cumulative, samples, right=True) - 1
    indices = indices.clamp(0, points.shape[0] - 2)
    local_start = cumulative[indices]
    local_length = segment_lengths[indices].clamp_min(1.0e-8)
    alpha = ((samples - local_start) / local_length).unsqueeze(-1)
    return (1.0 - alpha) * points[indices] + alpha * points[indices + 1]


def _tangents_from_points(points: Tensor) -> Tensor:
    forward = points[1:] - points[:-1]
    forward = forward / torch.linalg.norm(forward, dim=-1, keepdim=True).clamp_min(1.0e-8)
    return torch.cat((forward, forward[-1:]), dim=0)


def _normalize_length(points: Tensor, desired_length: float) -> Tensor:
    current_length = _polyline_length(points).clamp_min(1.0e-8)
    return points * (desired_length / current_length)


def _difficulty_value(name: str | None, mapping: dict[str, float], default: float) -> float:
    if name is None:
        return default
    return mapping.get(name, default)


def _make_dense_c_shape(device: torch.device, dtype: torch.dtype, *, difficulty: str | None = None, theta_end: float | None = None) -> Tensor:
    theta_max = theta_end if theta_end is not None else _difficulty_value(
        difficulty,
        {"mild": 0.55 * math.pi, "medium": 0.75 * math.pi, "strong": 1.05 * math.pi},
        0.75 * math.pi,
    )
    theta = torch.linspace(0.0, theta_max, 512, device=device, dtype=dtype)
    radius = 1.0
    return torch.stack((radius * torch.sin(theta), radius * (1.0 - torch.cos(theta)), torch.zeros_like(theta)), dim=-1)


def _make_dense_s_shape(device: torch.device, dtype: torch.dtype, *, difficulty: str | None = None, amplitude: float | None = None) -> Tensor:
    u = torch.linspace(0.0, 1.0, 512, device=device, dtype=dtype)
    x = u
    amplitude_value = amplitude if amplitude is not None else _difficulty_value(
        difficulty,
        {"mild": 0.16, "medium": 0.22, "strong": 0.30},
        0.22,
    )
    y = amplitude_value * torch.sin(2.0 * math.pi * u)
    return torch.stack((x, y, torch.zeros_like(x)), dim=-1)


def _make_dense_piecewise_signed_curvature(
    device: torch.device,
    dtype: torch.dtype,
    *,
    amplitude: float = 12.0,
    width_s: float = 0.12,
) -> Tensor:
    u = torch.linspace(0.0, 1.0, 512, device=device, dtype=dtype)
    ds = u[1] - u[0]
    curvature = amplitude * torch.exp(-0.5 * ((u - 0.32) / width_s).square())
    curvature = curvature - amplitude * torch.exp(-0.5 * ((u - 0.68) / width_s).square())
    theta = torch.cumsum(curvature * ds, dim=0)
    theta = theta - theta.mean()
    dx = torch.cos(theta) * ds
    dy = torch.sin(theta) * ds
    x = torch.cumsum(dx, dim=0)
    y = torch.cumsum(dy, dim=0)
    points = torch.stack((x, y, torch.zeros_like(x)), dim=-1)
    return points - points[:1]


def _make_dense_multi_bend_shape(device: torch.device, dtype: torch.dtype, *, amplitude: float = 0.24) -> Tensor:
    u = torch.linspace(0.0, 1.0, 512, device=device, dtype=dtype)
    x = u
    y = amplitude * (
        0.65 * torch.sin(2.0 * math.pi * u)
        + 0.35 * torch.sin(5.0 * math.pi * u)
    )
    z = 0.05 * torch.sin(3.0 * math.pi * u)
    return torch.stack((x, y, z), dim=-1)


def _make_dense_u_shape(device: torch.device, dtype: torch.dtype, *, difficulty: str | None = None, radius: float | None = None) -> Tensor:
    tail = torch.linspace(0.0, 0.25, 128, device=device, dtype=dtype)
    arc_theta = torch.linspace(0.0, math.pi, 256, device=device, dtype=dtype)
    left = torch.stack((torch.zeros_like(tail), tail, torch.zeros_like(tail)), dim=-1)
    radius_value = radius if radius is not None else _difficulty_value(
        difficulty,
        {"mild": 0.24, "medium": 0.30, "strong": 0.36},
        0.30,
    )
    arc = torch.stack((radius_value * torch.sin(arc_theta), 0.25 + radius_value * (1.0 - torch.cos(arc_theta)), torch.zeros_like(arc_theta)), dim=-1)
    right_tail = torch.stack(
        (
            torch.full_like(tail, 0.0),
            0.25 + 2.0 * radius_value + tail.flip(0),
            torch.zeros_like(tail),
        ),
        dim=-1,
    )
    raw = torch.cat((left, arc, right_tail), dim=0)
    raw[:, 0] = raw[:, 0] - raw[:, 0].min()
    return raw


def _make_dense_twist_3d(
    device: torch.device,
    dtype: torch.dtype,
    *,
    difficulty: str | None = None,
    y_amplitude: float | None = None,
    z_amplitude: float | None = None,
) -> Tensor:
    u = torch.linspace(0.0, 1.0, 512, device=device, dtype=dtype)
    x = u
    y_scale = y_amplitude if y_amplitude is not None else _difficulty_value(
        difficulty,
        {"mild": 0.12, "medium": 0.16, "strong": 0.22},
        0.16,
    )
    z_scale = z_amplitude if z_amplitude is not None else _difficulty_value(
        difficulty,
        {"mild": 0.08, "medium": 0.10, "strong": 0.14},
        0.10,
    )
    y = y_scale * torch.sin(2.0 * math.pi * u)
    z = z_scale * torch.sin(4.0 * math.pi * u)
    return torch.stack((x, y, z), dim=-1)


def _make_dense_offset_3d_shape(device: torch.device, dtype: torch.dtype) -> Tensor:
    u = torch.linspace(0.0, 1.0, 512, device=device, dtype=dtype)
    x = u + 0.08 * torch.sin(math.pi * u)
    y = 0.20 * torch.sin(2.0 * math.pi * u)
    z = 0.08 * (1.0 - torch.cos(2.0 * math.pi * u))
    return torch.stack((x, y, z), dim=-1)


def _apply_twist_profile(frames: Tensor, tangents: Tensor, twist_angles: Tensor) -> Tensor:
    rotated = []
    for frame, tangent, angle in zip(frames, tangents, twist_angles, strict=True):
        rot = rotation_matrix_from_rotvec(tangent * angle)
        rotated.append(torch.matmul(rot, frame))
    return torch.stack(rotated, dim=0)


def make_target_shape(
    name: str,
    num_points: int,
    length: float,
    device,
    dtype,
    *,
    shape_kwargs: dict | None = None,
) -> TargetShape:
    """Return a target residual shape."""

    torch_device = torch.device(device)
    torch_dtype = dtype if isinstance(dtype, torch.dtype) else torch.float32
    shape_kwargs = {} if shape_kwargs is None else dict(shape_kwargs)

    dense_builders = {
        "straight": lambda: torch.stack(
            (
                torch.linspace(0.0, 1.0, 512, device=torch_device, dtype=torch_dtype),
                torch.zeros(512, device=torch_device, dtype=torch_dtype),
                torch.zeros(512, device=torch_device, dtype=torch_dtype),
            ),
            dim=-1,
        ),
        "c_shape": lambda: _make_dense_c_shape(torch_device, torch_dtype, **shape_kwargs),
        "s_shape": lambda: _make_dense_s_shape(torch_device, torch_dtype, **shape_kwargs),
        "s_shape_piecewise_bend": lambda: _make_dense_piecewise_signed_curvature(
            torch_device,
            torch_dtype,
            amplitude=shape_kwargs.get("curvature_amplitude", 12.0),
            width_s=shape_kwargs.get("width_s", 0.12),
        ),
        "s_shape_hard": lambda: _make_dense_s_shape(torch_device, torch_dtype, difficulty="strong", amplitude=shape_kwargs.get("amplitude", 0.34)),
        "multi_bend_shape": lambda: _make_dense_multi_bend_shape(torch_device, torch_dtype, amplitude=shape_kwargs.get("amplitude", 0.24)),
        "u_shape": lambda: _make_dense_u_shape(torch_device, torch_dtype, **shape_kwargs),
        "u_shape_contactless_hard": lambda: _make_dense_u_shape(
            torch_device,
            torch_dtype,
            difficulty="strong",
            radius=shape_kwargs.get("radius", 0.42),
        ),
        "twist_3d": lambda: _make_dense_twist_3d(torch_device, torch_dtype, **shape_kwargs),
        "twist_3d_oriented": lambda: _make_dense_twist_3d(
            torch_device,
            torch_dtype,
            difficulty=shape_kwargs.get("difficulty", "strong"),
            y_amplitude=shape_kwargs.get("y_amplitude", 0.18),
            z_amplitude=shape_kwargs.get("z_amplitude", 0.14),
        ),
        "offset_3d_shape": lambda: _make_dense_offset_3d_shape(torch_device, torch_dtype),
    }
    if name not in dense_builders:
        raise ValueError(f"Unsupported target shape: {name}")

    dense_points = dense_builders[name]()
    dense_points = dense_points - dense_points[:1]
    dense_points = _normalize_length(dense_points, float(length))
    centerline = _resample_polyline(dense_points, num_points)
    centerline = centerline - centerline[:1]
    centerline = _normalize_length(centerline, float(length))
    tangents = _tangents_from_points(centerline)
    orientations = make_node_frames_from_tangents(tangents[:-1])
    orientations = torch.cat((orientations, orientations[-1:]), dim=0)
    metadata = {"length": float(length), "num_points": int(num_points), **shape_kwargs}

    if name == "s_shape_piecewise_bend":
        metadata["target_type"] = "piecewise_signed_curvature"
        metadata["bend_regions"] = [
            {
                "name": "positive_bend",
                "center_s": 0.32,
                "center_min_s": 0.20,
                "center_max_s": 0.45,
                "width_s": float(shape_kwargs.get("width_s", 0.12)),
                "target_sign": 1,
            },
            {
                "name": "negative_bend",
                "center_s": 0.68,
                "center_min_s": 0.55,
                "center_max_s": 0.80,
                "width_s": float(shape_kwargs.get("width_s", 0.12)),
                "target_sign": -1,
            },
        ]
    if name == "multi_bend_shape":
        metadata["target_type"] = "piecewise_signed_curvature"
        metadata["bend_regions"] = [
            {"name": "positive_bend_1", "center_s": 0.25, "width_s": 0.12, "target_sign": 1},
            {"name": "negative_bend", "center_s": 0.50, "width_s": 0.12, "target_sign": -1},
            {"name": "positive_bend_2", "center_s": 0.75, "width_s": 0.12, "target_sign": 1},
        ]

    if name == "twist_3d_oriented":
        twist_turns = float(shape_kwargs.get("twist_turns", 1.5))
        twist_angles = torch.linspace(0.0, 2.0 * math.pi * twist_turns, num_points, device=torch_device, dtype=torch_dtype)
        orientations = _apply_twist_profile(orientations, tangents, twist_angles)
        metadata["pseudo_twist_angles"] = twist_angles.detach().cpu().tolist()

    return TargetShape(
        name=name,
        centerline=centerline,
        tangents=tangents,
        orientations=orientations,
        metadata=metadata,
    )
