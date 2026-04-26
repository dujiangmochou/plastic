from __future__ import annotations

import math

import torch

Tensor = torch.Tensor


def normalize_vector(v: Tensor, eps: float = 1.0e-8) -> Tensor:
    """Normalize vectors along the last dimension."""

    return v / torch.linalg.norm(v, dim=-1, keepdim=True).clamp_min(eps)


def skew_matrix(v: Tensor) -> Tensor:
    """Return the skew-symmetric matrix for a vector batch."""

    zeros = torch.zeros_like(v[..., 0])
    return torch.stack(
        (
            torch.stack((zeros, -v[..., 2], v[..., 1]), dim=-1),
            torch.stack((v[..., 2], zeros, -v[..., 0]), dim=-1),
            torch.stack((-v[..., 1], v[..., 0], zeros), dim=-1),
        ),
        dim=-2,
    )


def rotation_matrix_from_rotvec(rotvec: Tensor, eps: float = 1.0e-8) -> Tensor:
    """Convert axis-angle vectors to rotation matrices."""

    theta = torch.linalg.norm(rotvec, dim=-1, keepdim=True)
    axis = rotvec / theta.clamp_min(eps)
    k = skew_matrix(axis)
    ident = torch.eye(3, device=rotvec.device, dtype=rotvec.dtype).expand(rotvec.shape[:-1] + (3, 3))
    theta_expanded = theta.unsqueeze(-1)
    sin_term = torch.sin(theta_expanded) * k
    cos_term = (1.0 - torch.cos(theta_expanded)) * (k @ k)
    small = theta < math.sqrt(eps)
    small_theta = theta_expanded
    small_rot = ident + k * small_theta + 0.5 * (k @ k) * (small_theta * small_theta)
    full_rot = ident + sin_term + cos_term
    return torch.where(small.unsqueeze(-1), small_rot, full_rot)


def rotation_matrix_log(rot: Tensor, eps: float = 1.0e-8) -> Tensor:
    """Return axis-angle vectors for rotation matrices."""

    trace = rot[..., 0, 0] + rot[..., 1, 1] + rot[..., 2, 2]
    clamp_eps = max(eps, 1.0e-12 if rot.dtype == torch.float64 else 1.0e-6)
    cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0 + clamp_eps, 1.0 - clamp_eps)
    theta = torch.acos(cos_theta)
    vee = torch.stack(
        (
            rot[..., 2, 1] - rot[..., 1, 2],
            rot[..., 0, 2] - rot[..., 2, 0],
            rot[..., 1, 0] - rot[..., 0, 1],
        ),
        dim=-1,
    )
    sin_theta = 0.5 * torch.linalg.norm(vee, dim=-1)
    scale = theta / (2.0 * sin_theta.clamp_min(eps))
    scale = scale.unsqueeze(-1)
    small_threshold = 1.0e-7 if rot.dtype == torch.float64 else 1.0e-4
    small = theta.abs() < small_threshold
    small_rotvec = 0.5 * vee
    full_rotvec = scale * vee
    return torch.where(small.unsqueeze(-1), small_rotvec, full_rotvec)


def orthonormalize_frame(frame: Tensor, eps: float = 1.0e-8) -> Tensor:
    """Orthonormalize a frame with columns [d1, d2, d3]."""

    d3 = normalize_vector(frame[..., :, 2], eps=eps)
    d1_raw = frame[..., :, 0] - (frame[..., :, 0] * d3).sum(dim=-1, keepdim=True) * d3
    fallback_axis = torch.zeros_like(d3)
    fallback_axis[..., 0] = 1.0
    alt_axis = torch.zeros_like(d3)
    alt_axis[..., 1] = 1.0
    fallback_axis = torch.where((d3[..., 0].abs() > 0.9).unsqueeze(-1), alt_axis, fallback_axis)
    d1_raw = torch.where(
        (torch.linalg.norm(d1_raw, dim=-1, keepdim=True) < eps),
        torch.cross(fallback_axis, d3, dim=-1),
        d1_raw,
    )
    d1 = normalize_vector(d1_raw, eps=eps)
    d2 = normalize_vector(torch.cross(d3, d1, dim=-1), eps=eps)
    d1 = normalize_vector(torch.cross(d2, d3, dim=-1), eps=eps)
    return torch.stack((d1, d2, d3), dim=-1)


def make_node_frames_from_tangents(tangents: Tensor, eps: float = 1.0e-8) -> Tensor:
    """Construct node frames whose third axis follows the supplied tangents."""

    tangent = normalize_vector(tangents, eps=eps)
    up = torch.zeros_like(tangent)
    up[..., 2] = 1.0
    alt_up = torch.zeros_like(tangent)
    alt_up[..., 1] = 1.0
    use_alt = (tangent[..., 2].abs() > 0.9).unsqueeze(-1)
    ref = torch.where(use_alt, alt_up, up)
    d1 = normalize_vector(torch.cross(ref, tangent, dim=-1), eps=eps)
    d2 = normalize_vector(torch.cross(tangent, d1, dim=-1), eps=eps)
    return torch.stack((d1, d2, tangent), dim=-1)


def quaternion_xyzw_to_rotation_matrix(quaternion: Tensor, eps: float = 1.0e-8) -> Tensor:
    """Convert quaternions in XYZW layout to rotation matrices."""

    q = quaternion / torch.linalg.norm(quaternion, dim=-1, keepdim=True).clamp_min(eps)
    x, y, z, w = q.unbind(dim=-1)
    two = quaternion.new_tensor(2.0)
    xx = two * x * x
    yy = two * y * y
    zz = two * z * z
    xy = two * x * y
    xz = two * x * z
    yz = two * y * z
    xw = two * x * w
    yw = two * y * w
    zw = two * z * w
    return torch.stack(
        (
            torch.stack((1.0 - yy - zz, xy - zw, xz + yw), dim=-1),
            torch.stack((xy + zw, 1.0 - xx - zz, yz - xw), dim=-1),
            torch.stack((xz - yw, yz + xw, 1.0 - xx - yy), dim=-1),
        ),
        dim=-2,
    )


def rotation_matrix_to_quaternion_xyzw(matrix: Tensor, eps: float = 1.0e-8) -> Tensor:
    """Convert rotation matrices to quaternions in XYZW layout."""

    m = matrix
    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    qw = torch.sqrt((1.0 + trace).clamp_min(eps)) * 0.5
    qx = (m[..., 2, 1] - m[..., 1, 2]) / (4.0 * qw.clamp_min(eps))
    qy = (m[..., 0, 2] - m[..., 2, 0]) / (4.0 * qw.clamp_min(eps))
    qz = (m[..., 1, 0] - m[..., 0, 1]) / (4.0 * qw.clamp_min(eps))
    quat = torch.stack((qx, qy, qz, qw), dim=-1)
    return quat / torch.linalg.norm(quat, dim=-1, keepdim=True).clamp_min(eps)


def apply_rotvec_to_frame(frame: Tensor, rotvec: Tensor) -> Tensor:
    """Rotate a frame by an axis-angle vector in the frame's world coordinates."""

    return rotation_matrix_from_rotvec(rotvec) @ frame
