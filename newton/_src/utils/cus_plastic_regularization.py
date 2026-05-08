# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from typing import Any

import numpy as np


def _axis_index_from_bend_axis(bend_axis: str) -> int:
    """Map a bend axis string to a plastic curvature component."""
    axis = str(bend_axis).strip().lower()
    if axis in {"x", "bend1"}:
        return 0
    if axis in {"y", "bend2"}:
        return 1
    raise ValueError("bend_axis must be 'x', 'y', 'bend1', or 'bend2'")


def _validate_profile(profile: Any, name: str) -> np.ndarray:
    """Return a finite ``(N, 3)`` profile array."""
    arr = np.asarray(profile, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3)")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _active_mask(mask: Any, count: int) -> np.ndarray:
    """Normalize an optional active mask."""
    if mask is None:
        return np.ones(count, dtype=bool)
    active = np.asarray(mask, dtype=bool)
    if active.shape != (count,):
        raise ValueError(f"active_mask must have shape ({count},)")
    return active


def _zero_twist(profile: np.ndarray) -> np.ndarray:
    """Return a profile copy with twist plasticity forced to zero."""
    out = np.array(profile, dtype=np.float64, copy=True)
    if out.size:
        out[:, 2] = 0.0
    return out


def _gaussian_smooth_values(values: np.ndarray, active: np.ndarray, radius: int, sigma: float) -> np.ndarray:
    """Smooth one scalar vector with a finite-radius Gaussian stencil."""
    out = np.array(values, dtype=np.float64, copy=True)
    radius_i = max(0, int(radius))
    sigma_f = max(float(sigma), 1.0e-12)
    if radius_i <= 0 or values.size <= 1 or not np.any(active):
        return out
    for i in range(values.size):
        if not active[i]:
            continue
        lo = max(0, i - radius_i)
        hi = min(values.size, i + radius_i + 1)
        idx = np.arange(lo, hi)
        idx = idx[active[idx]]
        if idx.size == 0:
            continue
        distances = idx.astype(np.float64) - float(i)
        weights = np.exp(-0.5 * (distances / sigma_f) ** 2)
        weight_sum = float(np.sum(weights))
        if weight_sum > 0.0:
            out[i] = float(np.sum(weights * values[idx]) / weight_sum)
    return out


def _preserve_selected_integral(
    reference: np.ndarray,
    candidate: np.ndarray,
    active: np.ndarray,
    axis_index: int,
    *,
    lobe_aware: bool,
) -> np.ndarray:
    """Scale the selected bend-axis values to conserve signed or lobe integrals."""
    out = np.array(candidate, dtype=np.float64, copy=True)
    if not np.any(active):
        return out
    ref = reference[:, axis_index]
    cand = out[:, axis_index]
    eps = 1.0e-12
    if lobe_aware:
        for positive in (True, False):
            if positive:
                ref_mask = active & (ref > eps)
                cand_mask = active & (cand > eps)
            else:
                ref_mask = active & (ref < -eps)
                cand_mask = active & (cand < -eps)
            ref_sum = float(np.sum(ref[ref_mask]))
            cand_sum = float(np.sum(cand[cand_mask]))
            if abs(ref_sum) > eps and abs(cand_sum) > eps:
                out[cand_mask, axis_index] *= ref_sum / cand_sum
        return out

    ref_sum = float(np.sum(ref[active]))
    cand_sum = float(np.sum(cand[active]))
    if abs(ref_sum) > eps and abs(cand_sum) > eps:
        out[active, axis_index] *= ref_sum / cand_sum
    elif abs(ref_sum) <= eps:
        out[active, axis_index] -= float(np.mean(out[active, axis_index]))
    return out


def _solve_proximal(values: np.ndarray, active: np.ndarray, lambda_reg: float, order: int, iterations: int) -> np.ndarray:
    """Solve a small dense proximal smoothing system on active entries."""
    out = np.array(values, dtype=np.float64, copy=True)
    active_idx = np.flatnonzero(active)
    m = active_idx.size
    if m <= 1 or float(lambda_reg) <= 0.0:
        return out
    lam = float(lambda_reg)
    order_i = 2 if int(order) == 2 else 1
    for _ in range(max(1, int(iterations))):
        raw = out[active_idx]
        if order_i == 1:
            d = np.zeros((max(0, m - 1), m), dtype=np.float64)
            for i in range(m - 1):
                d[i, i] = -1.0
                d[i, i + 1] = 1.0
        else:
            d = np.zeros((max(0, m - 2), m), dtype=np.float64)
            for i in range(m - 2):
                d[i, i] = 1.0
                d[i, i + 1] = -2.0
                d[i, i + 2] = 1.0
        if d.shape[0] == 0:
            return out
        a = np.eye(m, dtype=np.float64) + lam * (d.T @ d)
        out[active_idx] = np.linalg.solve(a, raw)
    return out


def smooth_plastic_profile(
    profile,
    *,
    radius: int = 3,
    sigma: float = 1.5,
    strength: float = 0.5,
    bend_axis: str = "y",
    preserve_integral: bool = True,
    lobe_aware: bool = False,
    active_mask=None,
) -> np.ndarray:
    """Gaussian neighbor smoothing of a plastic curvature profile.

    Only the bending components ``x`` and ``y`` are smoothed. The twist
    component is always returned as zero for the C/U/S plastic-shaping
    experiments. When ``preserve_integral`` is true, the selected ``bend_axis``
    signed integral is restored after smoothing; ``lobe_aware`` preserves
    positive and negative selected-axis lobes separately.
    """
    raw = _validate_profile(profile, "profile")
    active = _active_mask(active_mask, raw.shape[0])
    strength_f = float(np.clip(strength, 0.0, 1.0))
    smoothed = np.array(raw, dtype=np.float64, copy=True)
    for axis in (0, 1):
        axis_smoothed = _gaussian_smooth_values(raw[:, axis], active, radius, sigma)
        smoothed[active, axis] = (1.0 - strength_f) * raw[active, axis] + strength_f * axis_smoothed[active]
    smoothed = _zero_twist(smoothed)
    if preserve_integral:
        smoothed = _preserve_selected_integral(
            raw, smoothed, active, _axis_index_from_bend_axis(bend_axis), lobe_aware=lobe_aware
        )
    return _zero_twist(smoothed)


def smooth_plastic_increment(
    old_profile,
    raw_new_profile,
    *,
    radius: int = 3,
    sigma: float = 1.5,
    strength: float = 0.5,
    bend_axis: str = "y",
    preserve_integral: bool = True,
    lobe_aware: bool = False,
    active_mask=None,
) -> np.ndarray:
    """Smooth the plastic increment ``raw_new_profile - old_profile`` before accumulation."""
    old = _validate_profile(old_profile, "old_profile")
    raw = _validate_profile(raw_new_profile, "raw_new_profile")
    if old.shape != raw.shape:
        raise ValueError(f"profile shapes must match, got {old.shape} and {raw.shape}")
    increment = raw - old
    smoothed_increment = smooth_plastic_profile(
        increment,
        radius=radius,
        sigma=sigma,
        strength=strength,
        bend_axis=bend_axis,
        preserve_integral=preserve_integral,
        lobe_aware=lobe_aware,
        active_mask=active_mask,
    )
    out = _zero_twist(old + smoothed_increment)
    if preserve_integral:
        out = _preserve_selected_integral(
            raw, out, _active_mask(active_mask, raw.shape[0]), _axis_index_from_bend_axis(bend_axis), lobe_aware=lobe_aware
        )
    return _zero_twist(out)


def proximal_laplacian_regularize_profile(
    raw_profile,
    *,
    lambda_reg: float = 1.0,
    iterations: int = 1,
    bend_axis: str = "y",
    preserve_integral: bool = True,
    lobe_aware: bool = False,
    active_mask=None,
) -> np.ndarray:
    """Approximate ``min_p 0.5||p-raw||^2 + 0.5 lambda ||D p||^2``."""
    raw = _validate_profile(raw_profile, "raw_profile")
    active = _active_mask(active_mask, raw.shape[0])
    out = np.array(raw, dtype=np.float64, copy=True)
    for axis in (0, 1):
        out[:, axis] = _solve_proximal(raw[:, axis], active, lambda_reg, order=1, iterations=iterations)
    out = _zero_twist(out)
    if preserve_integral:
        out = _preserve_selected_integral(raw, out, active, _axis_index_from_bend_axis(bend_axis), lobe_aware=lobe_aware)
    return _zero_twist(out)


def proximal_biharmonic_regularize_profile(
    raw_profile,
    *,
    lambda_reg: float = 1.0,
    iterations: int = 1,
    bend_axis: str = "y",
    preserve_integral: bool = True,
    lobe_aware: bool = False,
    active_mask=None,
) -> np.ndarray:
    """Approximate second-order smoothing using a ``D2 p`` penalty."""
    raw = _validate_profile(raw_profile, "raw_profile")
    active = _active_mask(active_mask, raw.shape[0])
    out = np.array(raw, dtype=np.float64, copy=True)
    for axis in (0, 1):
        out[:, axis] = _solve_proximal(raw[:, axis], active, lambda_reg, order=2, iterations=iterations)
    out = _zero_twist(out)
    if preserve_integral:
        out = _preserve_selected_integral(raw, out, active, _axis_index_from_bend_axis(bend_axis), lobe_aware=lobe_aware)
    return _zero_twist(out)


def regularize_plastic_profile(
    old_profile,
    raw_new_profile,
    *,
    mode: str,
    bend_axis: str = "y",
    radius: int = 3,
    sigma: float = 1.5,
    strength: float = 0.5,
    lambda_reg: float = 1.0,
    iterations: int = 1,
    preserve_integral: bool = True,
    lobe_aware: bool = False,
    active_mask=None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Dispatch plastic regularization mode and return profile plus metrics."""
    old = _validate_profile(old_profile, "old_profile")
    raw = _validate_profile(raw_new_profile, "raw_new_profile")
    if old.shape != raw.shape:
        raise ValueError(f"profile shapes must match, got {old.shape} and {raw.shape}")

    mode_norm = str(mode).strip().lower()
    if mode_norm == "none":
        regularized = _zero_twist(raw)
    elif mode_norm == "gaussian-profile":
        regularized = smooth_plastic_profile(
            raw,
            radius=radius,
            sigma=sigma,
            strength=strength,
            bend_axis=bend_axis,
            preserve_integral=preserve_integral,
            lobe_aware=lobe_aware,
            active_mask=active_mask,
        )
    elif mode_norm == "gaussian-increment":
        regularized = smooth_plastic_increment(
            old,
            raw,
            radius=radius,
            sigma=sigma,
            strength=strength,
            bend_axis=bend_axis,
            preserve_integral=preserve_integral,
            lobe_aware=lobe_aware,
            active_mask=active_mask,
        )
    elif mode_norm == "proximal-laplacian":
        regularized = proximal_laplacian_regularize_profile(
            raw,
            lambda_reg=lambda_reg,
            iterations=iterations,
            bend_axis=bend_axis,
            preserve_integral=preserve_integral,
            lobe_aware=lobe_aware,
            active_mask=active_mask,
        )
    elif mode_norm == "proximal-biharmonic":
        regularized = proximal_biharmonic_regularize_profile(
            raw,
            lambda_reg=lambda_reg,
            iterations=iterations,
            bend_axis=bend_axis,
            preserve_integral=preserve_integral,
            lobe_aware=lobe_aware,
            active_mask=active_mask,
        )
    else:
        raise ValueError(f"unsupported plastic regularization mode {mode!r}")
    metrics = compute_regularization_metrics(raw, regularized, bend_axis=bend_axis)
    return regularized, metrics


def _distribution(values: np.ndarray) -> dict[str, float]:
    """Return scalar distribution diagnostics for one absolute profile vector."""
    abs_values = np.abs(np.asarray(values, dtype=np.float64))
    n = int(abs_values.size)
    eps = 1.0e-12
    if n == 0:
        return {
            "magnitude": 0.0,
            "support_width": 0.0,
            "peak_to_mean": 0.0,
            "smoothness": 0.0,
            "endpoint_fraction": 0.0,
        }
    peak = float(np.max(abs_values))
    support_width = float(np.count_nonzero(abs_values >= 0.2 * peak)) if peak > eps else 0.0
    energy = abs_values * abs_values
    endpoint_count = max(1, int(np.ceil(0.2 * n)))
    endpoint_mask = np.zeros(n, dtype=bool)
    endpoint_mask[:endpoint_count] = True
    endpoint_mask[-endpoint_count:] = True
    return {
        "magnitude": float(np.linalg.norm(abs_values)),
        "support_width": support_width,
        "peak_to_mean": float(peak / (float(np.mean(abs_values)) + eps)),
        "smoothness": float(np.linalg.norm(np.diff(abs_values))) if n > 1 else 0.0,
        "endpoint_fraction": float(np.sum(energy[endpoint_mask]) / (float(np.sum(energy)) + eps)),
    }


def compute_regularization_metrics(
    raw_profile,
    regularized_profile,
    teacher_profile=None,
    *,
    bend_axis: str = "y",
) -> dict[str, float]:
    """Compare raw and regularized plastic profiles.

    Metrics include support width, smoothness, peak-to-mean ratio, selected
    bend-axis integral conservation, regularization delta magnitude, and
    twist-plasticity leakage checks.
    """
    raw = _validate_profile(raw_profile, "raw_profile")
    regularized = _validate_profile(regularized_profile, "regularized_profile")
    if raw.shape != regularized.shape:
        raise ValueError(f"profile shapes must match, got {raw.shape} and {regularized.shape}")
    axis_index = _axis_index_from_bend_axis(bend_axis)
    raw_dist = _distribution(raw[:, axis_index])
    reg_dist = _distribution(regularized[:, axis_index])
    if teacher_profile is not None:
        teacher = _validate_profile(teacher_profile, "teacher_profile")
        teacher_dist = _distribution(teacher[:, axis_index])
        teacher_support = teacher_dist["support_width"]
    else:
        teacher_support = raw_dist["support_width"]
    delta = regularized - raw
    raw_integral = float(np.sum(raw[:, axis_index]))
    reg_integral = float(np.sum(regularized[:, axis_index]))
    return {
        "raw_support_width": raw_dist["support_width"],
        "reg_support_width": reg_dist["support_width"],
        "raw_support_width_ratio": float(raw_dist["support_width"] / (teacher_support + 1.0e-12)),
        "reg_support_width_ratio": float(reg_dist["support_width"] / (teacher_support + 1.0e-12)),
        "raw_peak_to_mean_ratio": raw_dist["peak_to_mean"],
        "reg_peak_to_mean_ratio": reg_dist["peak_to_mean"],
        "raw_endpoint_fraction": raw_dist["endpoint_fraction"],
        "reg_endpoint_fraction": reg_dist["endpoint_fraction"],
        "raw_smoothness": raw_dist["smoothness"],
        "reg_smoothness": reg_dist["smoothness"],
        "integral_before_regularization": raw_integral,
        "integral_after_regularization": reg_integral,
        "integral_change": float(reg_integral - raw_integral),
        "regularization_delta_norm": float(np.linalg.norm(delta)),
        "regularization_delta_max": float(np.max(np.abs(delta))) if delta.size else 0.0,
        "regularization_smoothing_effect": float(raw_dist["peak_to_mean"] - reg_dist["peak_to_mean"]),
        "raw_kappa_z_max": float(np.max(np.abs(raw[:, 2]))) if raw.size else 0.0,
        "regularized_kappa_z_max": float(np.max(np.abs(regularized[:, 2]))) if regularized.size else 0.0,
    }
