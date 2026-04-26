from __future__ import annotations

import torch

from sim.curvature_convention import plastic_bend_to_planar_signed_curvature
from sim.dlo_state import DLOState
from sim.dlo_energy import compute_elastoplastic_energy
from sim.dlo_strain import PLASTIC_BENDING_DIM, compute_dlo_strain
from sim.rotation import rotation_matrix_log
from targets.target_shapes import TargetShape

Tensor = torch.Tensor


def centerline_rmse(prediction: Tensor, target: Tensor) -> Tensor:
    diff = prediction - target
    return torch.sqrt(torch.mean(torch.sum(diff * diff, dim=-1)).clamp_min(1.0e-12))


def chamfer_distance(prediction: Tensor, target: Tensor) -> Tensor:
    pairwise = torch.cdist(prediction, target)
    return 0.5 * (pairwise.min(dim=1).values.mean() + pairwise.min(dim=0).values.mean())


def endpoint_error(prediction: Tensor, target: Tensor) -> Tensor:
    start = torch.linalg.norm(prediction[0] - target[0])
    end = torch.linalg.norm(prediction[-1] - target[-1])
    return 0.5 * (start + end)


def curvature_vectors(points: Tensor) -> Tensor:
    if points.shape[0] < 3:
        return torch.zeros((0, 3), device=points.device, dtype=points.dtype)
    return points[2:] - 2.0 * points[1:-1] + points[:-2]


def curvature_error(prediction: Tensor, target: Tensor) -> Tensor:
    pred_curvature = curvature_vectors(prediction)
    target_curvature = curvature_vectors(target)
    if pred_curvature.numel() == 0 or target_curvature.numel() == 0:
        return prediction.new_tensor(0.0)
    diff = pred_curvature - target_curvature
    return torch.sqrt(torch.mean(torch.sum(diff * diff, dim=-1)).clamp_min(1.0e-12))


def signed_curvature_profile(points: Tensor) -> Tensor:
    """Return discrete signed planar curvature at interior nodes."""

    if points.shape[0] < 3:
        return torch.zeros((0,), device=points.device, dtype=points.dtype)
    prev_vec = points[1:-1] - points[:-2]
    next_vec = points[2:] - points[1:-1]
    prev_len = torch.linalg.norm(prev_vec, dim=-1).clamp_min(1.0e-8)
    next_len = torch.linalg.norm(next_vec, dim=-1).clamp_min(1.0e-8)
    prev_tangent = prev_vec / prev_len.unsqueeze(-1)
    next_tangent = next_vec / next_len.unsqueeze(-1)
    cross = torch.cross(prev_tangent, next_tangent, dim=-1)
    dot = (prev_tangent * next_tangent).sum(dim=-1).clamp(-1.0 + 1.0e-8, 1.0 - 1.0e-8)
    signed_angle = torch.atan2(cross[:, 2], dot)
    arc = 0.5 * (prev_len + next_len)
    return signed_angle / arc


def signed_curvature_error(prediction: Tensor, target: Tensor) -> Tensor:
    pred = signed_curvature_profile(prediction)
    tgt = signed_curvature_profile(target)
    if pred.numel() == 0 or tgt.numel() == 0:
        return prediction.new_tensor(0.0)
    count = min(pred.shape[0], tgt.shape[0])
    return torch.sqrt(torch.mean((pred[:count] - tgt[:count]).square()).clamp_min(1.0e-12))


def _region_masks(num_values: int, regions: list[dict], device: torch.device, dtype: torch.dtype) -> list[tuple[dict, Tensor]]:
    if num_values <= 0:
        return []
    fractions = torch.linspace(0.0, 1.0, num_values + 2, device=device, dtype=dtype)[1:-1]
    masks = []
    for region in regions:
        center = float(region.get("center_s", 0.5))
        width = max(float(region.get("width_s", 0.1)), 1.0e-6)
        masks.append((region, torch.abs(fractions - center) <= 0.5 * width))
    return masks


def bend_region_curvature_loss(prediction: Tensor, target_shape: TargetShape) -> Tensor:
    regions = target_shape.metadata.get("bend_regions")
    if not isinstance(regions, list) or not regions:
        return prediction.new_tensor(0.0)
    pred = signed_curvature_profile(prediction)
    tgt = signed_curvature_profile(target_shape.centerline.to(device=prediction.device, dtype=prediction.dtype))
    if pred.numel() == 0 or tgt.numel() == 0:
        return prediction.new_tensor(0.0)
    count = min(pred.shape[0], tgt.shape[0])
    pred = pred[:count]
    tgt = tgt[:count]
    terms = []
    for _, mask in _region_masks(count, regions, prediction.device, prediction.dtype):
        if bool(mask.any()):
            terms.append(torch.mean((pred[mask] - tgt[mask]).square()))
    if not terms:
        return prediction.new_tensor(0.0)
    return torch.sqrt(torch.stack(terms).mean().clamp_min(1.0e-12))


def normalized_signed_curvature_error(prediction: Tensor, target_shape: TargetShape) -> Tensor:
    pred = signed_curvature_profile(prediction)
    target = signed_curvature_profile(target_shape.centerline.to(device=prediction.device, dtype=prediction.dtype))
    if pred.numel() == 0 or target.numel() == 0:
        return prediction.new_tensor(0.0)
    count = min(pred.shape[0], target.shape[0])
    pred = pred[:count]
    target = target[:count]
    regions = target_shape.metadata.get("bend_regions")
    if isinstance(regions, list) and regions:
        masks = [mask for _, mask in _region_masks(count, regions, prediction.device, prediction.dtype) if bool(mask.any())]
        if masks:
            mask = torch.stack(masks, dim=0).any(dim=0)
            pred = pred[mask]
            target = target[mask]
    numerator = torch.sqrt(torch.mean((pred - target).square()).clamp_min(1.0e-12))
    denominator = torch.sqrt(torch.mean(target.square()).clamp_min(1.0e-12))
    return numerator / denominator.clamp_min(1.0e-8)


def curvature_magnitude_ratio(prediction: Tensor, target_shape: TargetShape) -> Tensor:
    pred = signed_curvature_profile(prediction)
    target = signed_curvature_profile(target_shape.centerline.to(device=prediction.device, dtype=prediction.dtype))
    if pred.numel() == 0 or target.numel() == 0:
        return prediction.new_tensor(0.0)
    count = min(pred.shape[0], target.shape[0])
    pred = pred[:count]
    target = target[:count]
    regions = target_shape.metadata.get("bend_regions")
    if isinstance(regions, list) and regions:
        masks = [mask for _, mask in _region_masks(count, regions, prediction.device, prediction.dtype) if bool(mask.any())]
        if masks:
            mask = torch.stack(masks, dim=0).any(dim=0)
            pred = pred[mask]
            target = target[mask]
    return torch.mean(torch.abs(pred)) / torch.mean(torch.abs(target)).clamp_min(1.0e-8)


def _profile_ds(points: Tensor) -> Tensor:
    return polyline_length(points) / max(points.shape[0] - 1, 1)


def region_bend_angle_loss(prediction: Tensor, target_shape: TargetShape, *, normalized: bool = False) -> Tensor:
    regions = target_shape.metadata.get("bend_regions")
    if not isinstance(regions, list) or not regions:
        return prediction.new_tensor(0.0)
    pred = signed_curvature_profile(prediction)
    target_points = target_shape.centerline.to(device=prediction.device, dtype=prediction.dtype)
    target = signed_curvature_profile(target_points)
    if pred.numel() == 0 or target.numel() == 0:
        return prediction.new_tensor(0.0)
    count = min(pred.shape[0], target.shape[0])
    pred = pred[:count]
    target = target[:count]
    pred_ds = _profile_ds(prediction)
    target_ds = _profile_ds(target_points)
    terms = []
    for _, mask in _region_masks(count, regions, prediction.device, prediction.dtype):
        if bool(mask.any()):
            pred_angle = torch.sum(pred[mask]) * pred_ds
            target_angle = torch.sum(target[mask]) * target_ds
            diff = pred_angle - target_angle
            if normalized:
                diff = diff / torch.abs(target_angle).clamp_min(1.0e-8)
            terms.append(diff.square())
    if not terms:
        return prediction.new_tensor(0.0)
    return torch.stack(terms).mean()


def region_bend_angle_metrics(
    prediction: Tensor,
    target_shape: TargetShape,
    *,
    plastic_strain: Tensor | None = None,
    threshold: float = 0.1,
) -> dict:
    regions = target_shape.metadata.get("bend_regions")
    if not isinstance(regions, list) or not regions:
        return {
            "region_bend_angle_errors": None,
            "mean_region_bend_angle_error": None,
            "normalized_region_bend_angle_error": None,
            "region_bend_angle_ratio": None,
            "mean_region_bend_angle_ratio": None,
            "thresholded_curvature_sign_accuracy": None,
            "released_region_bend_angles": None,
            "target_region_bend_angles": None,
            "plastic_region_bend_angles": None,
        }

    released = signed_curvature_profile(prediction)
    target_points = target_shape.centerline.to(device=prediction.device, dtype=prediction.dtype)
    target = signed_curvature_profile(target_points)
    if released.numel() == 0 or target.numel() == 0:
        return {
            "region_bend_angle_errors": None,
            "mean_region_bend_angle_error": None,
            "normalized_region_bend_angle_error": None,
            "region_bend_angle_ratio": None,
            "mean_region_bend_angle_ratio": None,
            "thresholded_curvature_sign_accuracy": None,
            "released_region_bend_angles": None,
            "target_region_bend_angles": None,
            "plastic_region_bend_angles": None,
        }

    count = min(released.shape[0], target.shape[0])
    released = released[:count]
    target = target[:count]
    released_ds = _profile_ds(prediction)
    target_ds = _profile_ds(target_points)
    errors: dict[str, float] = {}
    ratios: dict[str, float] = {}
    released_angles: dict[str, float] = {}
    target_angles: dict[str, float] = {}
    plastic_angles: dict[str, float] = {}
    error_values = []
    normalized_errors = []
    ratio_values = []
    thresholded_hits = []

    for index, (region, mask) in enumerate(_region_masks(count, regions, prediction.device, prediction.dtype)):
        if not bool(mask.any()):
            continue
        name = str(region.get("name", f"region_{index}"))
        target_sign = 1.0 if float(region.get("target_sign", 1.0)) >= 0.0 else -1.0
        released_angle = torch.sum(released[mask]) * released_ds
        target_angle = torch.sum(target[mask]) * target_ds
        error = torch.abs(released_angle - target_angle)
        ratio = torch.abs(released_angle) / torch.abs(target_angle).clamp_min(1.0e-8)
        normalized_error = error / torch.abs(target_angle).clamp_min(1.0e-8)
        errors[name] = float(error.detach().cpu())
        ratios[name] = float(ratio.detach().cpu())
        released_angles[name] = float(released_angle.detach().cpu())
        target_angles[name] = float(target_angle.detach().cpu())
        error_values.append(float(error.detach().cpu()))
        normalized_errors.append(float(normalized_error.detach().cpu()))
        ratio_values.append(float(ratio.detach().cpu()))

        sign_matches = float(torch.sign(released_angle).detach().cpu()) == target_sign
        magnitude_ok = float(torch.abs(released_angle).detach().cpu()) > threshold * max(abs(float(target_angle.detach().cpu())), 1.0e-8)
        thresholded_hits.append(1.0 if sign_matches and magnitude_ok else 0.0)

        if plastic_strain is not None and plastic_strain.numel() > 0:
            segment_count = plastic_strain.shape[0]
            segment_fractions = torch.linspace(0.0, 1.0, segment_count, device=plastic_strain.device, dtype=plastic_strain.dtype)
            center = float(region.get("center_s", 0.5))
            width = max(float(region.get("width_s", 0.1)), 1.0e-6)
            seg_mask = torch.abs(segment_fractions - center) <= 0.5 * width
            if bool(seg_mask.any()):
                segment_ds = target_shape.centerline.new_tensor(float(polyline_length(target_points).detach().cpu()) / max(segment_count, 1))
                planar_plastic = plastic_bend_to_planar_signed_curvature(plastic_strain)
                plastic_angle = torch.sum(planar_plastic[seg_mask]) * segment_ds.to(device=plastic_strain.device, dtype=plastic_strain.dtype)
                plastic_angles[name] = float(plastic_angle.detach().cpu())

    return {
        "region_bend_angle_errors": errors,
        "mean_region_bend_angle_error": _mean_or_none(error_values),
        "normalized_region_bend_angle_error": _mean_or_none(normalized_errors),
        "region_bend_angle_ratio": ratios,
        "mean_region_bend_angle_ratio": _mean_or_none(ratio_values),
        "thresholded_curvature_sign_accuracy": _mean_or_none(thresholded_hits),
        "released_region_bend_angles": released_angles,
        "target_region_bend_angles": target_angles,
        "plastic_region_bend_angles": plastic_angles if plastic_angles else None,
    }


def polyline_length(points: Tensor) -> Tensor:
    if points.shape[0] < 2:
        return points.new_tensor(0.0)
    return torch.linalg.norm(points[1:] - points[:-1], dim=-1).sum()


def orientation_error(predicted: Tensor | None, target: Tensor | None) -> Tensor | None:
    if predicted is None or target is None:
        return None
    count = min(predicted.shape[0], target.shape[0])
    rot_err = torch.matmul(target[:count].transpose(-1, -2), predicted[:count])
    rotvec = rotation_matrix_log(rot_err)
    return torch.sqrt(torch.mean(torch.sum(rotvec.square(), dim=-1)).clamp_min(1.0e-12))


def pseudo_twist_error(
    predicted_orientations: Tensor | None,
    target_orientations: Tensor | None,
    target_tangents: Tensor | None,
) -> Tensor | None:
    if predicted_orientations is None or target_orientations is None or target_tangents is None:
        return None
    count = min(predicted_orientations.shape[0], target_orientations.shape[0], target_tangents.shape[0])
    rot_err = torch.matmul(target_orientations[:count].transpose(-1, -2), predicted_orientations[:count])
    rotvec = rotation_matrix_log(rot_err)
    tangents = target_tangents[:count]
    tangents = tangents / torch.linalg.norm(tangents, dim=-1, keepdim=True).clamp_min(1.0e-8)
    twist = torch.sum(rotvec * tangents, dim=-1)
    return torch.sqrt(torch.mean(twist.square()).clamp_min(1.0e-12))


def plastic_component_norms(plastic_strain: Tensor | None) -> dict[str, float | None]:
    if plastic_strain is None:
        return {
            "bending_plastic_norm": None,
            "mean_plastic_bending_strain": None,
            "mean_plastic_curvature": None,
            "max_plastic_curvature": None,
        }
    strain = plastic_strain.detach()
    curvature_norm = torch.linalg.norm(strain, dim=-1)
    return {
        "bending_plastic_norm": float(torch.linalg.norm(strain)),
        "mean_plastic_bending_strain": float(torch.mean(torch.abs(strain))),
        "mean_plastic_curvature": float(torch.mean(curvature_norm)),
        "max_plastic_curvature": float(torch.max(curvature_norm)),
    }


def compute_shape_metrics(
    state: DLOState,
    target_shape: TargetShape,
    *,
    loaded_state: DLOState | None = None,
    material_params=None,
    rest_lengths: Tensor | None = None,
) -> dict[str, float | None]:
    prediction = state.positions.detach()
    target = target_shape.centerline.detach()
    orientation_term = orientation_error(
        None if state.orientations is None else state.orientations.detach(),
        None if target_shape.orientations is None else target_shape.orientations.detach(),
    )
    pseudo_twist_term = pseudo_twist_error(
        None if state.orientations is None else state.orientations.detach(),
        None if target_shape.orientations is None else target_shape.orientations.detach(),
        None if target_shape.tangents is None else target_shape.tangents.detach(),
    )
    signed_curvature_rmse = signed_curvature_error(prediction, target)
    normalized_signed_curvature_rmse = normalized_signed_curvature_error(prediction, target_shape)
    magnitude_ratio = curvature_magnitude_ratio(prediction, target_shape)
    released_signed = signed_curvature_profile(prediction)
    target_signed = signed_curvature_profile(target)
    curvature_region_metrics = _compute_bend_region_metrics(
        released_signed,
        target_signed,
        target_shape.metadata.get("bend_regions"),
        state.plastic_strain.detach() if state.plastic_strain is not None else None,
    )
    bend_angle_metrics = region_bend_angle_metrics(
        prediction,
        target_shape,
        plastic_strain=state.plastic_strain.detach() if state.plastic_strain is not None else None,
    )

    energy_before_release = None
    energy_after_release = None
    release_energy_drop = None
    if material_params is not None and rest_lengths is not None:
        release_energy = compute_elastoplastic_energy(
            compute_dlo_strain(state, rest_lengths),
            state.plastic_strain if state.plastic_strain is not None else torch.zeros((state.num_segments, PLASTIC_BENDING_DIM), device=state.device, dtype=state.dtype),
            material_params,
        )
        energy_after_release = float(release_energy.detach().cpu())
        if loaded_state is not None:
            loaded_energy = compute_elastoplastic_energy(
                compute_dlo_strain(loaded_state, rest_lengths),
                loaded_state.plastic_strain
                if loaded_state.plastic_strain is not None
                else torch.zeros((loaded_state.num_segments, PLASTIC_BENDING_DIM), device=loaded_state.device, dtype=loaded_state.dtype),
                material_params,
            )
            energy_before_release = float(loaded_energy.detach().cpu())
            release_energy_drop = energy_before_release - energy_after_release

    metrics = {
        "centerline_rmse": float(centerline_rmse(prediction, target)),
        "chamfer_distance": float(chamfer_distance(prediction, target)),
        "endpoint_error": float(endpoint_error(prediction, target)),
        "curvature_error": float(curvature_error(prediction, target)),
        "final_curvature_rmse": float(curvature_error(prediction, target)),
        "signed_curvature_rmse": float(signed_curvature_rmse),
        "normalized_signed_curvature_rmse": float(normalized_signed_curvature_rmse),
        "curvature_sign_accuracy": curvature_region_metrics["curvature_sign_accuracy"],
        "positive_region_curvature_error": curvature_region_metrics["positive_region_curvature_error"],
        "negative_region_curvature_error": curvature_region_metrics["negative_region_curvature_error"],
        "bend_region_curvature_errors": curvature_region_metrics["bend_region_curvature_errors"],
        "normalized_bend_region_curvature_error": curvature_region_metrics["normalized_bend_region_curvature_error"],
        "curvature_magnitude_ratio": float(magnitude_ratio),
        "mean_abs_released_curvature": float(torch.mean(torch.abs(released_signed))) if released_signed.numel() else None,
        "mean_abs_target_curvature": float(torch.mean(torch.abs(target_signed))) if target_signed.numel() else None,
        "plastic_curvature_region_error": curvature_region_metrics["plastic_curvature_region_error"],
        "plastic_curvature_sign_accuracy": curvature_region_metrics["plastic_curvature_sign_accuracy"],
        "region_bend_angle_errors": bend_angle_metrics["region_bend_angle_errors"],
        "mean_region_bend_angle_error": bend_angle_metrics["mean_region_bend_angle_error"],
        "normalized_region_bend_angle_error": bend_angle_metrics["normalized_region_bend_angle_error"],
        "region_bend_angle_ratio": bend_angle_metrics["region_bend_angle_ratio"],
        "mean_region_bend_angle_ratio": bend_angle_metrics["mean_region_bend_angle_ratio"],
        "thresholded_curvature_sign_accuracy": bend_angle_metrics["thresholded_curvature_sign_accuracy"],
        "released_region_bend_angles": bend_angle_metrics["released_region_bend_angles"],
        "target_region_bend_angles": bend_angle_metrics["target_region_bend_angles"],
        "plastic_region_bend_angles": bend_angle_metrics["plastic_region_bend_angles"],
        "orientation_error": None if orientation_term is None else float(orientation_term),
        "pseudo_twist_error": None if pseudo_twist_term is None else float(pseudo_twist_term),
        "length_error": float(torch.abs(polyline_length(prediction) - polyline_length(target))),
        "energy_before_release": energy_before_release,
        "energy_after_release": energy_after_release,
        "release_energy_drop": release_energy_drop,
    }
    metrics.update(plastic_component_norms(state.plastic_strain))
    return metrics


def _mean_or_none(values: list[float]) -> float | None:
    return None if not values else float(sum(values) / len(values))


def _compute_bend_region_metrics(
    released_signed: Tensor,
    target_signed: Tensor,
    regions,
    plastic_strain: Tensor | None,
) -> dict:
    if not isinstance(regions, list) or not regions or released_signed.numel() == 0 or target_signed.numel() == 0:
        return {
            "curvature_sign_accuracy": None,
            "positive_region_curvature_error": None,
            "negative_region_curvature_error": None,
            "bend_region_curvature_errors": None,
            "normalized_bend_region_curvature_error": None,
            "plastic_curvature_region_error": None,
            "plastic_curvature_sign_accuracy": None,
        }

    count = min(released_signed.shape[0], target_signed.shape[0])
    released = released_signed[:count]
    target = target_signed[:count]
    region_errors: dict[str, float] = {}
    normalized_region_errors = []
    positive_errors = []
    negative_errors = []
    sign_hits = []
    plastic_errors = []
    plastic_sign_hits = []
    for index, (region, mask) in enumerate(_region_masks(count, regions, released.device, released.dtype)):
        if not bool(mask.any()):
            continue
        name = str(region.get("name", f"region_{index}"))
        target_sign = 1.0 if float(region.get("target_sign", 1.0)) >= 0.0 else -1.0
        released_mean = torch.mean(released[mask])
        target_mean = torch.mean(target[mask])
        error = float(torch.abs(released_mean - target_mean))
        normalized_error = float(torch.abs(released_mean - target_mean) / torch.mean(torch.abs(target[mask])).clamp_min(1.0e-8))
        region_errors[name] = error
        normalized_region_errors.append(normalized_error)
        sign_hits.append(1.0 if float(torch.sign(released_mean).detach().cpu()) == target_sign else 0.0)
        if target_sign > 0:
            positive_errors.append(error)
        else:
            negative_errors.append(error)

        if plastic_strain is not None and plastic_strain.numel() > 0:
            segment_count = plastic_strain.shape[0]
            segment_fractions = torch.linspace(0.0, 1.0, segment_count, device=plastic_strain.device, dtype=plastic_strain.dtype)
            center = float(region.get("center_s", 0.5))
            width = max(float(region.get("width_s", 0.1)), 1.0e-6)
            seg_mask = torch.abs(segment_fractions - center) <= 0.5 * width
            if bool(seg_mask.any()):
                planar_plastic = plastic_bend_to_planar_signed_curvature(plastic_strain)
                plastic_mean = torch.mean(planar_plastic[seg_mask])
                plastic_errors.append(float(torch.abs(plastic_mean - target_mean.to(plastic_mean.device, plastic_mean.dtype))))
                plastic_sign_hits.append(1.0 if float(torch.sign(plastic_mean).detach().cpu()) == target_sign else 0.0)

    return {
        "curvature_sign_accuracy": _mean_or_none(sign_hits),
        "positive_region_curvature_error": _mean_or_none(positive_errors),
        "negative_region_curvature_error": _mean_or_none(negative_errors),
        "bend_region_curvature_errors": region_errors,
        "normalized_bend_region_curvature_error": _mean_or_none(normalized_region_errors),
        "plastic_curvature_region_error": _mean_or_none(plastic_errors),
        "plastic_curvature_sign_accuracy": _mean_or_none(plastic_sign_hits),
    }
