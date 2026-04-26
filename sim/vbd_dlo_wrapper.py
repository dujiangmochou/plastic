from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .curvature_convention import plastic_bend_to_planar_signed_curvature
from .dlo_state import DLOState
from .dlo_strain import (
    BEND1_IDX,
    BEND2_IDX,
    PLASTIC_BENDING_DIM,
    STRAIN_DIM,
    STRETCH_IDX,
    TWIST_IDX,
    compute_dlo_strain,
    initialize_plastic_strain,
)
from .plasticity import compute_plastic_update_terms, update_plastic_strain
from .rotation import (
    apply_rotvec_to_frame,
    make_node_frames_from_tangents,
    orthonormalize_frame,
    quaternion_xyzw_to_rotation_matrix,
    rotation_matrix_to_quaternion_xyzw,
    rotation_matrix_from_rotvec,
    rotation_matrix_log,
)

try:
    import newton
    import warp as wp
except ImportError:  # pragma: no cover - Newton should be available in-repo
    newton = None
    wp = None

Tensor = torch.Tensor


@dataclass(slots=True)
class DifferentiableVBDDLOConfig:
    num_segments: int = 32
    dlo_length: float = 0.35
    dt: float = 0.01
    manipulation_steps: int = 100
    release_steps: int = 100
    device: str = "cpu"
    root_fixed: bool = True
    manipulation_blend: float = 0.22
    rotation_blend: float = 0.06
    smoothing_strength: float = 0.18
    smoothing_steps: int = 2
    gripper_sigma: float = 3.5
    transient_loaded_blend: float = 0.65


class DifferentiableVBDDLOWrapper:
    """Lightweight planning wrapper aligned with Newton cable conventions.

    The wrapper preserves the Newton rod/cable geometry conventions, but exposes
    a shear-free planner-facing centerline/state API for residual-shape optimization.
    """

    def __init__(self, config: DifferentiableVBDDLOConfig, dtype: torch.dtype = torch.float32):
        self.config = config
        self.device = torch.device(config.device)
        self.dtype = dtype
        self.rest_lengths = torch.full(
            (config.num_segments,),
            float(config.dlo_length / config.num_segments),
            device=self.device,
            dtype=self.dtype,
        )
        self.initial_state = self.make_initial_state()
        self.point_fractions = torch.linspace(
            0.0,
            1.0,
            config.num_segments + 1,
            device=self.device,
            dtype=self.dtype,
        )

    @property
    def num_points(self) -> int:
        return self.config.num_segments + 1

    @property
    def anchor_position(self) -> Tensor:
        return self.initial_state.positions[0]

    @property
    def anchor_frame(self) -> Tensor:
        return self.initial_state.orientations[0]

    def make_initial_state(self) -> DLOState:
        """Return a straight DLO state aligned with Newton's local +Z rod axis."""

        positions: Tensor
        node_frames: Tensor
        if newton is not None and wp is not None:
            points, quats = newton.utils.create_straight_cable_points_and_quaternions(
                start=wp.vec3(0.0, 0.0, 0.0),
                direction=wp.vec3(1.0, 0.0, 0.0),
                length=float(self.config.dlo_length),
                num_segments=self.config.num_segments,
            )
            positions = torch.tensor([[float(p[0]), float(p[1]), float(p[2])] for p in points], device=self.device, dtype=self.dtype)
            segment_quats = torch.tensor(
                [[float(q[0]), float(q[1]), float(q[2]), float(q[3])] for q in quats],
                device=self.device,
                dtype=self.dtype,
            )
            segment_frames = quaternion_xyzw_to_rotation_matrix(segment_quats)
            node_frames = torch.cat((segment_frames, segment_frames[-1:]), dim=0)
        else:  # pragma: no cover - repo environment should include Newton
            x = torch.linspace(0.0, self.config.dlo_length, self.num_points, device=self.device, dtype=self.dtype)
            positions = torch.stack((x, torch.zeros_like(x), torch.zeros_like(x)), dim=-1)
            tangents = torch.zeros((self.num_points, 3), device=self.device, dtype=self.dtype)
            tangents[:, 0] = 1.0
            node_frames = make_node_frames_from_tangents(tangents)

        velocities = torch.zeros_like(positions)
        angular_velocities = torch.zeros((self.config.num_segments, 3), device=self.device, dtype=self.dtype)
        plastic_strain = initialize_plastic_strain(self.config.num_segments, self.device, self.dtype)
        return DLOState(
            positions=positions,
            orientations=node_frames,
            velocities=velocities,
            angular_velocities=angular_velocities,
            plastic_strain=plastic_strain,
        )

    def reconstruct_state_from_strain(
        self,
        strain: Tensor,
        *,
        anchor_position: Tensor | None = None,
        anchor_frame: Tensor | None = None,
    ) -> DLOState:
        """Integrate a Cosserat-style state from per-segment strain."""

        anchor_position = self.anchor_position if anchor_position is None else anchor_position
        anchor_frame = self.anchor_frame if anchor_frame is None else anchor_frame

        positions = [anchor_position]
        frames = [orthonormalize_frame(anchor_frame)]
        for segment_index in range(strain.shape[0]):
            segment_frame = frames[-1]
            segment_length = self.rest_lengths[segment_index]
            local_delta = torch.stack(
                (
                    strain.new_tensor(0.0),
                    strain.new_tensor(0.0),
                    (1.0 + strain[segment_index, STRETCH_IDX]) * segment_length,
                )
            )
            global_delta = torch.matmul(segment_frame, local_delta)
            positions.append(positions[-1] + global_delta)
            rotvec = strain[segment_index, :3] * segment_length
            frames.append(torch.matmul(segment_frame, rotation_matrix_from_rotvec(rotvec)))

        position_tensor = torch.stack(positions, dim=0)
        frame_tensor = orthonormalize_frame(torch.stack(frames, dim=0))
        velocities = torch.zeros_like(position_tensor)
        angular_velocities = torch.zeros((strain.shape[0], 3), device=self.device, dtype=self.dtype)
        return DLOState(
            positions=position_tensor,
            orientations=frame_tensor,
            velocities=velocities,
            angular_velocities=angular_velocities,
            plastic_strain=initialize_plastic_strain(strain.shape[0], self.device, self.dtype),
        )

    def _weights_for_index(self, index: int) -> Tensor:
        point_indices = torch.arange(self.num_points, device=self.device, dtype=self.dtype)
        center = torch.tensor(float(index), device=self.device, dtype=self.dtype)
        sigma = torch.tensor(float(self.config.gripper_sigma), device=self.device, dtype=self.dtype)
        weights = torch.exp(-0.5 * ((point_indices - center) / sigma).square())
        if self.config.root_fixed:
            weights = torch.cat((weights.new_zeros(1), weights[1:]), dim=0)
        return weights / weights.max().clamp_min(1.0e-8)

    def _segment_weights_for_index(self, index: int) -> Tensor:
        segment_indices = torch.arange(self.config.num_segments, device=self.device, dtype=self.dtype)
        center = torch.tensor(float(index), device=self.device, dtype=self.dtype)
        sigma = torch.tensor(float(self.config.gripper_sigma), device=self.device, dtype=self.dtype)
        weights = torch.exp(-0.5 * ((segment_indices - center) / sigma).square())
        if self.config.root_fixed and weights.numel() > 0:
            weights = torch.cat((weights.new_zeros(1), weights[1:]), dim=0)
        return weights / weights.max().clamp_min(1.0e-8)

    @staticmethod
    def _with_node_delta(values: Tensor, index: int, delta: Tensor) -> Tensor:
        return torch.cat(
            (
                values[:index],
                values[index : index + 1] + delta.unsqueeze(0),
                values[index + 1 :],
            ),
            dim=0,
        )

    def _apply_smoothing(self, positions: Tensor) -> Tensor:
        current = positions
        for _ in range(self.config.smoothing_steps):
            midpoint = 0.5 * (current[:-2] + current[2:])
            interior = (1.0 - self.config.smoothing_strength) * current[1:-1] + self.config.smoothing_strength * midpoint
            current = torch.cat((current[:1], interior, current[-1:]), dim=0)
            if self.config.root_fixed:
                current = torch.cat((self.initial_state.positions[:1], current[1:]), dim=0)
        return current

    def _estimate_frames_from_positions(self, positions: Tensor) -> Tensor:
        tangents = positions[1:] - positions[:-1]
        tangents = tangents / torch.linalg.norm(tangents, dim=-1, keepdim=True).clamp_min(1.0e-8)
        segment_frames = make_node_frames_from_tangents(tangents)
        return torch.cat((segment_frames, segment_frames[-1:]), dim=0)

    @staticmethod
    def _piecewise_linear_curve(control_times: Tensor, control_points: Tensor, query_times: Tensor) -> Tensor:
        indices = torch.searchsorted(control_times, query_times, right=True) - 1
        indices = indices.clamp(0, control_times.shape[0] - 2)
        left_time = control_times[indices]
        right_time = control_times[indices + 1]
        alpha = ((query_times - left_time) / (right_time - left_time).clamp_min(1.0e-8)).unsqueeze(-1)
        return (1.0 - alpha) * control_points[indices] + alpha * control_points[indices + 1]

    def _build_control_curve(self, decoded_action: dict, time_index: int) -> Tensor:
        attachment_indices = decoded_action["attachment_indices"]
        base_positions = decoded_action["base_positions"]
        target_offsets = decoded_action["positions"][:, time_index]

        root_position = self.initial_state.positions[0]
        tip_position = self.initial_state.positions[-1]

        sorted_order = torch.argsort(attachment_indices)
        sorted_indices = attachment_indices[sorted_order]
        sorted_bases = base_positions[sorted_order]
        sorted_offsets = target_offsets[sorted_order]
        target_positions = sorted_bases + sorted_offsets

        fractions = sorted_indices.to(dtype=self.dtype) / max(self.num_points - 1, 1)
        control_times = torch.cat(
            (
                fractions.new_tensor([0.0]),
                fractions,
                fractions.new_tensor([1.0]),
            ),
            dim=0,
        )

        mean_offset = sorted_offsets.mean(dim=0) if sorted_offsets.ndim == 2 else sorted_offsets
        tip_offset = 0.6 * mean_offset + 0.4 * sorted_offsets[-1]
        control_points = torch.cat(
            (
                root_position.unsqueeze(0),
                target_positions,
                (tip_position + 0.75 * tip_offset).unsqueeze(0),
            ),
            dim=0,
        )

        positions = self._piecewise_linear_curve(control_times, control_points, self.point_fractions)
        positions = self._apply_smoothing(positions)
        if self.config.root_fixed:
            positions = torch.cat((self.initial_state.positions[:1], positions[1:]), dim=0)

        # Project back to the reference arclength to keep the rollout numerically stable
        # while preserving the target-induced tangent field.
        segment_vectors = positions[1:] - positions[:-1]
        segment_directions = segment_vectors / torch.linalg.norm(segment_vectors, dim=-1, keepdim=True).clamp_min(1.0e-8)
        projected_positions = [positions[:1]]
        for segment_index in range(self.config.num_segments):
            projected_positions.append(
                projected_positions[-1] + self.rest_lengths[segment_index] * segment_directions[segment_index : segment_index + 1]
            )
        return torch.cat(projected_positions, dim=0)

    def _actuated_state_from_action(
        self,
        current_state: DLOState,
        decoded_action: dict,
        time_index: int,
    ) -> tuple[DLOState, Tensor]:
        control_positions = self._build_control_curve(decoded_action, time_index)
        frames = self._estimate_frames_from_positions(control_positions)
        actuation_state = current_state.replace(positions=control_positions, orientations=frames)
        strain = compute_dlo_strain(actuation_state, self.rest_lengths)

        attachment_indices = decoded_action["attachment_indices"]
        target_offsets = decoded_action["positions"][:, time_index]
        target_rotvecs = decoded_action["rotvecs"][:, time_index]
        current_frames = self.initial_state.orientations

        extra_strain = torch.zeros_like(strain)
        for gripper_index, attachment_index in enumerate(attachment_indices.tolist()):
            segment_index = min(max(attachment_index, 0), self.config.num_segments - 1)
            weights = self._segment_weights_for_index(segment_index).unsqueeze(-1)
            local_translation = torch.matmul(
                current_frames[attachment_index].transpose(-1, -2),
                target_offsets[gripper_index].unsqueeze(-1),
            ).squeeze(-1)
            local_rotvec = torch.matmul(
                current_frames[attachment_index].transpose(-1, -2),
                target_rotvecs[gripper_index].unsqueeze(-1),
            ).squeeze(-1)

            contribution = torch.zeros_like(strain)
            contribution[:, BEND1_IDX] = self.config.rotation_blend * (0.5 * local_translation[1] + local_rotvec[0])
            contribution[:, BEND2_IDX] = self.config.rotation_blend * (0.5 * local_translation[0] + local_rotvec[1])
            contribution[:, TWIST_IDX] = self.config.rotation_blend * local_rotvec[2]
            contribution[:, STRETCH_IDX] = self.config.manipulation_blend * 0.35 * local_translation[2]
            extra_strain = extra_strain + weights * contribution

        total_strain = strain + extra_strain
        reconstructed = self.reconstruct_state_from_strain(
            total_strain,
            anchor_position=self.anchor_position,
            anchor_frame=self.anchor_frame,
        )
        blended_positions = (
            (1.0 - self.config.transient_loaded_blend) * reconstructed.positions
            + self.config.transient_loaded_blend * control_positions
        )
        blended_positions = self._apply_smoothing(blended_positions)
        if self.config.root_fixed:
            blended_positions = torch.cat((self.initial_state.positions[:1], blended_positions[1:]), dim=0)
        blended_frames = self._estimate_frames_from_positions(blended_positions)
        loaded_state = reconstructed.replace(positions=blended_positions, orientations=blended_frames)
        return loaded_state, total_strain

    def _sequential_stage_state(
        self,
        current_state: DLOState,
        decoded_action: dict,
        stage_index: int,
        ramp: Tensor,
    ) -> tuple[DLOState, Tensor]:
        plane_angle = decoded_action["bend_plane_angles"][stage_index].to(device=self.device, dtype=self.dtype)
        bend_profile = ramp * self._sequential_command_profile(decoded_action, stage_index)

        strain = torch.zeros((self.config.num_segments, STRAIN_DIM), device=self.device, dtype=self.dtype)
        strain[:, BEND1_IDX] = bend_profile * torch.cos(plane_angle)
        strain[:, BEND2_IDX] = bend_profile * torch.sin(plane_angle)
        reconstructed = self.reconstruct_state_from_strain(
            strain,
            anchor_position=self.anchor_position,
            anchor_frame=self.anchor_frame,
        )
        velocities = (reconstructed.positions - current_state.positions) / max(self.config.dt, 1.0e-8)
        return reconstructed.replace(velocities=velocities), strain

    def _sequential_command_profile(self, decoded_action: dict, stage_index: int) -> Tensor:
        segment_s = torch.arange(self.config.num_segments, device=self.device, dtype=self.dtype)
        segment_s = (segment_s + 0.5) / max(self.config.num_segments, 1)
        center = decoded_action["bend_centers_s"][stage_index].to(device=self.device, dtype=self.dtype)
        width = decoded_action["bend_widths_s"][stage_index].to(device=self.device, dtype=self.dtype).clamp_min(1.0e-4)
        amplitude_key = "bend_command_amplitudes" if "bend_command_amplitudes" in decoded_action else "bend_amplitudes"
        amplitude = decoded_action[amplitude_key][stage_index].to(device=self.device, dtype=self.dtype)
        gain = decoded_action.get("manipulation_bend_gain", 1.0)
        if isinstance(gain, Tensor):
            gain_tensor = gain.to(device=self.device, dtype=self.dtype)
        else:
            gain_tensor = torch.tensor(float(gain), device=self.device, dtype=self.dtype)
        kernel = self._local_bend_kernel(segment_s, center, width, str(decoded_action.get("kernel_type", "gaussian")))
        return gain_tensor * amplitude * kernel

    @staticmethod
    def _local_bend_kernel(segment_s: Tensor, center: Tensor, width: Tensor, kernel_type: str) -> Tensor:
        r = torch.abs(segment_s - center) / width.clamp_min(1.0e-6)
        if kernel_type == "gaussian":
            return torch.exp(-0.5 * r.square())
        if kernel_type == "raised_cosine":
            inside = r < 1.0
            values = 0.5 * (1.0 + torch.cos(segment_s.new_tensor(math.pi) * r))
            return torch.where(inside, values, torch.zeros_like(values))
        if kernel_type == "compact_bump":
            inside = r < 1.0
            denom = (1.0 - r.square()).clamp_min(1.0e-6)
            values = torch.exp(-1.0 / denom)
            values = values / values.max().clamp_min(1.0e-8)
            return torch.where(inside, values, torch.zeros_like(values))
        raise ValueError(f"Unsupported sequential bend kernel: {kernel_type}")

    def _sequential_kernel_profiles(self, decoded_action: dict) -> Tensor:
        segment_s = (torch.arange(self.config.num_segments, device=self.device, dtype=self.dtype) + 0.5) / max(self.config.num_segments, 1)
        profiles = []
        for stage_index in range(int(decoded_action["sequential_num_stages"])):
            profiles.append(
                self._local_bend_kernel(
                    segment_s,
                    decoded_action["bend_centers_s"][stage_index].to(device=self.device, dtype=self.dtype),
                    decoded_action["bend_widths_s"][stage_index].to(device=self.device, dtype=self.dtype),
                    str(decoded_action.get("kernel_type", "gaussian")),
                )
            )
        return torch.stack(profiles, dim=0)

    def _sequential_plastic_update_mask(self, decoded_action: dict, stage_index: int) -> Tensor | None:
        if not bool(decoded_action.get("localize_plastic_update", False)):
            return None
        segment_s = (torch.arange(self.config.num_segments, device=self.device, dtype=self.dtype) + 0.5) / max(self.config.num_segments, 1)
        center = decoded_action["bend_centers_s"][stage_index].to(device=self.device, dtype=self.dtype)
        width = decoded_action["bend_widths_s"][stage_index].to(device=self.device, dtype=self.dtype).clamp_min(1.0e-4)
        width_factor = torch.tensor(
            float(decoded_action.get("plastic_update_mask_width_factor", 1.2)),
            device=self.device,
            dtype=self.dtype,
        ).clamp_min(1.0e-4)
        kernel_type = str(decoded_action.get("plastic_update_mask_kernel", "same_as_bend"))
        if kernel_type == "same_as_bend":
            kernel_type = str(decoded_action.get("kernel_type", "gaussian"))
        mask = self._local_bend_kernel(segment_s, center, width * width_factor, kernel_type)
        min_value = float(decoded_action.get("plastic_update_mask_min_value", 0.0))
        if min_value > 0.0:
            mask = torch.clamp(mask, min=min_value, max=1.0)
        return mask.clamp(0.0, 1.0)

    def _sequential_plastic_update_mask_profiles(self, decoded_action: dict) -> Tensor | None:
        if not bool(decoded_action.get("localize_plastic_update", False)):
            return None
        profiles = []
        for stage_index in range(int(decoded_action["sequential_num_stages"])):
            mask = self._sequential_plastic_update_mask(decoded_action, stage_index)
            if mask is not None:
                profiles.append(mask)
        return torch.stack(profiles, dim=0) if profiles else None

    def _kernel_overlap_score(self, decoded_action: dict) -> Tensor:
        profiles = self._sequential_kernel_profiles(decoded_action)
        if profiles.shape[0] < 2:
            return profiles.new_tensor(0.0)
        overlaps = []
        for i in range(profiles.shape[0]):
            for j in range(i + 1, profiles.shape[0]):
                denom = torch.linalg.norm(profiles[i]) * torch.linalg.norm(profiles[j])
                overlaps.append(torch.sum(profiles[i] * profiles[j]) / denom.clamp_min(1.0e-8))
        return torch.stack(overlaps).mean()

    def _profile_integral(self, profile: Tensor) -> Tensor:
        return torch.sum(torch.abs(profile) * self.rest_lengths.to(device=profile.device, dtype=profile.dtype))

    def _plastic_curvature_integral(self, plastic_strain: Tensor) -> Tensor:
        curvature_norm = torch.linalg.norm(plastic_strain, dim=-1)
        return torch.sum(curvature_norm * self.rest_lengths.to(device=plastic_strain.device, dtype=plastic_strain.dtype))

    def _region_masks_from_decoded_action(self, decoded_action: dict) -> list[tuple[dict, Tensor]]:
        regions = decoded_action.get("bend_regions", [])
        segment_s = (torch.arange(self.config.num_segments, device=self.device, dtype=self.dtype) + 0.5) / max(self.config.num_segments, 1)
        masks = []
        if not isinstance(regions, list):
            return masks
        for index, region in enumerate(regions):
            center = float(region.get("center_s", 0.5))
            width = max(float(region.get("width_s", 0.1)), 1.0e-6)
            masks.append((region, torch.abs(segment_s - center) <= 0.5 * width))
        return masks

    def _region_plastic_trace(self, plastic_strain: Tensor, decoded_action: dict, stage_index: int, stage_increment: Tensor) -> dict:
        region_masks = self._region_masks_from_decoded_action(decoded_action)
        planar = plastic_bend_to_planar_signed_curvature(plastic_strain)
        increment_planar = plastic_bend_to_planar_signed_curvature(stage_increment)
        ds = self.rest_lengths.to(device=plastic_strain.device, dtype=plastic_strain.dtype)
        region_angles = {}
        region_norms = {}
        region_signs = {}
        write_efficiencies = {}
        all_region_rows = []
        current_mask = None
        for region_id, (region, mask) in enumerate(region_masks):
            name = str(region.get("name", f"region_{region_id}"))
            angle = torch.sum(planar[mask] * ds[mask]) if bool(mask.any()) else planar.new_tensor(0.0)
            norm = torch.sum(torch.abs(planar[mask]) * ds[mask]) if bool(mask.any()) else planar.new_tensor(0.0)
            target_sign = 1.0 if float(region.get("target_sign", 1.0)) >= 0.0 else -1.0
            sign = torch.sign(angle)
            region_angles[name] = angle
            region_norms[name] = norm
            region_signs[name] = sign
            write_efficiencies[name] = torch.abs(angle) / norm.clamp_min(1.0e-8)
            all_region_rows.append(
                {
                    "region_id": region_id,
                    "region_name": name,
                    "target_sign": target_sign,
                    "plastic_bend_angle": angle,
                    "plastic_curvature_norm": norm,
                    "plastic_sign": sign,
                    "sign_matches_target": (sign * target_sign) > 0.0,
                }
            )
            if region_id == stage_index:
                current_mask = mask

        if current_mask is None and region_masks:
            current_mask = region_masks[min(stage_index, len(region_masks) - 1)][1]
        if current_mask is None:
            leakage = planar.new_tensor(0.0)
        else:
            inside = torch.sum(torch.abs(increment_planar[current_mask]) * ds[current_mask])
            outside = torch.sum(torch.abs(increment_planar[~current_mask]) * ds[~current_mask])
            leakage = outside / inside.clamp_min(1.0e-8)

        return {
            "stage_id": stage_index,
            "stage_target_region_id": stage_index,
            "region_plastic_bend_angle_all_regions_after_stage": region_angles,
            "region_plastic_curvature_norms_after_stage": region_norms,
            "region_plastic_signs_after_stage": region_signs,
            "region_write_efficiency_after_stage": write_efficiencies,
            "region_rows": all_region_rows,
            "stage_cross_region_write_leakage": leakage,
        }

    def _region_retention_diagnostics(self, stage_region_traces: list[dict]) -> tuple[list[dict], Tensor, Tensor, Tensor]:
        diagnostics = []
        if not stage_region_traces:
            zero = torch.zeros((), device=self.device, dtype=self.dtype)
            return diagnostics, zero, zero, zero
        final_angles = stage_region_traces[-1]["region_plastic_bend_angle_all_regions_after_stage"]
        eps = torch.tensor(1.0e-8, device=self.device, dtype=self.dtype)
        retention_values = []
        for stage_index, trace in enumerate(stage_region_traces):
            angles_after_target_stage = trace["region_plastic_bend_angle_all_regions_after_stage"]
            region_names = list(angles_after_target_stage.keys())
            if stage_index >= len(region_names):
                continue
            region_name = region_names[stage_index]
            angle_after_target = angles_after_target_stage[region_name]
            final_angle = final_angles.get(region_name, angle_after_target.new_tensor(0.0))
            retention = torch.abs(final_angle) / torch.abs(angle_after_target).clamp_min(eps)
            signed_retention = final_angle / torch.where(torch.abs(angle_after_target) < eps, torch.sign(angle_after_target + eps) * eps, angle_after_target)
            retention_values.append(retention)
            diagnostics.append(
                {
                    "region_id": stage_index,
                    "region_name": region_name,
                    "target_sign": trace.get("stage_target_sign", 0.0),
                    "plastic_region_bend_angle_after_target_stage": angle_after_target,
                    "plastic_region_bend_angle_before_release": final_angle,
                    "region_retention_after_later_stages": retention,
                    "signed_region_retention": signed_retention,
                }
            )
        if not retention_values:
            zero = torch.zeros((), device=self.device, dtype=self.dtype)
            return diagnostics, zero, zero, zero
        stacked = torch.stack(retention_values)
        mean_retention = torch.mean(stacked)
        min_retention = torch.min(stacked)
        overwrite_score = 1.0 - mean_retention
        return diagnostics, mean_retention, min_retention, overwrite_score

    def _simulate_sequential_bend_rollout(
        self,
        initial_state: DLOState,
        decoded_action: dict,
        material_params,
        *,
        plastic_mode: str,
    ) -> tuple[DLOState, dict]:
        current_state = initial_state.clone()
        if current_state.plastic_strain is None:
            current_state = current_state.replace(
                plastic_strain=initialize_plastic_strain(self.config.num_segments, self.device, self.dtype)
            )

        position_history = [current_state.positions]
        strain_history = []
        plastic_history = [current_state.plastic_strain]
        stage_positions = []
        stage_plastic = []
        stage_write_diagnostics = []
        stage_region_traces = []
        stage_active_mask_sums = []
        stage_active_mask_means = []
        stage_active_mask_maxs = []
        num_stages = int(decoded_action["sequential_num_stages"])
        steps_per_stage = max(1, int(decoded_action.get("num_steps_per_stage", max(1, self.config.manipulation_steps // max(num_stages, 1)))))

        for stage_index in range(num_stages):
            stage_start_plastic = current_state.plastic_strain
            final_command_profile = self._sequential_command_profile(decoded_action, stage_index)
            active_plastic_mask = self._sequential_plastic_update_mask(decoded_action, stage_index)
            commanded_integral = self._profile_integral(final_command_profile)
            activation_means = []
            activation_maxima = []
            activation_fractions = []
            residual_before_means = []
            residual_after_means = []
            for local_step in range(steps_per_stage):
                alpha = torch.tensor(
                    float(local_step + 1) / float(steps_per_stage),
                    device=self.device,
                    dtype=self.dtype,
                )
                ramp = alpha * alpha * (3.0 - 2.0 * alpha)
                reconstructed, strain = self._sequential_stage_state(current_state, decoded_action, stage_index, ramp)
                update_terms = compute_plastic_update_terms(
                    strain,
                    current_state.plastic_strain,
                    material_params,
                    dt=self.config.dt,
                    mode=plastic_mode,
                    active_plastic_mask=active_plastic_mask,
                )
                new_plastic = update_terms["new_plastic_strain"]
                activation = update_terms["activation"]
                activation_means.append(torch.mean(activation))
                activation_maxima.append(torch.max(activation))
                activation_fractions.append(torch.mean((activation > 1.0e-6).to(dtype=self.dtype)))
                residual_before_means.append(torch.mean(update_terms["residual_norm_before"]))
                residual_after_means.append(torch.mean(update_terms["residual_norm_after"]))
                angular_velocities = rotation_matrix_log(
                    torch.matmul(current_state.orientations[:-1].transpose(-1, -2), reconstructed.orientations[1:])
                ) / max(self.config.dt, 1.0e-8)
                current_state = reconstructed.replace(
                    angular_velocities=angular_velocities,
                    plastic_strain=new_plastic,
                )
                position_history.append(current_state.positions)
                strain_history.append(strain)
                plastic_history.append(new_plastic)
            stage_positions.append(current_state.positions)
            stage_plastic.append(current_state.plastic_strain)
            if active_plastic_mask is None:
                mask_for_stats = torch.ones((self.config.num_segments,), device=self.device, dtype=self.dtype)
            else:
                mask_for_stats = active_plastic_mask
            stage_active_mask_sums.append(torch.sum(mask_for_stats))
            stage_active_mask_means.append(torch.mean(mask_for_stats))
            stage_active_mask_maxs.append(torch.max(mask_for_stats))
            stage_increment = current_state.plastic_strain - stage_start_plastic
            plastic_integral_after_stage = self._plastic_curvature_integral(current_state.plastic_strain)
            region_trace = self._region_plastic_trace(current_state.plastic_strain, decoded_action, stage_index, stage_increment)
            target_region = decoded_action.get("bend_regions", [{}])[stage_index] if isinstance(decoded_action.get("bend_regions"), list) and stage_index < len(decoded_action.get("bend_regions", [])) else {}
            region_trace.update(
                {
                    "stage_target_sign": float(target_region.get("target_sign", 0.0)),
                    "optimized_amplitude": decoded_action["bend_amplitudes"][stage_index],
                    "optimized_center_s": decoded_action["bend_centers_s"][stage_index],
                    "optimized_width_s": decoded_action["bend_widths_s"][stage_index],
                }
            )
            stage_region_traces.append(region_trace)
            stage_write_diagnostics.append(
                {
                    "stage_index": stage_index,
                    "commanded_bend_profile_norm": torch.linalg.norm(final_command_profile),
                    "commanded_bend_profile_max": torch.max(torch.abs(final_command_profile)),
                    "commanded_bend_profile_integral": commanded_integral,
                    "bending_residual_norm_before_update": torch.stack(residual_before_means).mean(),
                    "bending_residual_norm_after_update": torch.stack(residual_after_means).mean(),
                    "plastic_increment_norm": torch.linalg.norm(stage_increment),
                    "plastic_increment_unmasked_norm": update_terms["plastic_increment_unmasked_norm"],
                    "plastic_increment_max": torch.max(torch.abs(stage_increment)),
                    "active_mask_sum": torch.sum(mask_for_stats),
                    "active_mask_mean": torch.mean(mask_for_stats),
                    "active_mask_max": torch.max(mask_for_stats),
                    "masked_fraction": update_terms["masked_fraction"],
                    "plastic_update_activation_mean": torch.stack(activation_means).mean(),
                    "plastic_update_activation_max": torch.stack(activation_maxima).max(),
                    "plastic_update_activation_fraction_above_small_threshold": torch.stack(activation_fractions).mean(),
                    "plastic_curvature_norm_after_stage": torch.linalg.norm(current_state.plastic_strain),
                    "plastic_curvature_integral_after_stage": plastic_integral_after_stage,
                    "write_efficiency": plastic_integral_after_stage / commanded_integral.clamp_min(1.0e-8),
                }
            )

        stacked_strain = torch.stack(strain_history, dim=0)
        plastic_abs = torch.abs(current_state.plastic_strain)
        plastic_curvature_norm = torch.linalg.norm(current_state.plastic_strain, dim=-1)
        activation_means_all = [item["plastic_update_activation_mean"] for item in stage_write_diagnostics]
        activation_maxima_all = [item["plastic_update_activation_max"] for item in stage_write_diagnostics]
        activation_fractions_all = [item["plastic_update_activation_fraction_above_small_threshold"] for item in stage_write_diagnostics]
        write_efficiencies = [item["write_efficiency"] for item in stage_write_diagnostics]
        commanded_integrals = [item["commanded_bend_profile_integral"] for item in stage_write_diagnostics]
        commanded_maxima = [item["commanded_bend_profile_max"] for item in stage_write_diagnostics]
        leakage_values = [item["stage_cross_region_write_leakage"] for item in stage_region_traces]
        retention_diagnostics, mean_retention, min_retention, overwrite_score = self._region_retention_diagnostics(stage_region_traces)
        mask_profiles = self._sequential_plastic_update_mask_profiles(decoded_action)
        return current_state, {
            "manipulation_positions": torch.stack(position_history, dim=0),
            "sequential_stage_positions": torch.stack(stage_positions, dim=0),
            "sequential_stage_plastic": torch.stack(stage_plastic, dim=0),
            "bend_kernel_profiles": self._sequential_kernel_profiles(decoded_action),
            "plastic_update_mask_profiles": mask_profiles,
            "bend_kernel_overlap_score": self._kernel_overlap_score(decoded_action),
            "stage_write_diagnostics": stage_write_diagnostics,
            "stage_region_traces": stage_region_traces,
            "region_retention_diagnostics": retention_diagnostics,
            "mean_region_retention": mean_retention,
            "min_region_retention": min_retention,
            "stage_overwrite_score": overwrite_score,
            "stage_active_mask_sums": torch.stack(stage_active_mask_sums)
            if stage_active_mask_sums
            else stacked_strain.new_zeros((0,)),
            "stage_active_mask_means": torch.stack(stage_active_mask_means)
            if stage_active_mask_means
            else stacked_strain.new_zeros((0,)),
            "stage_active_mask_maxs": torch.stack(stage_active_mask_maxs)
            if stage_active_mask_maxs
            else stacked_strain.new_zeros((0,)),
            "stage_cross_region_write_leakage_mean": torch.stack(leakage_values).mean()
            if leakage_values
            else stacked_strain.new_tensor(0.0),
            "stage_cross_region_write_leakage_max": torch.stack(leakage_values).max()
            if leakage_values
            else stacked_strain.new_tensor(0.0),
            "plastic_update_activation_mean": torch.stack(activation_means_all).mean()
            if activation_means_all
            else stacked_strain.new_tensor(0.0),
            "plastic_update_activation_max": torch.stack(activation_maxima_all).max()
            if activation_maxima_all
            else stacked_strain.new_tensor(0.0),
            "plastic_update_activation_fraction": torch.stack(activation_fractions_all).mean()
            if activation_fractions_all
            else stacked_strain.new_tensor(0.0),
            "mean_stage_write_efficiency": torch.stack(write_efficiencies).mean()
            if write_efficiencies
            else stacked_strain.new_tensor(0.0),
            "commanded_bend_profile_norm": torch.linalg.norm(torch.stack(commanded_integrals))
            if commanded_integrals
            else stacked_strain.new_tensor(0.0),
            "commanded_bend_profile_max": torch.stack(commanded_maxima).max()
            if commanded_maxima
            else stacked_strain.new_tensor(0.0),
            "strain_history": stacked_strain,
            "plastic_history": torch.stack(plastic_history, dim=0),
            "max_strain": stacked_strain.abs().max(),
            "mean_plastic_bending_strain": torch.mean(plastic_abs),
            "bending_plastic_norm": torch.linalg.norm(current_state.plastic_strain),
            "mean_plastic_curvature": torch.mean(plastic_curvature_norm),
            "max_plastic_curvature": torch.max(plastic_curvature_norm),
        }

    def simulate_manipulation_rollout(
        self,
        initial_state: DLOState,
        decoded_action: dict,
        material_params,
        *,
        plastic_mode: str = "full",
    ) -> tuple[DLOState, dict]:
        """Run the abstract manipulation rollout and update plastic strain."""

        if decoded_action.get("action_mode", "waypoint").startswith("sequential"):
            return self._simulate_sequential_bend_rollout(
                initial_state,
                decoded_action,
                material_params,
                plastic_mode=plastic_mode,
            )

        current_state = initial_state.clone()
        if current_state.plastic_strain is None:
            current_state = current_state.replace(
                plastic_strain=initialize_plastic_strain(self.config.num_segments, self.device, self.dtype)
            )

        position_history = [current_state.positions]
        strain_history = []
        plastic_history = [current_state.plastic_strain]

        for time_index in range(decoded_action["positions"].shape[1]):
            reconstructed, strain = self._actuated_state_from_action(current_state, decoded_action, time_index)
            velocities = (reconstructed.positions - current_state.positions) / max(self.config.dt, 1.0e-8)
            new_plastic = update_plastic_strain(
                strain,
                current_state.plastic_strain,
                material_params,
                dt=self.config.dt,
                mode=plastic_mode,
            )
            angular_velocities = rotation_matrix_log(
                torch.matmul(current_state.orientations[:-1].transpose(-1, -2), reconstructed.orientations[1:])
            ) / max(self.config.dt, 1.0e-8)
            current_state = reconstructed.replace(
                velocities=velocities,
                angular_velocities=angular_velocities,
                plastic_strain=new_plastic,
            )
            position_history.append(current_state.positions)
            strain_history.append(strain)
            plastic_history.append(new_plastic)

        stacked_strain = torch.stack(strain_history, dim=0)
        plastic_abs = torch.abs(current_state.plastic_strain)
        plastic_curvature_norm = torch.linalg.norm(current_state.plastic_strain, dim=-1)
        return current_state, {
            "manipulation_positions": torch.stack(position_history, dim=0),
            "strain_history": stacked_strain,
            "plastic_history": torch.stack(plastic_history, dim=0),
            "max_strain": stacked_strain.abs().max(),
            "mean_plastic_bending_strain": torch.mean(plastic_abs),
            "bending_plastic_norm": torch.linalg.norm(current_state.plastic_strain),
            "mean_plastic_curvature": torch.mean(plastic_curvature_norm),
            "max_plastic_curvature": torch.max(plastic_curvature_norm),
        }

    def release_target_state(self, state: DLOState) -> DLOState:
        """Return the zero-load equilibrium implied by the current plastic strain."""

        plastic_strain = state.plastic_strain
        if plastic_strain is None:
            plastic_strain = initialize_plastic_strain(self.config.num_segments, self.device, self.dtype)
        rest_strain = torch.zeros((self.config.num_segments, STRAIN_DIM), device=self.device, dtype=self.dtype)
        rest_strain[:, :PLASTIC_BENDING_DIM] = plastic_strain
        target = self.reconstruct_state_from_strain(
            rest_strain,
            anchor_position=self.anchor_position,
            anchor_frame=self.anchor_frame,
        )
        return target.replace(plastic_strain=plastic_strain)

    @staticmethod
    def _scalar_param(value, default: float = 0.0) -> float:
        if isinstance(value, Tensor):
            if value.numel() == 0:
                return float(default)
            return float(value.detach().reshape(-1)[0].cpu())
        return float(value)

    def _state_to_body_q_numpy(self, state: DLOState) -> Tensor:
        segment_vectors = state.positions[1:] - state.positions[:-1]
        centers = 0.5 * (state.positions[1:] + state.positions[:-1])
        if state.orientations is not None and state.orientations.shape[0] >= self.config.num_segments:
            segment_frames = state.orientations[:-1]
        else:
            segment_frames = make_node_frames_from_tangents(
                segment_vectors / torch.linalg.norm(segment_vectors, dim=-1, keepdim=True).clamp_min(1.0e-8)
            )
        quats = rotation_matrix_to_quaternion_xyzw(segment_frames)
        return torch.cat((centers, quats), dim=-1)

    def _body_q_to_state(self, body_q_array, plastic_strain: Tensor) -> DLOState:
        body_q = torch.tensor(body_q_array, device=self.device, dtype=self.dtype)
        centers = body_q[:, :3]
        quats = body_q[:, 3:7]
        segment_frames = quaternion_xyzw_to_rotation_matrix(quats)
        segment_length = float(self.rest_lengths[0].detach().cpu())
        segment_axis = torch.matmul(segment_frames, torch.tensor([0.0, 0.0, segment_length], device=self.device, dtype=self.dtype))
        positions = [centers[:1] - 0.5 * segment_axis[:1]]
        for segment_index in range(centers.shape[0]):
            positions.append(centers[segment_index : segment_index + 1] + 0.5 * segment_axis[segment_index : segment_index + 1])
        position_tensor = torch.cat(positions, dim=0)
        orientations = torch.cat((segment_frames, segment_frames[-1:]), dim=0)
        velocities = torch.zeros_like(position_tensor)
        angular_velocities = torch.zeros((self.config.num_segments, 3), device=self.device, dtype=self.dtype)
        return DLOState(
            positions=position_tensor,
            orientations=orientations,
            velocities=velocities,
            angular_velocities=angular_velocities,
            plastic_strain=plastic_strain,
        )

    def simulate_newton_vbd_release_forward(self, state: DLOState, material_params, release_config) -> tuple[DLOState, dict]:
        """Run a forward-only Newton/VBD release using bending/twist plastic curvature only."""

        if newton is None or wp is None:
            raise RuntimeError("Newton/Warp are required for newton_vbd_forward release")

        builder = newton.ModelBuilder(gravity=0.0)
        newton.solvers.SolverVBD.register_custom_attributes(builder)
        rest_points, rest_quats = newton.utils.create_straight_cable_points_and_quaternions(
            start=wp.vec3(0.0, 0.0, 0.0),
            direction=wp.vec3(1.0, 0.0, 0.0),
            length=float(self.config.dlo_length),
            num_segments=self.config.num_segments,
        )
        rod_radius = max(0.005, 0.2 * float(self.rest_lengths[0].detach().cpu()))
        bodies, joints = builder.add_rod(
            positions=rest_points,
            quaternions=rest_quats,
            radius=rod_radius,
            stretch_stiffness=self._scalar_param(material_params.stretching_stiffness, 10.0),
            stretch_damping=1.0e-3,
            # Newton's rod constructor exposes this regularizer even though the
            # planner model is shear-free and does not expose shear material params.
            shear_stiffness=1.0e6,
            shear_damping=1.0e-3,
            bend_stiffness=self._scalar_param(material_params.bending_stiffness, 1.0),
            bend_damping=1.0e-3,
            twist_stiffness=self._scalar_param(material_params.twisting_stiffness, 0.5),
            twist_damping=1.0e-3,
            yield_bend=0.0,
            label="phase3_release",
            wrap_in_articulation=True,
        )
        if bodies:
            first_body = bodies[0]
            builder.body_mass[first_body] = 0.0
            builder.body_inv_mass[first_body] = 0.0
            builder.body_inertia[first_body] = wp.mat33(0.0)
            builder.body_inv_inertia[first_body] = wp.mat33(0.0)
        builder.color()
        try:
            model = builder.finalize(requires_grad=False)
        except TypeError:  # pragma: no cover - API fallback
            model = builder.finalize()
        solver_vbd = newton.solvers.SolverVBD(
            model,
            iterations=max(4, min(int(release_config.num_steps), 8)),
            rigid_enable_yield_plasticity=True,
        )
        solver_vbd.set_cable_yield_plasticity_parameters(0.05, model)
        state_0 = model.state()
        state_1 = model.state()
        control = model.control()
        contacts = model.contacts()

        body_q = self._state_to_body_q_numpy(state).detach().cpu().numpy()
        state_0.body_q.assign(body_q)
        state_1.body_q.assign(body_q)
        if hasattr(state_0, "body_qd"):
            zero_vel = state_0.body_qd.numpy()
            zero_vel[...] = 0.0
            state_0.body_qd.assign(zero_vel)
            state_1.body_qd.assign(zero_vel)

        plastic_strain = state.plastic_strain
        if plastic_strain is None:
            plastic_strain = initialize_plastic_strain(self.config.num_segments, self.device, self.dtype)
        for local_joint_id, joint_index in enumerate(joints[: plastic_strain.shape[0]]):
            bend = (plastic_strain[local_joint_id, :PLASTIC_BENDING_DIM] * self.rest_lengths[local_joint_id]).detach().cpu().tolist()
            kappa = (float(bend[0]), float(bend[1]), 0.0)
            solver_vbd.set_joint_plastic_curvature(int(joint_index), tuple(float(x) for x in kappa))

        energy_curve = []
        for _ in range(int(release_config.num_steps)):
            solver_vbd.step(state_0, state_1, control, contacts, float(release_config.dt))
            state_0, state_1 = state_1, state_0
            forward_state = self._body_q_to_state(state_0.body_q.numpy(), plastic_strain)
            strain = compute_dlo_strain(forward_state, self.rest_lengths)
            energy_curve.append(float(torch.mean(strain.square()).detach().cpu()))

        final_state = self._body_q_to_state(state_0.body_q.numpy(), plastic_strain)
        return final_state, {
            "energy_curve": energy_curve,
            "solver_name": "newton_vbd_forward",
            "differentiable": False,
            "release_solver_backend": "newton_vbd",
            "newton_vbd_interface_used": True,
            "newton_vbd_forward_available": True,
            "newton_vbd_differentiable_available": False,
            "plastic_state_used_by_newton_backend": True,
            "notes": "Newton/VBD forward release approximates bending plastic curvature only; twist and axial stretch remain elastic.",
        }
