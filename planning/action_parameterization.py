from __future__ import annotations

from dataclasses import dataclass
import hashlib

import torch

from sim.dlo_state import DLOState
from sim.curvature_convention import target_signed_curvature_to_plastic_bend
from targets.target_shapes import TargetShape

Tensor = torch.Tensor


@dataclass(slots=True)
class GripperTrajectoryConfig:
    num_waypoints: int = 8
    horizon_steps: int = 100
    use_orientation: bool = True
    use_two_grippers: bool = True
    max_translation_per_waypoint: float = 0.05
    max_rotation_per_waypoint: float = 0.5
    initialization: str = "heuristic_plus_noise"
    random_init_std: float = 0.2
    heuristic_scale: float = 0.5
    interpolation_mode: str = "smoothstep"
    action_mode: str = "waypoint"
    sequential_optimize_centers: bool = False
    sequential_optimize_widths: bool = False
    sequential_optimize_plane_angles: bool = False
    sequential_default_width_s: float = 0.18
    sequential_amplitude_init: float = 1.0
    sequential_amplitude_max: float = 3.0
    sequential_center_shift_max: float = 0.08
    sequential_width_delta_max: float = 0.08
    sequential_plane_angle_max: float = 3.141592653589793
    sequential_num_steps_per_stage: int = 50
    sequential_width_min_s: float = 0.05
    sequential_width_max_s: float = 0.25
    sequential_center_bound_margin_s: float = 0.10
    sequential_kernel: str = "gaussian"
    sequential_manipulation_bend_gain: float = 1.0
    sequential_stage_order: str = "metadata"
    sequential_localize_plastic_update: bool = False
    sequential_plastic_update_mask_width_factor: float = 1.2
    sequential_plastic_update_mask_kernel: str = "same_as_bend"
    sequential_plastic_update_mask_min_value: float = 0.0


class GripperTrajectoryParameterization:
    def __init__(self, config: GripperTrajectoryConfig):
        self.config = config
        self._attachment_indices: Tensor | None = None
        self._base_positions: Tensor | None = None
        self._last_initialization_info: dict | None = None
        self._sequential_regions: list[dict] | None = None

    @property
    def num_grippers(self) -> int:
        return 2 if self.config.use_two_grippers else 1

    @property
    def pose_dim(self) -> int:
        return 6 if self.config.use_orientation else 3

    def _is_sequential_mode(self) -> bool:
        return self.config.action_mode.startswith("sequential")

    def _sequential_parameterization_mode(self) -> str:
        mode = self.config.action_mode
        if mode == "sequential_two_bend":
            return "sequential_two_bend_amp_only"
        if mode in {
            "sequential_two_bend_amp_only",
            "sequential_two_bend_amp_width",
            "sequential_two_bend_amp_center",
            "sequential_two_bend_amp_center_width",
            "sequential_multi_bend",
        }:
            return mode
        if mode.startswith("sequential"):
            raise ValueError(f"Unsupported sequential action mode: {mode}")
        return "waypoint"

    def _optimize_centers(self) -> bool:
        mode = self._sequential_parameterization_mode()
        if mode in {"sequential_two_bend_amp_center", "sequential_two_bend_amp_center_width"}:
            return True
        if mode == "sequential_two_bend_amp_only" or mode == "sequential_two_bend_amp_width":
            return False
        return self.config.sequential_optimize_centers

    def _optimize_widths(self) -> bool:
        mode = self._sequential_parameterization_mode()
        if mode in {"sequential_two_bend_amp_width", "sequential_two_bend_amp_center_width"}:
            return True
        if mode == "sequential_two_bend_amp_only" or mode == "sequential_two_bend_amp_center":
            return False
        return self.config.sequential_optimize_widths

    def _attachment_index_tensor(self, dlo_initial_state: DLOState) -> Tensor:
        num_points = dlo_initial_state.num_points
        if self.num_grippers == 1:
            return torch.tensor([num_points // 2], device=dlo_initial_state.device, dtype=torch.long)
        return torch.tensor(
            [max(1, num_points // 3), min(num_points - 2, (2 * num_points) // 3)],
            device=dlo_initial_state.device,
            dtype=torch.long,
        )

    def _interpolate_waypoints(self, poses: Tensor) -> Tensor:
        zero_pose = torch.zeros((poses.shape[0], 1, poses.shape[-1]), device=poses.device, dtype=poses.dtype)
        poses = torch.cat((zero_pose, poses), dim=1)
        coarse_steps = poses.shape[1]
        coarse_times = torch.linspace(0.0, 1.0, coarse_steps, device=poses.device, dtype=poses.dtype)
        query_times = torch.linspace(0.0, 1.0, self.config.horizon_steps, device=poses.device, dtype=poses.dtype)
        segment_indices = torch.searchsorted(coarse_times, query_times, right=True) - 1
        segment_indices = segment_indices.clamp(0, coarse_steps - 2)
        left_time = coarse_times[segment_indices]
        right_time = coarse_times[segment_indices + 1]
        alpha = ((query_times - left_time) / (right_time - left_time).clamp_min(1.0e-8)).view(1, -1, 1)
        if self.config.interpolation_mode == "smoothstep":
            alpha = alpha * alpha * (3.0 - 2.0 * alpha)
        elif self.config.interpolation_mode != "linear":
            raise ValueError(f"Unsupported interpolation mode: {self.config.interpolation_mode}")
        left_pose = poses[:, segment_indices]
        right_pose = poses[:, segment_indices + 1]
        return (1.0 - alpha) * left_pose + alpha * right_pose

    @staticmethod
    def _tensor_checksum(tensor: Tensor) -> str:
        array = tensor.detach().cpu().to(dtype=torch.float64).contiguous().numpy()
        return hashlib.sha256(array.tobytes()).hexdigest()[:16]

    def _finalize_initialization(self, tensor: Tensor, mode: str) -> Tensor:
        reshaped = tensor.reshape(-1)
        self._last_initialization_info = {
            "mode": mode,
            "norm": float(torch.linalg.norm(reshaped).detach().cpu()),
            "checksum": self._tensor_checksum(reshaped),
        }
        return reshaped

    @property
    def last_initialization_info(self) -> dict | None:
        return self._last_initialization_info

    def parameter_block_info(self, flat_index: int) -> dict[str, int | str]:
        if self._is_sequential_mode():
            if self._sequential_regions is None:
                raise RuntimeError("Call initialize() before parameter_block_info().")
            block_sizes = [("sequential_bend_amplitude", len(self._sequential_regions))]
            if self._optimize_centers():
                block_sizes.append(("sequential_bend_center", len(self._sequential_regions)))
            if self._optimize_widths():
                block_sizes.append(("sequential_bend_width", len(self._sequential_regions)))
            if self.config.sequential_optimize_plane_angles:
                block_sizes.append(("sequential_bend_plane_angle", len(self._sequential_regions)))
            offset = 0
            for block, size in block_sizes:
                if flat_index < offset + size:
                    stage_id = int(flat_index - offset)
                    return {
                        "gripper_id": 0,
                        "waypoint_id": stage_id,
                        "component_id": 0,
                        "block": block,
                        "component_name": block.replace("sequential_bend_", ""),
                        "parameter_name": f"stage{stage_id}/{block}",
                    }
                offset += size
            raise IndexError(f"Parameter index {flat_index} out of range for sequential action")

        per_waypoint = self.pose_dim
        per_gripper = self.config.num_waypoints * per_waypoint
        gripper_id = int(flat_index // per_gripper)
        rem = int(flat_index % per_gripper)
        waypoint_id = rem // per_waypoint
        component_id = rem % per_waypoint
        if component_id < 3:
            block = "translation_waypoint"
            component_names = ["tx", "ty", "tz"]
        else:
            block = "orientation_waypoint"
            component_names = ["rx", "ry", "rz"]
        component_name = component_names[component_id if component_id < 3 else component_id - 3]
        return {
            "gripper_id": gripper_id,
            "waypoint_id": waypoint_id,
            "component_id": component_id,
            "block": block,
            "component_name": component_name,
            "parameter_name": f"g{gripper_id}/wp{waypoint_id}/{component_name}",
        }

    def _default_regions(self, target_shape: TargetShape) -> list[dict]:
        regions = target_shape.metadata.get("bend_regions")
        if isinstance(regions, list) and regions:
            selected = regions
        elif self.config.action_mode == "sequential_two_bend":
            selected = [
                {"name": "positive_bend", "center_s": 0.32, "width_s": self.config.sequential_default_width_s, "target_sign": 1},
                {"name": "negative_bend", "center_s": 0.68, "width_s": self.config.sequential_default_width_s, "target_sign": -1},
            ]
        else:
            raise ValueError(
                f"Target '{target_shape.name}' does not provide bend_regions metadata required by {self.config.action_mode}."
            )

        if self._sequential_parameterization_mode().startswith("sequential_two_bend"):
            selected = selected[:2]
            if len(selected) != 2:
                raise ValueError("sequential_two_bend requires exactly two bend regions")
        elif self._sequential_parameterization_mode() == "sequential_multi_bend":
            if self.config.sequential_stage_order == "reverse":
                selected = list(reversed(selected))
            elif self.config.sequential_stage_order == "middle_first" and len(selected) >= 3:
                middle = len(selected) // 2
                order = [middle] + [index for index in range(len(selected)) if index != middle]
                selected = [selected[index] for index in order]
            elif self.config.sequential_stage_order in {"metadata", "custom"}:
                selected = list(selected)
            else:
                raise ValueError(f"Unsupported sequential stage_order: {self.config.sequential_stage_order}")

        normalized = []
        for index, region in enumerate(selected):
            normalized.append(
                {
                    "name": str(region.get("name", f"bend_{index}")),
                    "center_s": float(region.get("center_s", 0.5)),
                    "width_s": float(region.get("width_s", self.config.sequential_default_width_s)),
                    "target_sign": 1 if float(region.get("target_sign", 1.0)) >= 0.0 else -1,
                    "center_min_s": float(region.get("center_min_s", max(0.02, float(region.get("center_s", 0.5)) - self.config.sequential_center_bound_margin_s))),
                    "center_max_s": float(region.get("center_max_s", min(0.98, float(region.get("center_s", 0.5)) + self.config.sequential_center_bound_margin_s))),
                }
            )
        return normalized

    @staticmethod
    def _logit_clamped(value: Tensor) -> Tensor:
        value = value.clamp(1.0e-4, 1.0 - 1.0e-4)
        return torch.log(value / (1.0 - value))

    @staticmethod
    def _inverse_bounded(value: float, lower: float, upper: float, device, dtype) -> Tensor:
        fraction = torch.tensor((float(value) - float(lower)) / max(float(upper) - float(lower), 1.0e-8), device=device, dtype=dtype)
        return GripperTrajectoryParameterization._logit_clamped(fraction)

    def _initialize_sequential(
        self,
        target_shape: TargetShape,
        dlo_initial_state: DLOState,
        *,
        mode: str,
        noise_scale: float,
    ) -> Tensor:
        self._attachment_indices = self._attachment_index_tensor(dlo_initial_state)
        self._base_positions = dlo_initial_state.positions[self._attachment_indices]
        self._sequential_regions = self._default_regions(target_shape)
        num_stages = len(self._sequential_regions)
        device = dlo_initial_state.device
        dtype = dlo_initial_state.dtype

        init_fraction = torch.tensor(
            self.config.sequential_amplitude_init / max(self.config.sequential_amplitude_max, 1.0e-8),
            device=device,
            dtype=dtype,
        )
        raw_parts = [self._logit_clamped(init_fraction).expand(num_stages).clone()]
        if self._optimize_centers():
            raw_parts.append(
                torch.stack(
                    [
                        self._inverse_bounded(region["center_s"], region["center_min_s"], region["center_max_s"], device, dtype)
                        for region in self._sequential_regions
                    ],
                    dim=0,
                )
            )
        if self._optimize_widths():
            raw_parts.append(
                torch.stack(
                    [
                        self._inverse_bounded(region["width_s"], self.config.sequential_width_min_s, self.config.sequential_width_max_s, device, dtype)
                        for region in self._sequential_regions
                    ],
                    dim=0,
                )
            )
        if self.config.sequential_optimize_plane_angles:
            raw_parts.append(torch.zeros(num_stages, device=device, dtype=dtype))

        raw = torch.cat(raw_parts, dim=0)
        if mode == "random":
            raw = noise_scale * torch.randn_like(raw)
        elif mode == "heuristic_plus_noise":
            raw = raw + noise_scale * torch.randn_like(raw)
        elif mode != "heuristic":
            raise ValueError(f"Unsupported initialization mode: {mode}")
        return self._finalize_initialization(raw, mode)

    def initialize(
        self,
        target_shape: TargetShape,
        dlo_initial_state: DLOState,
        *,
        mode: str | None = None,
        noise_scale: float | None = None,
    ) -> Tensor:
        """Return optimizable action parameters."""

        if self._is_sequential_mode():
            mode = self.config.initialization if mode is None else mode
            noise_scale = self.config.random_init_std if noise_scale is None else noise_scale
            return self._initialize_sequential(target_shape, dlo_initial_state, mode=mode, noise_scale=noise_scale)

        self._attachment_indices = self._attachment_index_tensor(dlo_initial_state)
        self._base_positions = dlo_initial_state.positions[self._attachment_indices]
        mode = self.config.initialization if mode is None else mode
        noise_scale = self.config.random_init_std if noise_scale is None else noise_scale
        raw = torch.zeros(
            (self.num_grippers, self.config.num_waypoints, self.pose_dim),
            device=dlo_initial_state.device,
            dtype=dlo_initial_state.dtype,
        )

        if mode == "random":
            raw = raw + noise_scale * torch.randn_like(raw)
            return self._finalize_initialization(raw, mode)

        target_positions = target_shape.centerline[self._attachment_indices]
        target_deltas = self.config.heuristic_scale * (target_positions - self._base_positions)
        translation_step = target_deltas.unsqueeze(1) / max(self.config.num_waypoints, 1)
        normalized_translation = translation_step / max(self.config.max_translation_per_waypoint, 1.0e-8)
        normalized_translation = normalized_translation.clamp(-0.95, 0.95)
        raw[:, :, :3] = torch.atanh(normalized_translation)

        if self.config.use_orientation and target_shape.tangents is not None:
            target_tangents = target_shape.tangents[self._attachment_indices]
            initial_tangents = dlo_initial_state.positions[1:] - dlo_initial_state.positions[:-1]
            initial_tangents = initial_tangents / torch.linalg.norm(initial_tangents, dim=-1, keepdim=True).clamp_min(1.0e-8)
            initial_tangents = initial_tangents[self._attachment_indices.clamp_max(initial_tangents.shape[0] - 1)]
            tangent_delta = self.config.heuristic_scale * (target_tangents - initial_tangents)
            rotation_step = tangent_delta.unsqueeze(1) / max(self.config.num_waypoints, 1)
            normalized_rotation = rotation_step / max(self.config.max_rotation_per_waypoint, 1.0e-8)
            normalized_rotation = normalized_rotation.clamp(-0.95, 0.95)
            raw[:, :, 3:] = torch.atanh(normalized_rotation)

        if mode == "heuristic":
            return self._finalize_initialization(raw, mode)
        if mode == "heuristic_plus_noise":
            raw = raw + noise_scale * torch.randn_like(raw)
            return self._finalize_initialization(raw, mode)
        raise ValueError(f"Unsupported initialization mode: {mode}")

    def decode(self, action_params: Tensor) -> dict:
        """Convert optimization vector to time-indexed gripper poses and constraints."""

        if self._attachment_indices is None or self._base_positions is None:
            raise RuntimeError("Call initialize() before decode().")
        if self._is_sequential_mode():
            if self._sequential_regions is None:
                raise RuntimeError("Call initialize() before decode().")
            num_stages = len(self._sequential_regions)
            cursor = 0
            raw_amplitudes = action_params[cursor : cursor + num_stages]
            cursor += num_stages
            amplitude_magnitudes = self.config.sequential_amplitude_max * torch.sigmoid(raw_amplitudes)

            base_centers = torch.tensor(
                [region["center_s"] for region in self._sequential_regions],
                device=action_params.device,
                dtype=action_params.dtype,
            )
            if self._optimize_centers():
                center_raw = action_params[cursor : cursor + num_stages]
                cursor += num_stages
                center_lows = torch.tensor(
                    [region["center_min_s"] for region in self._sequential_regions],
                    device=action_params.device,
                    dtype=action_params.dtype,
                )
                center_highs = torch.tensor(
                    [region["center_max_s"] for region in self._sequential_regions],
                    device=action_params.device,
                    dtype=action_params.dtype,
                )
                centers = center_lows + (center_highs - center_lows) * torch.sigmoid(center_raw)
            else:
                centers = base_centers

            _base_widths = torch.tensor(
                [region["width_s"] for region in self._sequential_regions],
                device=action_params.device,
                dtype=action_params.dtype,
            )
            if self._optimize_widths():
                width_raw = action_params[cursor : cursor + num_stages]
                cursor += num_stages
                width_low = action_params.new_tensor(self.config.sequential_width_min_s)
                width_high = action_params.new_tensor(self.config.sequential_width_max_s)
                widths = width_low + (width_high - width_low) * torch.sigmoid(width_raw)
            else:
                widths = _base_widths

            if self.config.sequential_optimize_plane_angles:
                plane_raw = action_params[cursor : cursor + num_stages]
                plane_angles = self.config.sequential_plane_angle_max * torch.tanh(plane_raw)
            else:
                plane_angles = torch.zeros(num_stages, device=action_params.device, dtype=action_params.dtype)

            signs = torch.tensor(
                [region["target_sign"] for region in self._sequential_regions],
                device=action_params.device,
                dtype=action_params.dtype,
            )
            signed_amplitudes = signs * amplitude_magnitudes
            command_amplitudes = target_signed_curvature_to_plastic_bend(signed_amplitudes)[:, 0]
            return {
                "action_mode": self.config.action_mode,
                "sequential_parameterization_mode": self._sequential_parameterization_mode(),
                "bend_regions": [dict(region) for region in self._sequential_regions],
                "bend_centers_s": centers,
                "bend_widths_s": widths,
                "bend_signs": signs,
                "bend_amplitudes": signed_amplitudes,
                "bend_command_amplitudes": command_amplitudes,
                "bend_amplitude_magnitudes": amplitude_magnitudes,
                "bend_plane_angles": plane_angles,
                "num_steps_per_stage": int(self.config.sequential_num_steps_per_stage),
                "sequential_num_stages": int(num_stages),
                "kernel_type": self.config.sequential_kernel,
                "manipulation_bend_gain": float(self.config.sequential_manipulation_bend_gain),
                "stage_order": self.config.sequential_stage_order,
                "localize_plastic_update": bool(self.config.sequential_localize_plastic_update),
                "plastic_update_mask_width_factor": float(self.config.sequential_plastic_update_mask_width_factor),
                "plastic_update_mask_kernel": self.config.sequential_plastic_update_mask_kernel,
                "plastic_update_mask_min_value": float(self.config.sequential_plastic_update_mask_min_value),
            }

        reshaped = action_params.reshape(self.num_grippers, self.config.num_waypoints, self.pose_dim)
        translation_increments = torch.tanh(reshaped[:, :, :3]) * self.config.max_translation_per_waypoint
        translation_waypoints = torch.cumsum(translation_increments, dim=1)
        if self.config.use_orientation:
            rotation_increments = torch.tanh(reshaped[:, :, 3:]) * self.config.max_rotation_per_waypoint
            rotation_waypoints = torch.cumsum(rotation_increments, dim=1)
        else:
            rotation_waypoints = torch.zeros(
                (self.num_grippers, self.config.num_waypoints, 3),
                device=action_params.device,
                dtype=action_params.dtype,
            )

        return {
            "action_mode": "waypoint",
            "attachment_indices": self._attachment_indices,
            "base_positions": self._base_positions,
            "positions": self._interpolate_waypoints(translation_waypoints),
            "rotvecs": self._interpolate_waypoints(rotation_waypoints),
            "waypoint_positions": translation_waypoints,
            "waypoint_rotvecs": rotation_waypoints,
        }

    def apply_to_sim(self, state: DLOState, decoded_action: dict, t: int):
        """Return gripper constraints to apply at timestep t."""

        return {
            "attachment_indices": decoded_action["attachment_indices"],
            "target_positions": decoded_action["positions"][:, t],
            "target_rotvecs": decoded_action["rotvecs"][:, t],
            "state": state,
        }

    def smoothness_loss(self, action_params: Tensor) -> Tensor:
        """Return differentiable smoothness regularization."""

        decoded = self.decode(action_params)
        if decoded.get("action_mode") != "waypoint":
            amplitudes = decoded["bend_amplitude_magnitudes"]
            amplitude_loss = amplitudes.square().mean()
            if amplitudes.numel() > 1:
                amplitude_loss = amplitude_loss + 0.25 * (amplitudes[1:] - amplitudes[:-1]).square().mean()
            plane_loss = decoded["bend_plane_angles"].square().mean()
            return amplitude_loss + 0.05 * plane_loss
        position_second_diff = decoded["waypoint_positions"][:, 2:] - 2.0 * decoded["waypoint_positions"][:, 1:-1] + decoded["waypoint_positions"][:, :-2]
        rotation_second_diff = decoded["waypoint_rotvecs"][:, 2:] - 2.0 * decoded["waypoint_rotvecs"][:, 1:-1] + decoded["waypoint_rotvecs"][:, :-2]
        return position_second_diff.square().mean() + rotation_second_diff.square().mean()
