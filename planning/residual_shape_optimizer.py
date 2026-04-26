from __future__ import annotations

import copy
import hashlib
import random
import time
from dataclasses import dataclass

import numpy as np
import torch

from .residual_shape_loss import ResidualShapeLossConfig, compute_residual_shape_loss
from sim.dlo_energy import DLOMaterialParams
from sim.dlo_state import DLOState
from sim.release_relaxation import ReleaseRelaxationConfig, simulate_release_relaxation
from targets.target_shapes import TargetShape

Tensor = torch.Tensor


@dataclass(slots=True)
class ResidualShapeOptimizerConfig:
    num_iterations: int = 300
    optimizer: str = "adam"
    learning_rate: float = 1.0e-2
    gradient_clip_norm: float = 1.0
    num_random_restarts: int = 4
    use_lbfgs_refinement: bool = False
    seed: int = 0
    log_every: int = 10
    plastic_mode: str = "full"
    objective_state: str = "released"
    search_strategy: str = "gradient"
    cem_iterations: int = 5
    cem_elite_fraction: float = 0.2
    action_init_mode: str = "heuristic_plus_noise"


class ResidualShapeOptimizer:
    def __init__(
        self,
        sim,
        material_params: DLOMaterialParams,
        action_parameterization,
        loss_config: ResidualShapeLossConfig,
        release_config: ReleaseRelaxationConfig,
        opt_config: ResidualShapeOptimizerConfig,
    ):
        self.sim = sim
        self.material_params = material_params
        self.action_parameterization = action_parameterization
        self.loss_config = loss_config
        self.release_config = release_config
        self.opt_config = opt_config

    @staticmethod
    def normalize_objective_state(value: str) -> str:
        if value in {"release", "released"}:
            return "released"
        if value in {"loaded", "grasped_final"}:
            return "grasped_final"
        raise ValueError(f"Unsupported objective state: {value}")

    def objective_state(self) -> str:
        return self.normalize_objective_state(self.opt_config.objective_state)

    def evaluation_state(self) -> str:
        return "released"

    def selection_metric(self) -> str:
        objective_state = self.objective_state()
        if objective_state == "grasped_final":
            return "objective_loss_grasped_final"
        return "objective_loss_released"

    def _set_seed(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    @staticmethod
    def _restart_seed(base_seed: int, restart_index: int) -> int:
        return int(base_seed * 1009 + restart_index)

    @staticmethod
    def _tensor_checksum(tensor: Tensor) -> str:
        array = tensor.detach().cpu().to(dtype=torch.float64).contiguous().numpy()
        return hashlib.sha256(array.tobytes()).hexdigest()[:16]

    def _evaluate(
        self,
        initial_state: DLOState,
        target_shape: TargetShape,
        action_params: Tensor,
    ) -> dict:
        decoded_action = self.action_parameterization.decode(action_params)
        loaded_state, rollout_info = self.sim.simulate_manipulation_rollout(
            initial_state,
            decoded_action,
            self.material_params,
            plastic_mode=self.opt_config.plastic_mode,
        )
        release_state = simulate_release_relaxation(
            loaded_state,
            self.material_params,
            self.sim,
            self.release_config,
        )

        rollout_info = dict(rollout_info)
        rollout_info["action_smoothness_loss"] = self.action_parameterization.smoothness_loss(action_params)
        rollout_info["decoded_action"] = decoded_action

        objective_state_name = self.objective_state()
        objective_state = release_state if objective_state_name == "released" else loaded_state
        objective_loss, objective_terms = compute_residual_shape_loss(
            objective_state,
            target_shape,
            action_params,
            rollout_info,
            self.loss_config,
        )
        release_loss, release_terms = compute_residual_shape_loss(
            release_state,
            target_shape,
            action_params,
            rollout_info,
            self.loss_config,
        )
        return {
            "decoded_action": decoded_action,
            "loaded_state": loaded_state,
            "release_state": release_state,
            "rollout_info": rollout_info,
            "objective_loss": objective_loss,
            "objective_terms": objective_terms,
            "release_loss": release_loss,
            "release_terms": release_terms,
            "objective_state_name": objective_state_name,
        }

    @staticmethod
    def _detach_terms(terms: dict) -> dict[str, float]:
        detached = {}
        for key, value in terms.items():
            if isinstance(value, Tensor):
                detached[key] = float(value.detach().cpu())
            else:
                detached[key] = float(value)
        return detached

    @staticmethod
    def _detach_nested(value):
        if isinstance(value, Tensor):
            return value.detach().clone()
        if isinstance(value, dict):
            return {key: ResidualShapeOptimizer._detach_nested(item) for key, item in value.items()}
        if isinstance(value, list):
            return [ResidualShapeOptimizer._detach_nested(item) for item in value]
        if isinstance(value, tuple):
            return tuple(ResidualShapeOptimizer._detach_nested(item) for item in value)
        return copy.deepcopy(value)

    def _optimize_gradient(
        self,
        initial_state: DLOState,
        target_shape: TargetShape,
        restart_index: int,
        restart_seed: int,
    ) -> dict:
        self._set_seed(restart_seed)
        init_params = self.action_parameterization.initialize(
            target_shape,
            initial_state,
            mode=self.opt_config.action_init_mode,
        )
        init_info = copy.deepcopy(self.action_parameterization.last_initialization_info or {})

        action_params = torch.nn.Parameter(init_params)
        if self.opt_config.optimizer.lower() == "adam":
            optimizer = torch.optim.Adam([action_params], lr=self.opt_config.learning_rate)
        elif self.opt_config.optimizer.lower() == "lbfgs":
            optimizer = torch.optim.LBFGS([action_params], lr=self.opt_config.learning_rate, max_iter=10)
        else:
            raise ValueError(f"Unsupported optimizer: {self.opt_config.optimizer}")

        history: list[dict] = []
        best_result = None
        best_objective_loss = float("inf")

        for iteration in range(self.opt_config.num_iterations):
            iteration_start = time.perf_counter()

            def closure():
                optimizer.zero_grad()
                result = self._evaluate(initial_state, target_shape, action_params)
                result["objective_loss"].backward()
                return result["objective_loss"]

            if isinstance(optimizer, torch.optim.LBFGS):
                optimizer.step(closure)
                result = self._evaluate(initial_state, target_shape, action_params)
            else:
                optimizer.zero_grad()
                result = self._evaluate(initial_state, target_shape, action_params)
                result["objective_loss"].backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_([action_params], self.opt_config.gradient_clip_norm)
                optimizer.step()
                result["gradient_norm"] = gradient_norm

            objective_loss_value = float(result["objective_loss"].detach().cpu())
            if objective_loss_value < best_objective_loss:
                best_objective_loss = objective_loss_value
                best_result = {
                    "action_params": action_params.detach().clone(),
                    "loaded_state": result["loaded_state"].detach_clone(),
                    "release_state": result["release_state"].detach_clone(),
                    "decoded_action": self._detach_nested(result["decoded_action"]),
                    "rollout_info": self._detach_nested(result["rollout_info"]),
                    "release_terms": self._detach_terms(result["release_terms"]),
                    "objective_terms": self._detach_terms(result["objective_terms"]),
                    "release_loss": float(result["release_loss"].detach().cpu()),
                }

            release_terms = self._detach_terms(result["release_terms"])
            gradient_norm = result.get("gradient_norm")
            if isinstance(gradient_norm, Tensor):
                gradient_norm = float(gradient_norm.detach().cpu())
            elif gradient_norm is None:
                gradient_norm = float(torch.linalg.norm(action_params.grad).detach().cpu()) if action_params.grad is not None else 0.0
            history.append(
                {
                    "iteration": iteration,
                    "total_loss": release_terms["total_loss"],
                    "objective_total_loss": float(result["objective_loss"].detach().cpu()),
                    "centerline_loss": release_terms["centerline_loss"],
                    "curvature_loss": release_terms["curvature_loss"],
                    "signed_curvature_loss": release_terms.get("signed_curvature_loss", 0.0),
                    "bend_region_curvature_loss": release_terms.get("bend_region_curvature_loss", 0.0),
                    "region_bend_angle_loss": release_terms.get("region_bend_angle_loss", 0.0),
                    "normalized_region_bend_angle_loss": release_terms.get("normalized_region_bend_angle_loss", 0.0),
                    "endpoint_loss": release_terms["endpoint_loss"],
                    "orientation_loss": release_terms.get("orientation_loss", 0.0),
                    "strain_penalty": release_terms["strain_penalty"],
                    "action_smoothness_loss": release_terms["action_smoothness_loss"],
                    "objective_centerline_loss": float(result["objective_terms"]["centerline_loss"].detach().cpu()),
                    "objective_curvature_loss": float(result["objective_terms"]["curvature_loss"].detach().cpu()),
                    "objective_endpoint_loss": float(result["objective_terms"]["endpoint_loss"].detach().cpu()),
                    "gradient_norm": gradient_norm,
                    "max_strain": float(result["rollout_info"]["max_strain"].detach().cpu()),
                    "mean_plastic_bending_strain": float(result["rollout_info"]["mean_plastic_bending_strain"].detach().cpu()),
                    "optimization_time": time.perf_counter() - iteration_start,
                }
            )

        if best_result is None:
            raise RuntimeError("Optimization did not produce any result")

        return {
            "best_action_params": best_result["action_params"],
            "best_release_state": best_result["release_state"],
            "best_loaded_state": best_result["loaded_state"],
            "best_loss": best_result["release_loss"],
            "best_objective_loss": best_objective_loss,
            "history": history,
            "rollout_info": best_result["rollout_info"],
            "decoded_action": best_result["decoded_action"],
            "best_terms": best_result["release_terms"],
            "best_objective_terms": best_result["objective_terms"],
            "objective_state": self.objective_state(),
            "evaluation_state": self.evaluation_state(),
            "selection_metric": self.selection_metric(),
            "restart_seed": restart_seed,
            "restart_id": restart_index,
            "action_init_mode": init_info.get("mode", self.opt_config.action_init_mode),
            "initial_action_norm": init_info.get("norm", float(torch.linalg.norm(init_params).detach().cpu())),
            "final_action_norm": float(torch.linalg.norm(best_result["action_params"]).detach().cpu()),
            "initial_action_checksum": init_info.get("checksum", self._tensor_checksum(init_params)),
            "final_action_checksum": self._tensor_checksum(best_result["action_params"]),
        }

    def _random_shooting(
        self,
        initial_state: DLOState,
        target_shape: TargetShape,
    ) -> dict:
        best = None
        history = []
        sampled_seeds = []
        for iteration in range(max(self.opt_config.num_iterations, self.opt_config.num_random_restarts)):
            sample_seed = self._restart_seed(self.opt_config.seed, iteration)
            sampled_seeds.append(sample_seed)
            self._set_seed(sample_seed)
            action_params = self.action_parameterization.initialize(target_shape, initial_state, mode="random")
            init_info = copy.deepcopy(self.action_parameterization.last_initialization_info or {})
            result = self._evaluate(initial_state, target_shape, action_params)
            release_terms = self._detach_terms(result["release_terms"])
            history.append(
                {
                    "iteration": iteration,
                    "total_loss": release_terms["total_loss"],
                    "objective_total_loss": float(result["objective_loss"].detach().cpu()),
                    "centerline_loss": release_terms["centerline_loss"],
                    "curvature_loss": release_terms["curvature_loss"],
                    "signed_curvature_loss": release_terms.get("signed_curvature_loss", 0.0),
                    "bend_region_curvature_loss": release_terms.get("bend_region_curvature_loss", 0.0),
                    "region_bend_angle_loss": release_terms.get("region_bend_angle_loss", 0.0),
                    "normalized_region_bend_angle_loss": release_terms.get("normalized_region_bend_angle_loss", 0.0),
                    "endpoint_loss": release_terms["endpoint_loss"],
                    "orientation_loss": release_terms.get("orientation_loss", 0.0),
                    "strain_penalty": release_terms["strain_penalty"],
                    "action_smoothness_loss": release_terms["action_smoothness_loss"],
                    "objective_centerline_loss": float(result["objective_terms"]["centerline_loss"].detach().cpu()),
                    "objective_curvature_loss": float(result["objective_terms"]["curvature_loss"].detach().cpu()),
                    "objective_endpoint_loss": float(result["objective_terms"]["endpoint_loss"].detach().cpu()),
                    "gradient_norm": 0.0,
                    "max_strain": float(result["rollout_info"]["max_strain"].detach().cpu()),
                    "mean_plastic_bending_strain": float(result["rollout_info"]["mean_plastic_bending_strain"].detach().cpu()),
                    "optimization_time": 0.0,
                }
            )
            objective_loss_value = float(result["objective_loss"].detach().cpu())
            if best is None or objective_loss_value < best["best_objective_loss"]:
                best = {
                    "best_action_params": action_params.detach().clone(),
                    "best_release_state": result["release_state"].detach_clone(),
                    "best_loaded_state": result["loaded_state"].detach_clone(),
                    "best_loss": float(result["release_loss"].detach().cpu()),
                    "best_objective_loss": objective_loss_value,
                    "history": history,
                    "rollout_info": self._detach_nested(result["rollout_info"]),
                    "decoded_action": self._detach_nested(result["decoded_action"]),
                    "best_terms": release_terms,
                    "best_objective_terms": self._detach_terms(result["objective_terms"]),
                    "objective_state": self.objective_state(),
                    "evaluation_state": self.evaluation_state(),
                    "selection_metric": self.selection_metric(),
                    "restart_seed": sample_seed,
                    "restart_id": iteration,
                    "action_init_mode": init_info.get("mode", "random"),
                    "initial_action_norm": init_info.get("norm", float(torch.linalg.norm(action_params).detach().cpu())),
                    "final_action_norm": float(torch.linalg.norm(action_params).detach().cpu()),
                    "initial_action_checksum": init_info.get("checksum", self._tensor_checksum(action_params)),
                    "final_action_checksum": self._tensor_checksum(action_params),
                }
        if best is None:
            raise RuntimeError("Random shooting failed to produce a candidate")
        best["history"] = history
        best["restart_seeds"] = sampled_seeds
        best["best_restart_id"] = best["restart_id"]
        best["num_random_restarts"] = len(sampled_seeds)
        return best

    def _cem(
        self,
        initial_state: DLOState,
        target_shape: TargetShape,
    ) -> dict:
        template = self.action_parameterization.initialize(target_shape, initial_state)
        mean = template.detach().clone()
        std = torch.ones_like(mean) * 0.5
        population = max(self.opt_config.num_random_restarts * 4, 32)
        elite_count = max(1, int(population * self.opt_config.cem_elite_fraction))
        history = []
        best = None
        sampled_seeds = []
        for iteration in range(self.opt_config.cem_iterations):
            sampled_seed = self._restart_seed(self.opt_config.seed, iteration)
            sampled_seeds.append(sampled_seed)
            self._set_seed(sampled_seed)
            samples = mean.unsqueeze(0) + std.unsqueeze(0) * torch.randn(
                (population, mean.numel()),
                device=mean.device,
                dtype=mean.dtype,
            )
            scored = []
            for sample in samples:
                result = self._evaluate(initial_state, target_shape, sample)
                loss_value = float(result["release_loss"].detach().cpu())
                scored.append((loss_value, sample.detach().clone(), result))
            scored.sort(key=lambda item: item[0])
            elite_samples = torch.stack([item[1] for item in scored[:elite_count]], dim=0)
            mean = elite_samples.mean(dim=0)
            std = elite_samples.std(dim=0).clamp_min(1.0e-3)
            best_loss, best_params, best_result = scored[0]
            release_terms = self._detach_terms(best_result["release_terms"])
            objective_terms = self._detach_terms(best_result["objective_terms"])
            history.append(
                {
                    "iteration": iteration,
                    "total_loss": release_terms["total_loss"],
                    "objective_total_loss": float(best_result["objective_loss"].detach().cpu()),
                    "centerline_loss": release_terms["centerline_loss"],
                    "curvature_loss": release_terms["curvature_loss"],
                    "signed_curvature_loss": release_terms.get("signed_curvature_loss", 0.0),
                    "bend_region_curvature_loss": release_terms.get("bend_region_curvature_loss", 0.0),
                    "region_bend_angle_loss": release_terms.get("region_bend_angle_loss", 0.0),
                    "normalized_region_bend_angle_loss": release_terms.get("normalized_region_bend_angle_loss", 0.0),
                    "endpoint_loss": release_terms["endpoint_loss"],
                    "orientation_loss": release_terms.get("orientation_loss", 0.0),
                    "strain_penalty": release_terms["strain_penalty"],
                    "action_smoothness_loss": release_terms["action_smoothness_loss"],
                    "objective_centerline_loss": float(best_result["objective_terms"]["centerline_loss"].detach().cpu()),
                    "objective_curvature_loss": float(best_result["objective_terms"]["curvature_loss"].detach().cpu()),
                    "objective_endpoint_loss": float(best_result["objective_terms"]["endpoint_loss"].detach().cpu()),
                    "gradient_norm": 0.0,
                    "max_strain": float(best_result["rollout_info"]["max_strain"].detach().cpu()),
                    "mean_plastic_bending_strain": float(best_result["rollout_info"]["mean_plastic_bending_strain"].detach().cpu()),
                    "optimization_time": 0.0,
                }
            )
            objective_loss_value = float(best_result["objective_loss"].detach().cpu())
            if best is None or objective_loss_value < best["best_objective_loss"]:
                best = {
                    "best_action_params": best_params,
                    "best_release_state": best_result["release_state"].detach_clone(),
                    "best_loaded_state": best_result["loaded_state"].detach_clone(),
                    "best_loss": float(best_result["release_loss"].detach().cpu()),
                    "best_objective_loss": objective_loss_value,
                    "history": history,
                    "rollout_info": self._detach_nested(best_result["rollout_info"]),
                    "decoded_action": self._detach_nested(best_result["decoded_action"]),
                    "best_terms": release_terms,
                    "best_objective_terms": objective_terms,
                    "objective_state": self.objective_state(),
                    "evaluation_state": self.evaluation_state(),
                    "selection_metric": self.selection_metric(),
                    "restart_seed": self.opt_config.seed + iteration,
                    "restart_id": iteration,
                    "action_init_mode": "cem",
                    "initial_action_norm": float(torch.linalg.norm(template).detach().cpu()),
                    "final_action_norm": float(torch.linalg.norm(best_params).detach().cpu()),
                    "initial_action_checksum": self._tensor_checksum(template),
                    "final_action_checksum": self._tensor_checksum(best_params),
                }
        if best is None:
            raise RuntimeError("CEM failed to produce a candidate")
        best["history"] = history
        best["restart_seeds"] = sampled_seeds
        best["best_restart_id"] = best["restart_id"]
        best["num_random_restarts"] = len(sampled_seeds)
        return best

    def optimize(
        self,
        initial_state: DLOState,
        target_shape: TargetShape,
    ) -> dict:
        """Optimize gripper actions for a target residual shape."""

        self._set_seed(self.opt_config.seed)

        if self.opt_config.search_strategy == "random_shooting":
            return self._random_shooting(initial_state, target_shape)
        if self.opt_config.search_strategy == "cem":
            return self._cem(initial_state, target_shape)

        restart_results = []
        restart_seeds = []
        for restart_index in range(self.opt_config.num_random_restarts):
            restart_seed = self._restart_seed(self.opt_config.seed, restart_index)
            restart_seeds.append(restart_seed)
            restart_results.append(self._optimize_gradient(initial_state, target_shape, restart_index, restart_seed))

        best_result = min(restart_results, key=lambda item: item["best_objective_loss"])
        return {
            "best_action_params": best_result["best_action_params"],
            "best_release_state": best_result["best_release_state"],
            "best_loaded_state": best_result["best_loaded_state"],
            "best_loss": best_result["best_loss"],
            "best_objective_loss": best_result["best_objective_loss"],
            "history": best_result["history"],
            "rollout_info": best_result["rollout_info"],
            "decoded_action": best_result["decoded_action"],
            "best_terms": best_result["best_terms"],
            "restart_results": restart_results,
            "best_objective_terms": best_result.get("best_objective_terms"),
            "objective_state": self.objective_state(),
            "evaluation_state": self.evaluation_state(),
            "selection_metric": self.selection_metric(),
            "restart_seeds": restart_seeds,
            "best_restart_id": best_result["restart_id"],
            "action_init_mode": best_result["action_init_mode"],
            "num_random_restarts": self.opt_config.num_random_restarts,
            "initial_action_norm": best_result["initial_action_norm"],
            "final_action_norm": best_result["final_action_norm"],
            "initial_action_checksum": best_result["initial_action_checksum"],
            "final_action_checksum": best_result["final_action_checksum"],
        }
