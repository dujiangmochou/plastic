from __future__ import annotations

import copy


def configure_method(method_name: str, base_config: dict) -> dict:
    """Return method-specific config overrides."""

    config = copy.deepcopy(base_config)
    optimization = config.setdefault("optimization", {})
    planning = config.setdefault("planning", {})

    planning["method"] = method_name
    planning["plastic_mode"] = "bending_plastic"
    planning["objective_state"] = "released"
    planning["search_strategy"] = "gradient"

    if method_name in {"full", "bending_plastic", "bending_plastic_only"}:
        planning["plastic_mode"] = "bending_plastic"
        return config
    if method_name == "elastic_only":
        planning["plastic_mode"] = "elastic_only"
        return config
    if method_name in {
        "bending_twisting_plastic",
        "twist_plastic_only",
        "stretch_plastic_only",
        "no_twist_plasticity",
        "no_stretch_plasticity",
        "stretch_shear_plastic_only",
        "no_shear_stretch_plasticity",
        "shear_plastic_only",
    }:
        raise ValueError(f"This model only supports bending plasticity. Method '{method_name}' is no longer valid.")
    if method_name == "no_release_objective":
        planning["plastic_mode"] = "bending_plastic"
        planning["objective_state"] = "grasped_final"
        return config
    if method_name == "random_shooting":
        planning["search_strategy"] = "random_shooting"
        optimization["num_random_restarts"] = max(int(optimization.get("num_random_restarts", 4)), 32)
        return config
    if method_name == "cem":
        planning["search_strategy"] = "cem"
        planning["cem_iterations"] = int(planning.get("cem_iterations", 5))
        planning["cem_elite_fraction"] = float(planning.get("cem_elite_fraction", 0.2))
        return config
    raise ValueError(f"Unsupported method: {method_name}")
