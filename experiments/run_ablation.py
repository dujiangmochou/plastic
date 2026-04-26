from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.logging_utils import set_global_seed
from experiments.common import load_yaml_config
from experiments.run_residual_shape_planning import apply_cli_overrides, run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ablations across targets, methods, and seeds.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--targets", nargs="+", default=["c_shape", "s_shape", "u_shape", "multi_bend_shape"])
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["bending_plastic", "elastic_only", "no_release_objective", "random_shooting"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/residual_shape_planning"))
    parser.add_argument("--num-iterations", type=int, default=None)
    parser.add_argument("--num-random-restarts", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--num-segments", type=int, default=None)
    parser.add_argument("--dlo-length", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_config = load_yaml_config(args.config)
    for target in args.targets:
        for method in args.methods:
            for seed in args.seeds:
                per_run_args = argparse.Namespace(
                    config=args.config,
                    target=target,
                    method=method,
                    seed=seed,
                    num_iterations=args.num_iterations,
                    num_random_restarts=args.num_random_restarts,
                    learning_rate=args.learning_rate,
                    num_segments=args.num_segments,
                    dlo_length=args.dlo_length,
                    device=args.device,
                    release_solver=None,
                    dtype=None,
                    output_dir=args.output_dir,
                )
                config = apply_cli_overrides(base_config, per_run_args)
                set_global_seed(seed)
                output_dir = Path(args.output_dir) / target / method / f"seed_{seed}"
                run_experiment(config, target_name=target, method_name=method, output_dir=output_dir)


if __name__ == "__main__":
    main()
