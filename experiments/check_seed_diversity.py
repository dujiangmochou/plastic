from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.logging_utils import ensure_dir, save_json, set_global_seed
from experiments.common import build_pipeline, get_target_kwargs, load_yaml_config
from planning.baselines import configure_method
from planning.residual_shape_optimizer import ResidualShapeOptimizer
from targets.target_shapes import make_target_shape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check whether seeds affect action initialization and restarts.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--target", type=str, default="c_shape")
    parser.add_argument("--method", type=str, default="full")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/seed_diversity_phase3"))
    return parser.parse_args()


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _plot_checksums(rows: list[dict], output_path: Path) -> None:
    x = np.arange(len(rows))
    y = [int(row["initial_action_checksum"], 16) % 1_000_000 for row in rows]
    colors = [row["seed"] for row in rows]
    figure, axis = plt.subplots(figsize=(8, 4.5))
    scatter = axis.scatter(x, y, c=colors, cmap="viridis", s=50)
    axis.set_xlabel("Seed / Restart Sample")
    axis.set_ylabel("Checksum bucket")
    axis.set_title("Initial Action Checksum Diversity")
    axis.grid(alpha=0.25)
    colorbar = figure.colorbar(scatter, ax=axis)
    colorbar.set_label("seed")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    rows = []
    summary = {"target": args.target, "method": args.method, "seeds": args.seeds, "per_seed": {}}
    for seed in args.seeds:
        config = configure_method(args.method, load_yaml_config(args.config))
        config["optimization"]["seed"] = int(seed)
        set_global_seed(int(seed))
        pipeline = build_pipeline(config)
        sim = pipeline["sim"]
        initial_state = pipeline["initial_state"]
        target_shape = make_target_shape(
            args.target,
            sim.num_points,
            sim.config.dlo_length,
            pipeline["device"],
            pipeline["dtype"],
            shape_kwargs=get_target_kwargs(config, args.target),
        )
        restart_checksums = []
        restart_seeds = []
        for restart_id in range(int(pipeline["optimizer_config"].num_random_restarts)):
            restart_seed = ResidualShapeOptimizer._restart_seed(int(seed), restart_id)  # noqa: SLF001
            restart_seeds.append(restart_seed)
            set_global_seed(restart_seed)
            action = pipeline["action_parameterization"].initialize(
                target_shape,
                initial_state,
                mode=pipeline["optimizer_config"].action_init_mode,
            )
            init_info = dict(pipeline["action_parameterization"].last_initialization_info or {})
            restart_checksums.append(init_info.get("checksum"))
            rows.append(
                {
                    "target": args.target,
                    "method": args.method,
                    "seed": int(seed),
                    "restart_id": restart_id,
                    "restart_seed": restart_seed,
                    "action_init_mode": init_info.get("mode"),
                    "initial_action_norm": init_info.get("norm"),
                    "initial_action_checksum": init_info.get("checksum"),
                }
            )
        summary["per_seed"][str(seed)] = {
            "restart_seeds": restart_seeds,
            "num_restarts": len(restart_seeds),
            "unique_restart_checksums": len(set(restart_checksums)),
            "all_restart_checksums": restart_checksums,
        }

    output_dir = ensure_dir(args.output_dir)
    _write_csv(output_dir / "seed_diversity.csv", rows)
    summary["num_unique_checksums_global"] = len({row["initial_action_checksum"] for row in rows})
    summary["all_unique_within_seed"] = all(item["unique_restart_checksums"] == item["num_restarts"] for item in summary["per_seed"].values())
    summary["seed_affects_initialization"] = summary["num_unique_checksums_global"] > 1
    save_json(output_dir / "seed_diversity.json", summary)
    _plot_checksums(rows, output_dir / "action_checksum_plot.png")


if __name__ == "__main__":
    main()
