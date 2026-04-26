#!/usr/bin/env bash
set -euo pipefail

TARGETS=("c_shape" "s_shape" "u_shape" "twist_3d")
METHODS=("full" "elastic_only" "bending_plastic_only" "no_release_objective" "random_shooting")
SEEDS=(0 1 2)

for target in "${TARGETS[@]}"; do
  for method in "${METHODS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      python experiments/run_residual_shape_planning.py \
        --target "$target" \
        --method "$method" \
        --seed "$seed" \
        --num-iterations 300
    done
  done
done

python experiments/summarize_results.py \
  --input-dir outputs/residual_shape_planning \
  --output-dir outputs/summary
