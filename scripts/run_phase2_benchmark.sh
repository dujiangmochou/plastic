#!/usr/bin/env bash
set -euo pipefail

TARGETS=("c_shape" "s_shape")
METHODS=("full" "elastic_only" "no_release_objective" "bending_plastic_only" "random_shooting")
SEEDS=(0 1 2)

for target in "${TARGETS[@]}"; do
  for method in "${METHODS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      iterations=150
      if [[ "$method" == "random_shooting" || "$method" == "cem" ]]; then
        iterations=200
      fi
      python experiments/run_residual_shape_planning.py \
        --target "$target" \
        --method "$method" \
        --seed "$seed" \
        --num-iterations "$iterations" \
        --config experiments/configs/residual_shape_phase2_stable.yaml \
        --output-dir outputs/residual_shape_planning_phase2
    done
  done
done

python experiments/summarize_results.py \
  --input-dir outputs/residual_shape_planning_phase2 \
  --output-dir outputs/summary_phase2
