#!/usr/bin/env bash
set -euo pipefail

MODE="full"
if [[ "${1:-}" == "--quick" ]]; then
  MODE="quick"
fi

CONFIG="experiments/configs/residual_shape_phase3_global.yaml"
OUTPUT_DIR="outputs/residual_shape_planning_phase3"

if [[ "$MODE" == "quick" ]]; then
  TARGETS=("c_shape" "s_shape")
  METHODS=("full" "elastic_only" "bending_plastic_only" "no_release_objective")
  SEEDS=(0 1)
  ITERS=100
else
  TARGETS=("c_shape" "s_shape" "u_shape" "twist_3d")
  METHODS=("full" "elastic_only" "bending_plastic_only" "no_release_objective" "random_shooting")
  SEEDS=(0 1 2 3 4)
  ITERS=120
fi

for target in "${TARGETS[@]}"; do
  for method in "${METHODS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      METRICS_PATH="$OUTPUT_DIR/$target/$method/seed_$seed/metrics.json"
      if [[ -f "$METRICS_PATH" ]]; then
        echo "Skipping existing result: $METRICS_PATH"
        continue
      fi
      python experiments/run_residual_shape_planning.py \
        --target "$target" \
        --method "$method" \
        --seed "$seed" \
        --num-iterations "$ITERS" \
        --config "$CONFIG" \
        --output-dir "$OUTPUT_DIR"
    done
  done
done

python experiments/summarize_results.py \
  --input-dir "$OUTPUT_DIR" \
  --output-dir outputs/summary_phase3
