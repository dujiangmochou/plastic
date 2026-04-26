#!/usr/bin/env bash
set -euo pipefail

MODE="full"
if [[ "${1:-}" == "--quick" ]]; then
  MODE="quick"
fi

CONFIG="experiments/configs/residual_shape_bending_plastic.yaml"
OUTPUT_DIR="outputs/residual_shape_planning_bending_plastic"
PYTHON_CMD="${PYTHON_CMD:-python}"

if [[ "$MODE" == "quick" ]]; then
  TARGETS=("c_shape" "s_shape" "u_shape" "multi_bend_shape")
  METHODS=("bending_plastic" "elastic_only" "no_release_objective" "random_shooting")
  SEEDS=(0 1)
  ITERS=100
else
  TARGETS=("c_shape" "s_shape" "s_shape_hard" "u_shape" "multi_bend_shape")
  METHODS=("bending_plastic" "elastic_only" "no_release_objective" "random_shooting" "cem")
  SEEDS=(0 1 2)
  ITERS=120
fi

for target in "${TARGETS[@]}"; do
  for method in "${METHODS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      METRICS_PATH="$OUTPUT_DIR/$target/waypoint/$method/seed_$seed/metrics.json"
      if [[ -f "$METRICS_PATH" ]]; then
        echo "Skipping existing result: $METRICS_PATH"
        continue
      fi
      $PYTHON_CMD experiments/run_residual_shape_planning.py \
        --target "$target" \
        --method "$method" \
        --action-mode waypoint \
        --seed "$seed" \
        --num-iterations "$ITERS" \
        --config "$CONFIG" \
        --output-dir "$OUTPUT_DIR"
    done
  done
done

$PYTHON_CMD experiments/summarize_results.py \
  --input-dir "$OUTPUT_DIR" \
  --output-dir outputs/summary_bending_plastic
