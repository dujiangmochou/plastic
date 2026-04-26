#!/usr/bin/env bash
set -euo pipefail

MODE="${1:---quick}"
if [[ "$MODE" != "--quick" ]]; then
  echo "Only --quick is currently supported for the sequential bend v3 benchmark." >&2
  exit 2
fi

OUTPUT_DIR="outputs/sequential_bend_v3_benchmark"
CONFIG="experiments/configs/residual_shape_bending_plastic_sequential_v3.yaml"
ITERATIONS=200
SEEDS=(0 1)
METHODS=("bending_plastic" "elastic_only" "no_release_objective")

for seed in "${SEEDS[@]}"; do
  for method in "${METHODS[@]}"; do
    python experiments/run_residual_shape_planning.py \
      --target s_shape_piecewise_bend \
      --method "$method" \
      --action-mode sequential_two_bend_amp_center_width \
      --seed "$seed" \
      --num-iterations "$ITERATIONS" \
      --config "$CONFIG" \
      --output-dir "$OUTPUT_DIR"

    python experiments/run_residual_shape_planning.py \
      --target multi_bend_shape \
      --method "$method" \
      --action-mode sequential_multi_bend \
      --seed "$seed" \
      --num-iterations "$ITERATIONS" \
      --config "$CONFIG" \
      --output-dir "$OUTPUT_DIR"
  done
done

python experiments/summarize_results.py \
  --input-dir "$OUTPUT_DIR" \
  --output-dir outputs/summary_sequential_bend_v3
