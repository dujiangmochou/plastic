#!/usr/bin/env bash
set -euo pipefail

CONFIG="experiments/configs/residual_shape_bending_plastic_wrapper_v7.yaml"
OUTPUT_DIR="outputs/stage_order_ablation_v7"
ITERATIONS="${ITERATIONS:-200}"
ORDERS=("metadata" "reverse" "middle_first")
IFS=' ' read -r -a SEEDS <<< "${SEEDS:-0 1 2 3 4}"

for order in "${ORDERS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    python experiments/run_residual_shape_planning.py \
      --target multi_bend_shape \
      --method bending_plastic \
      --action-mode sequential_multi_bend \
      --seed "$seed" \
      --num-iterations "$ITERATIONS" \
      --config "$CONFIG" \
      --set action.sequential_bend.stage_order="$order" \
      --output-dir "$OUTPUT_DIR"
  done
done

python experiments/summarize_results.py \
  --input-dir "$OUTPUT_DIR" \
  --output-dir outputs/summary_stage_order_ablation_v7
