#!/usr/bin/env bash
set -euo pipefail

MODE="full"
if [[ "${1:-}" == "--quick" ]]; then
  MODE="quick"
fi

CONFIG="experiments/configs/residual_shape_bending_plastic_sequential_v2.yaml"
WAYPOINT_CONFIG="experiments/configs/residual_shape_bending_plastic.yaml"
OUTPUT_DIR="outputs/sequential_bend_v2_benchmark"
PYTHON_CMD="${PYTHON_CMD:-python}"

if [[ "$MODE" == "quick" ]]; then
  TARGETS=("s_shape_piecewise_bend" "multi_bend_shape")
  METHODS=("bending_plastic" "elastic_only" "no_release_objective")
  SEEDS=(0 1)
  ITERS=150
else
  TARGETS=("s_shape_piecewise_bend" "multi_bend_shape")
  METHODS=("bending_plastic" "elastic_only" "no_release_objective" "random_shooting")
  SEEDS=(0 1 2)
  ITERS=200
fi

for target in "${TARGETS[@]}"; do
  ACTION_MODES=("waypoint" "sequential_two_bend_amp_only" "sequential_two_bend_amp_center_width")
  if [[ "$target" == "multi_bend_shape" ]]; then
    ACTION_MODES+=("sequential_multi_bend")
  fi
  for action_mode in "${ACTION_MODES[@]}"; do
    for method in "${METHODS[@]}"; do
      for seed in "${SEEDS[@]}"; do
        METRICS_PATH="$OUTPUT_DIR/$target/$action_mode/$method/seed_$seed/metrics.json"
        if [[ -f "$METRICS_PATH" ]]; then
          echo "Skipping existing result: $METRICS_PATH"
          continue
        fi
        RUN_CONFIG="$CONFIG"
        if [[ "$action_mode" == "waypoint" ]]; then
          RUN_CONFIG="$WAYPOINT_CONFIG"
        fi
        $PYTHON_CMD experiments/run_residual_shape_planning.py \
          --target "$target" \
          --method "$method" \
          --action-mode "$action_mode" \
          --seed "$seed" \
          --num-iterations "$ITERS" \
          --config "$RUN_CONFIG" \
          --output-dir "$OUTPUT_DIR"
      done
    done
  done
done

$PYTHON_CMD experiments/summarize_results.py \
  --input-dir "$OUTPUT_DIR" \
  --output-dir outputs/summary_sequential_bend_v2
