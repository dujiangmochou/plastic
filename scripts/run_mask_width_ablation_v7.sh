#!/usr/bin/env bash
set -euo pipefail

CONFIG="experiments/configs/residual_shape_bending_plastic_wrapper_v7.yaml"
OUTPUT_DIR="outputs/mask_width_ablation_v7"
ITERATIONS="${ITERATIONS:-200}"
IFS=' ' read -r -a TARGETS <<< "${TARGETS:-s_shape_piecewise_bend multi_bend_shape}"
IFS=' ' read -r -a WIDTH_FACTORS <<< "${WIDTH_FACTORS:-0.8 1.0 1.2 1.5 2.0}"
IFS=' ' read -r -a SEEDS <<< "${SEEDS:-0 1 2}"

action_mode_for_target() {
  case "$1" in
    s_shape_piecewise_bend) echo "sequential_two_bend_amp_center_width" ;;
    multi_bend_shape) echo "sequential_multi_bend" ;;
    *) echo "waypoint" ;;
  esac
}

for target in "${TARGETS[@]}"; do
  action_mode="$(action_mode_for_target "$target")"
  for width in "${WIDTH_FACTORS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      python experiments/run_residual_shape_planning.py \
        --target "$target" \
        --method bending_plastic \
        --action-mode "$action_mode" \
        --seed "$seed" \
        --num-iterations "$ITERATIONS" \
        --config "$CONFIG" \
        --set action.sequential_bend.plastic_update_mask_width_factor="$width" \
        --output-dir "$OUTPUT_DIR/mask_width_${width}"
    done
  done
done

python experiments/summarize_results.py \
  --input-dir "$OUTPUT_DIR" \
  --output-dir outputs/summary_mask_width_ablation_v7
