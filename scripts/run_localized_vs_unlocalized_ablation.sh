#!/usr/bin/env bash
set -euo pipefail

OUTPUT_DIR="outputs/localized_vs_unlocalized_v7"
ITERATIONS="${ITERATIONS:-200}"
TARGETS=("s_shape_piecewise_bend" "multi_bend_shape")
METHODS=("bending_plastic" "elastic_only" "no_release_objective")
IFS=' ' read -r -a SEEDS <<< "${SEEDS:-0 1 2}"
CONFIGS=(
  "experiments/configs/residual_shape_bending_plastic_release_proxy_v5.yaml"
  "experiments/configs/residual_shape_bending_plastic_wrapper_v7.yaml"
)

action_mode_for_target() {
  case "$1" in
    s_shape_piecewise_bend) echo "sequential_two_bend_amp_center_width" ;;
    multi_bend_shape) echo "sequential_multi_bend" ;;
    *) echo "waypoint" ;;
  esac
}

for config in "${CONFIGS[@]}"; do
  for target in "${TARGETS[@]}"; do
    action_mode="$(action_mode_for_target "$target")"
    for method in "${METHODS[@]}"; do
      for seed in "${SEEDS[@]}"; do
        python experiments/run_residual_shape_planning.py \
          --target "$target" \
          --method "$method" \
          --action-mode "$action_mode" \
          --seed "$seed" \
          --num-iterations "$ITERATIONS" \
          --config "$config" \
          --output-dir "$OUTPUT_DIR"
      done
    done
  done
done

python experiments/summarize_results.py \
  --input-dir "$OUTPUT_DIR" \
  --output-dir outputs/summary_localized_vs_unlocalized_v7
