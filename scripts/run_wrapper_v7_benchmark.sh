#!/usr/bin/env bash
set -euo pipefail

MODE="${1:---quick}"
if [[ "$MODE" != "--quick" && "$MODE" != "--full" ]]; then
  echo "Usage: $0 [--quick|--full]" >&2
  exit 2
fi

CONFIG="experiments/configs/residual_shape_bending_plastic_wrapper_v7.yaml"
OUTPUT_DIR="outputs/wrapper_v7_benchmark"
ITERATIONS="${ITERATIONS:-200}"
TARGETS=("c_shape" "u_shape" "s_shape_piecewise_bend" "multi_bend_shape")
METHODS=("bending_plastic" "elastic_only" "no_release_objective")
IFS=' ' read -r -a SEEDS <<< "${SEEDS:-0 1 2}"

if [[ "$MODE" == "--full" ]]; then
  METHODS=("bending_plastic" "elastic_only" "no_release_objective" "random_shooting")
  IFS=' ' read -r -a SEEDS <<< "${SEEDS:-0 1 2 3 4}"
fi

action_mode_for_target() {
  case "$1" in
    c_shape|u_shape) echo "waypoint" ;;
    s_shape_piecewise_bend) echo "sequential_two_bend_amp_center_width" ;;
    multi_bend_shape) echo "sequential_multi_bend" ;;
    *) echo "waypoint" ;;
  esac
}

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
        --config "$CONFIG" \
        --output-dir "$OUTPUT_DIR"
    done
  done
done

python experiments/summarize_results.py \
  --input-dir "$OUTPUT_DIR" \
  --output-dir outputs/summary_wrapper_v7
