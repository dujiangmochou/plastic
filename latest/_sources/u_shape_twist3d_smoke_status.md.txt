# `u_shape` And `twist_3d` Smoke Status

## Scope

This note records the requested phase-2 smoke runs for `u_shape` and
`twist_3d` using:

- config: `experiments/configs/residual_shape_phase2_stable.yaml`
- iterations: `100`
- seed: `0`
- output dir: `outputs/residual_shape_planning_phase2_smoke`

## Commands

```bash
python experiments/run_residual_shape_planning.py \
  --target u_shape \
  --method full \
  --seed 0 \
  --num-iterations 100 \
  --config experiments/configs/residual_shape_phase2_stable.yaml \
  --output-dir outputs/residual_shape_planning_phase2_smoke

python experiments/run_residual_shape_planning.py \
  --target u_shape \
  --method elastic_only \
  --seed 0 \
  --num-iterations 100 \
  --config experiments/configs/residual_shape_phase2_stable.yaml \
  --output-dir outputs/residual_shape_planning_phase2_smoke

python experiments/run_residual_shape_planning.py \
  --target twist_3d \
  --method full \
  --seed 0 \
  --num-iterations 100 \
  --config experiments/configs/residual_shape_phase2_stable.yaml \
  --output-dir outputs/residual_shape_planning_phase2_smoke

python experiments/run_residual_shape_planning.py \
  --target twist_3d \
  --method elastic_only \
  --seed 0 \
  --num-iterations 100 \
  --config experiments/configs/residual_shape_phase2_stable.yaml \
  --output-dir outputs/residual_shape_planning_phase2_smoke
```

## Status

All four commands ran successfully and produced the expected artifacts:

- `metrics.json`
- `history.csv`
- `final_shape_overlay.png`
- `loaded_vs_released_overlay.png`
- `plastic_strain_distribution.png`
- `rollout.mp4`

## Initial Metrics

### `u_shape`

- `full`
  - released RMSE: `0.1488393098115921`
  - grasped RMSE: `0.18180546164512634`
  - mean plastic strain: `0.9493694305419922`
  - loaded-to-released gap: `0.08898815512657166`
- `elastic_only`
  - released RMSE: `0.23973943293094635`
  - grasped RMSE: `0.23756623268127441`
  - mean plastic strain: `0.0`
  - loaded-to-released gap: `0.0038189063780009747`

Interpretation:

- `u_shape` benefits strongly from the residual-shape objective.
- The current wrapper can create a clear released-shape gain over
  `elastic_only` on this more strongly bent target.

### `twist_3d`

- `full`
  - released RMSE: `0.0715809315443039`
  - grasped RMSE: `0.07213778048753738`
  - mean plastic strain: `0.3512292802333832`
  - loaded-to-released gap: `0.010756178759038448`
- `elastic_only`
  - released RMSE: `0.07432468235492706`
  - grasped RMSE: `0.07426954805850983`
  - mean plastic strain: `0.0`
  - loaded-to-released gap: `0.0020003404933959246`

Interpretation:

- `twist_3d` runs successfully, but the gain of `full` over `elastic_only` is
  small.
- This is consistent with the current phase-2 diagnosis: the wrapper is much
  stronger on bending-dominated residual targets than on richer 3D/twist-heavy
  targets.

## Failure Status

No smoke command failed in this batch.

## Likely Cause Of The Remaining `twist_3d` Gap

The remaining limitation is most likely a combination of:

1. action expressiveness still being more centerline/bending oriented than
   truly torsion-rich
2. the current loss being dominated by centerline residual error rather than a
   stronger orientation/twist residual term
3. the fallback release relaxation being smoother and simpler than a full
   Newton/VBD internal torsional release solve

## Next Recommendation

If `twist_3d` is promoted from smoke to benchmark target, the next pass should:

1. strengthen orientation or torsion-sensitive objectives
2. expand pseudo-orientation control in the action parameterization
3. run a dedicated sweep for `twist_3d` instead of reusing the `c_shape`-tuned
   stable config unchanged
