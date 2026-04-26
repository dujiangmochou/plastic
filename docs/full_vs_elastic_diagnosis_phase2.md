# Full vs Elastic Diagnosis (Phase 2)

## Scope

This note summarizes the diagnostic run produced by:

`python experiments/diagnose_residual_planning.py --target c_shape --methods full elastic_only no_release_objective --seed 0 --num-iterations 100 --config experiments/configs/residual_shape_phase2_stable.yaml --output-dir outputs/diagnostics_phase2`

Diagnostic artifacts:

- `outputs/diagnostics_phase2/c_shape/diagnosis.json`
- `outputs/diagnostics_phase2/c_shape/diagnosis.csv`
- `outputs/diagnostics_phase2/c_shape/loaded_vs_released_overlay.png`
- `outputs/diagnostics_phase2/c_shape/plastic_strain_components.png`
- `outputs/diagnostics_phase2/c_shape/loaded_vs_released_objective_gap.png`

## Key Numbers

### `full`

- released RMSE: `0.1023`
- grasped RMSE: `0.1641`
- loaded-to-released gap: `0.0954`
- mean plastic strain: `0.9699`
- max plastic strain: `18.3363`

### `elastic_only`

- released RMSE: `0.2169`
- grasped RMSE: `0.2151`
- loaded-to-released gap: `0.0057`
- mean plastic strain: `0.0`
- max plastic strain: `0.0`

### `no_release_objective`

- released RMSE: `0.2024`
- grasped RMSE: `0.0775`
- loaded-to-released gap: `0.1708`
- mean plastic strain: `0.5516`
- max plastic strain: `3.6119`

Improvement on this diagnostic run:

- `full` vs `elastic_only` released RMSE improvement: about `52.8%`
- `full` vs `no_release_objective` released RMSE improvement: about `49.5%`

## 1. Did `full` really produce plastic update?

Yes.

Evidence:

- `full` mean plastic strain is `0.9699`, not near zero.
- bending plastic strain norm is `5.0108`.
- twist plastic strain norm is `0.2585`.
- stretch and shear plastic components are small but nonzero.

This means the `full` method is not winning by a metric trick. It is using the
plastic state.

## 2. Did `elastic_only` really disable plastic update?

Yes.

Evidence:

- `elastic_only` mean plastic strain is exactly `0.0`.
- all plastic component norms are `0.0`.
- loaded-to-released gap is only `0.0057`, which is consistent with a nearly
  elastic trajectory relaxing back toward its original shape.

## 3. Does the release objective really act on `release_state`?

Yes.

Evidence:

- `full` metadata reports:
  - `objective_state = released`
  - `evaluation_state = released`
  - `selection_metric = objective_loss_released`
- `full` objective loss and released evaluation loss are identical in the
  diagnosis because both are defined on the released state.

## 4. Does `no_release_objective` avoid release-oracle leakage?

Yes.

Evidence:

- `no_release_objective` metadata reports:
  - `objective_state = grasped_final`
  - `evaluation_state = released`
  - `selection_metric = objective_loss_grasped_final`
- grasped RMSE for `no_release_objective` is very low: `0.0775`
- released RMSE for the same method is much worse: `0.2024`

That is exactly the expected behavior for a fair transient-shape baseline:

- it becomes very good at the grasped final shape
- it does not become good at the released residual shape

If the baseline were secretly selecting by released loss, this gap would be much
smaller.

## 5. Why was the phase-1 advantage so small?

The diagnosis and follow-up parameter exploration point to three main causes.

### A. The original default simulation was too heavy and too weakly plastic

Phase-1 defaults used:

- `32` segments
- `100` manipulation steps
- `100` release steps
- relatively mild plasticity thresholds and flow rates

That setting was slow and made it expensive to explore action and material
parameters. It also produced a weaker released-shape separation between
`full` and the baselines.

### B. The original target/action regime underused plasticity

The phase-1 `c_shape` target was milder, and the action space used:

- fewer waypoints
- smaller translation range
- weaker heuristic warm start

That limited the planner’s ability to drive the DLO deeply into a plastic regime
where released residual shape becomes meaningfully different from elastic-only.

### C. The transient-shape baseline needed stronger loaded/released separation

The current wrapper uses a `transient_loaded_blend` to keep loaded geometry
distinct from released geometry. Raising that separation makes the fairness test
more visible:

- `full` learns a plastic residual shape
- `no_release_objective` learns a good grasped shape that does not persist

## 6. Is the current bottleneck action space, plasticity, target difficulty, or loss?

Current evidence:

- plasticity was a major bottleneck in phase 1
- target difficulty was also a major factor
- action expressiveness mattered, but less than plasticity magnitude and target
  regime
- loss weighting was not the primary issue

Reasoning:

- after increasing plastic flow and lowering yields, `full` started to separate
  clearly from `elastic_only`
- after increasing waypoint count and per-waypoint translation range, the
  planner could actually exploit the plastic model
- `no_release_objective` still fails on released evaluation even when its grasped
  objective becomes very good, which argues that the released objective itself
  is the critical modeling difference

## 7. Recommended adjustments

The most effective phase-2 adjustments are:

1. Use a lighter simulation setting for benchmarking:
   - fewer segments
   - fewer manipulation and release steps
   - preserve differentiability and fairness

2. Use stronger plasticity for the benchmark configuration:
   - lower bending and twisting yield
   - higher bending and twisting plastic rate

3. Use a more expressive but shared action space:
   - more waypoints
   - larger translation range
   - same action space for every method

4. Keep release evaluation fixed and explicit:
   - `full` selects by released objective
   - `no_release_objective` selects by grasped objective
   - final metrics are always released-state metrics

## Current Interpretation

The current simulation-only planner can already produce a stable qualitative
answer to the core question:

`full` can beat both `elastic_only` and `no_release_objective` on released
residual-shape matching without changing the metric or giving `full` a special
action space.

The remaining phase-2 work is now mostly about:

- multi-seed stability
- benchmark packaging
- honest documentation of the Newton/VBD integration boundary
