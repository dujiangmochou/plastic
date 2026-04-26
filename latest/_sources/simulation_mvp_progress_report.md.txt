# Simulation MVP Progress Report

## Scope

This report summarizes both:

1. the phase-1 simulation-only residual-shape programming MVP, and
2. the phase-2 stabilization work that turns the MVP into a more defensible
   experimental prototype.

The current stack is still a Newton-compatible differentiable planning wrapper,
not a solver-core rewrite of Newton/VBD cable plasticity. That distinction is
intentional and documented more explicitly in
`docs/newton_vbd_integration_boundary.md`.

## Completed Files

### Core simulation

- `sim/dlo_state.py`
- `sim/dlo_strain.py`
- `sim/dlo_energy.py`
- `sim/plasticity.py`
- `sim/release_relaxation.py`
- `sim/vbd_dlo_wrapper.py`
- `sim/rotation.py`

### Planning

- `planning/action_parameterization.py`
- `planning/residual_shape_loss.py`
- `planning/residual_shape_optimizer.py`
- `planning/baselines.py`

### Targets and analysis

- `targets/target_shapes.py`
- `analysis/metrics.py`
- `analysis/visualization.py`
- `analysis/video.py`
- `analysis/logging_utils.py`

### Experiments and configs

- `experiments/common.py`
- `experiments/configs/residual_shape_default.yaml`
- `experiments/configs/residual_shape_phase2_stable.yaml`
- `experiments/run_residual_shape_planning.py`
- `experiments/run_ablation.py`
- `experiments/run_gradient_check.py`
- `experiments/diagnose_residual_planning.py`
- `experiments/sweep_plasticity_params.py`
- `experiments/summarize_results.py`
- `scripts/run_simulation_mvp.sh`
- `scripts/run_phase2_benchmark.sh`

### Tests

- `tests/test_plasticity_update.py`
- `tests/test_release_relaxation.py`
- `tests/test_gradient_check.py`
- `tests/test_target_shapes.py`
- `tests/conftest.py`

### Audit and status docs

- `docs/code_audit_simulation_mvp.md`
- `docs/phase2_regression_status.md`
- `docs/full_vs_elastic_diagnosis_phase2.md`
- `docs/newton_vbd_integration_boundary.md`

## Passed Tests

Current regression status:

- `pytest tests/test_plasticity_update.py -q`
- `pytest tests/test_target_shapes.py -q`
- `pytest tests/test_release_relaxation.py -q`
- `pytest tests/test_gradient_check.py -q`
- `pytest tests -q`

All of the above pass, with the latest full run reporting `13 passed`.

## Phase-1 Smoke Outputs

The original phase-1 smoke outputs remain available under:

- `outputs/residual_shape_planning_smoke/c_shape/full/seed_0`
- `outputs/residual_shape_planning_smoke/c_shape/elastic_only/seed_0`
- `outputs/residual_shape_planning_smoke/c_shape/no_release_objective/seed_0`
- `outputs/residual_shape_planning_smoke/s_shape/full/seed_0`
- `outputs/residual_shape_planning_smoke/s_shape/elastic_only/seed_0`
- `outputs/gradient_check/c_shape`
- `outputs/summary_smoke`

Phase-1 representative numbers:

### `c_shape`

- `full` released centerline RMSE: `0.1534`
- `elastic_only` released centerline RMSE: `0.1716`
- `no_release_objective` released centerline RMSE: `0.1581`

### `s_shape`

- `full` released centerline RMSE: `0.0639`
- `elastic_only` released centerline RMSE: `0.0662`

These numbers established that the loop worked, but the full-method advantage
was still modest.

## Phase-2 Stable Configuration

Phase 2 added:

- regression logging
- a diagnosis script for `full` vs `elastic_only`
- a staged plasticity/action/target sweep
- a stable benchmark config at
  `experiments/configs/residual_shape_phase2_stable.yaml`
- stronger visualization and summary outputs

The stable config was selected from a structured sweep in
`outputs/sweeps_phase2` using the following criteria:

- `full_rmse < elastic_rmse`
- positive plastic strain for `full`
- no NaN or Inf
- shared action space across methods
- reasonable action and strain magnitudes

## Current Phase-2 Output Paths

### Regression and diagnostics

- `outputs/residual_shape_planning_phase2_smoke`
- `outputs/diagnostics_phase2/c_shape`
- `outputs/sweeps_phase2`
- `outputs/gradient_check/c_shape`

### Multi-seed benchmark

- `outputs/residual_shape_planning_phase2`
- `outputs/summary_phase2`

Representative artifacts now include:

- `final_shape_overlay.png`
- `loss_curve.png`
- `loaded_vs_released_overlay.png`
- `plastic_strain_distribution.png`
- `rollout.mp4`
- `metrics.json`
- `history.csv`

## Current Phase-2 Results

### `c_shape` multi-seed summary

- `full` mean RMSE: `0.01773`
- `elastic_only` mean RMSE: `0.13461`
- `no_release_objective` mean RMSE: `0.11644`
- `full` improvement vs `elastic_only`: `86.83%`
- `full` improvement vs `no_release_objective`: `84.77%`

### `s_shape` multi-seed summary

- `full` mean RMSE: `0.06185`
- `elastic_only` mean RMSE: `0.06626`
- `no_release_objective` mean RMSE: `0.07001`
- `full` improvement vs `elastic_only`: `6.66%`
- `full` improvement vs `no_release_objective`: `11.66%`

### Additional smoke checks

- `u_shape`
  - `full` RMSE: `0.14884`
  - `elastic_only` RMSE: `0.23974`
- `twist_3d`
  - `full` RMSE: `0.07158`
  - `elastic_only` RMSE: `0.07432`

## Why The Phase-1 Advantage Was Modest

The main phase-1 bottlenecks were:

1. a heavy default rollout configuration that made iteration counts expensive
   before enough sweep/diagnostic coverage had been run
2. a plasticity regime that was too weak to create a pronounced residual-shape
   separation
3. an action parameterization that was smooth and differentiable, but not yet
   strong enough to expose large loaded-vs-released gaps
4. target settings that were sometimes too easy for transient elastic shaping
   to mimic

## What The Phase-2 Diagnostics Show

The diagnosis in `docs/full_vs_elastic_diagnosis_phase2.md` shows:

1. `full` really does accumulate plastic strain
2. `elastic_only` really keeps plastic strain at zero
3. `full` optimizes the released state
4. `no_release_objective` optimizes the grasped terminal state and selects
   best actions by that grasped objective, not by released evaluation loss
5. the strongest gains currently happen on bending-dominated targets such as
   `c_shape`
6. the gains are smaller on `s_shape` and `twist_3d`, which suggests that the
   current wrapper still favors bending-rich residual shape programming over
   richer 3D residual effects

## Relationship To Newton/VBD Internals

The current implementation is best described as a Newton-compatible
differentiable planning wrapper:

- it reuses Newton cable conventions and initialization helpers
- it follows Newton material semantics
- it uses a wrapper-side 6D per-segment plastic state
- it currently reports `release_solver = fallback_gradient_relaxation`
- it does not yet inject the 6D plastic state into Newton/VBD solver internals

This means the current experimental claim is supported at the simulation-wrapper
level, not yet at the solver-core integration level.

## Current Risks And Open Issues

1. `c_shape` is now strong, but `s_shape` improvement is still far below the
   ideal `20%` to `30%` target.
2. `bending_plastic_only` currently slightly outperforms `full` on `c_shape`,
   which suggests the extra plastic channels are not yet consistently helping
   for simple planar curvature targets.
3. Multi-seed standard deviation is currently near zero for the deterministic
   gradient methods under the phase-2 config. That is reproducible, but it also
   means the current seed variation is not yet revealing much stochastic
   robustness.
4. `release_solver` is still the differentiable fallback relaxation, not a
   solver-core Newton/VBD release pass.

## Next Priorities

1. Improve the action-to-shape mapping for non-planar and multi-bend targets.
2. Make twist/stretch/shear plastic channels more useful instead of mostly
   relying on bending-driven gains.
3. Run a second sweep targeted specifically at `s_shape` and `twist_3d`.
4. Push more of the release and plastic state update path into actual
   Newton/VBD internals if a stronger solver-level claim is needed.
