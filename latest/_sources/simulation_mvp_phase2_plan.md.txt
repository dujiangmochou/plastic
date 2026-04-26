# Simulation MVP Phase 2 Plan

## Goal

Phase 2 is focused on turning the current simulation-only residual-shape
planning MVP from a working proof of concept into a more stable experimental
prototype with clearer baseline separation and multi-seed evidence.

## Execution Plan

### 1. Regression tests

- Re-run all unit tests before changing behavior.
- Re-run the requested phase-2 smoke commands for:
  - `c_shape/full`
  - `c_shape/elastic_only`
  - `c_shape/no_release_objective`
  - gradient check
- Record every command and result in `docs/phase2_regression_status.md`.

### 2. Diagnose the `full` vs `elastic_only` gap

- Add a dedicated diagnosis script.
- Report:
  - released RMSE
  - grasped RMSE
  - loaded-to-released gap
  - plastic strain magnitude and per-component split
  - max strain
  - action norm and smoothness
  - optimizer convergence statistics
- Use the diagnosis to determine whether the bottleneck is:
  - action expressiveness
  - plasticity magnitude
  - target difficulty
  - loss weighting
  - release relaxation behavior

### 3. Parameter and target sweep

- Run a controlled sweep, not a brute-force combinatorial explosion.
- Focus first on `c_shape` with one seed and moderate iteration counts.
- Sweep plasticity, action range, waypoint count, and target curvature.
- Select a phase-2 stable configuration using objective criteria.

### 4. Multi-seed benchmark

- Targets:
  - `c_shape`
  - `s_shape`
- Methods:
  - `full`
  - `elastic_only`
  - `no_release_objective`
  - `bending_plastic_only`
  - `random_shooting`
- Seeds:
  - `0`
  - `1`
  - `2`

### 5. Ablation coverage

- Ensure baseline fairness:
  - same action space
  - same target
  - same metric definition
  - different model/objective only
- Add diagnostic evidence that `no_release_objective` does not select actions
  using released evaluation loss.

### 6. Gradient-check cleanup

- Keep finite-difference checks, but classify near-zero sensitivities
  separately.
- Improve reporting so true mismatches are visible without over-reporting
  harmless near-zero relative errors.

### 7. Visualization enhancement

- Add:
  - `loaded_vs_released_overlay.png`
  - `plastic_strain_distribution.png`
  - objective-gap plots
- Keep `rollout.mp4` non-fatal if encoding fails.

### 8. Final acceptance criteria

- `pytest tests -q` passes.
- Phase-2 required commands run successfully.
- `c_shape` multi-seed mean RMSE for `full` is better than `elastic_only`.
- `s_shape` multi-seed mean RMSE for `full` is better than `elastic_only`, or
  a concrete diagnosis explains why not.
- `full` vs `no_release_objective` separation is documented honestly.
- Summary tables and plots are generated under `outputs/summary_phase2`.
