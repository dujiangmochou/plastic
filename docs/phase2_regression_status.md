# Phase 2 Regression Status

## 1. Individual Tests

Command:
`pytest tests/test_plasticity_update.py -q`

Result:
Passed

Key metrics:
`6 passed in 2.74s`

Error if any:
None

Fix applied:
None

Remaining issue:
None

---

Command:
`pytest tests/test_target_shapes.py -q`

Result:
Passed

Key metrics:
`1 passed in 3.99s`

Error if any:
None

Fix applied:
None

Remaining issue:
None

---

Command:
`pytest tests/test_release_relaxation.py -q`

Result:
Passed

Key metrics:
`5 passed in 3.29s`

Error if any:
None

Fix applied:
None

Remaining issue:
None

---

Command:
`pytest tests/test_gradient_check.py -q`

Result:
Passed

Key metrics:
`1 passed in 3.29s`

Error if any:
None

Fix applied:
None

Remaining issue:
The phase-1 gradient report still shows near-zero relative-error warnings and
needs the phase-2 reporting cleanup requested by the user.

## 2. Full Test Suite

Command:
`pytest tests -q`

Result:
Passed

Key metrics:
`13 passed in 3.54s`

Error if any:
None

Fix applied:
None

Remaining issue:
None

## 3. Smoke Runs

Command:
`python experiments/run_residual_shape_planning.py --target c_shape --method full --seed 0 --num-iterations 50 --output-dir outputs/residual_shape_planning_phase2_smoke`

Result:
Passed

Key metrics:
- `final_centerline_rmse = 0.156623974442482`
- `best_loss = 0.17847265303134918`
- `mean_plastic_strain = 0.10963424295186996`
- `max_strain = 15.702592849731445`
- output path:
  `outputs/residual_shape_planning_phase2_smoke/c_shape/full/seed_0`

Error if any:
None

Fix applied:
None

Remaining issue:
Runtime is very high for a 50-iteration smoke run: about `450.96s`.

---

Command:
`python experiments/run_residual_shape_planning.py --target c_shape --method elastic_only --seed 0 --num-iterations 50 --output-dir outputs/residual_shape_planning_phase2_smoke`

Result:
Passed

Key metrics:
- `final_centerline_rmse = 0.16840797662734985`
- `best_loss = 0.18621154129505157`
- `mean_plastic_strain = 0.0`
- `max_strain = 4.231631278991699`
- output path:
  `outputs/residual_shape_planning_phase2_smoke/c_shape/elastic_only/seed_0`

Error if any:
None

Fix applied:
None

Remaining issue:
Runtime is similarly high: about `450.87s`.

---

Command:
`python experiments/run_residual_shape_planning.py --target c_shape --method no_release_objective --seed 0 --num-iterations 50 --output-dir outputs/residual_shape_planning_phase2_smoke`

Result:
Passed

Key metrics:
- `final_centerline_rmse = 0.1664229780435562`
- `best_loss = 0.1993892639875412`
- `mean_plastic_strain = 0.07377656549215317`
- `max_strain = 54.92300033569336`
- output path:
  `outputs/residual_shape_planning_phase2_smoke/c_shape/no_release_objective/seed_0`

Error if any:
None

Fix applied:
None

Remaining issue:
This baseline still remains relatively close to `full` in released-shape RMSE.

---

Command:
`python experiments/run_gradient_check.py --target c_shape --num-checks 10 --epsilon 1e-4`

Result:
Passed

Key metrics:
- `Mean relative error = 2.674462e-01`
- `Max relative error = 1.000000e+00`
- warnings at indices:
  `45, 3, 28, 16`
- output path:
  `outputs/gradient_check/c_shape`

Error if any:
None

Fix applied:
None

Remaining issue:
Near-zero gradients are still being reported as severe relative-error warnings.
This will be cleaned up in phase 2 with explicit `near_zero_ok` status.

## 4. Smoke Comparison Snapshot

Current released RMSE on `c_shape` at 50 iterations:

- `full`: `0.156623974442482`
- `elastic_only`: `0.16840797662734985`
- `no_release_objective`: `0.1664229780435562`

Interpretation:

- `full` is still better than `elastic_only`
- `full` is still better than `no_release_objective`
- the gap is present but modest
- runtime is the most urgent practical issue before running phase-2 multi-seed
  benchmarks
