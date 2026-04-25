# DLO Sim-to-Sim Identification

This experiment now follows the paper-style design more closely:

1. jointly optimize a coupled parameter set
2. train on multiple short interaction motions instead of one long rollout
3. separate deformation-focused and plasticity-focused motions
4. validate on unseen mixed motions

The current parameter set is:

- `bend_stiffness`
- `stretch_stiffness`
- `yield_bend`

`body_mass` remains supported by the codebase, but the default paper-style run now keeps it fixed to the configured / measured value instead of optimizing it.

## Motion Dataset

The default training set contains four short motions:

- `bend_small`: sub-yield bending, mainly exposes elastic bending and inertia
- `stretch_pulse`: axial pull-and-release, mainly exposes stretch and inertia
- `bend_large_unload`: over-yield bending followed by unloading, exposes residual plasticity
- `bend_cycle`: repeated bending cycle with unloading, strengthens `yield_bend` observability

The default validation set contains two unseen motions:

- `mixed_bend_stretch`
- `long_cycle_validation`

This mirrors the paper's idea of reducing coupling by motion design rather than relying only on optimizer tricks.

## Loss

The training loss is aggregated over the training motion set:

- `state_loss`: centerline point MSE
- `endpoint_loss`: last body position MSE
- `velocity_loss`: finite-difference velocity MSE
- `residual_loss`: post-unload residual-shape MSE for plastic motions

`yield_bend` is no longer inferred only from transient trajectories; it is now directly supervised by the residual-shape term.

## Run

Default joint identification run:

```bash
python -m experiments.sim2sim.dlo_sim2sim
```

Explicit three-parameter run with fixed body mass:

```bash
python -m experiments.sim2sim.dlo_sim2sim \
  --params bend_stiffness,stretch_stiffness,yield_bend \
  --gradient-source finite_difference \
  --rollout-mode sequential \
  --num-iters 25
```

Warm-start baseline that first fits elastic terms and then opens `yield_bend`:

```bash
python -m experiments.sim2sim.dlo_sim2sim \
  --params bend_stiffness,stretch_stiffness,yield_bend \
  --gradient-source finite_difference \
  --rollout-mode sequential \
  --optimization-schedule staged_yield \
  --num-iters 25
```

If `body_mass` is omitted from `--params`, the experiment fixes it to `gt_body_mass` by default. To use a measured real-world mass, pass `--init-body-mass <value>` while keeping `body_mass` out of `--params`.

## Artifacts

By default, artifacts are written to `artifacts/sim2sim_dlo/`:

- `summary.json`
- per-restart `metrics.json`
- per-restart `history.json`
- `ground_truth_trajectories.npz`
- per-restart `trajectories.npz`
- loss / parameter / gradient curves
- per-motion train and validation endpoint / centerline plots

## Notes

- The paper-style multi-motion experiment currently uses `finite_difference` for optimization and gradient checking.
- `sequential` rollout is the intended mode because plastic curvature must accumulate across frames.
- `staged_yield` is retained as an engineering baseline, but the primary experiment is joint optimization with motion-designed supervision.
- When `body_mass` is not optimized, `run_experiment()` synchronizes the fixed mass to the ground-truth / measured value unless an explicit `init_body_mass` override is provided.
