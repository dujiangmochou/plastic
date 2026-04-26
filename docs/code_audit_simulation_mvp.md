# Simulation-Only Residual Shape Planning MVP Audit

## Scope

This audit summarizes the current Newton / VBD / cable support in this repo and
maps it to the requested simulation-only residual-shape programming MVP for
elastoplastic DLOs.

The main question is not whether the repo has cable simulation support. It
does. The key question is whether it already has the exact stack needed for:

1. differentiable gripper-action optimization,
2. 6D per-segment elastoplastic internal state,
3. release-only residual-shape objectives, and
4. experiment packaging around those pieces.

The short answer is:

- Newton already provides a strong cable / rod simulation base.
- The repo already has VBD cable joints, differentiable solver paths, and
  bending-focused plasticity state.
- The requested MVP still needs a new planning layer and a new 6D
  strain/plastic-state abstraction on top of the existing solver interfaces.

## 1. Current DLO State Representation

### Existing representation in Newton

The current rod / cable representation is rigid-body based, not particle-centerline
based:

- A rod is built with `ModelBuilder.add_rod(...)`.
- Each rod segment is a capsule rigid body.
- Adjacent capsules are connected by `JointType.CABLE` joints.

Relevant files:

- `newton/_src/sim/builder.py`
- `newton/_src/sim/state.py`
- `newton/_src/solvers/vbd/solver_vbd.py`

### Runtime state layout

For cable simulation, the dynamic configuration lives primarily in:

- `State.body_q`: rigid transforms for each capsule body
- `State.body_qd`: rigid-body spatial velocities
- `Model.joint_target_ke`: per-DOF joint stiffness targets
- solver-owned persistent cable plasticity buffers such as:
  - `solver.joint_kappa_plastic_prev`
  - `solver.joint_kappa_plastic_next`
  - `solver.joint_kappa_elastic_effective`
  - `solver.joint_bending_plastic_measure_prev`

### Important implication

The repo does **not** currently expose a user-facing `DLOState` object with:

- centerline positions `[N, 3]`
- optional segment orientations
- per-segment 6D plastic strain `[N-1, 6]`

That abstraction will need to be added for the MVP.

## 2. Current VBD Solver Step Interface

The main step entrypoint is:

```python
solver.step(state_in, state_out, control, contacts, dt)
```

Defined in:

- `newton/_src/solvers/vbd/solver_vbd.py`

The step structure is:

1. initialize rigid bodies / particles,
2. iterate AVBD/VBD solves,
3. finalize rigid bodies / particles,
4. update persistent cable history such as friction/plastic state.

This interface is already suitable as a low-level simulation kernel or wrapper
backend.

## 3. Current Energy Registration Path

Cable / rod stiffness is authored through `ModelBuilder.add_rod(...)`, which
internally creates `JointType.CABLE` joints.

The cable joint DOF layout is explicitly documented in:

- `newton/_src/solvers/vbd/rigid_vbd_kernels.py`

Current layout:

```text
[stretch, shear1, shear2, bend1, bend2, twist]
```

Relevant registration path:

1. `ModelBuilder.add_rod(...)`
2. `ModelBuilder.add_rod_graph(...)`
3. `ModelBuilder.add_joint_cable(...)`
4. stiffness stored in `model.joint_target_ke`

For rods, `add_rod(...)` length-normalizes material-like stiffnesses into
effective per-joint stiffnesses.

## 4. Existing Bending / Twisting / Stretching / Shearing Support

### Elastic terms

Yes, the current cable joint already supports all requested elastic DOFs:

- stretch
- shear1
- shear2
- bend1
- bend2
- twist

This is visible in:

- `newton/_src/sim/builder.py`
- `newton/_src/solvers/vbd/rigid_vbd_kernels.py`

### Plastic terms

Plasticity support exists, but only partially matches the requested MVP.

Current built-in plastic state is centered on cable curvature:

- `joint_kappa_plastic_prev`: `wp.vec3`
- `joint_kappa_elastic_effective`: `wp.vec3`

The current yield update path:

- `update_cable_yield_state(...)`
- `compute_cable_bending_return_mapping_anisotropic(...)`

Important limitation:

- current yield plasticity is bending-centric,
- anisotropic bending thresholds are supported,
- twist is kept elastic in the current return mapping,
- stretch and shear do not currently have corresponding plastic internal state.

So:

- elastic stretch/shear/bend/twist already exist,
- full 6D elastoplastic internal state does **not** exist yet.

## 5. Current Autograd / Differentiable Rollout Support

### What already exists

Warp backward is enabled in VBD rigid kernels:

- `newton/_src/solvers/vbd/rigid_vbd_kernels.py`

The repo also already contains differentiability diagnostics:

- `scripts/diagnose_cable_runtime_gradients.py`

This script demonstrates:

- `model.finalize(requires_grad=True)`
- `state = model.state(requires_grad=True)`
- `with wp.Tape(): ... solver.step(...) ... tape.backward(loss)`

So the repo already supports differentiable rollouts through Warp tape for at
least some cable runtime parameters and state paths.

### What does not exist yet

The current sim2sim workflow in `experiments/sim2sim/dlo_sim2sim.py` does **not**
use action optimization over a release-shape objective. It is a parameter
identification workflow and currently defaults to finite-difference gradients for
optimization.

## 6. Existing Plasticity State

Current persistent solver-side state includes:

- `joint_kappa_plastic_prev`
- `joint_kappa_plastic_next`
- `joint_bending_plastic_measure_prev`
- `joint_bending_plastic_measure_next`
- per-axis bending plastic measures
- `joint_yield_bend`
- `joint_plastic_flow_rate`
- `joint_yield_bend_hardening`

There is also a public helper:

- `solver.set_joint_plastic_curvature(...)`

Examples using this:

- `newton/examples/cable/example_rope_plasticity_simple.py`
- `newton/examples/cable/example_franka_rope_plasticity.py`

### Gap vs requested MVP

Requested MVP plastic state:

- per-segment `[kappa_1, kappa_2, tau, stretch, shear_1, shear_2]`

Current built-in plastic state:

- solver-owned `wp.vec3` curvature-like state, mainly for bending

This is the single biggest functionality gap.

## 7. Existing Trajectory Saving / Visualization / Video Export

### Existing trajectory and metric export

The sim2sim experiment stack already saves:

- `metrics.json`
- `summary.json`
- `trajectories.npz`
- `loss_curve.png`
- other matplotlib plots

Relevant file:

- `experiments/sim2sim/dlo_sim2sim.py`

### Existing recording / playback

The repo already has:

- `newton.viewer.ViewerFile`
- `newton/examples/basic/example_recording.py`
- `newton/examples/basic/example_replay_viewer.py`

This supports simulation recording and replay, but not an out-of-the-box
`rollout.mp4` export path for the requested MVP.

### Existing viewer stack

Available viewer backends include:

- `ViewerGL`
- `ViewerUSD`
- `ViewerRerun`
- `ViewerViser`
- `ViewerFile`

### Gap

There is no existing dedicated script that produces:

- target vs release overlay PNG
- optimization loss curve PNG for residual-shape planning
- rollout MP4 for this new planner

## 8. Reusable Modules

The following parts are directly reusable or strongly reusable.

### Geometry / cable construction

- `newton.utils.create_straight_cable_points(...)`
- `newton.utils.create_parallel_transport_cable_quaternions(...)`
- `newton.utils.create_straight_cable_points_and_quaternions(...)`

### Cable simulation core

- `ModelBuilder.add_rod(...)`
- `JointType.CABLE`
- `SolverVBD.step(...)`

### Existing cable stiffness/plasticity authoring

- `SolverVBD.register_custom_attributes(...)`
- `solver.set_cable_yield_plasticity_parameters(...)`
- `solver.set_cable_plastic_flow_rate(...)`
- `solver.set_cable_yield_bend_hardening(...)`
- `solver.set_joint_plastic_curvature(...)`

### Differentiable simulation examples

- `scripts/diagnose_cable_runtime_gradients.py`
- `newton/examples/diffsim/*`

### Experiment packaging patterns

- `experiments/sim2sim/dlo_sim2sim.py`
- `scripts/run_sim2sim_dlo.py`
- `scripts/run_sim2sim_dlo_plasticity.py`

### Plotting / metrics patterns

- existing matplotlib artifact generation in `experiments/sim2sim/dlo_sim2sim.py`

## 9. Missing Modules for the Requested MVP

The following pieces are not present and need to be added.

### State and strain abstraction

- `DLOState` with centerline positions and per-segment 6D plastic strain
- `compute_dlo_strain(...) -> [N-1, 6]`

### 6D elastoplastic material model

- elastoplastic energy over all six strain components
- smooth differentiable plastic update over all six strain components
- modes for `full`, `elastic_only`, `bending_only`

### Release-objective planning layer

- abstract differentiable gripper action parameterization
- manipulation rollout that updates plastic state
- release relaxation stage with plastic frozen by default
- residual-shape loss on released shape
- action optimizer over release objective

### Baselines / ablations

- `elastic_only`
- `bending_plastic_only`
- `no_release_objective`
- `random_shooting`

### Experiment entrypoints

- residual-shape planning runner
- gradient check runner
- batch script
- summary script

## 10. Suggested Integration Points

### Recommended approach

Use existing Newton cable conventions and interfaces where they are already
strong, but add a new planning stack above them rather than trying to force the
current built-in bending-only plastic state to represent the requested 6D model.

### Concrete integration points

1. Use Newton cable conventions as the canonical DOF order:
   - `[stretch, shear1, shear2, bend1, bend2, twist]`

2. Reuse current cable construction utilities:
   - for initial geometry
   - for length / segment bookkeeping

3. Keep a new planner-facing `DLOState` separate from `newton.State`.

4. Add a wrapper layer that can:
   - initialize from Newton-style straight rods,
   - preserve Newton naming / stiffness semantics,
   - optionally use Newton solver objects where helpful,
   - but expose a planner-friendly centerline and plastic state API.

5. Reuse existing experiment output patterns:
   - `metrics.json`
   - `.npz` trajectory dumps
   - matplotlib plot generation

6. Reuse Warp differentiability patterns from:
   - `scripts/diagnose_cable_runtime_gradients.py`

## 11. Risks and Assumptions

### Risk 1: Built-in plasticity does not cover the requested 6D model

The current solver-side plastic update is not a drop-in match for:

- twist plasticity,
- stretch plasticity,
- shear plasticity,
- explicit per-segment 6D plastic rest state.

This means the MVP must either:

- extend the solver deeply, or
- implement a planning-side 6D elastoplastic abstraction above the current
  solver layer.

### Risk 2: Full end-to-end action optimization through raw Newton VBD may be too
heavy for an MVP

The repo proves differentiability for some runtime parameter paths, but it does
not already provide a packaged residual-shape action-optimization loop with
release relaxation. A direct deep modification of the VBD internals would be
higher risk than an outer planning layer.

### Risk 3: Video export is not guaranteed by the current default runtime

The repo has recording support and plotting patterns, but MP4 export depends on
encoder availability in the runtime environment.

### Risk 4: Gauge freedom during release

A free DLO release objective has rigid translation / rotation ambiguity unless:

- part of the DLO is anchored, or
- the loss aligns shapes before comparison, or
- release normalization is added.

The MVP must choose one of these explicitly.

### Assumption 1

For the MVP, the most important success criterion is the residual-shape planning
closed loop:

- manipulate,
- update plastic state,
- release,
- relax,
- compare released shape to target,
- optimize action parameters.

### Assumption 2

It is acceptable for the MVP to be simulation-only and abstract the grippers as
differentiable waypoint constraints rather than full robot manipulation.

### Assumption 3

The current Newton cable conventions should be preserved where possible so that
future migration from the MVP layer to deeper solver integration stays easy.
