# Newton/VBD Integration Boundary

## Scope

This document describes what the current residual-shape planning stack reuses
from Newton/VBD, what remains wrapper-level abstraction, and what would still
need to change to claim a deeper internal Newton/VBD integration.

The goal is to be explicit about the current evidence boundary. The current
phase-2 implementation is useful and differentiable, but it is not a complete
rewrite of the Newton cable plasticity internals.

## 1. What currently reuses Newton/VBD

The current planner does reuse important parts of the repo:

1. Newton cable conventions:
   - cable segment ordering
   - cable joint semantic interpretation
   - rod/cable initialization conventions

2. Newton utility initialization:
   - `newton.utils.create_straight_cable_points_and_quaternions(...)`
   - used inside `sim/vbd_dlo_wrapper.py`

3. Repo-level material semantics:
   - bending
   - twist
   - stretch
   - shear

4. Repo audit and solver-interface alignment:
   - the wrapper was intentionally designed around the repo’s existing cable
     representation instead of introducing an unrelated state layout

## 2. What is currently wrapper / fallback / abstract control

The following pieces are planner-layer abstractions, not direct Newton/VBD
internal features:

1. `DLOState`
   - planner-facing centerline positions
   - per-segment 6D plastic strain
   - optional frame and velocity storage

2. `compute_dlo_strain(...)`
   - a centerline/frame-based 6D strain abstraction
   - not the native Newton solver state format

3. `update_plastic_strain(...)`
   - smooth differentiable 6D plastic update
   - lives outside the Newton cable plasticity kernels

4. `simulate_manipulation_rollout(...)`
   - an abstract control-curve based manipulation rollout
   - not a direct gripper contact solve inside Newton/VBD

5. `simulate_release_relaxation(...)`
   - a differentiable fallback relaxation toward the plastic rest state
   - not a true Newton VBD internal release solve

## 3. Current release solver

Current release solver:

- `fallback_gradient_relaxation`

This is the value now written into `metrics.json` as `release_solver`.

It is not a direct call into a Newton/VBD internal release-mode solver with the
new 6D plastic state inside the solver core.

## 4. Does the current 6D plastic state enter the Newton core?

No.

Current state:

- the 6D plastic state exists at the planning-wrapper level
- it affects reconstructed residual shape and planning losses
- it does not currently overwrite or extend Newton’s internal cable plasticity
  buffers for all six components

The built-in Newton plasticity is still mainly bending-oriented. The phase-2
planner has its own 6D differentiable plastic abstraction on top.

## 5. How the current 6D plastic state affects rollout

The current chain is:

1. abstract gripper action parameters
2. decoded waypoints and control curve
3. strain estimate from the control-induced state
4. smooth 6D plastic update during manipulation
5. release target reconstructed from plastic strain
6. differentiable release relaxation toward that plastic rest shape
7. released-shape loss

So the 6D plastic state is absolutely active in the planning loop, but its
influence currently flows through wrapper-side reconstruction and release logic.

## 6. What claims the current implementation supports

The current implementation supports the following claim:

- a simulation-only differentiable elastoplastic planner can optimize a shared
  abstract action space so that released residual shape matches a target curve
  better than elastic-only and transient-shape baselines

The current implementation does **not** yet support the stronger claim:

- Newton/VBD cable internals have been fully upgraded to a native 6D
  per-segment elastoplastic internal state with release dynamics solved inside
  the Newton core

## 7. What would need to change for deeper Newton/VBD integration

To move from the current wrapper into deeper Newton/VBD integration, the next
steps would likely include:

1. Extend internal cable state in Newton/VBD:
   - add native solver-side plastic variables for twist, stretch, and shear
   - not only bending-like curvature state

2. Update cable yield / return mapping kernels:
   - generalize the current plastic update path beyond bending-focused behavior

3. Feed action effects through a more physical interaction interface:
   - constraints or contacts inside Newton/VBD
   - instead of only wrapper-side control-curve deformation

4. Replace fallback release relaxation with a Newton-core release solve:
   - ideally with the same internal plastic state used during manipulation

5. Validate gradients through the deeper integrated path:
   - especially around release dynamics and plastic updates

## 8. Current risks

### A. Action-to-shape abstraction

The current manipulation rollout uses an abstract control curve and strain
reconstruction. That is useful for optimization, but it is not the same as a
contact-rich gripper simulation.

### B. Simplified release relaxation

Release currently uses a differentiable fallback relaxation, not a full Newton
internal release solve with contact and all internal solver effects.

### C. 6D strain vs cable DOF mapping

The mapping from the planner’s 6D strain vector to actual cable behavior is
reasonable and aligned with repo semantics, but it remains a wrapper-level
modeling choice.

### D. Gradient smoothness

The current planner deliberately uses smooth updates and numerically protected
rotation logs. That improves differentiability, but also makes the planner less
identical to a harder-threshold physical update rule.

### E. Sim-to-real gap

Because both manipulation and release are still partly abstract, the current
results should be interpreted as strong simulation-side evidence, not as
hardware-ready evidence.

## Bottom Line

The current phase-2 planner is:

- Newton-compatible
- differentiable
- useful for residual-shape-planning experiments

It is not yet:

- a full Newton/VBD internal 6D plastic cable implementation

That distinction matters, and the current documentation and experiment claims
should preserve it.
