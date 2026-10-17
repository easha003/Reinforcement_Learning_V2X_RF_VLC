# Reliability Recovery Frontier Plan

Status: RR0--RR4 complete on 2026-10-16. The study demonstrates a
counterfactual feasible region but does not identify a realizable optical
candidate or scheduler and does not authorize an exact-target PPO claim.

## Purpose

This branch determines what must change before another physical VLC design or
PPO campaign is justified. It does not assert that the target is already
feasible. The service objective remains 300 B within 10 ms with mean
conditional deadline-miss probability at most `1e-4` at each of densities 10,
20, and 30 vehicles/lane-km.

The completed VLC-diversity study showed that receiver-only diversity does not
change the density-20 RF-hard/VLC-unavailable tail. This continuation therefore
separates two different missing mechanisms:

1. optical rescue that is available on failures of the current headlamp path;
2. RF collision and endpoint half-duplex coordination after the population has
   chosen its RF/VLC actions.

## Interpretation of the axes

The optical axis is an analytical auxiliary-path bound. If the existing VLC
conditional miss probability is `p`, a declared residual factor `q` produces
`p*q`. Thus `q=0.1` means that the hypothetical auxiliary path rescues 90% of
primary-path misses, including the RF-hard tail. It does **not** mean that 90%
of all traffic is offloaded, and it is not a hardware claim. Independence is
used only to find a required conditional performance level that a later
calibrated path must meet or beat.

The RF axis contains four mechanism cases: current access, collision removed,
half duplex removed, and both removed. The zero-factor cases are optimistic
bounds. They retain pair-local demand construction and endpoint reservations,
but suppress the named loss probability when composing RF attempt risk. They
are not schedulers until an explicit conflict, timing, and resource contract is
implemented.

Together these axes answer questions that the current PPO cannot answer:

- Is a decorrelated optical path sufficient without changing RF access?
- If not, is collision or half duplex the dominant remaining mechanism?
- What is the weakest optical-rescue level that reaches `1e-4` under each RF
  coordination bound?
- Is there any counterfactual region worth translating into real hardware and
  a lightweight scheduler?

## Work sequence

### RR0 — Declaration and provenance freeze

- [x] Create the `reliability-recovery-frontier` branch from the completed VLC
  diversity result.
- [x] Freeze source artifacts, objective, axes, scan order, stop rules, claim
  boundaries, and output paths.
- [x] Validate the declaration without loading a population frame.

### RR1 — Counterfactual risk kernel

- [x] Implement a diagnostic-only risk transform for the auxiliary optical
  residual factor and RF collision/half-duplex residual factors.
- [x] Keep the production environment and nine-action contract unchanged.
- [x] Test identity, perfect-removal limits, probability bounds, monotonicity,
  RF-attempt exponentiation, DUP composition, and action ranking.
- [x] Prove that the kernel cannot be enabled by a training configuration.

### RR2 — Optical propagation screen

- [x] Reuse the frozen validation windows and current primary VLC/RF truth.
- [x] Evaluate the declared auxiliary factors as propagation-only necessary
  conditions, with collision and half duplex absent.
- [x] Report results per density, RF-risk-weighted optical miss, fixed-action
  risks, selected actions, and exact target multiples.
- [x] Retain all all-density survivors without adding post-hoc grid points.

### RR3 — Pair-local joint frontier

- [x] For each RF coordination regime, scan optical levels from weakest to
  strongest intervention.
- [x] Stop within a regime after its first all-density feasible level; preserve
  infeasible and inconclusive cells.
- [x] Recompute pair-local load, action allocation, collision, half duplex,
  optical offload, candidate risk, and certified lower bound in every cell.
- [x] Monitor the heavy run at the standing one-hour interval.

### RR4 — Translate the boundary

- [x] Identify the weakest passing counterfactual and the mechanism reductions
  it requires.
- [x] Convert the optical result into a target for RF-hard-row coverage,
  conditional miss probability, radiation pattern, power, correlation, and
  activation cost.
- [x] Convert the RF result into a minimal conflict-aware scheduling contract
  with explicit timing and half-duplex constraints.
- [x] Decide whether to implement hardware, scheduling, both, or retain an
  infeasibility/mechanism result.
- [x] Do not begin PPO until a realizable candidate—not merely a bound—passes
  the joint feasibility gate, unless a new exploratory override is recorded.

## Scientific stop rules

- A density average cannot hide a failed density.
- A propagation failure stops that optical level before joint evaluation.
- A perfect auxiliary-path bound that still fails stops the recovery project.
- A perfect RF-access bound that fails identifies propagation/optical support,
  not PPO, as the blocker.
- A counterfactual pass defines a requirement; it does not establish a
  deployable system or authorize an exact-reliability claim.
