# Auxiliary VLC offload study (AV0–AV8)

Authorized 2026-10-17. Branch: `auxiliary-vlc-offload`, based on `1041b11`.
The user requested uninterrupted execution through AV8. Scientific gates can
close later stages with an explicit negative/blocked verdict; a missing physical
path must never be replaced by an invented independent rescue probability.

## Closure

The AV0–AV8 numerical study is complete. See the
[results and matched comparisons](AUXILIARY_VLC_OFFLOAD_RESULTS.md).
No evaluated configuration meets the mean `1e-4` target at all three densities.
AV3's model implementation is complete, but measured auxiliary hardware
calibration remains unavailable. AV4 fails the propagation gate; AV5–AV8 were
completed as diagnostics, not as authorization for PPO or a deployable design.

Selective offload using the original VLC hardware gives a substantial gain;
auxiliary roof sectors provide an additional gain. The remaining density-20
propagation floor is `1.182919e-4`, concentrated in three observations of one
building-blocked pair. This conclusion applies to the frozen validation sample
and model assumptions, not all traffic realizations or all hybrid designs.

## Frozen experiment

- Existing Manhattan traces, densities 10/20/30 vehicles/lane-km, 300 B,
  10 ms deadline, 100 ms generation period, target mean conditional miss `1e-4`.
- Same nine validation windows (16 frames each) and environment seed as VD0.
- No test-split access, training, or changes to the production simulator.
- Preserve the inherited four-carrier, two-antenna ideal RF sensitivity profile;
  its optimistic assumptions remain part of every conclusion.
- Auxiliary hardware is evaluated as an explicitly declared model sensitivity.
  The existing optical artifact is a regulatory-derived envelope, not a
  measured auxiliary lamp. Reorientation does not upgrade that evidence.
- Geometry and blockage share the actual scene; no independent blockage draw.
- Resource, emitter count, optical airtime, and additional activation costs
  must be reported. Physical watts/joules are not inferred from normalized cost.
- Heavy simulations retain the standing 60-minute monitoring interval.

## Sequence and gates

1. AV0: freeze provenance and this plan; create the isolated branch.
2. AV1: capture the frozen validation scenes and baseline channel truth once;
   reconcile fixed DUP-4 and propagation means; report risk-weighted geometry.
3. AV2: screen a finite set of front/side/rear and elevated optical sectors
   against the difficult rows. An ideal steerable clear-path bound distinguishes
   beam problems from obstacles that direct vehicle-mounted light cannot fix.
4. AV3: implement explicit auxiliary ray geometry and reuse the same intensity
   envelope, receiver/noise/coding physics, and correlated obstruction scene.
   Declare physical calibration limitations; do not claim measured hardware.
5. AV4: test propagation at each density. Select the simplest surviving design
   by declared hardware complexity, then risk. If none passes, retain the lowest
   worst-density propagation-risk candidate for diagnostic offload/capacity
   analysis only; break ties by worst standalone VLC miss, then emitter count.
6. AV5: evaluate selective VLC-only offload at declared risk thresholds and
   RF/DUP attempt counts 1–4. Truth-based admissions are oracle bounds, not
   causal policies. Preserve observation-unavailable fallback behavior.
7. AV6: recompute pair-local access risk, neighborhood load, deadline-slot
   demand, and endpoint/clique necessary bounds. Neighborhood utilization is
   an indicator, neither a necessary nor sufficient graph scheduling test.
8. AV7: construct explicit conflict- and endpoint-aware reservations in the
   10 ms window. A failed greedy schedule is inconclusive about optimality;
   a failed clique/endpoint lower bound proves that reservation set cannot fit.
   Retain unserved attempts/packets as failures. Scheduling is an ideal
   centralized, zero-signaling-overhead bound until coordination is modeled.
9. AV8: aggregate all densities and compare the propagation, unscheduled, and
   scheduled results. Distinguish model feasibility from calibrated/deployable
   feasibility. No PPO launch belongs to this study.

## Corrections to the preceding informal plan

The inherited local utilization divides by a 100 ms generation period, not the
10 ms deadline. A local neighborhood also need not be a clique: some neighbors
may reuse a resource. Therefore utilization greater than one alone does not
prove that an explicit graph schedule is impossible. This study uses actual
slot allocation and valid clique/endpoint bounds instead.

The 99.9809% rescue figure in RR4 applies to *universal* VLC-only operation.
Selective offload can help at much lower global coverage. The present study
tests selective offload rather than treating that figure as its prerequisite.

The historical primary VLC ray only checks vehicles. New direct auxiliary rays
also check the existing building footprints. Baseline reconciliation remains
against historical truth; strict physical sensitivity reports this difference.

## Outputs

- `configs/evaluation/auxiliary_vlc_offload.yaml`: frozen declaration.
- `artifacts/evaluations/auxiliary_vlc/`: snapshots, numerical results, plots.
- `docs/AUXILIARY_VLC_OFFLOAD_RESULTS.md`: AV0–AV8 decisions and evidence.
- `docs/AUXILIARY_VLC_VERIFICATION.md`: executed checks and isolation record.
- Focused physics/scheduling tests, regression for the affected interfaces,
  lint, and type checks; no unrelated repeated full-suite run.
