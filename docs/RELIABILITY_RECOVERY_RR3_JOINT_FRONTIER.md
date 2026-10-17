# Reliability Recovery RR3 Joint Frontier

## Result

The complete counterfactual frontier contains seven evaluated cells after the
predeclared per-regime stop rules. Every RF coordination regime eventually has
an all-density candidate below `1e-4`, but none of the interventions is a
realized hardware or scheduler design.

Artifact:
`artifacts/evaluations/reliability_recovery_joint_frontier.json`, SHA-256
`c958c9589d1ca060286785c8a91536eba0a6d589d00d21d1ba5d838471dc4865`.

| RF-access case | Optical rescue | d10 | d20 | d30 | Cell verdict |
|---|---:|---:|---:|---:|---|
| Current | 90% | `8.5773e-5` | `7.4735e-4` | `1.3032e-3` | inconclusive/fail candidate |
| Current | 99% | `8.5773e-6` | `7.4735e-5` | `1.3032e-4` | inconclusive/fail candidate |
| Current | 99.9% | `8.5773e-7` | `7.4735e-6` | `1.3032e-5` | feasible counterfactual |
| Collision removed | 90% | `5.3416e-6` | `1.5229e-5` | `2.8968e-6` | feasible counterfactual |
| Half duplex removed | 90% | `2.1102e-5` | `4.9032e-4` | `9.8007e-4` | inconclusive/fail candidate |
| Half duplex removed | 99% | `2.1102e-6` | `4.9032e-5` | `9.8007e-5` | feasible counterfactual |
| Collision and half duplex removed | 90% | `5.2415e-62` | `1.1829e-5` | `1.7950e-62` | feasible counterfactual |

The failed current-access and half-duplex-only cells are formally
inconclusive, rather than infeasible, because their certified lower bounds pass
while the bounded joint search returns a failed realizable candidate. The
passing cells are sufficient feasibility witnesses within their counterfactual
models; they do not require proof that the heuristic found the global optimum.

## Mechanism interpretation

Collision is the larger RF-access limitation in this profile. At the
90%-rescue level, removing collision moves all densities below target while
removing half duplex leaves densities 20 and 30 at `4.90e-4` and `9.80e-4`.
Half-duplex removal still helps, but needs 99% optical rescue before the
density-30 candidate falls just below target at `9.80e-5`.

The observed mean collision probabilities under all-duplicate allocation rise
from about 0.108 at density 10 to 0.307 at density 20 and 0.452 at density 30.
Mean half-duplex probabilities are smaller: approximately 0.049, 0.068, and
0.074. These values explain the difference between the two mechanism-removal
frontiers.

The collision-removed pass is not yet a schedulable design. Its mean local
pool utilization is 0.595, 1.867, and 2.985, with maxima 1.4, 4.98, and 5.5.
Every density therefore contains overloaded frames, and densities 20 and 30
are overloaded even on average. A scheduler cannot make collision identically
zero in the unchanged pool when offered utilization exceeds one. It would need
VLC-only offload, more capacity, or a timing/resource change before conflict
avoidance can realize this bound.

## Action structure

Every passing non-perfect grid cell uses `DUP-3`/`DUP-4` on 100% of rows. The
current-access cells use `DUP-4` exclusively at densities 10 and 20 and a mix
of 63.68% `DUP-3` and 36.32% `DUP-4` at density 30. Once collision is removed,
the oracle uses `DUP-4` on every row.

Consequently, these passes demonstrate optical **rescue through duplication**,
not VLC-only RF offload. Their VLC-only fraction is zero. Reliability alone
continues to favor duplication; a resource-cost or load constraint is needed
if the intended learned behavior is to use VLC to reduce RF contention.
