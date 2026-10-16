# VLC Diversity VD1 Baseline Audit

Date completed: 2026-10-16

Status: **PASS — frozen baseline reproduced and failure mechanisms measured**

## Scope and safety boundary

VD1 replayed every canonical fixed action on the nine validation windows frozen
by VD0. It used the 300 B / 10 ms / `1e-4` service, independent-ideal
two-branch RF MRC, four full-carrier RF resources, nominal sensing, the current
single direct 60-degree VLC path, 200 m pair-local RF contention, and
endpoint-specific half duplex.

Current RF and VLC truth was read only by the diagnostic observer so that each
row could be labeled. It did not influence the fixed action. No trained actor,
checkpoint, new physical candidate, test trace, or PPO update was used.

The result is
`artifacts/evaluations/vlc_diversity_baseline_audit.json`, schema
`hybrid-rf-vlc-rl.vlc-diversity-baseline-audit.v1`, SHA-256
`dc4dd91077748cf4b0e14bd658b9e7745c98688d8c002acbf95fd6148cfd673a`.

## Reconciliation gate

The gate passed before any new VLC physics was authorized:

- all 27 fixed-action/density rows reproduced the frozen 10 ms pair-local A/B
  risk, row count, fallback count, and action count within `1e-12` relative and
  `1e-15` absolute tolerance;
- the `DUP-4` replay reproduced 40 propagation-tail channel strata containing
  61,688 transitions at densities 20 and 30 exactly; and
- every RF-n/DUP-n pair reproduced the same RF packet risk at its retry count.

The earlier propagation-tail artifact used the hardware-primary RF receiver,
whereas VD1 uses the frozen independent-ideal receiver. Therefore the exact
receiver-invariant channel-stratum counts are compared, not RF-risk magnitudes
that are expected to differ between those receiver profiles.

## Fixed-action risks

The table reports usable-row mean conditional deadline-miss probability.

| Action | Density 10 | Density 20 | Density 30 |
|---|---:|---:|---:|
| VLC | `5.252087e-1` | `2.799869e-1` | `1.817118e-1` |
| RF-1 | `4.078183e-2` | `1.063650e-1` | `1.589069e-1` |
| RF-2 | `7.926935e-3` | `4.582325e-2` | `8.979835e-2` |
| RF-3 | `2.835655e-3` | `3.161367e-2` | `7.410424e-2` |
| RF-4 | `1.475081e-3` | `2.795725e-2` | `7.364438e-2` |
| DUP-1 | `2.180840e-2` | `2.860225e-2` | `2.798359e-2` |
| DUP-2 | `4.382273e-3` | `1.227959e-2` | `1.592008e-2` |
| DUP-3 | `1.621782e-3` | `8.520991e-3` | `1.336019e-2` |
| DUP-4 | `8.693137e-4` | `7.579977e-3` | `1.349638e-2` |

No fixed action meets `1e-4`. `DUP-4` is best at densities 10 and 20, while
`DUP-3` is slightly better than `DUP-4` at density 30 because the fourth RF
reservation increases local contention and endpoint half-duplex exposure.
This is direct evidence that more retries are not monotonically beneficial
once their load is accounted for.

The frozen nominal joint baseline is slightly better than fixed `DUP-4` at
each density, but still misses the budget by 8.58, 74.74, and 130.32 times:

| Density | Nominal joint risk | Budget multiple |
|---:|---:|---:|
| 10 | `8.577271e-4` | 8.58 |
| 20 | `7.473536e-3` | 74.74 |
| 30 | `1.303173e-2` | 130.32 |

## RF-weighted VLC complementarity

RF-risk-weighted VLC miss is the optical miss probability after weighting each
row by its RF packet-miss risk. For matched RF-n/DUP-n cells,

`complementarity gain = 1 - risk(DUP-n) / risk(RF-n)`

is exactly `1 - RF-risk-weighted VLC miss`.

| RF attempts | Density 10 gain | Density 20 gain | Density 30 gain |
|---:|---:|---:|---:|
| 1 | 46.52% | 73.11% | 82.39% |
| 2 | 44.72% | 73.20% | 82.27% |
| 3 | 42.81% | 73.05% | 81.97% |
| 4 | 41.07% | 72.89% | 81.67% |

VLC is therefore useful and increasingly complementary as density rises. The
failure is not that VLC contributes nothing; its present miss probability on
the RF-hard rows remains far too large. At `DUP-4`, RF-weighted VLC miss is
58.93%, 27.11%, and 18.33% for densities 10, 20, and 30.

## VLC failure partitions under DUP-4

The partitions are exhaustive. Complete occlusion takes precedence because it
removes the direct path regardless of angular coverage; receiver FOV is next,
then transmitter beam coverage, then clear-path decoding. The JSON artifact
also preserves every co-occurring geometric cause separately.

| Density | Usable rows | Clear path | Occlusion first | FOV first | Beam first |
|---:|---:|---:|---:|---:|---:|
| 10 | 7,802 | 6,721 | 279 | 312 | 490 |
| 20 | 22,714 | 20,551 | 694 | 650 | 819 |
| 30 | 37,619 | 34,747 | 1,265 | 708 | 899 |

Clear-path rows are numerous and still carry nonzero decoding loss, but no
single isolated failure mechanism has enough removable risk to reach `1e-4`,
even under the optimistic assumption that every eligible row can be repaired
perfectly:

| Mechanism, perfect repair of all isolated eligible rows | Density 10 best risk | Density 20 best risk | Density 30 best risk |
|---|---:|---:|---:|
| Longer optical coding on clear paths | `2.177005e-4` | `3.004402e-3` | `6.283728e-3` |
| Angular receiver diversity, FOV-only rows | `8.608982e-4` | `7.493857e-3` | `1.337488e-2` |
| Spatial receiver diversity, occlusion-only rows | `8.314846e-4` | `6.928605e-3` | `1.116415e-2` |
| Transmitter coverage, beam-only rows | `7.650375e-4` | `6.401138e-3` | `1.158862e-2` |

These are lower bounds, not predicted candidate outcomes. In particular, a
real candidate cannot normally reduce every eligible row's risk to zero.
They prove that Stage A, B, C, or D alone cannot bridge the full joint gap.

An unconstrained perfect combined repair would have to eliminate the full
current risk of at least 1,374 of 7,802 rows at density 10, 4,776 of 22,714 at
density 20, and 5,985 of 37,619 at density 30. Those counts quantify the scale
of change; they do not assert that a physical design can repair those rows.

## Local-load diagnosis

Under fixed `DUP-4`, 606 usable rows at density 10, 20,469 at density 20, and
37,101 at density 30 are locally oversubscribed. Their mean local utilization
is 1.13, 2.05, and 3.06 respectively. The oversubscribed rows carry 37.2%,
99.1%, and 99.9% of the `DUP-4` risk sum.

This explains the apparent tension in the result:

1. VLC gives its largest relative rescue where RF contention is worst.
2. `DUP-3` and `DUP-4` keep every flow in the RF pool while also using VLC.
3. At high density, the marginal RF retry can raise system load enough to
   offset part of its own propagation benefit.
4. A successful VLC design must permit reliable VLC-only service on suitable
   rows and reduce RF demand, not merely append an optical copy to universal
   RF-4 use.

## VD1 decision

VD1 passes its reproduction and decomposition gate. It does not pass the
physical `1e-4` target and does not authorize PPO.

The evidence supports proceeding to VD2 with the following contract goals:

- use coding duration only for clear-path decoding loss;
- use angular diversity only for receiver acceptance coverage;
- use spatially distinct placement for direct-path occlusion diversity;
- treat wider or auxiliary transmitter coverage as a separately declared and
  costed mechanism;
- model shared failures explicitly and never multiply nominally separate
  branches as independent without a declared correlation case; and
- retain RF-3/RF-4 and DUP-3/DUP-4 as available state-dependent actions, but
  do not presume that the largest retry count is optimal at every density.

The next task is VD2: freeze the branch-resolved VLC diversity physical,
randomness, resource, and action contract before evaluating a new channel
frame.
