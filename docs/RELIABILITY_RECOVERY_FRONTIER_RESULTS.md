# Reliability Recovery Frontier Final Results

## Final decision

The feasibility study is complete. It establishes that a `1e-4` region exists
under analytical optical-rescue and RF-access interventions, but it does not
establish feasibility for the current physical RF/VLC system.

- **Counterfactual feasibility:** demonstrated.
- **Current physical-system feasibility:** not demonstrated.
- **Realizable collision-free scheduler:** not demonstrated.
- **Exact-target PPO authorization:** no.
- **Test split:** remains closed.

Source artifacts:

- RR2 propagation screen SHA-256:
  `dad3cf7b325a2340dd25902768db8062e1698a3a78fdc23a3211f0ab43c9394b`
- RR3 joint frontier SHA-256:
  `c958c9589d1ca060286785c8a91536eba0a6d589d00d21d1ba5d838471dc4865`
- RR4 assessment SHA-256:
  `9328b9d2f832a04dddc38178870f4a0f92ac0db5b64a394e23eb0da08e501d30`

## Frozen-grid boundary

| RF-access assumption | Weakest passing declared optical level | Worst-density result |
|---|---:|---:|
| Current collision and half duplex | 99.9% rescue (`q=0.001`) | d30 `1.3032e-5` |
| Collision removed; half duplex retained | 90% rescue (`q=0.1`) | d20 `1.5229e-5` |
| Half duplex removed; collision retained | 99% rescue (`q=0.01`) | d30 `9.8007e-5` |
| Collision and half duplex removed | 90% rescue (`q=0.1`) | d20 `1.1829e-5` |

These are sufficient counterfactual candidates. The optical factor means that
the hypothetical independent auxiliary path rescues a declared fraction of
misses of the primary VLC path, including the RF-hard rows. It is not the
percentage of traffic offloaded and is not a calibrated radiation pattern.

## Derived design requirements

The passing cells all retain the same all-duplicate assignments across their
linear optical-risk interval. This permits a sufficient fixed-assignment
interpolation without adding post-hoc frontier cells:

| Fixed assignment/access case | Maximum sufficient auxiliary residual `q` | Minimum optical rescue | Limiting density |
|---|---:|---:|---:|
| Current access, hybrid duplication | `0.0076736` | 99.2326% | 30 |
| Collision removed, hybrid duplication | `0.6566506` | 34.3349% | 20 |
| Half duplex removed, hybrid duplication | `0.0102033` | 98.9797% | 30 |
| Both removed, hybrid duplication | `0.8453663` | 15.4634% | 20 |
| VLC-only true RF offload | `0.000190786` | 99.9809% | 10 |

The interpolated values are sufficient for the observed fixed assignments;
they are not necessity proofs or newly evaluated physical cells. The VLC-only
threshold is a mean-risk threshold on these validation rows, not a rare-event
certificate.

## What the study says about VLC

There are two distinct ways to use a new optical path:

1. **Reliability rescue while still duplicating over RF.** With current RF
   access, the auxiliary residual must be no greater than approximately
   `0.00767` for the observed `DUP-3`/`DUP-4` allocation. This is the less
   demanding optical target, but it retains high RF load and does not fulfill
   the desired offload behavior.
2. **VLC-only offload.** To make the fixed VLC action meet the mean target at
   all densities, the auxiliary residual must be no greater than
   `1.90786e-4`, corresponding to at least 99.9809% rescue of primary-path
   misses. This is much harder optically but actually removes RF demand.

The selected path must be genuinely decorrelated on RF-hard rows. A lower
overall VLC miss rate that leaves those rows unsupported will repeat the failed
receiver-diversity result.

## What the study says about scheduling

Perfect collision removal is the strongest RF-side lever, but its passing cell
is an optimistic bound, not an implementable scheduler. Under universal
`DUP-4`, mean local utilization is 1.867 at density 20 and 2.985 at density 30,
and maximum utilization exceeds one at every density. Collision-free service
cannot be scheduled in the unchanged pool during overloaded frames.

A realizable coordination design therefore needs this order:

1. offload enough pairs to VLC-only and/or add explicitly costed capacity so
   local offered utilization is no greater than one;
2. construct a per-frame conflict graph for shared local resources and
   transmitter/receiver half-duplex conflicts;
3. allocate RF attempts to nonconflicting slots/resources within 10 ms;
4. prioritize pairs without reliable optical service;
5. report admission failures instead of silently setting collision to zero.

Half-duplex coordination alone is insufficient unless optical rescue is already
approximately 99% under the frozen grid. It is useful, but secondary to
collision/load reduction here.

## RF-3, RF-4, DUP-3, and DUP-4

Additional RF attempts help only inside the access and propagation conditions
that remain. In the feasible current-access counterfactual, densities 10 and
20 use `DUP-4`; density 30 uses mostly `DUP-3` because the fourth reservation
adds contention exposure. When collision is removed, `DUP-4` becomes dominant
everywhere. RF-only 3/4 actions are not selected in the passing cells because
the optical branch is essential to the target.

Thus RF-3/RF-4 and DUP-3/DUP-4 remain useful action choices for a future PPO,
but merely encouraging more retries cannot make the present physical system
feasible. Their value depends on optical availability and coordinated RF load.

## Recommended continuation

The next research implementation should be a **calibrated, decorrelated
auxiliary optical transmitter/path**, not PPO and not a perfect scheduler
flag. Its contract must define placement/orientation, measured or defensibly
calibrated radiation pattern, optical power, receiver geometry, blockage
correlation with the primary path, timing, and a separate activation cost.

Screen that candidate first on the RF-risk-weighted hard rows. If it passes
propagation, evaluate whether VLC-only offload brings local utilization below
one. Only then implement the minimal conflict-aware RF scheduler and rerun the
pair-local joint gate. PPO becomes scientifically meaningful after a realizable
profile passes, or under a separately declared exploratory objective that
studies reliability–resource tradeoffs without claiming `1e-4`.

## Verification

- Reliability-recovery focused tests: `42 passed`.
- Complete repository regression: `1686 passed`, `30 skipped`, and four known
  isolated-worktree failures. Those four structural checks require ignored
  mobility traces or historical evaluation artifacts at paths local to this
  worktree; they are the unchanged pre-study baseline failures, not regressions
  in the recovery modules.
- Ruff, strict mypy, and whitespace/provenance checks are required to pass for
  the final study commit.
