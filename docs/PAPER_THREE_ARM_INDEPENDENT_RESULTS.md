# Independent synthetic test: final numerical results

Status: completed one-time frozen test and saved predeclared audit, 2026-10-24.
The authoritative inputs are the [test result](../artifacts/evaluations/paper_three_arm_independent_v1/result.json),
[manifest](../artifacts/evaluations/paper_three_arm_independent_v1/manifest.json),
[audit](../artifacts/evaluations/paper_three_arm_independent_v1/analysis.json), and
[pre-test declaration](../configs/evaluation/paper_three_arm_independent_v1.json).
The audited manifest SHA-256 is
`005acece0085ae05c9de865e71faa26622b44ae6a40529805fb9bf318d24d73b`.
The audit recomputed all aggregates from the cached windows, verified matched
exogenous tapes and frozen checkpoint provenance, and did not select a test-best
policy. The four publication-oriented PDFs are the
[control schematic](../artifacts/figures/paper_causal_control_schematic_v1.pdf),
[independent trade-off](../artifacts/figures/paper_independent_frontier_v1.pdf),
[paired differences](../artifacts/figures/paper_independent_paired_effects_v1.pdf),
and [density-20 action mix](../artifacts/figures/paper_independent_density20_actions_v1.pdf).

## Scope and metric

Twelve frozen policies were evaluated on 36 independent synthetic mobility
traces: 12 traces per density, three eight-frame windows per trace, and
1,296 policy-windows in total. Each policy saw the same exogenous frames and
random tapes but owned its joint population actions and sequential feedback.
The eligible packet denominators, identical across policies, were 57,570,
166,929, and 273,527 for densities 10, 20, and 30. The 0.005 exploratory
budget applies to **conditional end-to-end deadline-miss probability at each
density**, not sampled miss rate or a pooled density average. RF is reserved
attempts per eligible packet, paid even if a copy succeeds early. The physical
profile is 300 bytes / 10 ms with primary VLC, four modeled RF carriers,
pair-local contention, and endpoint half-duplex.

## Main comparison

Each cell is `conditional miss / RF reservations per eligible packet`.
PPO rows are arithmetic five-seed means, not test-selected checkpoints.

| Frozen policy or arm | Density 10 | Density 20 | Density 30 | Meets 0.005 at all densities? |
| --- | ---: | ---: | ---: | --- |
| Simple geometry heuristic | 0.007717 / 1.980 | 0.018026 / 1.569 | 0.020007 / 1.295 | No |
| Calibrated causal reference | 0.002305 / 1.475 | 0.003186 / 1.069 | 0.003094 / 0.864 | Yes |
| Guided PPO, five-seed mean | 0.007389 / 1.438 | 0.006154 / 0.901 | 0.004497 / 0.641 | No |
| Unguided PPO, five-seed mean | 0.007686 / 1.422 | 0.006335 / 0.896 | 0.004623 / 0.638 | No |

The calibrated causal rule meets the exploratory budget at all densities.
The heuristic misses it at all densities and is dominated by the causal rule
on both metrics. Both PPO five-seed means miss at densities 10 and 20 while
using less RF than causal control. On the equal-density average, guided PPO
saves 0.1423 RF reservations/packet (about 12.5%) and unguided PPO saves
0.1505 (about 13.2%) versus causal, **at higher miss probability at every
density**. This is not a matched-budget PPO win. Guided means have slightly
lower miss and slightly higher RF use than unguided means; no arm-to-arm
superiority interval was predeclared here.

## Individual frozen PPO seeds

Every cell is `conditional miss / RF reservations per eligible packet`.
The `iNNN` suffix is the development-selected checkpoint iteration. A
seed's all-density budget screen requires all three conditional misses to
be at most 0.005.

| Seed and arm | Density 10 | Density 20 | Density 30 | All-density screen |
| --- | ---: | ---: | ---: | --- |
| Guided 1101, i009 | 0.004708 / 1.531 | 0.004960 / 0.908 | 0.003751 / 0.613 | Pass (point estimate) |
| Guided 1102, i005 | 0.015714 / 1.160 | 0.007772 / 0.829 | 0.005292 / 0.613 | Fail |
| Guided 1103, i010 | 0.005863 / 1.511 | 0.005670 / 0.943 | 0.004073 / 0.673 | Fail |
| Guided 1104, i010 | 0.005962 / 1.467 | 0.006710 / 0.910 | 0.005120 / 0.650 | Fail |
| Guided 1105, i010 | 0.004700 / 1.523 | 0.005658 / 0.918 | 0.004249 / 0.654 | Fail |
| Unguided 1101, i010 | 0.004943 / 1.509 | 0.005107 / 0.900 | 0.003680 / 0.609 | Fail |
| Unguided 1102, i005 | 0.016487 / 1.134 | 0.008029 / 0.822 | 0.005453 / 0.609 | Fail |
| Unguided 1103, i010 | 0.006364 / 1.485 | 0.005950 / 0.940 | 0.004327 / 0.672 | Fail |
| Unguided 1104, i009 | 0.005983 / 1.474 | 0.006657 / 0.916 | 0.005054 / 0.656 | Fail |
| Unguided 1105, i010 | 0.004653 / 1.507 | 0.005931 / 0.902 | 0.004603 / 0.643 | Fail |

Exactly one of five guided seeds (1101) passes its all-density point-estimate
screen; zero of five unguided seeds pass. Guided seed 1101 is close to the
density-20 boundary and is **not** promoted to an arm-level or field
reliability claim. The predeclared positive matched-budget gate fails for
both arms: the simple heuristic itself is infeasible, neither PPO arm's
five-seed mean is feasible, and neither arm has four feasible seeds.

## Paired whole-trace uncertainty versus causal control

The analysis used 2,000 paired bootstrap draws of **whole synthetic traces**,
stratified by density; five-seed variation is separate from trace resampling.
The miss difference is `PPO − causal` in units of `10^-3`; RF saving is
`causal − PPO` reservations per eligible packet. Parentheses give exploratory
95% bootstrap intervals, not a rare-event or real-world guarantee.

| Density | Arm | Excess miss ×10^-3 (95% interval) | RF saved/packet (95% interval) |
| --- | --- | ---: | ---: |
| 10 | Guided | 5.085 (4.807–5.372) | 0.0364 (0.0237–0.0491) |
| 10 | Unguided | 5.381 (5.101–5.689) | 0.0530 (0.0409–0.0650) |
| 20 | Guided | 2.969 (2.823–3.126) | 0.1671 (0.1602–0.1734) |
| 20 | Unguided | 3.149 (3.005–3.296) | 0.1723 (0.1659–0.1784) |
| 30 | Guided | 1.403 (1.273–1.524) | 0.2234 (0.2214–0.2254) |
| 30 | Unguided | 1.530 (1.391–1.660) | 0.2260 (0.2240–0.2281) |

The equal-density RF-saving intervals are 0.1373–0.1470 for guided and
0.1458–0.1550 for unguided PPO. The paired miss-difference intervals versus
causal are positive at every density, while the RF-saving intervals are also
positive: the observed result is a consistent modeled trade-off, not a
reliability-matched improvement.

## Sampled misses and density-20 behavior

The sampled misses below are realized packet counts on matched tapes, not the
conditional-miss values used for the budget screen. Denominators are
57,570 / 166,929 / 273,527 at densities 10 / 20 / 30.

| Policy | Sampled misses: d10 / d20 / d30 |
| --- | ---: |
| Simple heuristic | 454 / 2,977 / 5,487 |
| Calibrated causal | 138 / 530 / 837 |
| Guided 1101 / 1102 / 1103 / 1104 / 1105 | 286/853/975; 958/1,297/1,374; 362/978/1,080; 354/1,139/1,343; 289/967/1,125 |
| Unguided 1101 / 1102 / 1103 / 1104 / 1105 | 301/881/962; 1,006/1,351/1,426; 385/1,022/1,138; 358/1,128/1,320; 283/1,018/1,209 |

At density 20, packet action shares and stale-history shares are:

| Policy or arm | VLC | RF-2 | DUP-1 | DUP-2 | DUP-4 | Missing/stale optical history |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Calibrated causal | 59.67% | 0% | 0% | 27.24% | 13.09% | 13.09% |
| Simple heuristic | 25.06% | 71.44% | 0% | 0% | 3.50% | 68.58% |
| Guided PPO, five-seed mean | 54.12% | 33.74% | 7.48% | 0.01% | 3.50% | 39.75% |
| Unguided PPO, five-seed mean | 54.02% | 33.10% | 8.10% | 0.02% | 3.50% | 39.00% |

Small RF-1/RF-3/RF-4/DUP-3 counts account for the remaining shares. The
heuristic's and PPOs' executed DUP-4 includes the common no-observation
fallback; it is not always an explicit policy choice. All evaluated policies
had zero recorded primary-VLC optical-service denials in these windows.
The different action mixtures and history availability are descriptive under
**policy-owned population rollouts**. They do not identify the isolated
causal effect of replacing an individual action. In particular, action mix
alone does not prove VLC's incremental benefit over a fair RF-only controller.

## Paper claim boundary and remaining work

The test confirms no five-seed PPO arm passes the predeclared 0.005 all-density
screen. It does not justify test-driven checkpoint selection, budget
relaxation, or portraying a saving at higher miss probability as a constrained
win. This synthetic model has RF contention and half-duplex accounting but
not a realized slot-level MAC or hardware-calibrated optical deployment.
Figures and manuscript prose may be generated from this frozen result;
an RF-only ablation or a new PPO hypothesis would be a separately designed
experiment, not a completion step for this comparison.
