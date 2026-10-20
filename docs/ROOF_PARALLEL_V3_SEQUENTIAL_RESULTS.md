# Parallel roof-VLC v3 policy-owned causal confirmation

Status: completed, development-only, 2026-10-20. The [machine-readable
result](../artifacts/evaluations/roof_parallel_v3_sequential_causal/result.json)
runs the archived training-only primary and roof optical estimators as
separate, causal policies. Each controls its own sequential 16-frame rollout
on the same three validation windows per density. The packet tapes and
physical frames match. No oracle truth was passed to either policy, no test
split was opened, and no PPO update was run.

| Density | Primary causal miss | Parallel roof causal miss | Primary cost/packet | Roof cost/packet | Roof minus primary RF attempts/packet |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.004559 | 0.020636 | 3.991 | 11.725 | -0.267 |
| 20 | 0.002278 | 0.011652 | 2.792 | 10.583 | -0.209 |
| 30 | 0.001519 | 0.007936 | 2.205 | 10.036 | -0.169 |

The sequential miss estimates equal the corresponding same-frame matched
causal estimates exactly on these windows. The roof profile uses fewer RF
attempts because its estimator selects more VLC-only actions, but its higher
optical activation cost makes total normalized cost about 7.7–7.8 units per
packet greater. It also misses more often at every density. The observed
causal parallel-roof point is thus dominated by primary VLC in both miss and
total activation cost on this validation slice. The two models have different
training-only estimators but share the same physical trace, packet tape,
RF model, payload, and deadline.

The preflight's truth-assisted oracle offered only a small roof reliability
advantage, at much higher cost. The sequential result does not establish that
a causal controller—or PPO—can recover that oracle gap. The immediate next
scientific task is to diagnose which causal observations distinguish optical
success/failure and whether a *new, validation-tested* admission rule can beat
primary at a meaningful resource point. Without such a gate, a full roof PPO
seed is not a justified use of CPU time.

These are conditional-risk estimates from three temporal windows of one
validation replicate, not independent confidence intervals or a held-out
test verdict. A reporting-only action-count aggregation error in the first
summary was corrected using intact per-window simulator reports; the prior
summary remains copied locally as `result-pre-action-count-fix.json`. Miss,
RF, and cost values were unchanged by that correction.
