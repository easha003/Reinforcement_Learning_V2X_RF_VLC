# P2 density-20 postmortem: frozen causal versus PPO

Status: completed, development-only, 2026-10-19. The 24 matched diagnostic
windows and 55,300 eligible packets per policy reproduce the completed P2/T3
aggregates exactly. No PPO training or independent-test evaluation occurred.
The audited result is
`artifacts/evaluations/paper_p2_postmortem_v1/result.json` (SHA-256
`37f8f321ab0b113956b71a8b442a3bb635af55dec01b72e85a2e34040e5e8c1b`).
The frozen [protocol](PAPER_P2_POSTMORTEM_PROTOCOL.md) defines state classes
and interpretation limits.
The [development-only mechanism figure](../artifacts/figures/paper_p2_postmortem_v1.pdf)
is generated from this frozen result by
`scripts/plot_paper_p2_postmortem.py`.

## Main result

| Density 20, 300 B / 10 ms | Tuned causal `t4-DUP-2` | Frozen PPO `unguided-009` |
| --- | ---: | ---: |
| Conditional end-to-end miss probability | 0.003288 | 0.005371 |
| Reserved RF attempts / eligible packet | 1.087269 | 0.929458 |
| Sampled misses / 55,300 packets | 188 | 285 |

PPO saves 0.157812 RF attempts per packet but incurs 0.002082 higher
conditional miss probability. The paired four-trace bootstrap interval from
[P2](PAPER_CAUSAL_FRONTIER_P2_RESULTS.md) is +0.001842 to +0.002324 for
PPO-minus-causal miss and +0.144052 to +0.171530 for causal-minus-PPO RF.
These reused development traces are exploratory, not independent proof.

## Where the difference sits

The following cells pair the *same physical packet* across the two full
population rollouts. Risk contribution is PPO-minus-causal conditional miss
summed over that cell and divided by all 55,300 packets; RF contribution is
causal-minus-PPO reservations on the same scale.

| Causal action -> PPO action | Packets | Risk contribution | RF contribution |
| --- | ---: | ---: | ---: |
| DUP-4 -> DUP-1 | 3,537 | +0.001061 | +0.191881 |
| DUP-2 -> RF-2 | 15,519 | +0.000804 | 0 |
| VLC -> RF-2 | 3,048 | +0.000324 | −0.110235 |
| DUP-4 -> RF-2 | 1,369 | −0.000173 | +0.049512 |
| All transitions, including unchanged actions | 55,300 | **+0.002082** | **+0.157812** |

The first two cells account for about 90% of the *net* miss gap. In
particular, `DUP-2 -> RF-2` has the **same RF reservation count** but loses
optical backup; the `DUP-4 -> DUP-1` switch saves three reservations but is
associated with a much larger miss increase. This supports a specific
control-allocation diagnosis, not a general claim that additional RF always
improves reliability. `DUP-4 -> RF-2` illustrates the non-monotonicity of a
joint population rollout. Because the policies create different contention
and observation histories, none of these cells is an isolated action
counterfactual.

The pre-action optical-history classes also differ: 37.8% of PPO packets
have missing/stale optical history (over the frozen 0.25-s limit), compared
with 9.6% for the causal rule. Those classes contribute 0.004540 and
0.001035, respectively, to each policy's total miss probability. This is
consistent with policy-owned optical observations and backup decisions
being central to the gap, but class membership is policy-dependent; the
numbers do not prove that history staleness alone caused it. The selected RF
attempts have mean modeled collision probabilities 0.0890 for PPO and
0.1380 for causal, and half-duplex probabilities 0.0223 versus 0.0337.
Those selected-attempt components are neither disjoint cause shares nor a
controlled comparison; decoding-failure probabilities are negligible in
both summaries.

## Paper and next-decision boundary

This analysis supports a paper figure/table on **where a frozen PPO policy
traded optical backup for RF savings**, even though PPO missed the `5e-3`
exploratory all-density budget. It does not support a positive PPO
superiority claim. A bounded P3 hypothesis could explicitly penalize
RF-only substitutions when a causal optical backup is available and preserve
fresh optical-history acquisition, but its objective, matched control,
seeds, and stop rule must be frozen before training. Independent traces and
multiple seeds remain mandatory before a paper-level comparison.
