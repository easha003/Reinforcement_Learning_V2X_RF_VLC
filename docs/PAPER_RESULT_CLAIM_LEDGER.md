# Conference-paper result and claim ledger

Status: development evidence only, 2026-10-19. This ledger preserves a
publishable *question and measurement set* even if the exploratory reliability
budget is missed. It is not a manuscript claim of PPO superiority or a
reliability guarantee. Numerical values below come from the frozen
[P2 matched comparison](PAPER_CAUSAL_FRONTIER_P2_RESULTS.md).

The reproducible [development frontier figure](../artifacts/figures/paper_development_frontier_v1.pdf)
is generated from the frozen P2/T3 JSON files by
`scripts/plot_paper_development_frontier.py`. It is a candidate figure, not
an independent-test result; outlined markers identify the selected causal
rule and PPO-009.

| Candidate result | Development evidence | Paper-safe interpretation | Further evidence needed |
| --- | --- | --- | --- |
| Per-density miss/RF frontier | Five selected causal rules, frozen PPO checkpoints, fixed-action and prior-rule comparators on matched windows | Show the full resource/reliability trade-off and constraint violations, including dominated policies | Independent traces, seed stability, whole-trace uncertainty |
| `5e-3` exploratory budget | Tuned causal `t4-DUP-2` meets all three densities; no evaluated PPO checkpoint does | No matched-budget PPO RF-saving result in P2 | Prespecified new PPO hypothesis, if motivated, then independent evaluation |
| `1e-2` sensitivity | PPO-009 uses 1.041215 versus causal 1.151552 equal-density RF attempts/packet (~9.6% less), but has higher miss at every density and more RF at density 10 | A looser-budget, development-only saving; **not** a general PPO win or evidence for `5e-3` | Independent confirmation and explicit per-density reporting |
| Density-20 difference | Causal miss 0.003288/RF 1.087269; PPO-009 miss 0.005371/RF 0.929458 | PPO's RF saving coincides with a miss-budget failure; explain via packet/state analysis, not aggregate action shares alone | Frozen [P2 postmortem](PAPER_P2_POSTMORTEM_PROTOCOL.md), then independent confirmation |
| Density-20 packet mechanism | [Frozen postmortem](PAPER_P2_POSTMORTEM_RESULTS.md): the dominant action-transition cells are DUP-4 -> DUP-1 and DUP-2 -> RF-2; PPO has more missing/stale optical history | A state- and packet-conditioned association under separate population rollouts; not an isolated action effect | Independent confirmation and, for causal attribution, a separately designed intervention |
| More RF is not automatically safer under joint load | At density 20, fixed DUP-4 has miss 0.008381 with 4.0 RF reservations/packet versus tuned causal 0.003288 with 1.087269 | Population-coupled control can make maximal duplication a poor system policy in these modeled scenes; do not infer an isolated packet-level causal effect | Independent confirmation and explicit contention/half-duplex diagnostics |
| VLC contribution | RF/VLC and DUP actions are represented in the frontier | Action use alone does not prove VLC's incremental benefit | Fair RF-only, policy-owned control and matched replay if this claim is central |

Possible six-page result package: (1) a density-wise miss-versus-RF frontier;
(2) a numerical table with all-density budget qualification, per-density
miss/RF values, and paired trace-level intervals; (3) a state-conditioned
action/risk figure from the frozen density-20 postmortem; and (4) if budget
permits, a separately preregistered RF-only ablation or multi-seed PPO
learning figure. A schematic explains the causal information boundary.
Conditional model-based miss, sampled misses, and RF reservations remain
distinct quantities. No figure should imply that `1e-4`, `5e-4`, or `5e-3`
was met by PPO unless an independent matched evaluation supports it.

The defensible story if PPO never wins is a rigorous *negative* comparison:
in this finite-service, population-coupled model, a calibrated causal rule
reaches a tighter empirical miss/RF frontier than the tested PPO policies;
the packet postmortem identifies where the learned policy spent or withheld
backup. This can be scientifically useful, but the submitted manuscript's
overlap and the present single-seed/reused-development evidence mean that
novelty and conference acceptance still require independent confirmation
and careful framing.
