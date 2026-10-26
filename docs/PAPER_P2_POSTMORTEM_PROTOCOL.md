# P2 density-20 packet/state postmortem

Status: frozen before diagnostic rollouts, 2026-10-19. This is a bounded,
development-only explanation of the [P2 comparison](PAPER_CAUSAL_FRONTIER_P2_RESULTS.md).
It does not authorize new PPO training, test evaluation, or policy retuning.

## Question and frozen comparison

Why does the frozen `unguided-009` PPO checkpoint miss more packets at density
20 than the selected `causal-t4-DUP-2` rule, while reserving less RF capacity?
Re-run both policies on the identical physical packet/random tapes from the
12 already-examined density-20 development windows (validation replicates
000, 101, 102, and 103; frame starts 0, 4492, 8984; eight frames each).
Each policy retains its own sequential observation and load feedback. The
profile, model, checkpoint, action costs, and policy seed remain frozen.
The independent test split stays closed.

## Recorded measurements

For every eligible packet, record pre-action causal observation classes,
selected action, conditional end-to-end deadline-miss risk, sampled miss,
and reserved RF attempts. Classify optical history as unusable, missing/stale,
model-admitted, or model-backed-up using the frozen 0.25-s freshness and 0.01
predicted-risk thresholds. Also group by predicted blockage/FOV favorability
and observed RF-busy bins. Post-action RF collision, half-duplex, decoding,
and VLC diagnostics are recorded only for interpretation; neither policy
receives them as current-state truth.

Reconcile packet-level risk, RF cost, and packet count against the completed
P2/T3 aggregates. Pair policies by physical packet identity and show the
action-transition cells that contribute to the miss and RF gaps. A cell is an
**association**, not an isolated action counterfactual: different policies
change the joint population load and their own future observations. RF
failure-component probabilities are not disjoint cause counts and must not
be summed. This analysis cannot establish convergence or PPO superiority.

## Paper-safe outcome regardless of target attainment

Report the full miss-versus-RF frontier and explicit constraint violations at
each density. If PPO saves RF only while accepting higher miss probability,
label it a trade-off, not a matched-reliability win. A density-20 postmortem
can explain where that trade-off comes from and motivate one prespecified P3
hypothesis; it cannot itself justify a positive RL claim. The submitted paper
already contains the simulator setting, so the new contribution would need to
be causal population-coupled control evidence, uncertainty on independent
traces, and a clear distinction from the inherited model. If independent
confirmation still finds no RL advantage, a careful negative/benchmarking
result is possible, but conference acceptance is not guaranteed.
