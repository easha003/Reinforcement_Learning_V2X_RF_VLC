# Paper three-arm confirmation protocol

Status: pre-training declaration, 2026-10-20. This is a new fixed-budget
comparison, not a continuation or reversal of the stopped T3 guided pilot.
The earlier pilot and its `STOP_AFTER_T3` verdict remain intact and are
development evidence only. The independent test split is unopened.

## Question and fixed system

Compare a tuned causal controller, unguided PPO, and training-only
optical-teacher-guided PPO in the same primary-VLC, 300-byte/10-ms Manhattan
V2V system at densities 10, 20, and 30. Preserve nine actions, pair-local RF
contention, endpoint half-duplex, finite optical service, causal 37-column
actor observations, and policy-owned sequential feedback. The teacher may
inspect channel truth on declared training traces to create auxiliary labels;
neither PPO policy nor the causal rule may use truth at deployment.

The primary exploratory conditional end-to-end deadline-miss budget is
**0.005 at every density**. It is not a standards-compliance or field
reliability guarantee. Report actual misses and RF reservations per eligible
packet at every density, whether or not an arm meets the budget. A result above
0.005 is a violation, even when the excess is small. Do not alter the budget,
system profile, or analysis rule after seeing the new runs.

## Controllers and training

The causal comparator is the P2-selected `causal-t4-DUP-2` rule from
`configs/evaluation/paper_causal_frontier_v1.json`. It is not retuned after
the three-arm campaign begins. The two PPO arms start from fresh weights for
each of five paired policy seeds `1101..1105`, with the same nine training
traces, 300,000-transition cap, rollout schedule, architecture, optimizer,
reward, resource accounting, and random-stream convention. Each arm has its
own population rollout and feedback history. The sole intended arm difference
is the guided auxiliary loss; its training-only VLC-admission labels and
weight schedule remain the frozen pilot implementation (initial weight 0.05,
linear decay to zero by transition 150,000). No teacher label is an action
substitution. An imitation-only policy is a diagnostic, not one of the three
primary arms.

For both PPO arms, use a 10% warm-up at miss budget 0.01 followed by 90% at
the fixed 0.005 budget. This changes the stopped pilot's final 0.003 training
stage; consequently no old pilot checkpoint can be pooled with the new
campaign. Call these fixed-budget PPO runs, not converged runs unless separate
evidence supports convergence. No additional seeds, epochs, or hyperparameter
changes are triggered by an unfavorable interim result. Heavy CPU status is
recorded hourly, without frequent polling.

The machine-readable declaration is
`configs/training/paper_three_arm_v1.json`. Before full runs: validate all
inputs and training trace IDs, record code/config/trace hashes, and smoke-test
one guided and one unguided run in fresh destinations. Each full run must
record transitions, checkpoints, timing, action counts, miss estimates, RF
reservations, and optimizer/dual diagnostics. A failed run is reported and
restarted only under a documented infrastructure-failure rule; no partial
checkpoint is relabeled as a completed seed.

## Selection and independent evaluation

Use the previously examined development traces only for checkpoint selection
and diagnostics. For each seed and PPO arm, select the lowest-RF checkpoint
among those with conditional miss <= 0.005 at all three densities. If none
qualifies, select the checkpoint with the smallest maximum relative excess
`max_d max(0, miss_d/0.005 - 1)`, breaking ties by equal-density mean RF and
then earlier iteration. This rule is frozen before training. It does not turn
an infeasible checkpoint into a success. Include all checkpoints in the
development frontier; never select a test-best checkpoint.

After policies and code are frozen, evaluate them on independent mobility
traces with matched frame/random tapes but policy-owned feedback and joint
contention. Determine the independent trace count *before opening any test
outcome*, using development-trace variability and compute limits; the
existing three `test-000..002` per density alone permit only exploratory
trace-level uncertainty. No test-driven tuning or repeated test opening.

Report per-density conditional and sampled deadline misses, RF reservations
per eligible packet, normalized activation cost, VLC/RF/DUP action counts,
optical service denial, and density-20 optical-backup/history diagnostics.
Estimate uncertainty by resampling whole independent traces and showing
variation across the five training seeds; do not bootstrap packets as if
independent. The three-arm comparison may conclude that guided PPO does not
help or that both PPO arms trade reliability for RF capacity. Positive PPO
claims require a matched-budget, independent, non-dominated point. A fair
RF-only policy-owned ablation is needed before attributing a saving *causally*
to VLC rather than merely observing VLC use.

## Manuscript boundary

Only after independent analysis, draft the six-page IEEE-style paper. Treat
the submitted RF/VLC manuscript's mobility, physical model, and contention
assumptions as inherited, disclose overlap, and position the new contribution
as a controlled resource/reliability comparison with an explicit information
boundary. Preserve negative findings, density-specific qualifications, and
model limitations. Choose the target conference and its author kit before
final formatting or submission.
