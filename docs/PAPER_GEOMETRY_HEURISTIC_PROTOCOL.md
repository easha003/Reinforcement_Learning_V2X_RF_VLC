# Label-free geometry heuristic: pre-test protocol

Status: rule fixed before its complete 36-window development evaluation and
before any independent test communication outcome. The earlier PPO and causal
development results were already known when this baseline was requested and
designed; that chronology must be disclosed in the paper. This rule is a
**low-supervision engineering comparator**, not hardware-validated control.

## Decision rule and information boundary

The machine-readable declaration is
[`paper_geometry_heuristic_v1.json`](../configs/evaluation/paper_geometry_heuristic_v1.json).
On each usable causal actor observation, propose VLC if and only if all of
these hold:

- pair distance is strictly below **9.5 m**;
- optical FOV margin is strictly above **0.90 rad**;
- the geometric path does not span a junction.

Otherwise propose **RF-2**. The two numerical thresholds reuse the existing
geometry-baseline defaults; the junction exclusion and RF-2 fallback were
fixed as simple engineering choices before this rule's full development
rollout, not selected by a search over its outcomes. RF-2 avoids making the
existing geometry baseline's RF-4 fallback an artificially easy resource
target for PPO. The rule never reads simulated optical failure probability,
RF risk, future frames, labels, or another policy's feedback. It has no
fitted predictor, probability calibration, or PPO training. As with every
non-oracle policy, an unusable actor row proposes `None`; the common action
layer executes its configured **DUP-4 no-observation fallback**. Counts of
that fallback must not be described as a geometry-rule proposal.

The chosen thresholds are not claimed to follow measured hardware limits.
Geometry alone can miss dynamic optical blockage, and RF-2 may be insufficient
under contention or half-duplex risk. A miss above `0.005` remains a failure;
the rule is not retuned to manufacture feasibility.

## Matched experiments

Run the heuristic on the same 12 previously examined development traces
(four per density), with three eight-frame windows per trace at starts
`0`, `4492`, and `8984`. Use the same primary-VLC 300-byte/10-ms profile,
policy seed `1001`, matched packet random tapes, and policy-owned sequential
feedback as the completed causal and PPO development evaluations. Recompute
joint RF contention and optical service under its own actions. Audit all 36
window identities, action counts, physical-frame coverage, and tape hashes
before reporting results. This development result is exploratory, not an
independent confirmation.

The strong `causal-t4-DUP-2` controller remains a visible **simulator-calibrated
reference**, not the new primary baseline. The two five-seed PPO arms and
their development-selected checkpoint hashes remain unchanged. The planned
independent test uses the same 36 preregistered test mobility traces and
matched windows, with one additional heuristic policy. No test-best policy,
test-driven threshold change, new PPO training, or replacement trace is
permitted. The original three-arm preregistration and its amendments must
remain auditable; expanding the comparison is another pre-outcome amendment.

Report, at each density and for each policy or PPO arm: conditional and
sampled end-to-end deadline misses, sampled miss count, RF reservations per
eligible packet, normalized activation cost, VLC/RF/DUP action counts and
percentages, VLC-only fraction, and optical-service denials. Show the three
densities individually and the equal-density resource summary. Resample
**whole mobility traces** with paired IDs across policies for exploratory
95% intervals, and report PPO seed variation separately.

The primary question becomes whether either PPO arm improves RF use against
this label-free heuristic **at a common `0.005` miss budget**. Such a claim
requires the heuristic and PPO arm to meet the budget at every density, at
least four of five PPO seeds to meet it at every density, and a positive
lower bound on the paired equal-density RF saving. If the heuristic misses
the budget, a PPO-vs-heuristic result is descriptive or a Pareto comparison,
not a matched-budget resource-saving claim. All main result tables/plots must
also show the strong causal reference; beating only the heuristic cannot be
presented as beating the best non-RL controller studied.
