# Fixed-penalty (lambda) sweep: development results

Status: completed 2026-10-24, development-only. Protocol:
[PAPER_LAMBDA_SWEEP_PROTOCOL.md](PAPER_LAMBDA_SWEEP_PROTOCOL.md). No independent
test trace was opened. Machine-readable outputs:
`artifacts/evaluations/paper_lambda_sweep_v1/analysis.json` and
`development/result-lambda{30,100,300}.json`. Figure:
`artifacts/figures/paper_lambda_sweep_frontier_v1.pdf`.

## What ran

Three fresh unguided PPO runs (seed 1101, 295,620 transitions each, the frozen
three-arm configuration) with lambda pinned at 30, 100 and 300 at every
density; lambda stayed exactly at its value in every iteration. All 30
checkpoints were evaluated on the 12 previously examined validation traces,
three eight-frame windows each, with policy-owned feedback. Every window's
packet tape matched the reference causal window. The lambda ~= 10 point is the
existing unguided seed-1101 run (its multiplier drifted 10.00 -> 10.02).

## Selected checkpoints (frozen three-arm selection rule)

Conditional deadline-miss probability per density; RF is the equal-density mean
of reserved RF attempts per eligible packet.

| Policy | Miss d10 | Miss d20 | Miss d30 | RF | Meets 0.005 at all densities |
|---|---:|---:|---:|---:|---|
| PPO lambda ~= 10 (existing, i010) | 0.005027 | 0.005102 | 0.003540 | 1.019 | No |
| PPO lambda 30 (i010) | 0.003499 | 0.003446 | 0.002480 | 1.256 | Yes |
| PPO lambda 100 (i007) | 0.001665 | 0.002496 | 0.002405 | 1.772 | Yes |
| PPO lambda 300 (i010) | 0.000588 | 0.001712 | 0.001886 | 2.251 | Yes |
| Causal t4-DUP-2 (selected rule) | 0.002354 | 0.003288 | 0.003148 | 1.152 | Yes |
| Causal t4-RF-2 | 0.002030 | 0.003050 | 0.003010 | 1.353 | Yes |
| Causal t4-DUP-3 | 0.001320 | 0.002060 | 0.002470 | 1.465 | Yes |
| Causal t4-RF-3 | 0.001180 | 0.002070 | 0.002450 | 1.575 | Yes |
| Causal t3-DUP-4 | 0.001010 | 0.001760 | 0.002300 | 1.802 | Yes |
| Causal original (1e-3 / DUP-4) | 0.000852 | 0.001834 | 0.002270 | 1.903 | Yes |

Feasible checkpoints: 9/10 at lambda 30, 9/10 at lambda 100, and 8/10 at
lambda 300. In the earlier lambda ~= 10 campaign, 0/100 were
feasible.

## Findings

1. **The penalty scale explains the earlier budget failure.** With lambda
   fixed at 30 or higher, PPO meets 0.005 at every density from about the
   second checkpoint on. The three-arm conclusion "PPO cannot meet 0.005"
   was an artifact of a multiplier that never moved, and must not be stated
   without that qualification.
2. **PPO does not beat the causal family at matched RF.** At densities 10 and
   20, every causal point lies below and left of the PPO curve (lower miss at
   equal or lower RF). Example: at about 1.8 RF, causal t3-DUP-4 has lower
   miss at every density than PPO lambda 100. At density 30 the causal points
   lie essentially on the PPO curve.
3. **At the cheap end, PPO lambda 30 trades against t4-DUP-2.** It has lower
   miss at density 30 (0.00248 versus 0.00315), similar miss at 20, higher
   miss at 10, and about 9% more equal-density RF. Neither dominates the
   other, and PPO does not save RF at the budget.
4. **PPO extends the frontier to lower miss at higher RF.** Lambda 300
   reaches the lowest miss of any evaluated policy (0.00059 / 0.00171 /
   0.00189) at 2.25 RF. No evaluated causal finalist operates there, so this
   region is not a matched comparison. The causal family may reach it with
   lower admission thresholds, which were not evaluated on these traces.

## Interpretation

Correctly priced, PPO is a competent constrained controller that traces its
own reliability–RF frontier, but on these development traces that frontier is
no better than, and at the two lower densities worse than, a calibrated causal
admission rule with a fixed backup action. This supports the paper's negative
comparison, now made robust to the penalty scale rather than resting on one
accidental lambda.

## Limits

- One training seed per lambda; seed variation in the three-arm campaign was
  material (seed 1102 was an outlier in both arms).
- 300,000-transition cap. RF use was still falling at the last lambda-30
  checkpoint (1.29 -> 1.26), so longer training could move PPO's cheap end;
  the protocol did not permit extension.
- One lambda shared across densities; per-density lambdas could place each
  density at a different point of its own curve.
- Reused development traces; causal finalists were chosen on training
  selection traces, PPO checkpoints on these same development traces, which
  slightly favours PPO.
- Conditional model-based miss on synthetic traces; no rare-event or
  real-world reliability claim.
