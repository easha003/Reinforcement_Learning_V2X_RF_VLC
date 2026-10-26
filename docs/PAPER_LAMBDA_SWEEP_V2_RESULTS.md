# Lambda sweep v2: seeds, longer training, and test-trace results

Status: completed 2026-10-25 under the frozen
[v2 protocol](PAPER_LAMBDA_SWEEP_V2_PROTOCOL.md). Machine-readable:
`artifacts/evaluations/paper_lambda_sweep_v2/analysis.json` (development and
test sections), `development/result-*.json`, `test/result.json`. Figure:
`artifacts/figures/paper_lambda_sweep_test_frontier_v2.pdf`.

**Disclosure.** The 36 test traces were already opened once for the three-arm
comparison. Lambda values, seeds, the long-run checkpoint subset and the
selection rule were fixed before this second use, and test checkpoints were
selected automatically from development results; no test outcome influenced
any choice.

## What ran

- Four new 300k runs (lambda 30 and 100 x seeds 1102, 1103) and one
  1M-transition lambda-30 run (seed 1101). Lambda stayed exactly pinned in
  every iteration of every run.
- Development: all checkpoints of the seed runs; iterations 5, 10, 15, 20, 25
  and 30 (final) of the long run.
- Test: eight development-selected checkpoints (lambda 30 x 3 seeds, lambda 30
  long, lambda 100 x 3 seeds, lambda 300), 108 windows each, every tape matched
  to the causal test window. Paired whole-trace bootstrap versus
  `causal-t4-DUP-2`: 2,000 replicates, stratified by density.

## Development summary

| Run | Feasible checkpoints | Selected | Miss d10 / d20 / d30 | Equal-density RF |
|---|---:|---|---|---:|
| lambda 30, s1101 (v1) | 9/10 | i010 | 0.0035 / 0.0034 / 0.0025 | 1.256 |
| lambda 30, s1102 | 8/10 | i010 | 0.0034 / 0.0037 / 0.0027 | 1.292 |
| lambda 30, s1103 | 7/10 | i010 | 0.0031 / 0.0033 / 0.0023 | 1.375 |
| lambda 30, s1101, 1M | 4/6 | i015 | 0.0044 / 0.0049 / 0.0030 | 1.050 |
| lambda 100, s1101 (v1) | 9/10 | i007 | 0.0017 / 0.0025 / 0.0024 | 1.772 |
| lambda 100, s1102 | 4/10 | i007 | 0.0015 / 0.0021 / 0.0019 | 1.885 |
| lambda 100, s1103 | 6/10 | i010 | 0.0018 / 0.0028 / 0.0023 | 1.619 |
| Causal t4-DUP-2 | | | 0.0024 / 0.0033 / 0.0031 | 1.152 |

The long run did not converge to a better policy: after drifting toward the
budget edge (i010-i020), it degraded and violated the budget at density 20
from i025 (0.0056) and at densities 20 and 30 by i030 (0.0063, 0.0051).

## Test results

Each cell is conditional miss / RF reservations per eligible packet.

| Policy | Density 10 | Density 20 | Density 30 | Equal-density RF | Meets 0.005 |
|---|---:|---:|---:|---:|---|
| Causal t4-DUP-2 | 0.00230 / 1.475 | 0.00319 / 1.069 | 0.00309 / 0.864 | 1.136 | Yes |
| PPO lambda ~= 10 (s1101, existing) | 0.00494 / 1.509 | 0.00511 / 0.900 | 0.00368 / 0.609 | 1.006 | No |
| PPO lambda 30, 3-seed mean | 0.00329 / 1.820 | 0.00335 / 1.202 | 0.00248 / 0.855 | 1.292 | Yes (3/3 seeds) |
| PPO lambda 30, 1M (s1101) | 0.00430 / 1.499 | 0.00466 / 0.937 | 0.00314 / 0.675 | 1.037 | Yes (point estimate) |
| PPO lambda 100, 3-seed mean | 0.00153 / 2.444 | 0.00234 / 1.616 | 0.00208 / 1.169 | 1.743 | Yes (3/3 seeds) |
| PPO lambda 300 (s1101) | 0.00065 / 3.302 | 0.00162 / 2.016 | 0.00175 / 1.398 | 2.239 | Yes |

All seven new PPO policies meet the 0.005 budget at every density on test.

Paired 95% whole-trace intervals versus causal (excess miss in units of 1e-3;
positive RF saved means PPO uses less RF):

| Policy | Excess miss d10 | d20 | d30 | RF saved d10 | d20 | d30 | Equal-density RF saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| lambda 30, 3 seeds | 0.77 to 1.21 | 0.04 to 0.28 | **-0.73 to -0.49** | -0.36 to -0.33 | -0.14 to -0.13 | **0.005 to 0.013** | -0.162 to -0.151 |
| lambda 30, 1M | 1.75 to 2.29 | 1.34 to 1.62 | -0.08 to 0.17 | -0.04 to -0.01 | 0.12 to 0.14 | **0.19 to 0.19** | **0.094 to 0.104** |
| lambda 100, 3 seeds | -0.96 to -0.62 | -0.99 to -0.74 | -1.10 to -0.94 | -0.99 to -0.95 | -0.56 to -0.54 | -0.31 to -0.30 | -0.61 to -0.60 |

## Findings

1. **Seeds and test traces confirm v1.** Correctly priced PPO meets the
   budget at every density for every seed, on independent traces as well as
   development traces. The original "PPO cannot meet 0.005" outcome was caused
   by the multiplier staying at about 10.
2. **The comparison depends on density.** At densities 10 and 20 the causal
   rule lies below the PPO frontier (lower miss for equal or less RF). At
   density 30, the lambda-30 seed mean **dominates** the causal rule on test:
   lower miss (0.00248 versus 0.00309, interval entirely negative) and
   slightly less RF (interval entirely positive, though small: 0.005 to
   0.013). The PPO curve lies below the causal point at density 30 in the
   figure.
3. **The 1M run is a budget-matched RF saving, with qualifications.** It meets
   0.005 at every density on test and uses 8.7% fewer equal-density RF
   reservations than causal (95% interval 0.094 to 0.104 per packet, entirely
   positive). The saving comes from densities 20 and 30; at density 10 it uses
   slightly *more* RF. It obtains the saving by running much closer to the
   budget: miss is 1.3-2.3e-3 higher at densities 10 and 20, and its
   density-20 miss has a whole-trace 95% interval of 0.00435-0.00501, so
   about 3% of bootstrap replicates exceed the budget.
4. **The 1M result is one seed, from a run that later degraded.** Its
   checkpoint was chosen by the frozen rule on development traces, but
   training past it made the policy violate the budget. The protocol's claim
   gate requires a seed-mean point; this is a single-seed candidate.

## Interpretation for the paper

The defensible claims are:

- PPO's failure in the three-arm campaign was a penalty-scale artifact; with
  lambda fixed at 30 or 100 it is feasible across seeds and on test traces.
- At low and medium density, a calibrated causal rule reaches a better
  miss/RF trade-off than PPO. At high density (30 vehicles/lane-km), PPO's
  frontier is at least as good and the lambda-30 policies dominate the
  selected causal rule.
- A longer lambda-30 run found a policy that meets the budget with about 9%
  fewer RF reservations, by trading reliability margin for RF at densities 20
  and 30. This is a single-seed, near-boundary result and must be reported as
  such, not as a general PPO advantage.

Not supported: a general claim that PPO beats the causal rule, or that the
1M saving is robust to seed or to further training.

## Limits

- Second use of the test traces (see disclosure).
- One lambda shared across densities; per-density lambda was not tested.
- Long run: one seed, and a checkpoint subset rather than every checkpoint.
- Only `causal-t4-DUP-2` was evaluated on test; the other causal variants
  were evaluated on development only.
- Conditional model-based miss on synthetic traces; trace-level bootstrap
  over 12 traces per density; no field-reliability claim.
