# Lambda sweep v2: seeds, longer training, and test-trace confirmation

Status: frozen before any v2 training or evaluation, 2026-10-24. This extends
the completed [v1 sweep](PAPER_LAMBDA_SWEEP_RESULTS.md) without changing it.
The configuration, lambda pinning, action space, observations, traces and
selection rule are exactly those of v1 (`sweep_config` with a different seed
or transition cap); nothing is retuned on v1 or v2 outcomes.

## Questions

1. **Seed robustness.** Do the v1 lambda-30 and lambda-100 results hold for
   other training seeds?
2. **Training length.** RF use was still falling at the 300,000-transition
   cap for lambda 30. Does a longer run move PPO's cheap end past the causal
   rule?
3. **Independent traces.** Does the development-trace frontier ordering hold
   on the 36 test traces?

## Runs

| Run | Lambda | Seed | Transition cap | Checkpoints evaluated on development |
|---|---:|---:|---:|---|
| seed replication | 30 | 1102, 1103 | 300,000 | all |
| seed replication | 100 | 1102, 1103 | 300,000 | all |
| long run | 30 | 1101 | 1,000,000 | iterations 5, 10, 15, 20, 25, 30 and the final |

The long run's evaluated subset is fixed here to bound compute (about 34
checkpoints would otherwise be screened). Its selection rule applies to that
subset only. A one-iteration smoke of the long-run configuration, with a
hash-verified restore, precedes training. Lambda stays pinned (learning rate
`1e-12`, maximum equal to lambda); any drift aborts.

Development evaluation is identical to v1: the 12 previously examined
validation traces, three eight-frame windows each, policy seed 1001,
policy-owned feedback, and every tape matched to the reference causal window.

## Test-trace evaluation

The test roster is fixed by rule, not by inspection. For each of the eight
runs below, the checkpoint chosen by the frozen three-arm selection rule on
development traces is evaluated once:

- lambda 30: seeds 1101, 1102, 1103 (300k), and the 1M long run
- lambda 100: seeds 1101, 1102, 1103
- lambda 300: seed 1101

Selection is computed automatically by the job from development results
before any test window is generated. No test-best checkpoint, seed exclusion,
lambda change or causal retuning is allowed.

The test set is the same 36 traces as the three-arm independent test (12 per
density, three windows each at starts 0/4492/8984, eight frames, policy seed
1001). **Disclosure:** these traces were already opened once for the
three-arm comparison. The lambda grid, seeds and selection rule were fixed on
development traces, so no test-driven choice enters, but this is a
second use of the test set and must be reported as such. The causal,
heuristic and lambda ~= 10 PPO test windows are reused read-only; every new
window's tape fingerprint must equal the causal window's.

## Reporting

- Per run and per density: conditional and sampled miss, RF reservations per
  eligible packet, action counts, 0.005 all-density screen.
- Per lambda: seed mean and range (lambda 30 and 100), reported separately for
  the 300k seeds and the long run.
- Paired whole-trace bootstrap versus `causal-t4-DUP-2` on test (2,000
  replicates, stratified by density, same trace draws for every policy):
  PPO-minus-causal miss and causal-minus-PPO RF, per density and
  equal-density.
- A test-trace frontier figure in the v1 style.

A positive PPO claim needs a lambda whose seed-mean point meets 0.005 at every
density on test with fewer equal-density RF reservations than causal and a
positive lower bound on that saving. Otherwise the conclusion remains that
PPO's frontier does not beat the causal rule. These are conditional
model-based miss probabilities on synthetic traces, not field reliability.
