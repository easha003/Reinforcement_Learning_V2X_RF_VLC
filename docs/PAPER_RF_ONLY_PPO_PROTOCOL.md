# Paper RF-only PPO: retraining under the paper's main resource metric

Status: frozen 2026-10-26 before any training or evaluation in this branch.
Branch `rf-only-ppo`, started from `f9d93fc` (paper campaign commit).

## Why this experiment exists

The paper's main resource metric is **RF reservations per eligible packet**
(option C with A as the main metric, decided 2026-10-26). RF reservations
are the shared, contended sidelink resource that Part I's pool constraint
describes. VLC uses no pooled spectrum, and its real limit — finite optical
endpoint service — already appears as missed packets in the simulator.

Every earlier paper PPO run trained with `cost.vlc_activation = 1.0`, so its
reward charged one unit per VLC activation, the same as one RF attempt.
Policies and the calibrated rule were nevertheless selected and compared on
RF reservations alone. Re-scoring the existing evaluation windows showed that
the PPO-versus-rule verdict depends on that price (see the Part II record of
2026-10-26). This experiment removes the mismatch: PPO is retrained with a
reward that matches the main metric, and is selected and compared on it.

## The single change

`cost.vlc_activation` changes from `1.0` to `0.01` for the `primary-serial-v1`
optical profile. The configuration model requires a positive value; `0.01`
only breaks exact ties between DUP-k and RF-k. The optical-execution validator
admits exactly these two prices for this profile (1.0 keeps the frozen v1
contract for all earlier runs).

Everything else equals the frozen three-arm unguided campaign configuration
(`campaign_config(root, arm="unguided", seed)`): physical profile, 300 B /
10 ms service, densities 10/20/30, the nine training traces, network
architecture, PPO hyperparameters, curriculum, and the 300,000-transition
budget. The density multipliers are pinned as in the lambda sweeps
(`initial_value = maximum = lambda`, dual learning rate `1e-12`). No teacher
guidance.

## Runs

| Run | Lambda | Policy seed |
|---|---:|---:|
| lambda30-seed1101 | 30 | 1101 |
| lambda30-seed1102 | 30 | 1102 |
| lambda30-seed1103 | 30 | 1103 |
| lambda100-seed1101 | 100 | 1101 |
| lambda100-seed1102 | 100 | 1102 |
| lambda100-seed1103 | 100 | 1103 |

The smoke check uses `lambda30-seed1101` with the frozen smoke settings
(2,048 rollout packets, three frames per trace, one iteration) and must show
the multipliers unchanged and a hash-verified checkpoint restore.

## Development evaluation and selection

Every checkpoint of every run is evaluated on the 12 development traces
(validation replicates 0, 101, 102, 103 per density) at window starts
0 / 4492 / 8984 with 8 frames each, deterministic masked-argmax actions,
evaluation policy seed 1001, and the training-fitted frozen normalization.
Each window's matched random-tape fingerprint must equal the
`causal-t4-DUP-2` development window of the three-arm reference. Each policy
keeps its own sequential feedback.

Checkpoint selection per run is unchanged (`select_checkpoint`): the lowest
equal-density mean RF reservations among checkpoints whose conditional miss is
at most `5e-3` at every density; if none qualifies, the smallest maximum
relative excess (reported as infeasible).

## Development analysis

The analysis reports, descriptively and on development traces only:

- per run: selection, feasible-checkpoint count, per-density miss and RF;
- per lambda: seed means of the selected checkpoints;
- the calibrated rule family (`causal-t3-DUP-4`, `causal-t4-DUP-2`,
  `causal-t4-DUP-3`, `causal-t4-RF-2`, `causal-t4-RF-3`) and the existing
  price-1 PPO selections (lambda sweeps v1/v2) on the same windows;
- resource cost at VLC prices 0, 0.3, 0.5 and 1 for every policy, recomputed
  from recorded action counts (sensitivity only; RF reservations remain the
  main metric).

## What this stage does not do

It opens no test trace. The final comparison will use a freshly generated,
never-examined test set and a roster declared in a separate frozen protocol
**before** any of its outcomes are opened. Development results from this stage
may inform that roster; test outcomes may not inform anything here.

## Compute and monitoring

Two lanes run in parallel after the smoke check (lambda 30 and lambda 100),
each training its three seeds and then evaluating them. Expected wall time is
about 12 hours on the Apple M2 (about 40 minutes per training run and about
3 hours per run of development evaluation). The job is checked hourly.
