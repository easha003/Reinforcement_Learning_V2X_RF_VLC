# Phase 8 exploratory PPO profile and smoke gate

Date: 2026-10-15

Status: pre-run gate passed; full seed-1001 exploratory training authorized

## Claim boundary

The scientific service contract remains 300 bytes, 10 ms, and deadline-miss
probability at most `1e-4`. The completed joint characterization established
that the nominal selected cell is not feasible at that target: its worst
density realizable candidate mean is `1.303173e-2`, or 130.32 times the exact
budget. The training run therefore studies policy behavior and distance to the
realizable joint oracle. It must not be reported as satisfying `1e-4`.

The training curriculum is separately and explicitly labeled exploratory:

```text
5e-2 -> 3e-2 -> 2e-2
```

The final `2e-2` budget is the smallest simple round value above the nominal
joint-oracle floor. Dual variables start at 10, retaining the intervention that
corrected the first seed-1001 run's RF-1/VLC collapse.

## Frozen configuration

- 300-byte payload, 100-ms generation period, 10-ms deadline
- exact scientific miss budget `1e-4`
- 2.0-ms QPSK RF attempts, at most four attempts per action
- four complete 10-MHz, 24-RB carrier resources per slot
- nominal sensing band (`0.85` analytical sensing reliability)
- independent ideal, integrated zero-loss, two-branch MRC
- unchanged wide 60-degree VLC receiver
- pair-local 200-m RF contention and endpoint-specific half duplex
- canonical nine-action policy space and `DUP-4` no-observation fallback
- causal 37-column actor and centralized 78-column critic contracts unchanged
- test split closed

The selected MRC model is an optimistic sensitivity assumption, not a
hardware-primary claim.

The frozen configuration hash is:

```text
f654d1e573d905b369aeaf8e3a127fc77be0112d440d820b57a661f07bd39513
```

The exact layer list is exposed by `exploratory_ppo_config_layers`, and
`scripts/run_exploratory_ppo_training.py` validates every frozen field plus the
completed exploratory-authorization artifact before it opens a training trace.

## Configuration equivalence and regression gates

- 53 targeted configuration, validation, and authoritative-rollout tests pass.
- A compact rollout proves that configuration-driven nominal sensing,
  four-carrier capacity, and ideal MRC exactly match the former explicit
  evaluation overrides.
- Historical headline hashes remain exactly
  `69254a26b691629163f9a404777d0e0d0188867caff2f964c52b647f430e8531`
  and `46fecd53689db6f2c9aa21b4314da610b0caa7e47444a4a9b01f5ba4a3b1cb29`
  for the run and policy-environment scopes, respectively.
- 25 hash tests pass, including proof that non-default RF controls remain
  hash-bearing.
- All 74 tests in the provenance/frontier files affected by the schema change
  pass.
- Ruff passes for all changed files; strict Mypy passes for the eight changed
  source files when its cache is placed in a writable temporary directory.

## Bounded smoke result

Command:

```bash
.venv/bin/python scripts/run_exploratory_ppo_training.py \
  --project-root . \
  --output artifacts/logs/phase8-exploratory-10ms-smoke-seed1001 \
  --policy-seed 1001 \
  --max-iterations 1 \
  --rollout-packets 4096 \
  --max-frames-per-trace 3
```

The smoke run completed one balanced three-density PPO iteration:

| Quantity | Result |
|---|---:|
| Environment transitions | 10,205 |
| Rollout transitions | 6,824 |
| PPO learning rows | 5,342 |
| Episodes completed | 60 |
| Optimizer steps | 60 |
| Entropy | 2.162532 |
| Approximate KL | 0.015711 |
| Clip fraction | 0.184407 |

| Density | Conditional miss estimate | Stage-0 budget | Dual before -> after |
|---:|---:|---:|---:|
| 10 | `6.288163e-2` | `5e-2` | `10 -> 10.000644` |
| 20 | `5.835164e-2` | `5e-2` | `10 -> 10.000418` |
| 30 | `5.754382e-2` | `5e-2` | `10 -> 10.000377` |

All nine actions appeared in the rollout. The large `DUP-4` count includes the
declared no-observation fallback rows and is not evidence of a converged policy.
These are untrained first-iteration diagnostics, not reliability results.

The checkpoint is 365,436 bytes with SHA-256:

```text
892ecb55fa0fae5cb9de09602a6404d0218f6c714040c15705c6626f144fee43
```

Independent restoration verified the configuration hash, policy seed,
counters, normalization, duals, optimizers, and the named NumPy/Torch random
generators.

## Full-run rule

The full seed-1001 run starts from transition zero in a new directory. It does
not resume the smoke checkpoint because the smoke used a shortened rollout
target and fixed three-frame development windows. The full trainer uses the
frozen 32,768-packet rollout target and adaptive trace windows.

```bash
.venv/bin/python scripts/run_exploratory_ppo_training.py \
  --project-root . \
  --output artifacts/logs/phase8-exploratory-10ms-full-seed1001 \
  --policy-seed 1001
```

During the heavy CPU run, Codex checks progress at one-hour intervals unless
the user changes that interval. The test split remains closed.
