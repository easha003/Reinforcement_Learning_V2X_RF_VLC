# P1 preflight: existing causal backup candidates

Status: preflight completed 2026-10-19; the subsequent P1 sweep and audit are
also complete. See [P1 results](PAPER_CAUSAL_FRONTIER_P1_RESULTS.md). This is **not** a matched
PPO-versus-causal result. The source is the already-frozen
`artifacts/evaluations/causal_reliability_gate/selected-controller.json`,
specifically its `backup_trials` from **training selection replica 002** at
three eight-frame windows per density. PPO T3 numbers came from different,
previously examined validation traces. Comparing their values directly would
mix data splits and produce an invalid resource-saving claim.
Source SHA-256: `cf9a66913401cdc810efbac2015473203478d57493e5a72684dda3d037617ada`.

Each candidate uses the same fitted, calibrated optical-history estimator,
admission threshold `0.001`, and a fixed listed RF/DUP backup. Stale optical
history triggers a real DUP-4 probe, so a row labeled RF-2 or DUP-2 is not an
exclusive two-action policy. All joint sequential rollouts recomputed their
own feedback and RF load. The model and threshold were originally chosen for
the stricter `5e-4` gate, **not** optimized for the proposed `5e-3` budget.

| Backup | Worst-density conditional miss | Mean RF reservations, equal density | Mean normalized cost, equal density | All densities <= `5e-3`? |
| --- | ---: | ---: | ---: | --- |
| RF-1 | 0.013093 | 1.206 | 1.955 | No |
| RF-2 | 0.003777 | 1.456 | 2.206 | Yes, selection only |
| RF-3 | 0.002815 | 1.706 | 2.456 | Yes, selection only |
| RF-4 | 0.002606 | 1.956 | 2.706 | Yes, selection only |
| DUP-1 | 0.013950 | 0.876 | 1.876 | No |
| DUP-2 | 0.003895 | **1.227** | 2.227 | Yes, selection only |
| DUP-3 | 0.002796 | 1.579 | 2.579 | Yes, selection only |
| DUP-4 | 0.002557 | 1.930 | 2.930 | Yes, selection only |

Among these *pre-existing* backup candidates, DUP-2 has the fewest mean RF
reservations while meeting `5e-3` at every density on training selection
windows. RF-2 uses a little more RF but a little less total normalized
activation cost. For `3e-3`, DUP-3 has the fewest RF reservations among the
passing candidates. None of these is a validated frontier point or proof that
PPO is dominated: the estimates may move on development/fresh traces, and a
threshold sweep may improve the causal family further.

The bounded sweep and split contract are declared in
`configs/evaluation/paper_causal_frontier_v1.json`: five admission thresholds,
eight RF/DUP backup actions (40 causal rules), and nine fixed-action baselines.
The declaration forbids test use and automatic PPO training. All 49 policies
were subsequently evaluated on train-002 selection windows and audited.

`scripts/run_paper_causal_frontier.py` now implements the training-selection
stage, with per-window provenance/cache checks and a no-simulation preflight.
The preflight found all three train-002 traces and the frozen estimator. A
one/two-frame rollout smoke check reconciled the observer risk with the
authoritative simulator for causal and fixed policies. The first frame of each
independent window uses the common DUP-4 history initialization; subsequent
frames apply the named policy. The full 49-policy training-selection sweep
completed on 2026-10-19. Progress and the frozen selection are in
`artifacts/evaluations/paper_causal_frontier_v1/`.

```sh
PYTHONPATH=src ../.venv/bin/python scripts/run_paper_causal_frontier.py
PYTHONPATH=src ../.venv/bin/python scripts/run_paper_causal_frontier.py --run-selection
```

P1 is closed. The next step is to compare the five frozen finalists with PPO
on the **same** previously examined development frames and random tapes.
Do not touch the unopened test split or restart PPO for this preflight.

Reproduce this inventory without a simulation:

```sh
jq -r '.backup_trials[] |
  [.spec.backup, ([.densities[].mean_miss]|max),
   ([.densities[].mean_rf_attempts]|add/3),
   ([.densities[].mean_cost]|add/3)] | @tsv'
  artifacts/evaluations/causal_reliability_gate/selected-controller.json
```
