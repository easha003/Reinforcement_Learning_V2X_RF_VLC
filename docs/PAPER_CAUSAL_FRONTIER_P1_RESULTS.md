# P1 closure: training-selection causal frontier

Status: completed and audited, 2026-10-19. This is **selection-only** evidence,
not a matched PPO comparison or independent validation. The source is
`artifacts/evaluations/paper_causal_frontier_v1/selection.json` (SHA-256
`0c238eeb9c903d581a69a3c8980407d4a017ce0b7533d8b8535a20e767f50f19`).

The 40 threshold-by-backup causal rules and nine fixed actions all completed.
The read-only audit reproduced the aggregates and selection frontier from 441
policy-owned windows (49 policies × three densities × three window starts),
verified all nine matched packet tapes, and matched the frozen declaration,
trace-manifest hashes, and estimator provenance. No validation or test trace
was opened by P1, and no PPO training began. Audit artifact:
`artifacts/evaluations/paper_causal_frontier_v1/p1_audit.json`.

| Exploratory budget | All-density feasible policies on train-002 | Minimum-RF representative | Worst-density miss | Equal-density RF reservations/packet |
| --- | ---: | --- | ---: | ---: |
| `3e-3` | 16 | `causal-t4-DUP-3` | 0.002740 | 1.466112 |
| `5e-3` | 24 | `causal-t4-DUP-2` | 0.003569 | 1.152165 |
| `1e-2` | 24 | `causal-t4-DUP-2` | 0.003569 | 1.152165 |

At `5e-3`, the selected rule's per-density conditional miss was 0.002658,
0.003569, and 0.003517 at densities 10, 20, and 30, respectively. These
values are from **one training-selection trace per density**. They must not be
compared numerically with T3 PPO's separate development traces.

The union of predeclared shortlists for the three budgets freezes five P2
causal candidates: `causal-t4-DUP-3`, `causal-t3-DUP-4`, `causal-t4-RF-3`,
`causal-t4-DUP-2`, and `causal-t4-RF-2`. P2 may evaluate these candidates and
the already-frozen PPO checkpoints on the same previously examined validation
traces, with policy-owned sequential feedback. It must not start training or
open the independent test split.

Reproduce the audit without rerunning simulation:

```sh
PYTHONPATH=src ../.venv/bin/python scripts/audit_paper_causal_frontier.py
```
