# Causal teacher PPO real-trace smoke

Status: **PASS** for the integration gate only. This is not a reliability or
convergence result and does not decide whether the method merits a full run.

The frozen `primary-serial-v1`, 300-byte/10-ms, three-density pilot profile was
used with only the declared training traces. Guided and unguided PPO each ran
one fresh optimizer iteration under policy seed 1001 in separate output roots.
Neither used the paused roof-profile checkpoint.

| Check | Guided | Unguided |
|---|---:|---:|
| Environment transitions | 4,446 | 4,446 |
| Learning rows | 1,482 | 1,482 |
| PPO minibatch updates | 20 | 20 |
| Actor loss after update objective assembly | 3.033700 | 2.935193 |
| Reward critic loss | 7.161902 | 7.161902 |
| Cost critic loss | 0.013696 | 0.013696 |

The three segment-level matched packet-tape fingerprints agree exactly
between guided and unguided runs. Their pre-update action counts also agree;
all nine actions were sampled. The guided auxiliary weight for this update was
`0.048518`, derived from the **end** transition count. Its actor loss differs
because the training-only optical label loss was added; the critic losses are
identical. Both checkpoints restored with their own pilot configuration and
the same 4,446-transition counter.

The training-window conditional miss estimates (`0.01934`, `0.02356`,
`0.02829` at densities 10/20/30) are pre-learning smoke measurements on only
three frames per density. They are not held-out results and are not compared
with the full-window causal reliability gate.

Machine-readable input/code/trace hashes and checkpoint SHA-256 values are in
`artifacts/evaluations/causal_teacher_pilot/smoke.json`. The smoke output roots
are `artifacts/logs/causal-teacher-ppo-smoke-{guided,unguided}-seed1001/`.
No test trace was opened, and no 300,000-transition pilot had begun when this
report was written.
