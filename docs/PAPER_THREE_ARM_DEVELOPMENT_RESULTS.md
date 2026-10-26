# Three-arm paper campaign: development audit and five-seed results

Status: completed development analysis, 2026-10-22. **Not an independent-test
result.** The test split was not opened. The frozen protocol is
[PAPER_THREE_ARM_PROTOCOL.md](PAPER_THREE_ARM_PROTOCOL.md); the source results
are `artifacts/evaluations/paper_three_arm_development_v1/result.json`.

## Completion and provenance

All ten fresh PPO runs (guided and unguided, seeds 1101–1105) ended normally at
295,620 transitions each. The balanced-rollout stopping rule prevented another
complete round within the 300,000-transition cap; these are completed
fixed-budget runs, **not evidence of convergence**. The development-evaluation
supervisor finished with exit code 0 on 2026-10-22 at 21:40 EDT.

The read-only audit in `scripts/analyze_paper_three_arm_development.py`
revalidated training-summary and checkpoint hashes, the frozen manifest and
development-trace hashes, all 101 policy identities, all 3,636 policy-owned
windows, 36 matched trace/window random-tape fingerprints, frame and action
coverage, all saved aggregates, and the predeclared checkpoint choices. No
independent test trace appears in the evaluated window roster. The 101 policies
are the frozen causal comparator plus ten checkpoints for each of ten PPO runs.
Each policy has its own sequential feedback and recomputed population load;
matched random tapes do not force the same contention outcomes.

## Frozen checkpoint-selection outcome

The primary exploratory budget is conditional deadline-miss probability
**<= 0.005 at each density**, not an equal-density mean criterion. For each
PPO run, the predeclared rule chooses the lowest-RF checkpoint among those
meeting all densities; if none qualifies, it chooses the checkpoint with the
smallest maximum relative miss-budget excess. The fallback selection is still
**infeasible**. All 100 PPO checkpoints were screened; zero qualify at all
three densities. The causal rule qualifies.

Conditional miss entries below are in units of `10^-3`. RF is the
equal-density mean **reserved attempts per eligible packet**, not RF successes
or the packet-weighted mean. The causal comparator is not retrained across PPO
seeds.

| Controller / seed | Selected checkpoint | Miss d10 | Miss d20 | Miss d30 | RF | All-density <= 5e-3? |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Causal | `causal-t4-DUP-2` | 2.354 | 3.288 | 3.148 | 1.152 | Yes |
| Guided 1101 | i009 | 4.853 | 5.061 | 3.612 | 1.032 | No |
| Unguided 1101 | i010 | 5.027 | 5.102 | 3.540 | 1.019 | No |
| Guided 1102 | i005 | 16.250 | 8.320 | 5.488 | 0.874 | No |
| Unguided 1102 | i005 | 17.115 | 8.630 | 5.667 | 0.860 | No |
| Guided 1103 | i010 | 6.110 | 5.929 | 4.063 | 1.056 | No |
| Unguided 1103 | i010 | 6.501 | 6.190 | 4.298 | 1.046 | No |
| Guided 1104 | i010 | 6.109 | 7.040 | 5.098 | 1.022 | No |
| Unguided 1104 | i009 | 6.194 | 6.947 | 5.092 | 1.028 | No |
| Guided 1105 | i010 | 4.710 | 6.045 | 4.364 | 1.044 | No |
| Unguided 1105 | i010 | 4.614 | 6.329 | 4.708 | 1.029 | No |

Across the five selected checkpoints per arm, the **descriptive** seed means
are:

| Arm | Mean miss d10 | Mean miss d20 | Mean miss d30 | Mean equal-density RF | Feasible seeds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Guided | 0.007606 | 0.006479 | 0.004525 | 1.005645 | 0/5 |
| Unguided | 0.007890 | 0.006640 | 0.004661 | 0.996224 | 0/5 |

Guidance produces a slightly lower five-seed mean miss at all three densities,
but also a slightly higher mean RF reservation rate. Seed 1102 is a prominent
high-miss case in **both** arms, so a mean alone hides important run-to-run
variation. At seed 1104, guidance does not reduce density-20 or density-30
miss. Neither the small mean difference nor the near miss at seed 1101
establishes a reliable guided-PPO advantage. Five training seeds sharing four
examined validation traces per density are not independent field replications.

Both PPO arms have lower mean RF reservations than the causal comparator, but
at a higher miss probability. It would be incorrect to report those RF
differences as **matched-reliability savings** at `5e-3`. The defensible
development statement is that, under these trained policies and this frozen
evaluation, the tuned causal rule meets the exploratory budget while neither
PPO arm does. This does not establish that PPO is intrinsically incapable, or
that the simulator achieves a real-world reliability guarantee.

## Next gate before independent evaluation

Do not choose a visually favorable PPO seed, change the budget, or retune the
causal rule. The ten selected checkpoint identities/hashes, independent trace
count, and analysis gate are now fixed in the
[pre-test preregistration](PAPER_THREE_ARM_INDEPENDENT_PREREGISTRATION.md).
The remaining launch gate is an implemented, tested, and frozen evaluator with
metadata-only preflight; **no independent outcome has been opened**. Then
evaluate once with paired mobility/random tapes and policy-owned feedback,
report all five seeds and the full per-density miss/RF table, and bootstrap
whole traces rather than packets. A negative independent result remains
reportable; it must not trigger test-driven tuning.

Reproduce this read-only audit from the worktree root:

```sh
PYTHONPATH=src:scripts ../.venv/bin/python scripts/analyze_paper_three_arm_development.py
```
