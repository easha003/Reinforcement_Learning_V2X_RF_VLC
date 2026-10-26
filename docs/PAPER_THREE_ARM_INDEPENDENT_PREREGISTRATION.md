# Independent evaluation: pre-test freeze and heuristic amendment

Status: **design, checkpoint identities, and evaluator code frozen before
independent outcomes**, 2026-10-22. No independent test outcome has been
opened, and this document does **not** authorize launching the test. The
machine-readable declaration is
[`paper_three_arm_independent_v1.json`](../configs/evaluation/paper_three_arm_independent_v1.json).
It binds the ten selected PPO checkpoint names and full SHA-256 hashes to the
audited development manifest/result, the frozen `causal-t4-DUP-2` estimator,
and the subsequently added simple `geometry-vlc-rf2` heuristic declaration,
implementation, and development artifacts.
The [development audit](PAPER_THREE_ARM_DEVELOPMENT_RESULTS.md) found zero
all-density-feasible PPO checkpoints, but that fact does not change selection.

## Why 12 traces per density

The existing three `test-000..002` traces per density would provide only very
coarse trace-level uncertainty. From the **four examined development traces**
per density, the largest sample standard deviation of conditional miss among
the ten selected individual PPO policies is approximately `0.001362`
(density 10). A nominal two-sided Student-t half-width is about `0.00338`
with three traces (`t_0.975,2 = 4.303`) versus `0.00087` with twelve
(`t_0.975,11 = 2.201`). These values are **planning heuristics**, not a
power calculation or promised test precision: four synthetic development
traces may understate distributional variation. The other arm-level and
paired development standard deviations are recorded by
`scripts/plan_paper_three_arm_test.py` and are smaller than the worst
individual-seed value.

Accordingly, the one-time independent set is fixed at **12 traces at each of
densities 10, 20, and 30**: existing `test-000..002` plus new independent
`test-003..011`. Each trace contributes the same predeclared three eight-frame
windows beginning at `0`, `4492`, and `8984`. Trace identity, not frame or
packet, is the uncertainty unit. The new IDs must be generated with the same
Manhattan mobility/physical configuration, with only the test split roster
extended for generation; their full trace IDs determine distinct mobility
seeds. Before any outcome, the implementation must verify existing/new trace
metadata and physical compatibility, then stop on any mismatch. It must not
silently drop or replace a difficult trace.

The 101-policy development screen took about 33.4 hours for 3,636
policy-windows. Evaluating the frozen 12 policies on 36 traces × three windows
is 1,296 policy-windows, suggesting roughly **12 CPU hours for evaluation**
at the prior rate, plus time to generate the 27 new mobility traces. Existing
test-trace size suggests roughly **8 GiB** of additional trace storage; this
must be checked again before generation. These are planning estimates, not
runtime guarantees. If the prespecified set cannot be produced, stop and
document the infrastructure reason *before* any test outcome; do not shrink
the sample after viewing results.

## Frozen analysis and claim boundary

- Evaluate the unchanged simple geometry heuristic, calibrated causal rule,
  and all **ten** development-selected PPO checkpoints. No test-best
  checkpoint, seed exclusion, new training, budget change, heuristic retuning,
  or causal retuning is permitted.
- Use the same 300-byte/10-ms primary-VLC profile, pair-local RF contention,
  endpoint half-duplex, finite optical service, and matched frame/random tapes
  as development. Let each policy own its sequential feedback and recompute
  joint load. Do not replay another policy's outcomes.
- At each density, report conditional and sampled deadline miss, sampled miss
  counts, RF reservations per eligible packet, normalized activation cost,
  action counts, VLC-only fraction, and optical-service denials for causal and
  every PPO seed. Also report five-seed mean/range for each arm and the
  density-20 optical-backup/history diagnostics specified in the protocol.
- Check the `0.005` conditional-miss budget **separately at all three
  densities** for each seed and for each arm's five-seed mean. Values above it
  are failures, even if close. A mean cannot hide a failing individual seed.
- Resample whole independent traces, stratified by density, with **the same
  sampled trace IDs across policies and seeds** for 2,000 paired bootstrap
  replicates. Report trace-level 95% intervals as exploratory uncertainty and
  show between-seed variation separately. Do not bootstrap packets as
  independent observations or interpret a narrow conditional-risk interval as
  real-world reliability certification.
- A positive *arm-level* matched-budget PPO saving against the simple
  heuristic requires **both** that heuristic and the PPO five-seed mean to
  meet `0.005` at every density, at least four of five individual PPO seeds to
  meet it at every density, lower equal-density mean RF reservations than the
  heuristic on the same test traces, and a positive lower bound for that RF
  saving in the paired whole-trace 95% bootstrap interval. The same
  reliability–RF comparisons against the calibrated causal rule must be shown
  separately. Beating only the weak heuristic must not be presented as beating
  the strongest non-RL controller studied. Disclose any density where RF use
  or miss worsens. This is a conservative exploratory claim gate, not proof
  of a universal system constraint.

The existing development finding—PPO saving RF only while missing the
budget—must not be relabeled a constrained PPO win on test. If the
independent evaluation confirms no PPO advantage, report the negative result
and reconsider manuscript novelty; do not tune on the test set. Any RF-only
ablation remains a separately designed experiment and is not smuggled into
this frozen comparison.

The [heuristic development audit](PAPER_GEOMETRY_HEURISTIC_DEVELOPMENT_RESULTS.md)
found conditional misses of `0.007201 / 0.018195 / 0.020159` at densities
10 / 20 / 30; its RF reservations were also **higher** than the calibrated
causal controller at every density. The heuristic is therefore a useful
low-supervision comparator but is not an already feasible budget baseline.
This result was known before the independent test; it cannot be concealed or
used to relax the claim gate.

## Evaluator freeze and launch gate

The [resumable evaluator](../scripts/run_paper_three_arm_independent.py) and
[predeclared analysis](../scripts/analyze_paper_three_arm_independent.py) are
implemented. The declaration freezes their execution-code/configuration tree
fingerprint as
the `execution_code_sha256` value in the machine-readable declaration.
The evaluator refuses code drift, verifies the selected checkpoints and trace
metadata, binds the one-time output manifest, checks paired random tapes, and
refuses to reopen a completed result. Generation and test evaluation require
**different explicit CLI flags**; neither runs from preflight. The analysis
recomputes every aggregate from cached windows and uses stratified, paired
whole-trace bootstrap draws with frozen seed `20261022`.

Metadata-only preflight passed on 2026-10-22: all **nine existing** test trace
manifests and archived configurations have the expected identity, mobility
seed, and current `mobility_trace` replay-scope hash
`aeb6b7044383abcfc0a64dc0d7f3fae158dbb5df4373ebab646ee164bee74923`.
The **27 new** trace IDs are absent, as expected. Their absence blocks the
evaluation command. No mobility rows, communication outcomes, or test windows
were read or generated by preflight. The old trace manifests' broader legacy
mobility digest differs from the modern profile; the archived configs agree
under the replay-specific scope enforced by the simulator.

The next operational step is to generate only test-003..011 at each density,
subject to an explicit authorization, disk recheck, and metadata/validation
gate. After all 36 identities exist and are validated, the one-time test run
needs a separate explicit authorization. Preserve the project's one-hour
status interval during that later heavy run. A failed or partial run may
resume only against the same frozen manifest; an already completed result
cannot be rerun for a more favorable policy selection.

### Pre-outcome implementation amendment, 2026-10-22

The previous execution fingerprint was
`cc91eedc44fecd156ee4bfd3433cd2ba07eac1d777b12ffa605676addeefc7cb`.
During metadata-only trace preparation, review found that the reused frozen
PPO wrapper admitted `validation` frames only; the independent evaluator
will supply `test` frames. The wrapper now has an explicit evaluation-split
parameter: its old T3 default remains `validation`, while only this
independent evaluator passes `test`. Training frames and oracle channel truth
remain rejected. A regression test covers these cases. The selected policies,
checkpoint hashes, trace roster, metrics, comparison rule, and bootstrap
remain unchanged. No test communication outcome was opened before this
correction and fingerprint refresh.

### Pre-outcome heuristic amendment, 2026-10-22

After the original three-controller freeze, a simple causal-observation-only
heuristic was requested as an additional baseline. Its rule was frozen before
its complete development rollout, while the prior PPO and causal development
results were already known. Its full matched development result was then
audited and revealed all-density budget infeasibility. **Before opening any
independent communication outcome**, the independent roster was amended from
11 to 12 policies to include this unchanged heuristic on the same 36 trace
IDs and windows. The ten PPO checkpoints, strong causal rule, `0.005` budget,
trace-roster identities, uncertainty unit, and no-test-selection rule remain
unchanged. The declaration separately hashes the heuristic rule, code, and
development manifest/result/analysis, and the evaluator's execution-code
fingerprint was refreshed before any independent outcome. No heuristic
threshold or fallback was selected from the full heuristic rollout.

Verify the frozen identities without reading a test trace:

```sh
PYTHONPATH=src:scripts ../.venv/bin/python scripts/verify_paper_three_arm_test_freeze.py
PYTHONPATH=src:scripts ../.venv/bin/python scripts/plan_paper_three_arm_test.py
PYTHONPATH=src:scripts ../.venv/bin/python scripts/run_paper_three_arm_independent.py preflight
```
