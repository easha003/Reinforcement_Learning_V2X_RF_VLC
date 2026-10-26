# Paper experiment status

## Current status — 2026-10-24 (EDT)

The frozen independent simulation is **complete**: all 12 policies and
1,296/1,296 policy-windows finished. The
[test result](../artifacts/evaluations/paper_three_arm_independent_v1/result.json)
and saved [predeclared audit](../artifacts/evaluations/paper_three_arm_independent_v1/analysis.json)
are available. The audit verified provenance, all cached windows, matched
exogenous random tapes, policy-owned feedback, per-density aggregates, and
paired whole-trace intervals. The
[independent results report](PAPER_THREE_ARM_INDEPENDENT_RESULTS.md)
records the full comparison: the calibrated causal rule meets 0.005 at all
densities, but neither PPO five-seed mean nor the simple heuristic does.
One guided seed passes the three-density point-estimate screen; this does not
pass the predeclared arm-level claim gate. No further training or trace
generation is needed for this frozen experiment.

The vector [trade-off figure](../artifacts/figures/paper_independent_frontier_v1.pdf),
[paired-effect figure](../artifacts/figures/paper_independent_paired_effects_v1.pdf),
and [action-mix figure](../artifacts/figures/paper_independent_density20_actions_v1.pdf)
are generated. The [IEEEtran draft](../paper/draft.tex) now uses independent
numbers and states the negative matched-budget conclusion. It builds as a
five-page working PDF, not a submission-ready paper. Remaining work is
advisor review of claims and overlap, conference selection/author-kit checks,
and normal manuscript polish. A fair RF-only ablation or renewed PPO effort
would be a **new experiment**, not an incomplete part of this frozen test.

## Historical pre-test status — 2026-10-22 (EDT)

The simple `geometry-vlc-rf2` heuristic completed its 36-window matched **development** evaluation. Its result was audited against the 36 matched windows of the strong causal controller and ten frozen PPO checkpoints. The [result report](PAPER_GEOMETRY_HEURISTIC_DEVELOPMENT_RESULTS.md), [machine-readable audit](../artifacts/evaluations/paper_geometry_development_v1/analysis.json), and [development figure](../artifacts/figures/paper_geometry_development_v1.pdf) are complete. The heuristic fails the `0.005` conditional-miss budget at densities 10, 20, and 30, and is dominated by the calibrated causal controller on both miss and RF reservations. It must remain a disclosed low-supervision baseline, not be retuned on these results.

The independent comparison is **frozen but has not opened test communication outcomes**. The [pre-test declaration](../configs/evaluation/paper_three_arm_independent_v1.json) binds the heuristic declaration/code/development hashes, calibrated causal estimator, ten PPO checkpoint hashes, 36 test mobility identities, 8-frame windows at starts 0/4492/8984, policy seed 1001, `0.005` budget, paired whole-trace bootstrap, and execution-code fingerprint. The test roster is 12 policies × 36 traces × 3 windows = **1,296 policy-windows**. The frozen evaluator constructs all 12 policies successfully; a validation-frame smoke check of its independent observer reconciles packet risks and records its diagnostic fields. Unit tests (12) and Ruff pass. Metadata-only preflight passes and reports `test_outcomes_opened: false`.

Mobility-only generation of the 27 new test traces was already running when the heuristic was added. At the last metadata preflight, 18 of 36 total test trace identities were present (the nine historical test traces plus nine new density-10 traces); 18 new density-20/30 identities remained. The generation process must exit successfully and all 36 identities must pass metadata/artifact validation **before** the one-time test starts. Trace generation is not communication evaluation.

Next sequence, without policy or budget changes:

1. Check mobility generation at the agreed one-hour interval. Confirm its exit code is zero; do not infer success merely from a directory existing.
2. Run metadata-only `PYTHONPATH=src:scripts ../.venv/bin/python scripts/run_paper_three_arm_independent.py preflight`; require zero missing traces and `test_outcomes_opened: false`.
3. Launch the separately flagged one-time/resumable independent evaluation with `PYTHONPATH=src:scripts ../.venv/bin/python scripts/run_paper_three_arm_independent.py run --authorize-test`. It verifies every trace artifact before the first outcome and refuses code, identity, or policy drift. The user authorized completing the full experiment; monitor this heavy CPU run at one-hour intervals.
4. After `result.json` exists, run `PYTHONPATH=src:scripts ../.venv/bin/python scripts/analyze_paper_three_arm_independent.py`. This recomputes all policy/density aggregates from cached windows and writes `analysis.json`, with paired whole-trace intervals and the prespecified claim gates. Then run `PYTHONPATH=src:scripts ../.venv/bin/python scripts/plot_paper_independent.py` for the frozen twelve-policy miss–RF figure. Produce the independent-test table and an evidence-bounded results narrative. Do not choose a test-best checkpoint, revise the heuristic, or conceal a failed budget.

The earlier three-controller plan remains historically documented. The pre-outcome heuristic amendment did not change the already selected PPO checkpoints, calibrated causal controller, physical profile, or test trace roster. The independent result will be a synthetic-simulation confirmation, not a real-world reliability certification.

Do not edit `src/hybrid_v2x_rl`, the evaluator/analysis scripts named in `SCRIPT_DEPENDENCIES`, or configurations while the one-time test runs: the preregistration fingerprints those inputs, and a drift would prevent a safe resume against its manifest. Figure/report prose can be completed after the immutable result exists.
