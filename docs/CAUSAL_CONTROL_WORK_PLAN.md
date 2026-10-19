# Causal optical admission and RF backup

Final status: Steps 1–6 are complete. The predeclared reliability gate returned
**HOLD** on fresh validation at every density. See
`CAUSAL_RELIABILITY_GATE_RESULTS.md` for the final measurements. This campaign
did not launch or resume PPO; the roof-profile run remains paused.

## Objective and boundaries

Work toward a deployable, causal controller near `5e-4` mean deadline miss,
without claiming that the existing oracle result proves causal feasibility.
The scientific reference target remains `1e-4`. Keep the original VLC profile,
300-byte payload, 10-ms deadline, road model, contention, half-duplex, and finite
optical endpoint service fixed for the first diagnostic step.

The previous roof-profile seed-1001 PPO run remains explicitly paused. Its
package source/configuration manifest must not change during this work. New
diagnostics live in `scripts/`, outside that frozen manifest. Do not resume the
run, replace its artifacts, or start another full PPO run as part of Step 1.

## Step 1 — admission error audit

Status: complete. All nine windows (144 frames, 69,626 packet decisions)
reconciled against the earlier causal/oracle results. The source/configuration
manifest remained unchanged. See `CAUSAL_ADMISSION_ERROR_AUDIT.md` and
`CAUSAL_ADMISSION_INTERPRETATION.md`.

The standalone runner is `scripts/run_causal_admission_audit.py`. It reuses the
frozen **primary-VLC** estimator, trained only on training traces, with its
unchanged `1e-4` optical admission threshold. It evaluates the same nine
validation windows used in the previous preflight: three 16-frame windows at
each density, starting at frames 0, 4492, and 8984. This is diagnosis of existing
evidence, not a new test set or reliability certification.

Deliverables:

- Disjoint decision groups: safe VLC admission, unsafe VLC admission, missed
  offload, needed RF backup, and missing-observation fallback.
- Packet-weighted contributions to aggregate conditional miss probability,
  with sampled miss counts reported separately.
- Matched repairs of unsafe admissions, missed offloads, and both. Each joint
  ledger recomputes RF population load and endpoint half-duplex exposure.
- Additive, explicitly model-based RF backup attribution across collision,
  half-duplex, and decoding; optical cause and service-denial diagnostics.
- Frozen-estimator calibration bins and compressed pair-level evidence,
  including the causal features and diagnostic labels kept separate.
- Exact reconciliation against earlier causal/oracle results, and against the
  authoritative rollout executed with the causal policy's own feedback.
- Final report at `docs/CAUSAL_ADMISSION_ERROR_AUDIT.md`; numerical artifacts at
  `artifacts/evaluations/causal_admission_audit/`.

Execution from this worktree:

```sh
PYTHONPATH=src ../.venv/bin/python scripts/run_causal_admission_audit.py
```

Complete windows are published atomically and reused only if provenance
matches. A changed estimator, script, configuration, or reference artifact
causes a fail-closed error rather than silently mixing results. Do not change
the runner while it is executing. Its generated report is published only
after all windows reconcile and the paused PPO manifest is verified again.

Verification: the initial 70 targeted tests passed before launch, followed by
an expanded, deduplicated run of 201 tests covering the audit, baseline,
optical execution, packet outcomes, RF risk/pipeline, and action ledger. Ruff
and strict Mypy checking of the standalone runner passed. OS inspection
confirmed both the existing PPO worker and supervisor remained stopped.
The test set includes a tiny artificial example demonstrating that the frozen
logit-regression objective is not a calibrated conditional-mean risk estimator.
No trace-based estimator was refitted.

## Subsequent steps — automatic campaign authorized

The user authorized continuing through establishment of the reliability gate,
before returning to PPO. The implementation is isolated in
`scripts/causal_risk_models.py`, `scripts/run_causal_reliability_gate.py`, and
`scripts/causal_reliability_job.py`. The predeclared experiment is
`configs/evaluation/causal_reliability_gate.json`.

Historical execution checkpoint, 2026-10-18 02:15 UTC
(2026-10-17 22:15 EDT; superseded by the final gate result):

- Step 2 complete: all 27 training-data windows collected; three estimator
  families fitted and raw/calibrated variants screened using disjoint traces.
- Steps 3–4 complete: six sequential admission candidates and all eight
  RF/DUP backup variants evaluated with their own feedback. The frozen choice
  is `optical-history-mlp-calibrated-t2-DUP-4`, with a `1e-3` **admission
  threshold**, not a relaxed aggregate reliability benchmark.
- Step 5 in progress: all six expanded-validation windows are complete.
  Fresh validation is continuing automatically; at this checkpoint density
  10 replicas 101–103 and density 20 replicas 101–102 were evaluated, and
  density 20 replica 103 was being generated. Density 30 remains pending.
- Step 6 is implemented and awaits complete fresh coverage. There is no
  final PASS/HOLD verdict yet. The original PPO run remains paused.

See `CAUSAL_CONTROL_INTERIM_RESULTS.md` for the completed selection and
expanded-validation results. These are not the final fresh-trace gate results.
Do not alter the frozen controller in response to these diagnostics.

2. Fit and calibrate candidate causal estimators on grouped training traces.
   Use Step 1 to choose the error objective and any additional causal features.
   Do not train on validation truth or assume a small prediction error is
   sufficient for a rare-event admission decision.
3. Evaluate joint optical admission and RF backup. Start with the interpretable
   VLC/DUP-4 controller; later compare all nine actions, including RF-3/4 and
   DUP-3/4, without assuming those actions must be frequent.
4. Validate each history-aware controller through its own sequential rollouts.
   Do not borrow observations or feedback from another policy's trajectory.
5. Expand grouped validation and fresh trace replicates. Report uncertainty,
   per-density behavior, RF utilization, optical service, and both conditional
   and sampled miss measures. Reused windows cannot certify rare events.
6. Establish a PASS/HOLD evidence gate. A bounded PPO pilot is a **later**
   action requiring review of this verdict; this campaign never launches or
   resumes PPO, including when its verdict is PASS.

### Frozen execution sequence

- Complete 27 train-only data windows: all nine training traces at frames
  0, 4492, and 8984, eight frames per window. Compatible earlier caches are
  reused; missing windows are collected. This removes the earlier confounding
  between trace replica and early/middle/late coverage.
- Assign entire replica-000 traces to fitting, replica-001 to calibration,
  and replica-002 to selection, at every density. No row-random split.
- Fit a context-only linear probability model, a small context MLP, and a
  small optical-history MLP using probability cross-entropy. Equal total
  weight per trace prevents density-30 row counts dominating fitting.
- Calibrate monotonically on separate calibration traces. Compare raw and
  calibrated predictions on selection training traces. Preserve calibration
  diagnostics rather than assuming calibration must help.
- The history candidate uses only current optical quality/age and the **four
  newest** delayed optical-quality readings, alongside causal context. The
  oldest padded-only entries of the eight-reading actor history are excluded
  from this bounded fitting study. No hidden geometry or optical truth enters
  inference. No RF delivery labels are repurposed as optical feedback.
- Screen one context and one history finalist; run each at optical thresholds
  `1e-4`, `5e-4`, and `1e-3`, with DUP-4 backup, on its own sequential selection
  trajectories. Thresholds are candidate decision rules, not changes to the
  scientific requirement or aggregate gate.
- With the best estimator/threshold fixed, compare all eight RF/DUP backup
  choices through their own trajectories. This covers all nine canonical
  actions across the controller family; it is **not** a learned dynamic
  nine-way selector. Rank feasible candidates by cost; otherwise rank by
  worst-density conditional miss. Missing observations fall back to DUP-4;
  history candidates also request real DUP-4 probes if optical feedback is
  missing or older than 250 ms.
- Freeze one controller before further validation. Evaluate additional
  32-frame windows at 2250 and 6742 on the original validation traces.
- Generate validation-only replicas 101, 102, and 103 at each density, with
  unchanged 300-s mobility warm-up and 900-s saved duration. Evaluate three
  16-frame windows per fresh trace. Retain original physical/access parameters.
  No held-out test traces are opened and no fresh results drive retuning.
- Produce `docs/CAUSAL_RELIABILITY_GATE_RESULTS.md` and the machine-readable
  `artifacts/evaluations/causal_reliability_gate/reliability-gate.json`.

### Reliability gate — declared before candidate fitting

Every density must have complete coverage of three fresh trace replicas and
must satisfy **all** of:

1. Mean conditional deadline miss at most `5e-4`.
2. One-sided 95th-percentile whole-trace bootstrap estimate at most `5e-4`.
3. Each fresh trace's conditional mean at most `5e-4`.
4. Observed sampled miss rate at most `5e-4`.
5. At least 10% VLC-only offload, fewer than four mean RF reservations per
   packet, and no conditional-miss regression against the original causal
   baseline on the same fresh physical frames.

The bootstrap resamples whole traces, not independent packets. Three traces
per density are insufficient for a distribution-free rare-event certificate;
PASS is an engineering gate for considering a pilot, **not** proof of real-world
or population-wide `5e-4` reliability. The `1e-4` scientific reference remains
unchanged. HOLD is a valid completed outcome, not a reason to silently relax
the gate. Infrastructure errors are reported separately and are not scientific
HOLD verdicts.

### Operation and preservation

The workflow publishes completed windows atomically, verifies source and input
hashes, and uses a lock to prevent duplicate campaign execution. It checks
available disk space before generating each fresh trace. Existing artifacts
are not overwritten to change their scientific provenance. Do not edit the
campaign scripts or declaration while it is running.

Launch and on-demand status from this worktree:

```sh
../.venv/bin/python scripts/causal_reliability_job.py launch
../.venv/bin/python scripts/causal_reliability_job.py status
```

The dedicated supervisor logs status **hourly** and waits for completion. It
does not send automatic chat messages. It keeps this CPU job awake on macOS,
limits numerical library threads to one, and has no PPO-launch path. The
previous PPO worker/supervisor and checkpoint remain untouched.

Pre-launch verification: 240 tests passed across the new campaign, Step 1
audit, baseline profiles, optical execution, packet outcomes, RF risk/pipeline,
and resource ledger. This includes real sequential rollout checks for
context/history controllers, RF-only/DUP backups, isolated comparators, and
fresh-artifact evaluation/resume. Ruff and strict Mypy passed for the new
model and campaign modules. The paused PPO manifest was verified unchanged.
