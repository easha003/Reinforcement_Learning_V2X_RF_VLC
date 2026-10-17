# Optimistic causal VLC offload to PPO

Authorized by the user: complete preparation through launch of a full PPO run.
This continues AV0–AV8 without changing its frozen results. It is an optimistic
simulation extension, not a calibrated hardware or road-deployment claim.

## Execution contract (v1)

- Keep Manhattan mobility, 300 B, 10 ms deadline, 100 ms generation period,
  densities 10/20/30, four full RF carriers, nominal statistical RF access,
  ideal independent two-antenna MRC, and existing RF collision/half-duplex.
- Compare `primary-serial-v1` against `roof-eight-serial-v1`. Both check primary
  building blockage. The latter retains the AV roof geometry, eight emitters,
  four receiver directions, and minimum-branch miss (no independent rescue).
- The primary block occupies 2.4 ms; the roof bundle occupies 4.8 ms. One
  transmit bank and one receive bank can each serve one packet at a time.
  Transmit and receive banks, and RF versus VLC, are independent. Optical
  self/cross-user interference and coordination/switching overhead are omitted.
- Distinct pair packets remain distinct, never silently merged into broadcasts.
  A deterministic frame-rotating, pair-ID-ordered allocator reserves the earliest
  complete common TX/RX slot. It uses requests and identities, not channel truth.
  Unserved optical copies have miss probability one; RF copies still operate.
  This ideal zero-overhead service abstraction is not a new full MAC protocol.
- All requested activations are charged, including unserved copies, matching the
  existing committed-resource objective. Primary VLC costs 1 normalized unit;
  the roof bundle costs 9 (primary plus eight auxiliary blocks). RF costs 1 per
  requested attempt. These are not measured joules. Optical activation counts
  in legacy metrics mean bundles; emitter-block counts are derived separately.
- Keep nine actions and 37 actor columns. Geometry/FOV features retain their
  existing primary-link meanings. Delayed VLC quality describes the selected
  optical bundle, with existing measurement noise and ages. An unserved optical
  copy produces no invented quality measurement. Current geometry/channel truth
  never enters PPO. The actor learns availability from causal features/history.
- Keep the existing train-only optical-risk estimator as a causal baseline,
  refitted separately for each architecture. Use current true optical risk only
  in an explicitly labeled oracle comparator. Neither comparator is a proven
  global optimum; both use the authoritative service/outcome path.
- Preserve historical hashes when the new execution profile is disabled. Enabled
  profiles and activation costs are configuration-hash bearing. Old checkpoints
  must not be resumed under the new profile. Training starts from transition zero.

## Ordered tasks and gates

1. [x] Freeze configuration and implement common optical physics/service path.
2. [x] Test selection equivalence, endpoint capacity, missed-service accounting,
   causal information/feedback boundaries, and historical compatibility.
3. [ ] Collect train-only causal rows and fit the baseline estimator. Evaluate
   original/roof profiles on matched validation windows with fixed DUP-4,
   causal selective offload, and oracle selective offload. Report service drops,
   miss, cost, and action shares; keep held-out test traces closed.
4. [ ] Freeze an explicitly exploratory curriculum after the matched check.
   Select its final budget from 0.001/0.003/0.01/0.03/0.05/0.1/0.2/0.5, taking
   the smallest value at least 1.25 times the worst-density causal-baseline mean
   for the roof architecture. No selected value replaces the scientific `1e-4`
   target or implies held-out feasibility. If no value fits, stop for review.
5. [ ] Run one balanced three-density PPO smoke iteration and verify finite
   metrics, action accounting, source/configuration hashes and checkpoint restore.
6. [ ] Launch one fresh seed-1001 full 10-million-transition CPU run in a new
   output directory. Preserve the earlier PPO run. Poll heavy training hourly.

The 10^-4 building-blocked propagation limit remains; this work measures causal
learning and resource trade-offs, not a promise to defeat that limit. Missing
hardware calibration is not a blocker for this user-authorized optimistic study.

## Outputs

- Versioned channel/execution profile and gated PPO runner.
- Train-only fitted estimator and matched validation report.
- Frozen exploratory training configuration, smoke/restoration evidence.
- New full-run directory, launcher/process metadata, and terminal progress view.

## Verification and operation

- 152 focused tests passed: configuration, optical service and AV equivalence,
  actor causality, packet outcomes, deterministic rollout, PPO training and
  checkpoint restoration regressions.
- Ruff passed for all changed Python files. Strict mypy passed for the new
  preparation runner and affected rollout/outcome/feedback modules.
- The disabled-profile historical configuration hash remains
  `f654d1e573d905b369aeaf8e3a127fc77be0112d440d820b57a661f07bd39513`.
- Preparation freezes all package source and training configuration hashes.
  Drift stops the smoke/full gate. Never edit those inputs during this campaign.
- `scripts/optimistic_vlc_job.py launch --trace-root PATH` launches the gated
  preparation → smoke → full workflow in a separate process, prevents idle sleep
  on macOS, and records local hourly status. It stops on any failed stage and
  never automatically reuses a previous output directory or old checkpoint.
- In this worktree, use `../.venv/bin/python scripts/optimistic_vlc_job.py status`
  for an explicit terminal status read. Run artifacts live under
  `artifacts/logs/optimistic-vlc-job/` and the two new PPO output directories.
  The supervisor records progress locally; it does not send chat notifications.

The initial preparation attempt was stopped before PPO: an interleaved catalog
order exposed a training-window selection bug. Windows now follow replicate
indices (000 early, 001 middle, 002 late) at **every** density, with an
order-invariance regression test. Partial outputs and process records are
preserved under the `*-superseded-window-order-20261017` artifact directories;
they are not reused by the corrected campaign.

Status: implementation and regression checks complete; corrected numerical
preparation in progress. Smoke and full launch remain gated on its result.
