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
3. [x] Collect train-only causal rows and fit the baseline estimator. Evaluate
   original/roof profiles on matched validation windows with fixed DUP-4,
   causal selective offload, and oracle selective offload. Report service drops,
   miss, cost, and action shares; keep held-out test traces closed.
4. [x] Freeze an explicitly exploratory curriculum after the matched check.
   Select its final budget from 0.001/0.003/0.01/0.03/0.05/0.1/0.2/0.5, taking
   the smallest value at least 1.25 times the worst-density causal-baseline mean
   for the roof architecture. No selected value replaces the scientific `1e-4`
   target or implies held-out feasibility. If no value fits, stop for review.
5. [x] Run one balanced three-density PPO smoke iteration and verify finite
   metrics, action accounting, source/configuration hashes and checkpoint restore.
6. [x] Launch one fresh seed-1001 full 10-million-transition CPU run in a new
   output directory. Preserve the earlier PPO run. Poll heavy training hourly.

The previously observed density-20 building-blocked propagation floor is not
removed. That result applies to the frozen validation sample and model, not all
possible hybrid designs. This work measures causal learning and resource
trade-offs. Missing hardware calibration is not a blocker for this
user-authorized optimistic study.

## Outputs

- Versioned channel/execution profile and gated PPO runner.
- Train-only fitted estimator and matched validation report.
- Frozen exploratory training configuration, smoke/restoration evidence.
- New full-run directory, launcher/process metadata, and terminal progress view.

## Verification and operation

- 247 focused tests passed: configuration, optical service and AV equivalence,
  actor causality, packet outcomes, deterministic rollout, PPO training and
  checkpoint restoration regressions, geometry leakage, baseline ordering,
  congestion/link feedback, metrics and population binding.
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

## Preparation closure and full-run launch — 2026-10-17

All six tasks through **launch** are complete. Training was subsequently paused
at the user's request (see below); this does not close Phase 8, establish
convergence, or establish feasibility.

- Code commits: `71f90d4` (integration), `fa491a7` (window-order correction),
  published on `auxiliary-vlc-offload`; the previous PPO run is untouched.
- Each architecture's estimator used 40,135 causal training rows from nine
  training traces, with early/middle/late coverage at every density.
- Each architecture was checked on the same 144 validation frames and 69,626
  pair packets. Fixed-policy counterfactual risks matched the authoritative
  rollout. No test-trace body was opened.
- See [the complete matched report](OPTIMISTIC_VLC_PPO_PREFLIGHT.md). The roof
  causal offload miss means were 0.02505538, 0.01475660 and 0.01485521 at
  densities 10/20/30. These are **worse**, not better, than primary causal
  offload (0.00455929, 0.00227788, 0.00151914).
- Roof fixed DUP-4 improves miss modestly over primary fixed DUP-4, but at
  increased normalized cost. This is not evidence that the roof architecture
  improves the overall causal reliability/cost frontier.
- With the roof's longer bundle, 136/7,938, 289/23,204 and 577/38,484 optical
  requests lack a complete endpoint-service slot. All three comparison policies
  request optical service for every packet (VLC or DUP-4), so their denial counts
  agree. Offloading a denied packet to VLC alone removes its RF safety copy.
- The optical-truth threshold comparator is **not** a service-aware optimal
  oracle. A perfect propagation estimate does not guarantee optical admission.
  PPO also has RF-only actions that can release optical slots; whether it learns
  a useful improvement is an open experimental question, not an assumed gain.
- The predeclared rule gives `1.25 × 0.02505538 = 0.03131922`; the next allowed
  grid value is **0.05**. Curriculum budgets are **0.10 → 0.075 → 0.05** over
  10%/20%/70% of the transition budget. These are exploratory miss allowances,
  much weaker than `1e-4`; even success at them would not meet the scientific
  target. The cost objective does not force the learner to use VLC.
- Frozen training configuration SHA-256:
  `1d4cf947ac9eade2a24f643b43c4a87a6e5ed5f088f4d386a00efd1a07070a99`.
- Local evidence SHA-256 values: `preflight.json`
  `533b43ead46fb3be02d55faa72bdf3c99ab4a913c85fa157559309bc2a04621d`;
  `smoke.json`
  `28eb6f4ce5aae71e18cc2bc68b77eec8f4eb3a921265a7dcec1c68db53b1a1e3`.
- Smoke passed: one optimizer iteration, 10,205 environment transitions,
  5,342 learning rows, 60 minibatch updates, all three densities and all nine
  actions represented. Checkpoint SHA validation and full state restoration
  passed. Smoke data/checkpoints are separate from the fresh full run.
- Full training started at **13:06:06 EDT**, fresh seed **1001**, CPU, configured
  **10,000,000** environment transitions. The balanced-round stopping rule can
  leave a small unused budget tail. Output:
  `artifacts/logs/optimistic-vlc-ppo-full-seed1001/`.
- Verified at the first hourly check (~13:20 EDT): one completed update,
  42,668 transitions (0.42668%) and a saved checkpoint; worker PID `96899`,
  supervisor PID `96898`. Iteration metrics use zero-based index `0` for that
  first completed update. These are early training observations, not final results.
- The first hourly supervisor record was written successfully. Local status
  checks repeat every 3,600 seconds; chat notifications are not provided by this
  supervisor. Do not restart, change source/configuration, or reuse its output
  directory while the run remains active.

### User-requested pause — 2026-10-17 13:51 EDT

The user explicitly requested a pause. Worker `96899` and supervisor `96898`
were suspended with `SIGSTOP` and both verified in stopped (`T`) state. The
run's `caffeinate` helper was terminated to release idle-sleep inhibition.
No checkpoint or training artifact was deleted, and no algorithm/configuration
was changed.

Latest durable checkpoint: iteration **7**, **277,867 / 10,000,000** environment
transitions (**2.77867%**),
`checkpoints/checkpoint-iteration-000007.pt` under the full-run directory.
SHA-256: `54d9ee2df1b2da3d4627dc13ebc7514cf746e691cee71524842614adbc00cea7`.
The current unfinished iteration remains in process memory, separate from that
durable checkpoint. Process metadata in `artifacts/logs/optimistic-vlc-job/state.json`
now records `paused: true` and `running: false`.

Do not resume without a user request. If these same processes still exist,
verify their identities, clear the paused metadata, and continue both with
`SIGCONT`; reinstate idle-sleep protection if appropriate. If the processes
have been lost (for example after a reboot), use a separately validated
checkpoint-resume invocation. Do not invoke this workflow's fresh `full` or
`launch` commands on the existing run directory.
