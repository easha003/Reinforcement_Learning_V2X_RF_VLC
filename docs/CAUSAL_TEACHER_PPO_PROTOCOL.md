# Causal teacher-guided PPO: bounded feasibility pilot

Status: experiment contract frozen before pilot implementation or training.
Branch: `causal-teacher-ppo`, forked from `auxiliary-vlc-offload` at `0dcf2a5`.
The roof-profile seed-1001 job is paused in the other worktree; it is not a
checkpoint or training-data source for this experiment.

## Question and interpretation

Can **training-only** optical truth help a policy that receives only causal
observations improve the deadline-miss versus resource frontier over the best
existing causal controller? A teacher's low miss rate is a diagnostic reference,
not evidence that a deployable student can reach it. Teacher guidance itself is
not a new RL algorithm; the possible contribution is its carefully evaluated
use for causal optical admission and joint RF/VLC decisions under this model.

The frozen [causal gate](CAUSAL_RELIABILITY_GATE_RESULTS.md) is **HOLD**:
conditional miss means are `1.006249e-3`, `1.583853e-3`, and `1.560147e-3` at
densities 10/20/30. These numbers are a starting comparator, not training
targets. `5e-4` is an aspirational benchmark; `1e-4` remains the scientific
reference. Neither is silently replaced by an exploratory PPO curriculum.

## Fixed environment and information boundary

- Original `primary-serial-v1` VLC only; 300-byte messages, 10-ms deadline,
  100-ms generation period, Manhattan traces, densities 10/20/30, the present
  four-carrier RF model, pair-local contention, endpoint half-duplex and finite
  optical endpoint service. No roof sectors, additional capacity, or MAC-model
  change in this pilot.
- Preserve the nine persistent actions `VLC`, `RF-1` through `RF-4`, and
  `DUP-1` through `DUP-4`; all nine remain available to the student. Keep the
  37-column causal actor observation and existing action mask, reward, cost,
  normalizer, and centralized **causal** critic contract unless a separately
  documented implementation check demonstrates a necessary correction.
- Only training-split data may supply instantaneous optical/channel truth to
  construct teacher targets. Actor and critic inference, action selection,
  validation, and test get no teacher output or channel truth. Audit tensors,
  checkpoints, normalization, and batch assembly for leakage; reject forbidden
  fields by test. Teacher targets are produced separately from policy input.
- The initial teacher is the existing *thresholded diagnostic*, not a global
  optimizer: on a usable training pair, recommend VLC-only when the current
  optical failure probability is at most `1e-4`; otherwise recommend DUP-4.
  Its missing-observation fallback is DUP-4. This teacher does not solve
  joint population contention, may ignore service interactions, and supplies
  no evidence that other six actions are useless.
- The calibrated causal comparator is **frozen**, not refitted after the pilot.
  Its committed `artifacts/evaluations/causal_reliability_gate/estimators.json`
  and `selected-controller.json` carry the selected model and threshold;
  verify the latter against SHA-256
  `cf9a66913401cdc810efbac2015473203478d57493e5a72684dda3d037617ada`.
- Start with an **optical-admission** auxiliary target (VLC-only versus backup),
  not hard nine-way imitation throughout PPO. Guidance must decay or be removed
  so PPO may select RF-1..4 and DUP-1..4. Record teacher agreement and each
  action's frequency. A separate imitation-only student provides the direct
  transfer baseline; its own sequential rollout supplies its delayed feedback.
  Estimate its observation normalizer only on training traces, freeze it,
  **then** collect initial imitation examples under fixed-DUP-4 training
  trajectories. Do not fit one offline model to a mixture of differently
  normalized online rows. The same frozen normalizer is used at evaluation.
  guided PPO must query the teacher on its **own** training trajectories so
  feedback histories are not borrowed from another policy.

## Data roles and allowed comparisons

| Role | Traces | Allowed use |
|---|---|---|
| Fit/teacher queries | Existing nine `train-000..002` trajectories | Teacher targets, imitation fit, PPO updates and normalization |
| Development | Existing `validation-000` and previously examined `validation-101..103` | Debugging, checkpoint choice, exploratory plots only; not independent confirmation |
| One-time pilot confirmation | Newly generated `validation-201..203`, each density | Paired, frozen-policy go/no-go; no retuning after opening |
| Final test | Existing unopened `test-000..002`, each density | Only after method, checkpoints and claims are frozen; never pilot selection |

Generate the confirmation traces with the same mobility configuration but
independent seeds and a new provenance-bearing destination. Confirm their IDs
and seeds do not overlap existing traces before running policy comparisons.
Do not describe previously examined validation windows as fresh evidence.

## Ordered execution and fixed budget

1. **T0 — preserve and isolate (complete).** Commit the completed gate result,
   frozen controller, and code on `auxiliary-vlc-offload`; use this separate worktree. Never edit,
   resume, or reuse the paused roof run's outputs.
2. **T1 — implement teacher/causality boundary.** Create a train-only label
   path and a deterministic imitation-only policy. Unit-test split guards,
   actor/critic feature isolation, missing-observation fallback, all action
   masks, checkpoint provenance, and sequential feedback. Check one tiny
   train rollout; do not launch PPO yet.
3. **T2 — bounded pilot.** Run one policy seed (`1001`) for at most **300,000
   environment transitions** for teacher-guided PPO and one matched unguided
   PPO control, from fresh weights and the same physical profile, training
   traces, transition budget, and random-tape conventions. The imitation-only
   student is evaluated under its own sequential rollout. Freeze the guidance
   weight/schedule and exploratory constraint curriculum before either PPO
   run. Do not reuse the roof checkpoint. Log hourly while heavy CPU training
   runs; no 30-second polling.

   Frozen guidance schedule: binary VLC-vs-backup auxiliary loss weight starts
   at `0.05`, declines linearly with completed environment transitions, and is
   zero from transition `150,000` onward. Evaluate the weight at the **end** of
   each collected PPO batch, so a batch crossing that boundary receives zero
   guidance. No teacher label changes the action
   mask or substitutes an action. Use the same exploratory miss curriculum in
   the matched unguided control: `0.01` for the first 10%, `0.005` for the next
   20%, and `0.003` for the final 70% of each 300,000-transition budget. These
   are learning budgets, not the `1e-4` scientific target. The machine-readable
   declaration is `configs/training/causal_teacher_pilot.json`.
4. **T3 — development screen.** Evaluate frozen checkpoints, the calibrated
   `optical-history-mlp-calibrated-t2-DUP-4` controller, fixed DUP-4,
   imitation-only, and unguided PPO on matched development frames. Match
   physical frames and random tapes; give each policy its **own** feedback and
   recompute joint RF load and optical service. If guided PPO is not promising
   by the rule below, stop. Do not generate fresh confirmation traces.
5. **T4 — one-time confirmation if T3 passes.** Freeze the chosen checkpoints
   and evaluation code, then generate/evaluate the `201..203` traces once.
   No threshold, policy or baseline retuning from these results. A failed gate
   ends this pilot; it is not proof that causal RL is impossible.
6. **T5 — full experiment only if T4 passes.** Separately start fresh matched
   multi-seed guided and unguided PPO, then use the unopened test split once.
   A full run is not authorized by a teacher/oracle score or by T2 alone.

Pilot implementation must record exact code/config/data hashes, CPU time,
environment transitions, model seeds, optimization steps, and any interrupted
run. Do not relabel a short-run result as convergence.

## Predeclared pilot decision rule

The primary measure is **conditional end-to-end deadline-miss probability**,
with per-density RF reservations per packet and total normalized activation
cost as joint resource measures. Also report sampled misses, trace-level
bootstrap intervals, optical offload fraction, service denials, density-wise
action shares, and risk/cost across checkpoints. Bootstrap entire trajectories,
not packets; three confirmation traces per density give exploratory uncertainty,
not rare-event certification.

At T3, proceed to fresh confirmation only if the guided policy has a checkpoint
with (i) lower equal-density mean miss than both unguided PPO and imitation-only,
(ii) at least 10% lower equal-density mean miss than the calibrated causal
controller, (iii) no density more than 10% worse than that controller, and
(iv) neither RF reservations nor total activation cost more than 5% higher at any
density. These are screening thresholds, not a paper-level significance claim.

At T4, advance only if the frozen guided policy again has at least 10% lower
equal-density mean miss than the calibrated causal controller and unguided PPO,
no density more than 10% worse than the causal controller, and neither RF
reservations nor total cost more than 5% higher at any density. Report paired trace-level
confidence intervals for all differences even if they cross zero. A pass is a
budget decision for a full experiment, **not** proof of `5e-4` or `1e-4`.
For a publication claim, require independent test evidence across multiple
training seeds with honest uncertainty and no test-driven tuning.

If no checkpoint satisfies T3 or T4, archive the negative result and stop the
full-run path. Do not add data, alter the gate, or extend the transition budget
because the first attempt was unfavorable.

## Implementation checkpoint

T1 is complete. `src/hybrid_v2x_rl/agents/causal_teacher.py` provides the
train-only label collector, on-policy PPO label alignment, deterministic
imitation-only comparator, frozen-normalization collection guard, and a
provenance-checked model artifact payload. A real four-frame training rollout
and a separate imitation rollout passed. The focused training/checkpoint/
normalization and causal-gate suite passed **152 tests**, with Ruff and strict
Mypy clean. No pilot PPO run or fresh confirmation trace was started. T2 still
requires a separately configured auxiliary PPO loss and frozen training
schedule; merely collecting labels does not constitute guided PPO.

## Paper boundary

The submitted manuscript and this extension may share the Manhattan mobility,
RF/VLC physical model, contention and half-duplex assumptions. The new claim
must instead be supported by *causal learned control*: training-only privileged
guidance, matched deployment-time evaluation, ablations against unguided PPO
and imitation-only, and measured reliability/resource trade-offs. Disclose the
earlier manuscript and avoid presenting its shared simulator or oracle curves
as a new independent contribution.
