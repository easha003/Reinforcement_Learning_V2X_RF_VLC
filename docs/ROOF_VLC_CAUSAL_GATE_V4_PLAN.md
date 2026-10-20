# Roof-VLC causal-information and PPO gate v4

Status: protocol completed; the PPO gate failed, so no PPO training was
started. This branch starts
from `roof-vlc-parallel-v3` commit `4aad5da`. The prior v1 run archive, v2
capacity result, v3 matched/sequential results, and independent primary-VLC
paper worktree are unchanged.

Question: with the existing 300-byte/10-ms parallel-roof simulator and the
actor's **causal** observations, is a `5e-4` conditional end-to-end miss rate
at each density sufficiently plausible to justify a new PPO pilot? The
truth-assisted v3 oracle is below `5e-4` on the evaluated windows but is not
a causal policy. The existing causal threshold rule is 16–41 times above the
target and more costly than primary VLC. We do not assume PPO can bridge it.

1. **Observation audit.** Capture actor observations and unscheduled optical
   conditional risk under a fixed DUP-4 *measurement* policy. Use nine
   training windows (three independent training traces per density) for
   fitting/selection and nine already-examined validation windows for the
   development check. Match frame rosters, packet tapes, and fixed-policy
   risk to the frozen v3 preflight. No test trace is opened. The label is
   simulator truth used for fitting/evaluation only; it is never an action
   input. Because DUP-4 probes VLC on every packet, histories in this audit
   are an optimistic information condition for a policy that probes less.
2. **Causal prediction gate.** Compare the frozen 11-feature ridge predictor
   with one predeclared nonlinear predictor using the complete actor vector.
   Fit on training replicates 000/001, select regularization/epoch on training
   replicate 002, and freeze before inspecting validation labels. Report
   optical-risk calibration and the true risk of packets admitted by fixed
   predicted-risk thresholds. A prediction model alone is not an end-to-end
   controller.
3. **Matched control gate.** Evaluate a small, predeclared threshold × RF
   backup policy set through policy-owned sequential validation rollouts,
   using the frozen fitted predictor. Compare miss, RF reservations, total
   activation cost, and action mix against current causal, fixed DUP-4,
   primary causal, and truth-assisted diagnostic. Do not choose a paper result
   on these already-examined windows.
4. **PPO decision.** If at least one causal candidate approaches or meets
   `5e-4` at all densities with a meaningful resource point, freeze a fresh
   v3 PPO objective, stronger causal comparator, seed/budget, and stop rule.
   Run smoke plus checkpoint restoration, then a short pilot. If the gate
   fails, do **not** run full PPO under the present observation/action
   contract; report "not established under current causal information," not
   "physically impossible." A pilot improvement must beat the strongest
   causal comparator at a matched reliability/resource point, not merely the
   old weak threshold rule.

The current v3 loader inherits an exploratory final miss budget of `2e-2`,
not `5e-4`; it has no fresh v3 PPO training entrypoint. Those must be changed
and frozen before any training. The nine-action contract also has no cheap
primary-only VLC mode inside the roof profile; any action-space expansion is
a separate experiment, not a silent change to this gate.

The completed evidence and no-go decision are recorded in
[the v4 results](ROOF_VLC_CAUSAL_GATE_V4_RESULTS.md). The old `2e-2` PPO
configuration was deliberately left unchanged because the causal gate did
not authorize a pilot or full run.

Training/validation packet risks are model-conditional estimates, not field
reliability or independent test evidence. Three validation windows of one
replicate per density cannot certify a rare-event `5e-4` claim; independent
confirmation and final held-out testing remain necessary after method lock.

## Development amendment after the first sequential density results

The original control gate uses a common training-selection offload quantile
across all densities. Density 10 and density 20 favored different points of
that frozen grid. A separate *exploratory* follow-up therefore evaluates the
already-declared `1e-4` predicted optical-risk cutoff (the predictor audit's
`optical_risk_cutoff`) as one constant physical-risk rule across densities.
It was added after inspecting development results, so it cannot be treated as
a prospective or held-out result. Its policy remains causal, uses the same
train-fitted MLP, and is evaluated through policy-owned sequential validation
rollouts on the frozen packet tapes. No validation label is used as an action
input and the test split remains unopened.
