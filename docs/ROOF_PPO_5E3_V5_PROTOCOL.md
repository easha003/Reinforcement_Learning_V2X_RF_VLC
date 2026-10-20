# Parallel roof-VLC PPO at a 5e-3 miss limit: bounded pilot protocol

Status: frozen before PPO implementation/training. This separate branch
`roof-vlc-ppo-5e3-v5` starts from the completed v4 causal gate at `c6f8e6f`.
The v4 results and the independent primary-VLC comparison are not modified.

## Question and fixed system

Can a fresh nine-action PPO policy meet **conditional end-to-end
deadline-miss probability at most `5e-3` at each density** while using fewer
RF reservations than the strongest completed *roof-VLC* causal controller?
The workload remains 300-byte packets, a 10-ms deadline, Manhattan-grid
synthetic traces, densities 10/20/30, the existing pair-local RF contention
and endpoint half-duplex model, and the `roof-eight-parallel-v3` optical
profile. No optical service, RF capacity, traffic, or action-space change is
part of this pilot. The actor receives only the existing causal observation;
no private optical truth or fitted predictor is an actor input.

The comparator is the fixed `predicted optical risk <= 1e-4` rule in the
[v4 causal result](ROOF_VLC_CAUSAL_GATE_V4_RESULTS.md), verified against its
frozen result SHA-256 in the machine-readable declaration. Its validation
miss probabilities are `0.0007051551`, `0.0022397058`, `0.0034723738`, RF
reservations per packet are `3.1579743`, `2.4954318`, `2.1597547`, and
normalized total costs per packet are `12.1579743`, `11.4954318`,
`11.1597547` for densities 10/20/30. The equal-density mean RF baseline is
`2.6043869421`. These are already-examined development windows, not field
reliability or independent proof. The old weaker roof causal rule is not the
success comparator.

## Ordered work and data roles

1. Freeze this protocol, the JSON declaration, and a new training layer;
   validate their resolved hashes. Set the service/evaluation miss limit to
   `5e-3` and the PPO curriculum to `2e-2` for 10% of transitions, `1e-2`
   for 20%, and `5e-3` for 70%. Retain the existing conditional-miss cost
   signal and all nine actions. This 300,000-transition, seed-1001 run is a
   pilot, not convergence or a multi-seed result.
2. Run a one-iteration smoke on training traces; require optimizer updates,
   all three densities, all action counts, and a hash-verified checkpoint
   restore. Start the pilot from **fresh weights**, never from the smoke or
   an older roof/primary PPO checkpoint. Save iteration reports/checkpoints.
3. Evaluate every frozen pilot checkpoint deterministically on the three
   previously examined 16-frame validation-000 windows per density. The
   causal comparator and PPO must have matching physical packet tapes;
   each keeps its own sequential action/feedback history and recomputes RF
   contention and endpoint service. These development windows select only a
   pilot candidate, never substantiate a paper claim.
4. Apply the rule below without moving thresholds after seeing the result.
   If no checkpoint passes, stop; do not lengthen training or try a new seed
   because the first pilot failed. If one passes, freeze it and separately
   prepare independent confirmation traces before any full multi-seed run.

Only existing training traces may update PPO weights and normalization.
Development uses validation-000 only. The existing test split stays unopened.
No fresh confirmation traces or full campaign are authorized automatically.

## Predeclared pilot win rule

One checkpoint must satisfy **all** of the following on the matched
development windows:

- Miss probability `<= 0.005` at **each** density, not just pooled over
  densities.
- Equal-density mean RF reservations/packet at least **5% lower** than the
  causal comparator (at most `0.95 * 2.6043869421`).
- RF reservations/packet at each density no more than 5% above the causal
  value, and normalized total cost/packet at each density no more than 5%
  above the causal value.

Report all per-density miss values, RF reservations, total costs, sampled
misses, action counts, and the best checkpoint even if the rule fails. A
passing pilot is grounds for independent confirmation, **not** proof that
PPO outperforms causal control in general or achieves field reliability.
Multiple PPO seeds, fresh traces, and uncertainty intervals are needed
before a conference-paper superiority claim.

Heavy pilot training should be checked at the user's requested 10-minute
interval; a later full training run, if authorized, uses hourly checks.
