# Roof-VLC parallel v3: bounded hardware feasibility candidate

Status: implementation, same-frame matched preflight, and policy-owned
sequential causal confirmation complete; no PPO
training or test split opened. This branch starts from the frozen roof-capacity
v2 commit `437ad74`. It does not change the archived roof-v1 run, the v2
result, or the independent primary-VLC causal-versus-PPO worktree.

The [v2 preflight](ROOF_CAPACITY_V2_PREFLIGHT_RESULTS.md) showed that a better
two-slot scheduler reduced avoidable denials but did not give causal roof
offloading a useful miss/resource advantage. Simply routing every remaining
denied request to RF could not close the full density-10/20 gaps even under
an unrealistic perfect fallback bound.

This v3 candidate changes **hardware service**, not propagation truth or the
deadline. It assumes separately operable primary and roof optical transmit
and receive chains at each endpoint, allowing both paths of one bundle to run
concurrently. A full bundle therefore occupies 2.4 ms rather than 4.8 ms,
yielding four complete endpoint slots within the same 10-ms deadline. Each
endpoint still serves at most one bundle per slot. The scheduler admits a
maximum-cardinality set and assigns finite slots without looking at channel
outcomes. The 300-byte payload, RF pool, half-duplex behavior, best-branch
roof propagation model, and 9-unit roof activation cost remain unchanged.

The propagation output still selects the better primary/roof branch with a
shared decoding draw; it does not invent independent-error combining. This is
intentionally optimistic on service hardware: independent optical chains, concurrent
coding, optical interference isolation, synchronization, switching overhead,
and power/thermal feasibility have **not** been demonstrated or calibrated.
The old v1/v2 profiles remain selectable and unchanged on their frozen
branches. Results from v3 must be labeled a hardware-feasibility bound, not
deployment evidence.

Sequence:

1. Unit-test four-slot endpoint service, overload, and channel-truth
   isolation. Check static types/lint.
2. **Complete:** replay the same nine frozen validation windows against roof
   v2, roof v1, and primary with identical packet tape, actions, RF
   reservations, and activation costs. The [results](ROOF_PARALLEL_V3_PREFLIGHT_RESULTS.md)
   show zero optical denials and a small oracle reliability advantage over
   primary, but the causal rule remains much worse and costlier than primary.
3. **Complete:** the [policy-owned sequential comparison](ROOF_PARALLEL_V3_SEQUENTIAL_RESULTS.md)
   confirms the same miss and cost estimates on all nine windows. This
   rules out fixed-policy counterfactual feedback history as the explanation
   for the observed causal gap on this validation slice.
4. **PPO gate not passed.** A further causal observation/admission feasibility
   study is needed before training. The oracle's hidden-truth advantage is
   not evidence that PPO will recover it. Freeze a new experiment and run
   PPO from transition zero only if that causal gate passes. Never resume the
   retired roof-v1 checkpoint.

No 10-ms-to-longer-deadline sensitivity, new test-split evaluation, or full
PPO is implied by merely implementing this candidate. A deadline change
requires both primary and roof arms to be matched and rerun.
