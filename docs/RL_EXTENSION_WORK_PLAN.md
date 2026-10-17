# Hybrid RF/VLC Reinforcement-Learning Extension — Work Plan

## Current auxiliary-VLC continuation

The completed AV0–AV8 study is preserved as diagnostic evidence. The subsequent
user-authorized optimistic causal PPO preparation and fresh-run gates are tracked
in [OPTIMISTIC_VLC_PPO_WORK_PLAN.md](OPTIMISTIC_VLC_PPO_WORK_PLAN.md). This does not
retroactively change the earlier profile or claim all-density `1e-4` feasibility.
Preparation and smoke/restoration passed; a fresh 10-million-transition seed-1001
run started on 2026-10-17 at 13:06 EDT. Its exploratory curriculum is
`0.10 → 0.075 → 0.05`, selected from the matched causal baseline, not a claim that
the scientific `1e-4` target is feasible. See the linked closure for the
finite-optical-service limitations and the [matched report](OPTIMISTIC_VLC_PPO_PREFLIGHT.md).

## Document purpose

This document defines the Phase 0–9 execution plan for the reinforcement-learning extension of the hybrid RF/VLC V2X system.

The central research question is:

> Can causal, decentralized RF/VLC decisions reduce activation cost and shared RF-pool use while satisfying a packet deadline-miss constraint, when the joint actions of the vehicle population change the RF contention experienced by every vehicle?

The plan deliberately builds an algorithm-independent, population-coupled environment and strong baselines before committing substantial compute to reinforcement learning. Primal-dual PPO is the primary learner to test, but PPO itself is not the proposed scientific contribution.

## Repository and data boundaries

- Implementation repository: `Hybrid_RF_VLC_RL`
- GitHub repository: `https://github.com/easha003/Reinforcement_Learning_V2X_RF_VLC`
- Completed paper repository: `CMDP_PPO` — read-only reference material for this extension
- Initial dataset: existing synthetic microscopic mobility traces
- Mobility role: exogenous environment input, not an offline behavior-policy dataset
- Generated traces, caches, checkpoints, and result files must remain outside Git unless they are intentionally small test fixtures
- Train, validation, and test trace splits must remain disjoint

## Fixed initial decisions

| Item | Initial decision |
|---|---|
| Agent | One active transmitter–receiver pair |
| Policy sharing | One policy shared by all agents |
| Decision timing | All active agents act synchronously at packet-generation frames |
| Mobility | Exogenous; communication actions do not change vehicle motion |
| Observation | Causal local information plus explicitly delayed/measured congestion feedback |
| Action space | Nine categorical RF/VLC actions |
| Reward | Negative RF-attempt and VLC-activation cost |
| Constraint | Deadline-miss probability, enforced separately at each traffic density |
| Primary learner | Primal-dual PPO, subject to the baseline go/no-go gate in Phase 6 |
| Final reliability evidence | Realized misses plus cluster-aware one-sided confidence bounds |

### Initial action space

| Action | VLC active | RF attempts |
|---|---:|---:|
| `VLC` | Yes | 0 |
| `RF-1` | No | 1 |
| `RF-2` | No | 2 |
| `RF-3` | No | 3 |
| `RF-4` | No | 4 |
| `DUP-1` | Yes | 1 |
| `DUP-2` | Yes | 2 |
| `DUP-3` | Yes | 3 |
| `DUP-4` | Yes | 4 |

The action set makes both medium selection and RF reservation intensity learnable. VLC-only traffic returns its RF reservation and therefore contributes no RF attempts to the shared pool.

## Definition of success

The extension succeeds only if the learned policy:

1. Is statistically feasible at every declared traffic density.
2. Uses causal information available at execution time.
3. Reduces activation cost, RF-pool use, or both relative to the strongest feasible deployable baseline.
4. Remains credible across policy seeds, independent mobility replicates, and declared sensitivity tests.
5. Preserves performance on an untouched test split after all modeling and checkpoint-selection choices are frozen.

An improvement in average reward alone is not sufficient. Reliability feasibility is checked first; resource efficiency is compared only among feasible policies.

## Phase overview

| Phase | Work | Completion gate |
|---:|---|---|
| 0 | Repository baseline | Inherited tests pass, trace locations are configured, and no generated data are committed |
| 1 | Formal environment specification | Every observation, action, reward, constraint, timing rule, tensor shape, unit, range, and causal restriction is documented |
| 2 | Frame-oriented trace layer | Deterministic chronological replay reproduces source counts, frames, agent births, and terminations |
| 3 | Population action model | RF and VLC accounting is exact for every action and population composition |
| 4 | Shared RF-pool dynamics | RF risk responds correctly and monotonically to simultaneous population demand |
| 5 | Mean-field environment | Long deterministic rollouts have no leakage, invalid actions, NaNs, or lifecycle errors |
| 6 | Baselines and oracle checks | Baselines are reproducible and an explainable sequential-control opportunity for RL exists |
| 7 | Primal-dual PPO | Unit tests verify returns, constraint estimation, dual direction, clipping, masking, and checkpoint restoration |
| 8 | Training | Learning is stable and at least one validation-feasible checkpoint exists per density |
| 9 | Final evaluation | The frozen policy meets the reliability rule and improves resource use over the strongest feasible deployable baseline |

---

## Phase 0 — Repository baseline

### Objective

Create a clean, reproducible starting point in the extension repository without importing completed-paper artifacts or generated datasets.

### Tasks

- [x] Confirm that `origin` points to `Reinforcement_Learning_V2X_RF_VLC`.
- [x] Review the extension repository structure and package name.
- [x] Define the supported Python version and install the project in an isolated environment.
- [x] Run all inherited unit and integration tests before changing behavior.
- [x] Record the baseline test result and dependency versions.
- [x] Configure paths for raw traces, caches, checkpoints, and results outside Git tracking.
- [x] Verify `.gitignore` coverage for generated and machine-specific files.
- [x] Create the first clean baseline commit when the repository contents are verified.

### Deliverables

- Reproducible local environment
- Passing inherited test suite
- External-data path convention
- Clean baseline commit

### Completion gate

All inherited tests pass, the working tree contains only intended source files, and no raw/generated dataset or experiment artifact is tracked.

---

## Phase 1 — Formal environment specification

### Objective

Freeze the mathematical and software contract before implementing the RL environment.

Status: complete in
[`RL_ENVIRONMENT_CONTRACT_V1.md`](RL_ENVIRONMENT_CONTRACT_V1.md), contract
version `1.0.0` and project configuration schema `1.1`.

### Tasks

- [x] Define one decision epoch and the ordering of observation, action, population aggregation, outcome generation, reward/cost assignment, feedback update, and time advance.
- [x] Define the local observation vector, feature units, normalization, valid ranges, missing-data behavior, and causal availability.
- [x] Define any mean-field input, such as delayed CBR, delayed RF load, or a population-action histogram.
- [x] Define the nine actions and their RF/VLC resource consequences.
- [x] Define reward as negative activation/resource cost, with separate coefficients for VLC activation and each RF attempt.
- [x] Define the deadline event and per-packet constraint cost.
- [x] Define the per-density constrained objective and dual variables.
- [x] Define pair birth, normal transition, trace-boundary truncation, and pair termination semantics.
- [x] Separate decentralized actor inputs from any centralized critic-only inputs.
- [x] Document all tensor shapes for variable population sizes and batching.

### Core formulation

For active pair `i` at frame `t`, the shared policy samples an action

```text
a_t^i ~ pi_theta(. | o_t^i, m_t)
```

where `o_t^i` is causal local information and `m_t` is an explicitly permitted delayed or measured population signal.

Population RF demand is action-dependent:

```text
D_t = sum_i RF_attempts(a_t^i)
```

A generic activation cost is

```text
g(a_t^i) = c_vlc * I[VLC active] + c_rf * RF_attempts(a_t^i)
```

with reward `r_t^i = -g(a_t^i)`. The primary constraint is the expected deadline-miss cost at each density `rho`:

```text
J_cost,rho(pi) <= epsilon_rho
```

The numerical cost coefficients, deadline definition, and reliability budgets must be read from versioned configuration rather than silently embedded in code.

### Deliverables

- [Versioned environment contract](RL_ENVIRONMENT_CONTRACT_V1.md)
- Observation and action schema in contract Sections 3 and 6
- Reward/constraint specification in contract Sections 1 and 4
- Timing and lifecycle specification in contract Sections 2 and 10
- Centralized-training/decentralized-execution boundary in contract Section 8

### Completion gate

Another researcher can implement a compatible environment from the written contract without guessing a unit, tensor shape, timing rule, or source of information.

---

## Phase 2 — Frame-oriented trace layer

Prerequisite status (2026-09-19): **passed**. The complete 21-trace campaign
passed Gate 1, full artifact-integrity verification, split reconciliation, and
pair-lifecycle reconciliation. See
[`TRACE_CAMPAIGN_VALIDATION.md`](TRACE_CAMPAIGN_VALIDATION.md). Phase 2
implementation began on 2026-09-19 with the verified chronological reader and
lifecycle types in `hybrid_v2x_rl.mean_field.frames`. It completed on
2026-09-19 after all 21 configured traces passed source-to-frame reconciliation
and immutable compact caches were published. See
[`PHASE2_FRAME_REPLAY_VALIDATION.md`](PHASE2_FRAME_REPLAY_VALIDATION.md).

### Objective

Convert the existing trace replay into a chronological population view that preserves simultaneous decisions.

### Why this is required

An episode-grouped, one-pair-at-a-time cache loses simultaneous population structure. It can also freeze RF collision risk before actions are selected, which prevents an agent from learning the system-level effect of moving traffic away from the RF pool.

### Tasks

- [x] Read raw trace records in chronological order.
- [x] Group all active pairs that share a decision time into one population frame.
- [x] Preserve trace ID, pair ID, timestamp, density, episode membership, and neighbor relationships.
- [x] Represent pair births, continuing pairs, natural terminations, and trace truncations explicitly.
- [x] Keep train, validation, and test trace membership immutable.
- [x] Make replay deterministic under a fixed seed and configuration.
- [x] Validate source counts: records, frames, unique pairs, births, terminations, and densities.
- [x] Add small synthetic fixtures that test asynchronous births and variable population sizes.

### Safe precomputation

The cache may precompute policy-independent quantities:

- Pair and neighbor geometry
- Noisy tracking inputs
- VLC optical geometry and occlusion inputs
- RF propagation state before population contention
- Episode and split membership

It must not precompute action-dependent quantities:

- Final RF collision probability
- Population CBR or RF demand
- RF outcomes that depend on selected reservation levels
- Mean-field state derived from current joint actions

### Deliverables

- Chronological frame reader/cache
- Frame and pair lifecycle data structures
- Deterministic replay tests
- Source-to-cache validation report

### Completion gate

Repeated replay produces identical frames; all counts reconcile with the source traces; and simultaneous active pairs, births, and terminations are preserved exactly.

---

## Phase 3 — Population action model

Status (2026-09-20): **complete**. The authoritative contract-`1.0.0`
nine-action indices and resource mapping are implemented in
`hybrid_v2x_rl.core.policy_actions`. Configuration order, RF-attempt counts,
VLC activations, costs, and rewards now derive from that single table. The
hardware/profile-only mask and missing-observation fallback are implemented in
`hybrid_v2x_rl.mean_field.action_masks`; transient channel truth and predictions
cannot enter that API. `hybrid_v2x_rl.mean_field.action_ledger` now binds one
validated action to every active pair in canonical frame order and computes
exact committed RF demand without merging flows that share a physical endpoint.
Each ledger row also derives RF use, VLC use, duplication, activation cost, and
resource reward from the authoritative mapping and configured cost coefficients.
VLC-only rows explicitly release the current-frame RF reservation; ledgers are
rebuilt from current actions so an earlier RF or DUP reservation cannot carry
forward. Lifecycle snapshots keep born and final agents in their active frame,
emit bootstrap semantics, and mark final pair state for release only after that
packet is processed; inactive IDs are rejected by exact action coverage. The
test matrix covers every action in isolation and all 81 ordered two-pair action
combinations, including non-unit configured resource prices. The
reusable conservation audit now reconciles active-pair count, RF attempts, VLC
activations, RF/VLC/duplication counts, RF releases, activation cost, and reward
exactly between immutable per-agent rows and published population totals. It
passes for all actions, mixed and empty populations, and fails closed with
field-level diagnostics if an aggregate drifts. The
inherited three-action packet interface remains isolated until the population
ledger can replace it without changing validated legacy behavior.

### Objective

Translate simultaneous agent actions into exact VLC activation and shared RF-pool demand.

### Tasks

- [x] Implement a single authoritative action-to-resource mapping.
- [x] Apply action masks when a medium or reservation choice is physically unavailable.
- [x] Aggregate RF attempts across all active pairs in the frame.
- [x] Track per-packet RF use, VLC use, duplication, and activation cost.
- [x] Ensure VLC-only decisions release their RF reservation.
- [x] Define deterministic handling for inactive, born, and terminated agents.
- [x] Test every action individually and in mixed populations.
- [x] Test accounting conservation across per-agent and population totals.

### Deliverables

- Population action ledger
- Action-mask rules
- Exact resource-accounting unit tests

### Completion gate

Per-agent accounting sums exactly to population totals for all nine actions, and VLC-only traffic contributes zero RF demand.

---

## Phase 4 — Shared RF-pool dynamics

Status (2026-09-20): **complete**. The Phase 4 input boundary now accepts
only a complete, conservation-audited population action ledger and snapshots
the current frame's canonical per-pair RF reservations. Its unclipped
``offered_rf_attempts`` is exactly contract quantity ``D_t``; VLC-only and empty
populations contribute zero, and each new joint action produces a fresh demand
without carrying an earlier reservation forward. The RF-pool adapter now maps
``D_t`` through the existing analytical collision model using configured
per-attempt airtime. It exposes unclipped utilization, clipped CBR, hidden
contenders, and focal-attempt collision probability for every declared sensing
band. The adapter removes one focal attempt before evaluating contenders and
does not reapply the legacy RF-use fraction because offload is already reflected
in ``D_t``. RF propagation now has an explicit deterministic boundary containing
only geometry, blockage, shadowing, and fading inputs. The per-attempt risk
composition adds the current pool collision probability and population-mean
half-duplex exposure afterward, while retaining collision, half-duplex,
decoding, access, and total failure probabilities as separate diagnostics. It
does not sample an outcome or consume a random tape. The versioned matched
outcome-tape boundary now generates exactly four RF entries and one VLC entry
from root seed, trace ID, stable pair-episode ID, packet index, physical link,
mechanism, and attempt index. Every scalar draw has an independent namespace,
so population iteration and future mechanism additions cannot shift existing
draws. RF-n and DUP-n select the same immutable RF prefix, with DUP-n and VLC
sharing the packet's one optical entry; action selection never generates or
advances randomness. Actor observations now append the two-column mean-field
signal through a frame-ordered state machine. Frame ``t`` observations freeze
the previously queued signal before any current action, and the audited pool
response from frame ``t`` is promoted only when frame ``t+1`` begins. Reset is
encoded as ``[0, 0]`` while a measured empty frame becomes ``[0, 1]``. The
actor schema remains exactly the 35 local causal columns followed by delayed
mean RF-attempt fraction and validity; current demand, CBR, collision risk, and
action histograms are not appended. The named load-regime suite now exercises
the complete demand-to-feedback boundary at empty (zero demand), light load
(40 of 400 attempt resources), exact saturation (400 of 400), and overload
(800 of 400). It checks unclipped utilization, clipped CBR, contender and
hidden-contender counts, analytical collision probability, the overload flag,
and the next-frame actor suffix. In particular, overload remains explicit in
the unclipped utilization even though both bounded CBR and a fully committed
population's delayed mean-attempt fraction equal one. Monotonicity is now
checked at every adjacent integer demand from zero through 800 attempts while
holding 200 active pairs fixed. The sweep covers all three declared sensing
bands at sensed fractions zero, one-half, and one. Collision risk never falls,
is strictly increasing once a focal attempt has a contender, and continues to
increase from saturation to overload even while clipped CBR remains one.
Independent closed-form checks now cover zero demand, a lone focal attempt,
one below saturation, exact saturation, first overload, and twice-capacity
demand. They derive airtime, utilization, CBR, contenders, hidden contenders,
and collision probability directly from frozen primitives, using a stable
``log1p``/``expm1`` birthday calculation rather than the production helpers.
The zero-sensed-fraction limit also confirms that sensitivity-band differences
vanish. The legacy fixed-point allocator is intentionally not used as a numeric
oracle here because it solves a fractional allocation equilibrium rather than
the realized integer-reservation boundary; its oracle role remains in Phase 6.

### Objective

Make RF reliability depend on the joint actions selected in the current frame.

### Tasks

- [x] Recompute offered RF load after all population actions are known.
- [x] Map offered load to pool utilization, CBR, and collision probability using the validated RF model.
- [x] Combine contention risk with policy-independent RF propagation state.
- [x] Generate matched/counterfactual randomness where required for fair policy comparison.
- [x] Expose only delayed or measured congestion information to the next actor observation.
- [x] Test empty, light-load, saturation, and overload conditions.
- [x] Test monotonicity: increasing offered RF load must not reduce collision risk under fixed channel conditions.
- [x] Cross-check limiting cases against analytical calculations or the existing fixed-point oracle.

### Deliverables

- Action-coupled RF-pool model
- Collision/load validation suite
- Analytical limiting-case checks

### Completion gate

The RF-pool response is numerically stable, physically interpretable, monotonic in offered load, and consistent with reference calculations.

---

## Phase 5 — Mean-field environment

Status (2026-09-21): **complete**. The
environment boundary is frozen as a Gymnasium-shaped multi-agent frame protocol
without inheriting from ``gymnasium.Env``. It preserves ``reset(seed,
options)``, the five-part step result, separate termination/truncation
semantics, and ``close()``, while intentionally returning pair-aligned vectors
because the active population can change between decision frames.
``FrameObservation`` contains only canonical
stable IDs, the ``float32`` decentralized actor matrix, and boolean action
masks. ``FrameStepOutput`` separately aligns rewards and lifecycle flags to the
actors that just acted through ``transition_pair_ids``; the next observation
owns its possibly different IDs. Versioned schema construction derives and
asserts the configured 37 actor columns and nine actions. Validated arrays and
step metadata are immutable, empty frames retain zero-row contract shapes, and
the exact deviation from scalar Gymnasium is recorded in
``docs/PHASE5_FRAME_API.md``. A chronological variable-population binding now
uses Phase 2 active pair IDs as the sole row-order authority, requires exactly
one keyed actor row per active ID, and replicates the Phase 3 profile mask for
each row. It reports entered, continuing, and exited stable IDs across changing
populations, processes empty frames without dropping time, rejects frame gaps
or trace drift, and forbids a retired ID from reappearing without a new episode
identity. Reset clears identity history at the sampled-episode boundary. The
causal actor-observation assembler now adapts each simultaneous Phase 2 pair to
the existing noisy/delayed perception boundary, freezes all local rows before
accepting current outcomes, and appends only the preceding frame's mean-field
signal. Unavailable tracks remain explicit `None` rows for fallback handling
rather than fabricated vectors, including the physical trace-start frame before
the first latency-delayed awareness report arrives. Link feedback is accepted
once per active pair, only within the packet deadline, and only as bounded
reports for media actually used. The exact persistent nine-action index is
retained as `previous_action`, while reset clears tracks, pair histories, and
delayed population state together. Centralized training state is now
materialized in a separate immutable critic frame, never in
`FrameObservation`. It validates the exact actor/population-frame identity,
computes the 37-column mean only from frozen normalized actor rows, appends the
configured three-density one-hot and `log1p(N_t)`, and repeats that 41-column
suffix beside each local row to form the contract's 78-column reward/cost
critic input. Empty frames emit no critic rows or invented mean. The actor
tensor stays 37 columns and shares no storage with the training-only tensor.
The packet-outcome boundary now copies committed resource reward from the
audited action ledger, evaluates the selected RF retry prefix and VLC leg on
each identity-addressed matched tape, and emits immutable pair-aligned
``float32`` reward, sampled binary miss-cost, and conditional miss-risk arrays.
RF-n conditional risk is the current per-attempt risk raised to its reserved
retry count; DUP-n multiplies that packet-level RF risk by the selected VLC
risk. Early RF success stops sampled retry evaluation without refunding any
reservation. Mechanism outcomes, link diagnostics, and the RF-pool response
remain in step information and are absent from both actor and critic tensors.
Pair birth is now an explicit lifecycle boundary. Frame rows require the birth
flag exactly at pair episode step zero, and after the first sampled frame the
current stable-ID entrants must equal the declared births in both causal
assembly and API binding. Every entrant receives a newly allocated empty link
tracker; pre-existing state is rejected. Its first usable row therefore carries
zero-padded unmeasured qualities and histories, `-1` ages and previous
action/outcome, and zero consecutive misses. Missing causal tracks still emit
no row. A physical birth leaves continuing-pair histories and the preceding
frame's valid delayed population signal intact. The first sampled frame remains
the documented exception: pairs already underway in the source trace are new
to the rollout and begin with fresh local history without being relabelled as
physical births. A deterministic validation harness now composes trace replay,
causal actor rows, masked random/scripted actions, joint resource accounting,
the shared RF pool, action-independent physical channels, matched packet tapes,
selected-action outcomes, feedback, and return boundaries. On the real
``synthetic-d10-train-000`` artifact, random and cycle policies each completed
100 frames and 18,810 transitions; a fresh second pass reproduced each complete
report and fingerprint exactly. The four passes exercised 75,240 transitions
without an invariant failure. Results and limitations are recorded in
``docs/PHASE5_DETERMINISTIC_ROLLOUTS.md``. The train-only observation-
normalization workflow now freezes Welford count, mean, and second central
moment for every complete decision frame, transforms valid rows before action
selection, and batch-updates once only after the joint action validates. Four
encoded columns pass through unchanged; finite missing sentinels and padded
history values remain training samples in every other column. Unavailable rows
are excluded and must choose the configured fallback. Unfrozen validation/test
input is rejected, frozen evaluation cannot update state, and versioned
checkpoint restoration fails closed on schema or configuration drift. The
real 100-frame replay incorporated exactly its 18,669 learning-usable rows per
policy and reproduced normalized actor rows plus final checkpoint state on the
second pass. ``docs/PHASE5_OBSERVATION_NORMALIZATION.md`` records the workflow
and mechanical leakage checks.

### Objective

Combine trace replay, local observations, joint-action coupling, channel outcomes, rewards, costs, and lifecycle handling into one testable environment.

### Decision-frame sequence

```text
Load all active pairs
        ↓
Construct causal raw observations
        ↓
Transform with frozen training statistics
        ↓
Shared policy selects all actions
        ↓
Batch-update training statistics once
        ↓
Aggregate RF attempts
        ↓
Calculate pool load and collisions
        ↓
Evaluate RF and VLC outcomes
        ↓
Assign rewards and constraint costs
        ↓
Update action-dependent link feedback and delayed congestion
        ↓
Advance to the next population frame
```

### Tasks

- [x] Implement a Gymnasium-compatible API or document any intentional deviation.
- [x] Support variable numbers of active agents with masks and stable agent IDs.
- [x] Construct causal actor observations from trace state and past feedback only.
- [x] Keep centralized critic information separate from actor observations.
- [x] Produce reward, sampled binary miss cost, and simulator conditional-risk diagnostics.
- [x] Handle pair birth without fabricated history.
- [x] Handle pair termination and trace truncation correctly for return estimation.
- [x] Seed every stochastic component.
- [x] Add invariant checks for finite values, valid probabilities, valid actions, and legal lifecycle transitions.
- [x] Run long deterministic rollouts with random and scripted policies.

### Deliverables

- [x] Vectorized population environment
- [x] Environment checker and invariant suite
- [x] Deterministic rollout script
- [x] Observation-normalization workflow fitted on training data only

### Completion gate

Long rollouts show no future leakage, invalid action, NaN, probability violation, identity error, or incorrect episode boundary.

---

## Phase 6 — Baselines and oracle checks

### Objective

Establish whether RL has a genuine opportunity and define the comparisons required for a publishable claim.

### Required baselines

1. Always RF, including each permitted RF-attempt level where meaningful.
2. Always VLC.
3. Duplicate-all.
4. Observable geometry-threshold selector.
5. Contextual policy without temporal/link history.
6. Supervised optical-risk estimator plus analytical load allocation.
7. Analytical truth-risk equilibrium as a non-deployable oracle bound.

### Tasks

- [x] Implement every baseline through the same environment and accounting path.
- [x] Use matched trace splits and matched random numbers for policy comparison.
- [x] Verify expected ordering in simple/limiting scenarios.
- [x] Report reliability and resource metrics at each density.
- [x] Measure the gap between the best deployable baseline and oracle.
- [x] Test whether link history or population coupling creates a sequential advantage over contextual selection.

### RL go/no-go gate

Proceed to full PPO implementation and training only if at least one of these opportunities remains:

- A meaningful cost or RF-use gap exists between the strongest deployable baseline and the oracle.
- Temporal/link-history information improves decisions beyond a contextual policy.
- Population-coupled actions create congestion-management behavior that fixed-risk selection cannot express.

If none remains, revise the research question or environment before spending substantial training compute.

### Deliverables

- Reproducible baseline suite
- Oracle comparison
- Phase 6 opportunity report
- Explicit PPO go/no-go decision

### Completion gate

Resource accounting and baseline ordering are explainable, comparisons are statistically consistent, and a concrete learnable gap has been demonstrated.

---

## Phase 7 — Primal-dual PPO

### Objective

Implement a shared categorical policy that minimizes activation cost while learning separate reliability multipliers for each traffic density.

### Initial architecture

- Shared categorical actor over nine actions
- Reward critic
- Cost critic
- Two hidden layers of 64 units per network, subject to smoke-test revision
- Feed-forward policy initially; recurrence is postponed
- Separate nonnegative dual variable for each density
- Centralized critic inputs permitted only when explicitly documented

### Tasks

- [x] Implement masked categorical action sampling and deterministic evaluation.
- [x] Implement reward and cost generalized advantage estimation.
- [x] Distinguish true terminations from trace/time-limit truncations during bootstrapping.
- [x] Implement PPO clipped actor and critic updates.
- [x] Implement per-density dual ascent with nonnegative projection.
- [x] Decide and document whether the actor uses sampled binary costs, conditional risk, or a staged combination.
- [x] Log policy loss, value losses, entropy, KL divergence, clip fraction, explained variance, constraint estimates, and dual variables.
- [x] Save model, optimizers, duals, normalization state, configuration, seed state, and training counters in checkpoints.
- [x] Restore a checkpoint and verify bitwise-identical deterministic actions where practical.

### Required tests

- [x] GAE across termination and truncation boundaries
- [x] Cost-advantage and reward-advantage separation
- [x] PPO clipping behavior
- [x] Action-mask correctness
- [x] Dual update increases after violation and decreases/stays projected at zero after slack
- [x] Density-to-dual assignment
- [x] Checkpoint save/restore
- [x] Tiny learnable environment convergence

### Deliverables

- Primal-dual PPO implementation
- Training/checkpoint API
- Algorithm unit tests
- Tiny-environment learning test

### Completion gate

All mathematical unit tests pass, the learner solves a small known problem, and checkpoint restoration preserves the complete training state.

---

## Phase 8 — Training

### Objective

Train reproducible policies gradually, selecting checkpoints by validation reliability before resource cost.

### Training sequence

1. [x] Overfit a tiny deterministic environment to confirm the full learning path.
2. [x] Run short smoke training on one trace and one traffic density.
3. [x] Profile environment throughput, memory, and bottlenecks on the MacBook Pro M2.
   - [x] Materialize and train through bootstrap-valid internal truncations using
     the old episode ID's next physical observation.
4. [ ] Train jointly across densities 10, 20, and 30 vehicles per lane-kilometer.
   - [x] Build a versioned density-balanced rollout accumulator and execute one
     shared PPO/dual update across all three densities.
   - [x] Extend the one-iteration boundary to resumable multi-iteration training
     under the configured transition budget.
   - [x] Complete a two-update configured-trace checkpoint/resume pilot and
     audit counter, RNG, metric, hash, and immutable-artifact continuity.
   - [x] Add deterministic, checkpoint-resumable within-trace window progression;
     the versioned schedule now resets causal state at sampled boundaries,
     projects the hard budget over the selected interval, records wrap metadata,
     and passes configured split-versus-uninterrupted coverage auditing.
   - [x] Complete and audit the first configured seed-1001 joint-density run:
     265 iterations reached 9,998,802 of 10,000,000 transitions and exercised
     all three curriculum stages, but the reliability gate failed and blocks
     launching the remaining seeds with the unchanged hyperparameters.
   - [x] Add versioned, read-only pre-update constraint-pressure diagnostics by
     density, including reward, cost, dual-weighted, and combined advantages;
     action probabilities, masks, counts, and entropy; and prove that recording
     them leaves checkpoints, metrics, model state, and RNG state unchanged.
   - [x] Implement a versioned training-fitted causal state-regime coverage and
     nine-action counterfactual-feasibility audit that freezes normalization
     before validation and cannot open the test split.
   - [x] Complete the bounded `3 x 16` evidence-scale state-regime audit: all
     five regimes occur in both train and validation at campaign level, but
     only 4 of 30 strict split/density/regime cells meet the declared row and
     cluster minima; uncertainty is present once temporal windows are used.
   - [x] Freeze the coverage claim as campaign-level with density-conditioned
     support and add regime-conditioned PPO evaluation before changing
     constraint scaling. The bounded validation replay of the failed seed-1001
     checkpoint reports causal-regime action probabilities, exact
     policy-induced feasibility and miss risk, resource regret, and the three
     declared load sensitivities without opening the test split.
   - [x] Run the bounded constraint-pressure recovery experiment and require a
     material increase in feasible action mass before restarting seed 1001.
     Both dual-pressure arms passed the frozen validation gate; entropy alone
     failed. The predeclared rule selected dual initialization at 10, increasing
     row-weighted feasible action mass from 0.383729 to 0.590858 and reducing
     policy-expected risk from 0.190319 to 0.026301. This establishes learning
     response, not final `1e-4` feasibility; the next run is a fresh full
     seed-1001 campaign with that single selected change.
   - [x] Complete the fresh full seed-1001 run with density multipliers
     initialized at 10 and apply the frozen validation audit. The run reached
     9,998,802 transitions in 265 updates and reduced last-20 training risk by
     76--83% relative to the original pilot. Frozen validation risk fell by
     about 78%, and feasible action mass increased from 0.502278 to 0.655464,
     but all 13 observed density/regime cells remain 59--200 times above the
     `1e-4` target. Seed 1001 therefore fails the reliability gate and seeds
     1002--1005 remain blocked.
   - [x] Quantify the residual validation oracle-risk floor and separate
     unavoidable physical/load infeasibility from policy action regret before
     predeclaring another bounded recovery arm. The all-usable-row v2 replay
     closes `selected risk = minimum action floor + action regret`: regret
     explains 95.0%--99.5% of selected risk, while the fixed-policy-load floor
     passes at density 10 (`6.13e-5`) but fails at densities 20 (`2.23e-4`)
     and 30 (`4.46e-4`). The zero-other-RF-load floor is below target at every
     density, so the unresolved barrier is population RF-load coupling rather
     than an intrinsic focal-link/action-space floor. See
     `PHASE8_SEED1001_RESIDUAL_FEASIBILITY.md`.
   - [x] Compute a population-joint validation oracle by enumerating aggregate
     RF-attempt load and solving the exact one-action-per-pair assignment at
     each load. Use its per-density floor to decide between a coordinated
     learner/recovery arm and revision of the physical/action system. The
     exact frozen-validation floors are `5.40e-4`, `1.48e-3`, and `1.85e-3`
     at densities 10, 20, and 30, so every density fails the target even with
     omniscient joint control. See
     `PHASE8_SEED1001_POPULATION_JOINT_ORACLE.md`.
   - [x] Audit whether the mean-field RF pool matches the declared physical
     contention domain before interpreting the joint-oracle failure as system
     infeasibility. The current implementation pools all frame-wide attempts,
     while the actor, legacy physical model, and collision evidence use a
     transmitter-centred 200 m domain. Across 69,626 frozen validation rows,
     the median global/local active-flow ratio is 6.55 and 84.74% of globally
     pooled flows lie outside the focal domain; zero rows have a truly global
     200 m domain. The global-oracle result is therefore retained as a code-
     model result but superseded as a physical feasibility gate. See
     `PHASE8_RF_CONTENTION_DOMAIN_AUDIT.md`.
   - [x] Specify and implement pair-local RF contention with spatial reuse,
     pair-specific pool responses, geometry-aware sensing, endpoint-correct
     half-duplex accounting, and conservation across shared endpoints. Then
     rerun baselines and a feasibility oracle appropriate for overlapping
     local domains before authorizing more PPO training.
     - [x] Freeze and implement pair-local topology and action-coupled demand
       contract v1. The action-independent 200 m transmitter graph is stable,
       reciprocal, inclusive at the radius, pair-aligned, and empty-safe;
       selected RF reservations conserve exactly inside each overlapping
       domain; distant actions cannot change focal demand; and distinct flows
       sharing one transmitter remain distinct ledger reservations. This
       boundary is tested and is now wired through the authoritative atomic
       rollout assembler. See
       `PAIR_LOCAL_RF_CONTENTION_CONTRACT_V1.md`.
     - [x] Add pair-local geometric sensing visibility and a pair-specific
       sensed-fraction boundary without exposing simulator truth to the actor.
       Building obstruction is cached per undirected physical-transmitter edge;
       shared-transmitter flows remain distinct but locally known; and external
       sensed fractions are weighted by exact selected RF attempts, with a
       neutral value only when external demand is zero. The boundary is tested
       and live through the atomic rollout assembler. See
       `PAIR_LOCAL_RF_SENSING_CONTRACT_V1.md`.
     - [x] Produce pair-specific RF collision/CBR responses from local demand
       and prove load monotonicity and limiting cases in every declared band.
       All local reservations contribute occupancy, but only external physical
       transmitters contribute random collision contenders. Effective hidden
       load combines building-hidden attempts with declared sensing failures;
       the response preserves overload after CBR saturation and is tested over
       every integer external load from 0 through 800 in all three bands. It is
       live through the atomic rollout assembler. See
       `PAIR_LOCAL_RF_RESPONSE_CONTRACT_V1.md`.
     - [x] Replace population-mean half-duplex risk with endpoint-specific
       physical transmit activity while conserving multiple service flows.
       Every selected attempt is assigned once to its physical transmitter in
       canonical serialized order; shared-transmitter flows remain distinct;
       inbound traffic does not create transmit activity; and each focal flow
       receives the exact current duty cycle of its physical receiver. Endpoint
       overload remains explicit. The boundary is live in rollout. See
       `ENDPOINT_RF_SCHEDULE_CONTRACT_V1.md`.
     - [x] Compose pair-specific RF attempt risk from local collision,
       receiver-specific half-duplex exposure, and propagation without changing
       the matched outcome-tape contract. The versioned frame boundary covers
       exactly the RF-using pair subset, checks frame/timing/reservation
       agreement, preserves every mechanism as a diagnostic, and validates the
       analytical access and total-failure equations. It neither samples an
       outcome nor accepts or advances a random tape, so the identity-addressed
       v1 tape and its four RF draws remain unchanged. The boundary is tested
       and live in rollout. See
       `PAIR_LOCAL_RF_RISK_CONTRACT_V1.md`.
     - [x] Migrate packet outcomes, delayed feedback, baselines, and the
       feasibility oracle atomically to the pair-local response contract. One
       shared `LocalRFPhysicsModel` now assembles topology, geometric sensing,
       action-coupled load, pair responses, endpoint schedules, and attempt
       risks for rollout and counterfactual consumers. The feasibility
       evaluator exhaustively proves small joint spaces and returns a
       realizable candidate plus a certified optimistic lower bound for larger
       spaces, so an open optimality gap is reported as inconclusive rather
       than false infeasibility. See `PAIR_LOCAL_ROLLOUT_MIGRATION_V1.md`.
       Pre-migration PPO checkpoints are analysis-only and must not be resumed
       for optimization; any later learner starts fresh after the corrected
       feasibility gate passes.
     - [x] Isolate the effect of the accounting migration with matched
       fixed-action A/B replays at both 3 ms and 10 ms. All 18 declared cells
       reuse identical joint actions, RF/VLC truth, validation windows, and
       environment seed; only the legacy global/population-mean versus current
       pair-local/endpoint-specific accounting changes. The usable-row VLC
       negative controls are exact. Pair-local accounting reduces campaign
       mean conditional risk by 15.72%--31.50% across RF-involving 3 ms cells
       and 15.85%--29.35% across RF-involving 10 ms cells. It removes
       84.3%--85.4% of global utilization attributed outside the typical focal
       domain while correctly redistributing endpoint-specific risk rather
       than lowering every row. This validates the migration but is not a
       `1e-4` feasibility result. See
       `PHASE8_GLOBAL_LOCAL_ACCOUNTING_AB.md`.
   - [x] Predeclare and execute a bounded system-feasibility frontier around
     the certificate-aware pair-local joint evaluator. Vary explicit RF
     capacity, declared sensing band,
     named optical configuration, and fallback handling; identify the smallest
     scientifically defensible system change that passes `1e-4` at every
     density before authorizing another learner or policy seed. This task is
     now unblocked by the completed atomic local-contention migration. Exact
     feasibility claims require exhaustive completion; otherwise the frontier
     must retain the candidate/lower-bound optimality gap.
     The full frozen frontier completed on 2026-09-28. All 36 cells and all
     108 density-level evaluations are certified infeasible; no cell is merely
     inconclusive. There is no robust-feasible or Pareto-minimal design in the
     declared grid, the test split remains closed, and a new learner is not
     authorized. See `PHASE8_PAIR_LOCAL_SYSTEM_FEASIBILITY_FRONTIER.md`.
     - [x] Freeze the validation windows, 18-point physical grid, two fallback
       views, certificate-aware verdict hierarchy, robust training gate, and
       Pareto-minimal change rule before observing any frontier result. The
       declaration is fail-closed and no learner, checkpoint, or test trace is
       used. See `PHASE8_PAIR_LOCAL_SYSTEM_FEASIBILITY_FRONTIER.md`.
     - [x] Implement the versioned frontier executor and result-artifact
       contract, then pass a structural dry run without opening the test split.
       The artifact-backed dry run resolved all nine windows, both optical
       configurations, every effective RF capacity/sensing combination, and
       exactly 36 ordered cells without evaluating a channel frame. Execution
       is opt-in through `--execute`; the default CLI remains dry-run only.
     - [x] Execute all 36 predeclared evaluation cells, retain every open
       candidate/lower-bound gap, and apply the frozen training-authorization
       rule before starting any new policy seed. The resumable CPU execution
       completed every cell without opening the test split. All 36 cell
       verdicts are infeasible, the robust training gate failed, and training
       remains blocked. The diagnostic all-rows lower bounds are
       `2.271923e-4`, `6.895343e-4`, and `3.897709e-4` at densities 10, 20,
       and 30, respectively, so the next intervention must change per-link or
       architecture-level reliability rather than PPO hyperparameters.
   - [x] Predeclare an architecture-level reliability frontier that changes a
     mechanism capable of lowering the certified propagation floor. Quantify
     the required per-link improvement first; then bound physically
     interpretable RF-link and/or optical-diversity interventions. Keep PPO
     training and the test split blocked until a realizable actual-contract
     design passes `1e-4` at every validation density.
     - [x] Execute the predeclared RF-decoding reliability-scaling diagnostic
       at divisors `1x, 2x, 4x, 8x, 16x, 32x`. It replays the frozen validation
       truth once, calculates the optimistic lower bound without joint-action
       search, and cannot authorize training. See
       `PHASE8_RF_DECODING_RELIABILITY_SCALING.md`. Factor `1x` exactly
       reproduced the frozen frontier; both fallback views first pass at the
       declared `2x` point. The limiting continuous optimistic threshold is
       `1.620462x` at density 20. Training remains blocked because contention
       and half-duplex risk were intentionally excluded.
     - [x] Translate the required RF decoding improvement into physically
       interpretable link configurations with explicit coding, MCS, power, or
       independent-diversity assumptions. Freeze the configurations and their
       calibration evidence before running another certificate-aware joint
       feasibility frontier; do not treat the abstract divisor as deployable.
       - [x] Audit the active RF link calculation, standards anchors,
         calibration-artifact availability, and collision-pool allocation
         semantics. `PHASE8_RF_PHYSICAL_CALIBRATION_AUDIT.md` records the live
         `n=2419`, `k=2784` finite-blocklength input and finds that each link
         consumes all 24 RB while the collision model counts two 12-RB
         subchannels. The rate-1/3 block cannot fit one such subchannel, and
         the declared RF calibration artifact is absent. The audit therefore
         fails closed and starts no training.
       - [x] Freeze the full-10-MHz-carrier allocation contract and correct the
         physical pool mapping to 1/2/4 resources at 10/20/40 MHz. The baseline
         now has 200 rather than 400 candidates and repeats attempts at one
         carrier centre; only wider pools obtain inter-carrier frequency
         diversity. The corrected 36-cell declaration passed its structural
         dry run without evaluating frames. See
         `PHASE8_FULL_CARRIER_ALLOCATION_CONTRACT.md`.
       - [x] Complete the calibrated independent receive-diversity frontier
         and re-run only the affected certificate-aware feasibility evidence;
         mobility traces and completed state audits remain reusable.
         - [x] Freeze a literature-bounded SISO control plus two-branch MRC
           declaration with explicit antenna count, perfect-CSI assumption,
           complex branch-correlation sensitivity, secondary-chain loss
           sensitivity, shared-failure boundary, staged screening rule, and
           conditional claim boundary. The corrected 1/2/4 full-carrier
           source produces ten receive profiles and at most 360 predeclared
           evaluation cells. Structural validation evaluated zero frames and
           opened no test data. See
           `PHASE8_RECEIVE_DIVERSITY_FRONTIER_DECLARATION.md`.
         - [x] Implement the keyed correlated second fading branch and MRC
           link calculation, prove SISO equivalence and limiting cases, and
           connect the frozen receive profile to the pair-local evaluator.
           The primary stream remains bit-exact, only diffuse fading receives
           a separately keyed branch innovation, all access and large-scale
           mechanisms remain shared, and the frozen profile now reaches the
           authoritative deterministic rollout and joint-evaluation boundary.
           The structural validator instantiates 180 physical combinations
           without evaluating a frame. See
           `PHASE8_RECEIVE_DIVERSITY_PHYSICAL_MODEL.md`.
         - [x] Execute the propagation screen and certificate-aware frontier,
           retain every candidate/lower-bound gap, and apply the frozen
           headline-profile authorization rule before any new PPO seed.
           The roughly 2-hour-50-minute validation run screens all ten
           profiles and finds zero survivors. Every MRC profile passes density
           10 but fails densities 20 and 30. The headline lower bounds are
           `6.464405e-4` and `2.895417e-4`, respectively; even the best
           declared zero-loss sensitivities remain above budget. The surviving
           joint grid is therefore empty, training is not authorized, and the
           test split remains closed. See
           `PHASE8_RECEIVE_DIVERSITY_EXECUTION.md`.
     - [x] Decompose the failing density-20 and density-30 propagation tails by
       selected lower-bound action, actor usability/fallback status, RF
       propagation class, and VLC availability. The bounded replay exactly
       reproduces all four source means. At density 20, 16 of 23,204 rows carry
       effectively all risk; at density 30, 12 of 38,484 do. Every material
       row is actor-usable, selects `RF-4`, is RF NLOS, and has geometrically
       unavailable VLC. Wide and concentrated optical profiles have identical
       limiting means. This selects a predeclared 10 ms longer-block RF
       frontier with the existing four-attempt/nine-action contract as the
       next intervention; PPO and the test split remain blocked. See
       `PHASE8_PROPAGATION_TAIL_DECOMPOSITION.md`.
     - [x] Complete the 300 B / 10 ms / `1e-4` longer-block RF frontier before
       any joint frontier or PPO training. See
       `PHASE8_LONGER_BLOCK_RF_FRONTIER.md`.
       - [x] Freeze the 0.5, 1.0, 1.5, and 2.0 ms per-attempt candidates,
         resource-grid expectations, headline MRC receiver, optical profiles,
         validation windows, control-reuse rule, shortest-survivor rule, and
         no-training/no-test boundary.
       - [x] Implement fail-closed structural validation plus a candidate-level
         resumable propagation-only executor without changing the nine-action,
         four-attempt policy contract.
       - [x] Execute the frozen propagation screen, record the shortest
         survivor if one exists, and authorize only that candidate for the
         pair-local contention and half-duplex frontier. No candidate survives.
         The 2.0 ms QPSK row reduces the density-20 lower bound from
         `6.464405e-4` to `1.723841e-4` and makes density 30 pass, but density
         20 remains 1.724 times over budget. No joint cell or PPO run is
         authorized.
     - [x] Diagnose the residual density-20 tail for the 2.0 ms QPSK candidate
       and complete the deadline-edge blocklength threshold screen bounded by
       2.475 ms per attempt before adding any new candidate or changing the
       physical intervention. See
       `PHASE8_DEADLINE_EDGE_BLOCKLENGTH_THRESHOLD.md`.
       - [x] Freeze the density-20 source row, paired replay, five threshold
         anchors, exact integer-channel-use search, evidence hashes, and
         no-training/no-test boundary.
       - [x] Implement fail-closed source reproduction, residual-tail
         decomposition, resumable optical-profile execution, and explicit
         continuous-deadline versus full-slot-grid decisions.
       - [x] Execute both frozen optical profiles, record the exact first
         passing threshold if it exists, and select the next physical step
         without opening the joint frontier unless the current slot grid also
         passes. No threshold exists: the 2.475 ms continuous boundary reaches
         only `1.294405e-4` (1.294 times budget). Four of 23,204 transitions
         carry effectively all source risk; each is actor-usable, selects
         `RF-4`, is RF NLOS, and has occluded/out-of-FOV VLC. The next minimal
         task is a predeclared propagation-only screen combining the
         grid-realizable 2.0 ms QPSK block with all three already-frozen
         integrated zero-loss MRC correlation profiles.
     - [x] Complete the combined 2.0 ms QPSK and integrated zero-loss MRC
       propagation frontier before any new joint experiment or PPO run. See
       `PHASE8_COMBINED_RECEIVER_BLOCK_FRONTIER.md`.
       - [x] Freeze all three existing correlation profiles, both optical
         configurations, all validation densities/windows, and the
         worst-density-first selection rule without adding new physics.
       - [x] Freeze the exact `1e-4` scientific gate separately from a 10%
         exploratory near-feasible gate at `1.1e-4`; a near selection must
         never be reported as satisfying the target.
       - [x] Implement fail-closed structural validation, complete-grid
         propagation replay, profile-level resume checkpoints, and separate
         exact/near decisions. PPO and the test split remain closed.
       - [x] Execute the three-profile screen. If an exact or exploratory-near
         pair exists, send only the frozen best pair to the pair-local joint
         contention frontier before deciding whether to resume PPO. No pair
         reaches either gate. The independent-ideal zero-loss profile is best
         at density 20 with `1.182919e-4`: 18.29% above the exact target and
         7.54% above the frozen near boundary. The hardware-primary profile
         reaches `1.292880e-4`, while correlated stress reaches
         `2.154571e-4`. Densities 10 and 30 pass for every profile.
     - [x] Decide whether to stop at the frozen 10% boundary or record a
       user-directed exploratory override selecting the independent-ideal
       zero-loss/wide-optical pair. Under an override, run its pair-local joint
       contention frontier before PPO and never claim that it meets `1e-4`.
       The user authorized the exploratory override on 2026-09-29.
     - [x] Complete the selected pair's exploratory pair-local joint
       characterization before resuming PPO. See
       `PHASE8_EXPLORATORY_JOINT_OVERRIDE.md`.
       - [x] Freeze the selected 2.0 ms QPSK, independent-ideal zero-loss MRC,
         wide-optical pair and preserve its failed `1e-4` provenance.
       - [x] Freeze the already-declared maximum 4x full-carrier capacity,
         nominal/pessimistic/optimistic sensing bands, contract fallback, all
         validation densities/windows, and the explicit exploratory claim
         boundary.
       - [x] Implement fail-closed structural validation, resumable joint-cell
         evaluation, exact verdict reporting, and a separate user-directed
         exploratory-training authorization.
       - [x] Execute all three joint cells, record the nominal training-cell
         floor and sensing sensitivity, then freeze the exploratory PPO
         physical/training profile without opening the test split. The
         optimistic, nominal, and pessimistic worst-density candidate means are
         `1.245986e-2`, `1.303173e-2`, and `1.391849e-2`. Density 20 is proven
         infeasible in every cell; the nominal cell is 130.32 times the exact
         target. The override nevertheless authorizes separately labeled
         exploratory training, not an exact-feasibility claim.
     - [x] Freeze the exact nominal exploratory PPO configuration—2.0 ms QPSK,
       independent-ideal zero-loss MRC, wide optical, 4x full-carrier capacity,
       nominal sensing, and contract fallback—then run a bounded smoke campaign
       before any full multi-seed training. Evaluate learning against the
       realizable joint oracle rather than claiming that PPO can reach
       `1e-4`; keep the test split closed.
       - [x] Promote RF capacity, sensing band, and receive diversity into the
         resolved trainer configuration; preserve historical hashes whenever
         the new explicit fields equal the former SISO/one-carrier/nominal
         defaults, while keeping every non-default exploratory value
         hash-bearing.
       - [x] Freeze the exact `300 B / 10 ms / 1e-4` physical profile and an
         explicitly non-claim-bearing `5e-2 -> 3e-2 -> 2e-2` exploratory
         curriculum. The final `2e-2` training budget is above the nominal
         realizable joint-oracle floor (`1.303173e-2`); it does not replace the
         service/evaluation target.
       - [x] Run the fresh seed-1001 three-density smoke gate. It produced
         6,824 rollout transitions, 5,342 learning rows, all nine actions, 60
         optimizer steps, finite JSON metrics, directionally correct dual
         updates, and a hash-verified restorable checkpoint. See
         `PHASE8_EXPLORATORY_PPO_PROFILE_AND_SMOKE.md`.
5. [x] Apply the reliability curriculum:

   ```text
   1e-2 → 1e-3 → 1e-4
   ```

   - [x] Implement cumulative-transition stage selection and persist the active
     miss budget and boundary accounting in every iteration report.
   - [x] Execute and analyze the curriculum during the full seed-1001 campaign;
     `PHASE8_SEED1001_CURRICULUM_AUDIT.md` records artifact integrity,
     trace coverage, numerical stability, severe infeasibility, and the
     constraint-scaling recovery gate.

6. [ ] Add a `1e-5` target only as a declared secondary experiment after the `1e-4` pipeline is stable and statistically supportable.
7. [ ] Train five independent policy seeds.
8. [ ] Select checkpoints using validation feasibility first and resource cost second.
9. [ ] Freeze all choices before opening the test split.

### Initial configuration to profile

- Policy seeds: `1001, 1002, 1003, 1004, 1005`
- Initial transition budget: 10 million per seed
- Rollout size: 32,768 packet decisions
- Minibatch size: 1,024
- PPO epochs per update: 10
- Initial learning rate: `3e-4`
- Discount: `0.99`
- GAE lambda: `0.95`
- PPO clip ratio: `0.2`
- Initial entropy coefficient: `0.01`

These are starting values, not fixed scientific constants. Change them only using training/validation evidence, record every change in versioned configuration, and never tune on the final test split.

### Compute policy

The M2 is sufficient for environment development, tests, profiling, smoke runs, and likely small-to-medium feed-forward PPO experiments. A GPU is optional, not required for correctness. Decide whether full five-seed training needs external compute only after measuring transitions per second and estimating wall-clock time from the actual environment.

### Deliverables

- Tiny-overfit result
- Smoke-run report
- Throughput and wall-clock estimate
- Versioned full-run configurations
- Five-seed training logs and checkpoints
- Validation checkpoint-selection table

### Completion gate

Training is stable, runs are reproducible, diagnostics show no silent collapse, and at least one validation-feasible checkpoint is available for every declared density.

---

## Phase 9 — Final evaluation

### Objective

Evaluate frozen policies on untouched traces and determine whether the research claim is supported.

### Evaluation protocol

- [ ] Freeze code version, configuration, normalization statistics, checkpoints, and decision rules.
- [ ] Evaluate every policy seed on untouched test traces.
- [ ] Use independent mobility replicates as reliability clusters.
- [ ] Use matched random numbers for fair comparisons where valid.
- [ ] Report both pooled summaries and seed/replicate-level results.
- [ ] Apply the same feasibility test to RL and all baselines.
- [ ] Evaluate declared density and channel-model shifts.
- [ ] Run all required ablations.
- [ ] Record failures and infeasible cases rather than filtering them out.

### Required metrics by density and policy

- Deadline-miss probability
- Realized miss count and evaluated packet count
- One-sided cluster-aware reliability upper confidence bound
- RF attempts per packet
- RF-use fraction
- VLC-use fraction
- Duplication fraction
- Mean activation/resource cost
- RF-pool demand and utilization
- CBR and collision probability
- Performance near junctions and blockage transitions
- Results for every policy seed and mobility replicate
- Training and inference compute cost

### Required ablations

1. With versus without action-dependent link history.
2. Population-coupled versus fixed RF risk.
3. With versus without the mean-field/congestion signal.
4. Local-only versus centralized critic information during training.
5. Medium-only actions versus medium plus RF-attempt control.
6. Conditional-risk training versus sampled binary-cost training.
7. Densities outside the training support.
8. RF/VLC channel parameters outside the nominal training support.

### Statistical decision rule

For every declared density, a policy is feasible only when its one-sided cluster-aware reliability upper confidence bound is at or below the stated miss budget. Among feasible policies, lower activation cost and lower RF-pool use determine superiority. If no learned policy is feasible, the correct result is a failed constraint claim, not a cost comparison based only on point estimates.

### Deliverables

- Locked test-evaluation configuration
- Baseline, oracle, and learned-policy comparison tables
- Reliability confidence analysis
- Ablation and sensitivity results
- Reproducibility manifest
- Paper-ready figures and tables generated from immutable result files

### Completion gate

At least one frozen learned policy meets the statistical reliability requirement at every claimed density and improves cost or RF-pool use over the strongest feasible deployable baseline. Otherwise, report the limitation and narrow or revise the claim.

---

## Phase dependencies

```text
Phase 0: reproducible repository
   ↓
Phase 1: frozen environment contract
   ↓
Phase 2: population-frame trace replay
   ↓
Phase 3: joint action/resource ledger
   ↓
Phase 4: action-coupled RF-pool dynamics
   ↓
Phase 5: complete mean-field environment
   ↓
Phase 6: baselines, oracle, and RL go/no-go
   ↓
Phase 7: primal-dual PPO
   ↓
Phase 8: staged multi-seed training
   ↓
Phase 9: locked final evaluation
```

Later phases may be scaffolded early, but no phase should be treated as scientifically complete before its dependency gates pass.

## Experiment hygiene

- Use configuration files as the source of truth for model, environment, training, and evaluation settings.
- Store the Git commit, configuration hash, trace split, seed, package versions, and machine information with every run.
- Fit observation normalization on the training split only and save it with checkpoints.
- Never select hyperparameters or checkpoints using final test results.
- Preserve raw per-packet or per-cluster evaluation summaries needed to recompute confidence bounds.
- Separate exploratory runs from confirmatory final runs.
- Use identical evaluation code paths for learned policies and deployable baselines.

## Main research risks and responses

| Risk | Evidence to monitor | Response |
|---|---|---|
| No RL advantage over strong baselines | Baseline-oracle gap is negligible | Stop at Phase 6 and revise the research question |
| Sparse reliability violations destabilize learning | Cost critic and dual estimates have extreme variance | Use validated conditional-risk signals for training while retaining sampled misses for final evaluation |
| Policy exploits noncausal simulator state | Ablation or feature audit reveals future/truth information | Remove the feature and repeat training |
| RF population feedback is modeled incorrectly | Load monotonicity or limiting-case tests fail | Do not train; repair Phase 4 first |
| One policy hides density-specific violations | Aggregate performance passes while one density fails | Maintain separate density constraints and dual variables |
| Test leakage | Test traces influence tuning or normalization | Invalidate affected result and rerun with frozen choices |
| Full runs are too slow locally | M2 throughput estimate implies impractical wall time | Optimize/vectorize first, then move only full runs to suitable external compute |
| Statistical evidence is too weak at very low miss rates | Confidence upper bound remains above the target despite few observed misses | Increase independent evaluation exposure or narrow the reliability claim |

## Deferred scope

The following items are intentionally postponed until the synthetic-trace study is complete:

- Real-world mobility or communication datasets
- Calibration against real RF/VLC measurements
- Communication-dependent vehicle motion
- Agent-specific multi-agent networks
- Recurrent policy architecture
- Hardware-in-the-loop or road deployment

These are future extensions, not prerequisites for demonstrating the first population-coupled RL result.

## Immediate next step

Phases 2 and 3 are complete. Phase 4 now maps complete current-frame joint
actions to RF-pool load and combines the resulting per-attempt contention risk
with a deterministic, policy-independent propagation/decoding result. The
combined risk preserves separate mechanism diagnostics. Its versioned,
identity-addressed outcome tape fixes four RF entries and one VLC entry before
action choice, preserves the RF-n/DUP-n prefix rule, and is independent of
population iteration order. A frame-ordered feedback state now appends only the
one-frame-delayed mean RF-attempt fraction and validity flag to the 35-column
local observation. A named four-regime suite now validates the complete path
from current joint demand through RF-pool diagnostics to that delayed actor
suffix. Adjacent-load sweeps now establish collision-risk monotonicity through
twice the headline pool capacity under every declared sensing band and three
fixed sensed-fraction conditions. Independent stable closed-form calculations
now verify the RF-pool response at its zero-load, focal-only, saturation, and
overload limits, completing Phase 4. Phase 5 now has a typed, validated
Gymnasium-shaped multi-agent frame API and an explicit record of its necessary
scalar-API deviation. A chronological population binding now preserves stable
pair identity and mask alignment through entries, continuations, exits, and
empty frames. A frame-ordered causal assembler now builds each local row from
noisy delayed trace perception, retains only past action-dependent link
feedback, appends the preceding frame's population signal, and represents a
missing causal track without inventing a numeric observation. A separate
training-only critic boundary now constructs and validates the 78-column
centralized tensor without altering the 37-column actor API. Pair-aligned
packet outcomes now provide committed resource reward, realized binary miss
cost, and selected-action conditional miss risk while retaining current RF/VLC
truth only as simulator diagnostics. Pair-aligned return boundaries now keep
natural termination, internal truncation, and physical trace truncation
distinct; require final observations exactly for valid internal bootstraps;
stop recursive advantages at every reset; and release pair-local state only
after the final packet outcome closes. A single reset-seed authority now binds
causal sensing, matched packet tapes, noisy feedback, correlated shadowing, and
correlated fading to the root seed plus stable trace/pair/packet/mechanism
identity. Pair ordering, population size, source ordering, and NumPy global RNG
state cannot shift those draws. Runtime invariant boundaries now reject
non-finite targets, invalid probabilities, malformed or masked actions, and
illegal cross-frame lifecycle transitions before they enter a rollout buffer.
Phase 5 is complete: its task checklist, deliverables, invariant suite,
normalization leakage checks, checkpoint-state round trip, and long-rollout
completion gate all pass. Phase 6 is also complete: every required baseline
runs through the shared path with matched randomness, reliability-first density
metrics, a guarded deployable-to-oracle comparison, and a sequential-opportunity
report. The complete held-out population evidence produces a Phase 6 PPO gate
decision of `go`; the bounded history sample remains diagnostic. Phase 7 is
complete: the independently tested actor, critics, estimators, PPO updater,
dual ascent, metrics, and complete checkpoint state now pass an end-to-end
tiny-CMDP test whose constrained and reward-only optima disagree. Phase 8 now
has a reproducible one-iteration smoke run and a three-repeat CPU performance
profile on the real density-10 training trace. The M2 profile measures a median
450.5 environment transitions/s and estimates 6.90 core-compute hours per
10-million-transition seed; the environment, not PPO, is the bottleneck. The
internal-truncation prerequisite is now closed: current feedback is applied
before the old episode's next physical observation is materialized, the old
history is released only afterward, normalization is read-only for that extra
row, and reward/cost critics evaluate it with the ordinary next population's
centralized summary. Recursive GAE still stops at the reset. The first
joint-density vertical slice cycles configured training replicates in
deterministic density-balanced rounds, adaptively sizes complete bounded
segments toward the packet target, performs one shared PPO/dual update, and
publishes restorable state plus a versioned report. That boundary is now
resumable across immutable per-iteration checkpoints: models, optimizers,
density duals, normalization, counters, source schedule, and named random
streams continue exactly; metrics append without rewriting prior evidence; the
reliability curriculum advances from cumulative acted transitions; and exact
pre-round accounting prevents the configured transition budget from being
crossed. Split-versus-uninterrupted equivalence and budget-tail behavior are
covered by integration tests. A two-update configured-trace resume pilot also
passed checkpoint, counter, dual, RNG, metric-order, restoration, and
artifact-immutability audits, then exposed a blocking frame-zero coverage
defect. That defect is now closed by a versioned deterministic window schedule:
nonzero windows reset causal histories without rewriting physical lifecycle,
late Parquet ranges are filtered directly, budget projection is interval-aware,
and v2 reports persist every start/end/cycle/wrap decision. A second configured
audit sampled frames 0, 997, 4,099, and 5,096, reached 56.8% through the time
axis in two updates, and produced byte-identical checkpoints and metrics for
split/resumed versus uninterrupted execution. The first full seed-1001 run now
reached 9,998,802 of 10,000,000 configured transitions over 265 updates, all
nine training traces, and all three curriculum stages. Its artifacts,
checkpoints, trace windows, and numerical diagnostics pass engineering audits,
but its final-20 conditional miss estimates remain approximately 0.065--0.072
under a `1e-4` target while 99.58% of actions concentrate on `RF-1` or `VLC`.
The run is therefore an engineering pilot, not a selectable paper seed. The
v3 iteration report now adds a versioned pre-update constraint-pressure record
whose enabled/disabled paths produce byte-identical checkpoints and metrics.
The bounded `3 x 16` state-regime audit now shows all five contexts in both
train and validation at campaign level, including uncertainty once causal
temporal windows are used. Support is density-dependent: only 4 of 30 strict
split/density/regime cells meet 10,000 rows plus 200 clusters, and density 10
has essentially no moderate-RF or heavy-contention/optical-permitted context.
The counterfactual oracle also does not reproduce the proposed hand-written
action table: RF-2/RF-3 are exceptional, while VLC, RF-1, RF-4, and DUP-4 carry
nearly all selections as load changes. The coverage claim is now frozen as
campaign-level with density-conditioned support, and the bounded seed-1001
validation replay reports regime-conditioned policy probabilities, exact
policy-load feasibility, conditional risk, and resource regret. It confirms
context sensitivity but also severe constrained failure: actual regime risks
are approximately 0.024--0.101 under a `1e-4` budget, and feasible
deterministic selections range from 20% to 80%. The bounded constraint-pressure
recovery experiment is now complete: dual learning-rate 5 and dual
initialization 10 both pass the predeclared feasible-mass gate, entropy 0.05
does not, and the selection rule chooses initialization 10. The resulting fresh
full seed-1001 run is now complete: it materially improves training and frozen
validation behavior, avoids RF-1 collapse, and remains numerically stable, but
all 13 observed validation density/regime cells fail the `1e-4` reliability
gate. The residual policy concentrates on VLC and RF-2 while counterfactual
feasibility frequently requires RF-4 or DUP-4. The residual-feasibility
diagnosis now shows that 95.0%--99.5% of selected risk is action regret, but
the unilateral minimum-action floor under current population load still
exceeds `1e-4` at densities 20 and 30. The optimistic VLC-offload floor passes
at every density, whereas uniform RF-4 pressure fails severely. Seeds
1002--1005 remain blocked. The exact population-joint oracle found global-pool
validation floors of `5.40e-4`, `1.48e-3`, and `1.85e-3` at densities 10, 20,
and 30. The subsequent RF contention-domain audit now limits that conclusion:
the mean-field environment pools the complete Manhattan frame even though the
actor, legacy physical model, and collision evidence define a 200 m local
domain. The median global/local active-flow ratio is 6.55 and 84.74% of pooled
flows lie outside the focal domain. The global-oracle result remains correct
for the implemented code but is superseded as a physical feasibility gate. No
further PPO recovery arm or capacity frontier is authorized yet. Pair-local RF
contention contract v1 freezes the action-independent 200 m topology plus
exactly conserved action-coupled local demand. Pair-local sensing contract v1
adds deterministic Manhattan building visibility and an exact attempt-weighted
external sensed fraction while preserving actor information boundaries.
Pair-local RF response contract v1 maps every local domain to its own
utilization, CBR, effective hidden load, and analytical collision probability,
with limiting cases and adjacent-load monotonicity established in every sensing
band. Endpoint RF schedule contract v1 assigns all selected attempts exactly
once to physical transmitters, serializes shared-transmitter flows without
merging them, and replaces population-mean half-duplex exposure with the focal
receiver's current transmit duty cycle. Pair-local RF attempt-risk contract v1
combines each focal collision response, exact receiver duty cycle, and
propagation row into independently auditable access and total per-attempt
probabilities without consuming randomness or altering the matched-tape
schema. The atomic migration is now complete: one authoritative assembler
drives packet outcomes, one-frame-delayed aggregate feedback, analytical
baselines, state-regime counterfactuals, and the population-joint feasibility
evaluation. The old global RF-pool module remains only for historical contract
tests and archived analyses; it is no longer in the live rollout path. Because
overlapping local domains destroy the former scalar-load separability, the
corrected feasibility evaluator is exact only when it exhausts the declared
joint space. Larger frames publish a realizable candidate, a certified
zero-contention lower bound, and the remaining optimality gap. The bounded
pair-local frontier and RF-scaling diagnosis are now complete, and the
full-carrier allocation correction plus receive-diversity experiment
declaration, physical model, and resumable executor are complete. The bounded
propagation screen eliminates all ten receive profiles: every MRC profile
passes density 10 but fails densities 20 and 30, including headline bounds of
`6.464405e-4` and `2.895417e-4`. The survivor grid is empty, so no joint cells
run, the test split remains closed, and PPO remains unauthorized. The
propagation-tail decomposition now localizes effectively all failed lower-bound
risk to a handful of actor-usable, RF-NLOS rows where VLC is geometrically
unavailable and the optimistic oracle already selects `RF-4`. The bounded 300
B / 10 ms / `1e-4` longer-block RF frontier is now complete. It monotonically
improves the propagation bound and makes density 30 pass from 1.5 ms onward,
but even the 2.0 ms candidate leaves density 20 at `1.723841e-4`. The
deadline-edge threshold screen is now complete: its best possible continuous
mean at 2.475 ms is `1.294405e-4`, so no threshold passes and the current
full-slot grid also remains infeasible. The next minimal task is to predeclare
a combined 2.0 ms QPSK plus integrated zero-loss two-branch MRC propagation
screen across all three previously frozen correlation levels. That combined
screen is now complete. Its best pair, independent-ideal zero-loss MRC at 2.0
ms QPSK, reaches `1.182919e-4`; the hardware-primary pair reaches
`1.292880e-4`. Neither the exact target nor the frozen 10%-over exploratory
gate passes. The user has now explicitly authorized a separately labeled
exploratory continuation with the best pair. Its three-cell pair-local joint
characterization is complete at the maximum already-declared full-carrier
capacity. The nominal realizable worst-density mean is `1.303173e-2`, about
130.32 times the target, and density 20 is certified infeasible. Exploratory
PPO remains authorized only to study hybrid-policy learning and oracle gap, not
to claim `1e-4`. A matched 18-cell global-versus-local accounting A/B is also
complete at both 3 ms and 10 ms. Its exact VLC negative controls and
15.72%--31.50% (3 ms) and 15.85%--29.35% (10 ms) RF-involving risk reductions
confirm that the pair-local/endpoint correction materially benefits the hybrid
system, but do not change the feasibility claim. The immediate task is to
freeze the exact nominal 10 ms training profile and pass a bounded smoke
campaign while the test split stays closed.
