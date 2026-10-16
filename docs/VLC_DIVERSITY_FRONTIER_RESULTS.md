# VLC Diversity Frontier Final Results

## Final decision

The frozen receiver-only VLC diversity frontier does **not** make the 300 B / 10
ms / `1e-4` system feasible. Its best realizable propagation-only result remains
`1.182919e-4` at density 20, 18.29% above the budget (a 15.46% reduction from
that result would be needed to reach the boundary). Because this is already an
optimistic lower bound with RF contention and endpoint half-duplex removed,
the VD4 gate fails. VD5 joint feasibility and VD6 PPO were therefore not run.

This is the planned scientific stop rule, not an incomplete simulation. The
side-project branch should be retained as a negative/mechanism result and not
merged into `main` as a feasible profile.

The completed artifact is
`artifacts/evaluations/vlc_diversity_propagation_frontier.json`, SHA-256
`98d02f1f05f0841f88613140d250c1a38976522314433ec3a4e141d4f07b8492`.
It uses all nine frozen validation windows, evaluates no test data, loads no
actor/checkpoint, and performs no training.

## Propagation frontier

The table reports the oracle's optimistic hybrid propagation-only mean. Densities
10 and 30 fall to the numerical RF model floor under the independent-ideal,
zero-loss two-branch RF receiver. Those values must not be interpreted as
measured reliability.

| Physical cell | d10 | d20 | d30 | All-density gate |
|---|---:|---:|---:|---:|
| 2.4 ms VLC control | `5.241e-61` | `1.182919e-4` | `1.795e-61` | fail |
| 4.8 ms coded VLC | `5.241e-61` | `1.182919e-4` | `1.795e-61` | fail |
| 7.2 ms coded VLC | `5.241e-61` | `1.182919e-4` | `1.795e-61` | fail |
| 9.6 ms coded VLC | `5.241e-61` | `1.182919e-4` | `1.795e-61` | fail |
| Three-branch angular receiver bank | `3.719e-61` | `1.182919e-4` | `1.325e-61` | fail |
| Two placements, shared blockage | `5.241e-61` | `1.182919e-4` | `1.795e-61` | fail |
| Two placements, scene-correlated blockage | `5.241e-61` | `1.182919e-4` | `1.795e-61` | fail |

At density 20, longer coding reduces standalone mean VLC miss only from
`0.278513` to `0.278461`; it changes already-decodable clear paths and leaves
the joint RF-hard/VLC-unavailable tail untouched. The angular bank improves
standalone VLC miss to `0.199942` and reduces receiver-FOV failures, but its
RF-4-risk-weighted VLC miss remains exactly `1.0`: every row carrying material
RF-4 propagation risk still has no usable optical path.

The scene-correlated upper receiver lowers aggregate geometric outage from
9.322% to 9.098%, but the branch's mean miss even when unblocked is 0.9146.
Its higher placement changes vertical beam sampling and does not produce a
useful complementary path on the limiting rows. Consequently, its aggregate
standalone mean is unchanged at `0.278513` and its RF-weighted miss remains
`1.0`.

The C3 marginal-independent calculation reaches `3.0222e-5` at density 20,
but it is deliberately non-realizable: it breaks the shared scene correlation
instead of constructing a second physical path. It cannot proceed to VD5 or
PPO. Its value is diagnostic—it shows that **decorrelation from the RF-hard
geometry**, not simply adding detectors, is the useful lever.

D0 is the unchanged headlamp control. D1 was not evaluated because there is no
calibrated auxiliary-transmitter pattern and no versioned cost for an extra
transmitter activation. Inventing either would violate the contract.

## Do RF-3, RF-4, DUP-3, or DUP-4 solve the target?

They help, but they do not solve it. In the limiting density-20 propagation
screen:

| Action | Mean propagation-only miss | Multiple of `1e-4` |
|---|---:|---:|
| RF-3 | `1.207451e-4` | 1.207× |
| RF-4 | `1.182919e-4` | 1.183× |
| DUP-3 | `1.207451e-4` | 1.207× |
| DUP-4 | `1.182919e-4` | 1.183× |

The fourth RF attempt improves on the third by only about 2.03%. DUP-3 and
DUP-4 exactly equal their RF-only counterparts in the material tail because
VLC miss probability is one on those RF-hard rows. Thus maximum duplication
cannot turn this physical profile into a `1e-4` system.

The pair-local joint results tell a complementary but different story:

| Density | RF-3 | RF-4 | DUP-3 | DUP-4 | Best of these |
|---:|---:|---:|---:|---:|---:|
| 10 | `2.8357e-3` | `1.4751e-3` | `1.6218e-3` | `8.6931e-4` | DUP-4 |
| 20 | `3.1614e-2` | `2.7957e-2` | `8.5210e-3` | `7.5800e-3` | DUP-4 |
| 30 | `7.4104e-2` | `7.3644e-2` | `1.3360e-2` | `1.3496e-2` | DUP-3 |

Here duplication is very beneficial because VLC rescues many ordinary
RF-contention/half-duplex failures. More RF is not monotonic, however: at
density 30, DUP-3 is slightly better than DUP-4 because the fourth reservation
adds local load and half-duplex exposure. A future PPO can learn this adaptive
resource tradeoff, but it cannot overcome the missing optical path in the rare
propagation tail.

## What would have to change to pursue `1e-4`

Small receiver-only parameter changes are exhausted by this declared grid. A
credible continuation must change the failure support rather than improve
already-successful rows:

1. **Create a genuinely decorrelated optical path.** Examples are a calibrated
   roof/side/rear auxiliary emitter, a second transmitter with distinct
   orientation, infrastructure-assisted VLC, or a relay. It must be available
   specifically on the RF-NLOS rows where the present headlamp path is
   occluded/misaligned. It needs a measured or defensibly calibrated radiation
   pattern, power budget, blockage correlation evidence, and a separately
   charged activation/action contract.
2. **Validate the candidate on the RF-risk-weighted tail first.** A lower
   standalone VLC mean is insufficient. The required metric is VLC miss
   conditioned and weighted by RF-3/RF-4 risk; it is currently `1.0` at d20.
3. **Then address joint RF access.** Even if propagation passes, the previous
   nominal pair-local joint means are `8.58e-4`, `7.47e-3`, and `1.303e-2`.
   Reaching end-to-end `1e-4` would additionally require much larger optical
   offload and/or an explicitly modeled scheduling/coordination change that
   reduces contention and endpoint half-duplex. Receiver diversity alone does
   neither.
4. **Alternatively redefine the research claim.** The existing system is
   suitable for exploratory PPO that studies adaptive RF/VLC selection,
   resource cost, regret, and density-dependent behavior, while reporting the
   best attainable reliability rather than claiming the `1e-4` constraint is
   met.

Adding an RF fifth attempt is not a clean fix under the current profile: four
2 ms attempts already occupy 8 ms, the marginal RF-3-to-RF-4 propagation gain
is small, and extra reservations worsen the pair-local contention and
half-duplex terms. It would also require a new action and matched-tape contract.

## Gate record

- VD0 provenance: pass.
- VD1 exact baseline/failure reconciliation: pass.
- VD2 physical/action/randomness contract: pass.
- VD3 implementation and invariants: pass.
- VD4 propagation gate: fail at density 20; no realizable survivor.
- VD5 pair-local joint frontier: not executed by design after VD4 failure.
- VD6 PPO smoke: not authorized; no candidate and no override.
- VD7 evidence package: complete; retain this branch as a negative result.

The validation split was used for bounded design selection. Confidence
intervals and real-world certification are not claimed: these are mean
conditional model risks on synthetic traces, not enough independent rare-event
observations to empirically demonstrate 99.99% reliability. The test split
remains closed because no final feasible system was selected.

The final repository regression produced 1,650 passes and 30 skips. Four
pre-existing structural tests failed only because this isolated Git worktree
does not contain the ignored multi-gigabyte trace directories and three nested
historical result artifacts at their default relative paths; this is the same
worktree-evidence limitation recorded at VD1. The VD2--VD4 contract, physics,
rollout, accounting, progress, and frontier tests all pass, as do Ruff and
strict mypy for the new implementation.
