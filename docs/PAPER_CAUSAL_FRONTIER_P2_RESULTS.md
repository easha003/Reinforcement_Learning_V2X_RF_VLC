# P2 results: matched, development-only causal versus PPO comparison

Status: completed, 2026-10-19. Five P1-frozen causal finalists ran on 12
previously examined validation traces (four per density) at three eight-frame
windows per trace: 180 causal policy-owned windows. The 21 T3 comparator
policies were reused from their completed matched windows after provenance,
frame, aggregate, and packet-tape checks. Each policy retained its own
sequential feedback and recomputed joint contention. No PPO training,
independent confirmation, or test evaluation occurred. Results:
`artifacts/evaluations/paper_causal_development_v1/result.json` (SHA-256
`66edac8ad3a3df4fda970a5cd68b11cf07f210040d6be3792d843365778c3820`).
Paired whole-trace analysis:
`artifacts/evaluations/paper_causal_development_v1/analysis.json`.

The metrics are conditional **end-to-end deadline-miss probability** for
300-byte packets with a 10-ms deadline, and reserved RF attempts per eligible
packet. Budgets below are exploratory decision thresholds, not standards
compliance or field reliability claims.

| Exploratory all-density budget | Feasible causal policies | Feasible unguided PPO checkpoints | Lowest-RF causal rule | Equal-density RF reservations/packet |
| --- | ---: | ---: | --- | ---: |
| `3e-3` | 4 | 0 | `causal-t4-DUP-3` | 1.465144 |
| `5e-3` (primary) | 6 | 0 | `causal-t4-DUP-2` | 1.151552 |
| `1e-2` (sensitivity) | 6 | 7 | `causal-t4-DUP-2` | 1.151552 |

At the primary `5e-3` budget, `causal-t4-DUP-2` meets all densities:

| Density | Causal conditional miss | Causal RF/packet | Unguided PPO-009 conditional miss | PPO-009 RF/packet |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 0.002354 | 1.505244 | 0.004690 | 1.574690 |
| 20 | 0.003288 | 1.087269 | **0.005371** | 0.929458 |
| 30 | 0.003148 | 0.862143 | 0.003567 | 0.619497 |

The prior frozen causal rule used 1.903227 RF reservations/packet on the same
development traces. The tuned causal rule uses about **39.5% less RF** while
remaining below `5e-3` at every density, though its miss probabilities are
higher than the old rule's. None of the nine unguided or nine guided pilot
checkpoints meets `5e-3` at all densities. Thus P2 gives **no matched-budget
PPO resource-saving claim at the primary budget**. Density 20 is not
physically infeasible at this budget in these modeled scenes: the causal rule
achieves 0.003288 there.

At `1e-2`, the lowest-RF feasible unguided checkpoint is `unguided-009`, at
1.041215 equal-density RF reservations/packet, about 9.6% below the selected
causal rule. This is a *looser-budget, development-only* result, not a win at
`5e-3`: PPO has higher miss at **all** densities and also uses **more** RF
at density 10 (1.574690 versus 1.505244). Paired trace bootstrap estimates
for causal-minus-PPO RF reservations are −0.0694 at density 10
(95% interval −0.0960 to −0.0491), +0.1578 at density 20
(+0.1441 to +0.1715), and +0.2426 at density 30
(+0.2370 to +0.2483). PPO-minus-causal conditional miss is positive at
all three densities. These intervals resample only four already-examined
traces per density; they are exploratory and cannot certify rare-event
reliability or independent generalization.

Density-20 action counts suggest a control-allocation issue worth diagnosing:
the causal rule chose VLC for 58.7%, DUP-2 for 28.2%, and DUP-4 for 13.1% of
packets; `unguided-009` chose VLC for 53.8%, RF-2 for 36.1%, DUP-1 for 6.6%,
and DUP-4 for 3.5% (other actions negligible). This is **consistent with**
less RF/VLC backup in the PPO policy, but aggregate action shares do not prove
which states or failures caused its misses. Both policies recorded zero
optical-service denials in these windows, so that counter is not the observed
explanation for their difference. Packet/state-conditioned diagnosis is the
next bounded task before proposing new PPO training.

The guided PPO pilot remains stopped by its predeclared T3 gate. P2 cannot
retroactively revive it. The independent test split remains unopened; no
conference-paper superiority claim follows from this development comparison.

Reproduce the paired analysis without simulation:

```sh
PYTHONPATH=src:scripts ../.venv/bin/python scripts/analyze_paper_causal_development.py
```
