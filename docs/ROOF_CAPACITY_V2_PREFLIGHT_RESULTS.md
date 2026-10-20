# Roof-VLC capacity v2 matched preflight

Status: completed, development-only, 2026-10-20. No test split or new PPO
training was opened. The [machine-readable result](../artifacts/evaluations/roof_capacity_v2_preflight/result.json)
replays the frozen validation replicate 000 at densities 10/20/30: three
16-frame windows per density. New roof v2 and archived roof v1 use identical
packets, actions, RF reservations, optical activation costs, and matched random
tapes. The only change between these two arms is finite optical scheduling.
Primary results are the corresponding archived 10-ms reference.

| Density | Policy | Primary miss | Roof v1 miss | Roof v2 miss | Roof v2 RF attempts/packet | Roof v2 cost/packet |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 10 | Fixed DUP-4 | 8.58e-4 | 7.92e-4 | 7.72e-4 | 4.00 | 13.00 |
| 10 | Causal offload | 4.56e-3 | 2.51e-2 | 2.32e-2 | 2.72 | 11.72 |
| 10 | Oracle offload | 1.38e-4 | 1.28e-2 | 4.37e-3 | 1.89 | 10.89 |
| 20 | Fixed DUP-4 | 7.47e-3 | 6.21e-3 | 6.15e-3 | 4.00 | 13.00 |
| 20 | Causal offload | 2.28e-3 | 1.48e-2 | 1.35e-2 | 1.58 | 10.58 |
| 20 | Oracle offload | 3.25e-4 | 6.61e-3 | 4.45e-3 | 0.99 | 9.99 |
| 30 | Fixed DUP-4 | 1.33e-2 | 1.15e-2 | 1.12e-2 | 4.00 | 13.00 |
| 30 | Causal offload | 1.52e-3 | 1.49e-2 | 1.16e-2 | 1.04 | 10.04 |
| 30 | Oracle offload | 2.10e-4 | 1.03e-2 | 6.47e-3 | 0.67 | 9.67 |

Roof v1 denied 136/289/577 optical requests at densities 10/20/30. The
capacity-aware roof v2 denied only 53/164/371, exactly the unavoidable count
for two 4.8-ms endpoint slots on these frames. The fixed DUP-4 roof v2 policy
is slightly more reliable than fixed primary DUP-4, but activates a 9-unit
optical bundle instead of the primary's 1-unit bundle (total action cost 13
versus 5). It does not establish a useful miss/resource frontier by itself.
Both causal and truth-assisted roof-v2 offloading remain less reliable and
costlier than their primary-VLC counterparts. The oracle arm uses hidden
outcomes and is diagnostic only, not a deployable controller.

An optimistic bound clarifies why admission of the remaining denied requests
is insufficient on its own. Even if every denied optical request caused one
miss and an RF fallback repaired every such miss without adding RF contention,
the maximum absolute miss reduction is 53/7,938 = 0.0067 at density 10 and
164/23,204 = 0.0071 at density 20. The observed causal roof-v2 minus primary
gaps are 0.0186 and 0.0112, respectively. This bound does not predict the
actual fallback effect; it only excludes denial-only repair as a complete
explanation for those two gaps. At density 30 the bound does not exclude it.

The 48 frames per density come from only three temporal windows of one
validation replicate. Causal roof-v2 window miss estimates range from
0.0087–0.0311, 0.00023–0.0211, and 0.00021–0.0194 across densities
10/20/30. These are descriptive ranges, not independent confidence
intervals. The causal and oracle entries are same-frame matched policy
counterfactuals inside a fixed-policy rollout, not separate closed-loop
sequential rollouts. Do not promote them to held-out or converged-PPO results.

**Gate decision:** do not start full PPO on `roof-eight-capacity-v2`. The
next bounded candidate is independently parallel primary/roof optical chains
with a declared 2.4-ms bundle and finite four-slot endpoint service at the
same 10-ms deadline. That is a *new hardware assumption*, not a correction to
the old profile. It needs unit tests and a matched preflight before a PPO
decision. Extending the deadline would be a separate, matched experiment for
both primary and roof arms.
