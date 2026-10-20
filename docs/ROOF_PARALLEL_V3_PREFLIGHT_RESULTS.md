# Parallel roof-VLC v3 matched preflight

Status: completed, development-only, 2026-10-20. The [machine-readable
result](../artifacts/evaluations/roof_parallel_v3_preflight/result.json) uses
the same three 16-frame validation windows per density as the archived
primary/serial-roof and capacity-v2 checks. The packet tape, action counts,
RF reservations, and activation costs are matched between roof v2 and v3.
Only the optical bundle service changes from two serial 4.8-ms slots to four
parallel 2.4-ms slots within the same 10-ms deadline. Roof propagation and
the 9-unit optical activation cost are unchanged. This parallel hardware
remains hypothetical and uncalibrated.

| Density | Policy | Primary miss | Roof v2 miss | Parallel v3 miss | V3 RF attempts/packet | V3 cost/packet |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 10 | Fixed DUP-4 | 8.58e-4 | 7.72e-4 | 7.68e-4 | 4.00 | 13.00 |
| 10 | Causal offload | 4.56e-3 | 2.32e-2 | 2.06e-2 | 2.72 | 11.72 |
| 10 | Oracle offload | 1.38e-4 | 4.37e-3 | 8.24e-5 | 1.89 | 10.89 |
| 20 | Fixed DUP-4 | 7.47e-3 | 6.15e-3 | 6.01e-3 | 4.00 | 13.00 |
| 20 | Causal offload | 2.28e-3 | 1.35e-2 | 1.17e-2 | 1.58 | 10.58 |
| 20 | Oracle offload | 3.25e-4 | 4.45e-3 | 2.30e-4 | 0.99 | 9.99 |
| 30 | Fixed DUP-4 | 1.33e-2 | 1.12e-2 | 1.05e-2 | 4.00 | 13.00 |
| 30 | Causal offload | 1.52e-3 | 1.16e-2 | 7.94e-3 | 1.04 | 10.04 |
| 30 | Oracle offload | 2.10e-4 | 6.47e-3 | 1.26e-4 | 0.67 | 9.67 |

The parallel service denied **zero** optical requests on all 144 validation
frames (7,938/23,204/38,484 requests by density). This is observed capacity
on these frames, not a guarantee for all traffic. It improves every roof-v2
miss estimate. The truth-assisted oracle now has slightly lower miss risk than
the primary oracle at all three densities, but costs about 8 more normalized
activation units per packet. It uses hidden channel outcomes and is neither
causal nor implementable as stated.

The existing causal policy selects many VLC-only packets and has substantially
higher miss: its v3 estimates remain 0.0206/0.0117/0.00794, versus
0.00456/0.00228/0.00152 for the primary-VLC causal comparator. That gap
cannot be blamed on optical slot denial in these frames. This is evidence of
an admission/observation problem under the current rule, although direct
per-action failure attribution still needs study. It is not proof that PPO
can or cannot solve the gap. The roof candidate also incurs substantially
higher activation cost regardless of policy.

The three temporal windows per density are not independent replicates.
Causal v3 window miss estimates span 0.00868–0.0277, 0.000227–0.0186, and
0.000212–0.0156 at densities 10/20/30. These broad descriptive ranges
preclude a precise uncertainty claim here. Causal and oracle entries are
same-frame matched counterfactuals inside a fixed-policy rollout, not
separate closed-loop sequential campaigns or trained PPO results.

**Gate:** the bounded [policy-owned sequential causal check](ROOF_PARALLEL_V3_SEQUENTIAL_RESULTS.md)
confirms exactly the same miss estimates on these windows. Do not launch a
full PPO run or claim deployment feasibility from this oracle gap. A new
10-ms-to-longer-deadline comparison would require matched primary and roof
arms as a separate study.
