# Geometry heuristic: matched development results

Status: audited **development-only** comparison. No independent test communication outcome was opened. The heuristic rule and its 9.5-m / 0.9-rad thresholds were fixed before the complete heuristic rollout; they were not revised after the pilot or the results below. The earlier causal and PPO development results were already known when this simple comparator was designed, and that chronology must remain explicit in the paper.

The [audit](../artifacts/evaluations/paper_geometry_development_v1/analysis.json) recomputed every aggregate from 36 eight-frame windows per policy: four previously examined validation mobility traces per density, three windows per trace, policy seed 1001. It verified policy identities, action reconciliation, matched exogenous-tape fingerprints, and policy-owned sequential feedback against the same causal/PPO development windows. The comparison comprises the geometry heuristic, the strong calibrated causal controller, and five previously selected checkpoints in each PPO arm. The uncertainty unit is a whole mobility trace, not a packet.

## Reliability and RF use

Conditional miss is the mean simulated *end-to-end deadline-miss probability* per eligible packet. RF is the mean number of carrier reservations per eligible packet. Each cell is `conditional miss / RF`; PPO values are equal-weight five-seed means, not a selected best seed. The exploratory budget is `0.005` at **each** density.

| Policy | Density 10 | Density 20 | Density 30 | All-density budget? |
| --- | ---: | ---: | ---: | --- |
| Simple geometry heuristic | 0.007201 / 1.992 | 0.018195 / 1.578 | 0.020159 / 1.275 | No |
| Guided PPO, five-seed mean | 0.007606 / 1.466 | 0.006479 / 0.916 | 0.004525 / 0.635 | No |
| Unguided PPO, five-seed mean | 0.007890 / 1.446 | 0.006640 / 0.911 | 0.004661 / 0.632 | No |
| Calibrated causal controller | 0.002354 / 1.505 | 0.003288 / 1.087 | 0.003148 / 0.862 | Yes |

The heuristic fails `0.005` at all densities and is **dominated by the calibrated causal controller** in both conditional miss and RF reservations at every density. It is therefore a transparency/low-supervision baseline, not a credible stand-in for the best non-RL controller or a valid comparator for a *matched-`0.005`-budget* RF-saving claim. Both PPO five-seed means use fewer RF reservations and have lower miss than the heuristic at densities 20 and 30. At density 10, both use fewer RF reservations but have slightly higher conditional miss. Neither PPO arm meets the `0.005` budget at all densities in this development set. The causal controller remains the strong non-RL reference in every main plot and table.

The heuristic processed 18,878 / 55,300 / 91,203 packets at densities 10 / 20 / 30. Its sampled misses were 149 / 974 / 1,854 (sampled fractions 0.007893 / 0.017613 / 0.020328). The corresponding causal sampled misses were 50 / 188 / 305. These sampled realizations should not be substituted for the prespecified conditional-miss budget check.

## Action mix and mechanism

| Density | VLC | RF-2 | Executed DUP-4 fallback |
| --- | ---: | ---: | ---: |
| 10 | 631 (3.34%) | 17,693 (93.72%) | 554 (2.93%) |
| 20 | 13,608 (24.61%) | 39,745 (71.87%) | 1,947 (3.52%) |
| 30 | 36,496 (40.02%) | 51,260 (56.20%) | 3,447 (3.78%) |

The heuristic explicitly chooses only VLC or RF-2 from a usable observation. DUP-4 is the environment's common fallback when that observation is unusable, not an explicit heuristic choice. The rule's tight geometry admission yields little VLC offload at density 10 and otherwise exposes many packets to RF-2 under contention and half-duplex effects. This is a plausible mechanism, not an isolated causal attribution: changing one rule changes joint traffic and feedback. The calibrated causal controller instead uses VLC, DUP-2, and DUP-4, so its superior outcome cannot be reduced to a single action substitution.

Across densities, the heuristic's equal-density RF average is 1.615 reservations/packet. The paired, stratified **four-development-trace** bootstrap estimates heuristic-minus-guided RF use at 0.609 (95% interval 0.599–0.621), heuristic-minus-unguided at 0.619 (0.608–0.630), and heuristic-minus-causal at 0.464 (0.450–0.476). Those intervals describe variation among these few synthetic development traces only. They do not establish population-level precision or a real-world reliability guarantee. The audited [figure](../artifacts/figures/paper_geometry_development_v1.pdf) shows the per-density miss–RF trade-off; it must be labeled development-only.

## Decision before independent test

Freeze this simple heuristic without retuning it. Retain it as a low-supervision engineering baseline and the calibrated causal controller as a strong reference. Keep the predeclared `0.005` all-density gate: beating the heuristic on RF or even dominating it does **not** by itself establish a constrained advantage, because the heuristic is infeasible on the development split. Do not choose new PPO checkpoints or alter the independent test roster. The independent evaluation may test whether these patterns transfer, but no test outcome may be used to revise the rule or select a more favorable policy.
