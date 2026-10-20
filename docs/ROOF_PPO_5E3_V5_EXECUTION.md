# Roof-VLC PPO 5e-3 pilot execution record

Status: bounded seed-1001 pilot and matched PPO-versus-causal development
evaluation completed. **Decision: `STOP_AFTER_PILOT`.** No checkpoint passed
the frozen reliability/resource gate; no confirmation or full training is
authorized by this pilot.

The [protocol](ROOF_PPO_5E3_V5_PROTOCOL.md) was frozen on branch
`roof-vlc-ppo-5e3-v5` at `f267375` before the pilot began. No older
checkpoint is a starting point for this run.

Preflight passed with resolved config hash
`bfdab568d8ddadb98222a32b6dd84476b051ae8a0e62d2d91f4ea31ef35e0c82`
and mobility scope hash
`aeb6b7044383abcfc0a64dc0d7f3fae158dbb5df4373ebab646ee164bee74923`.
The v4 causal comparator result was verified against SHA-256
`c42423d539b247c2163020b1ce5e4761ce1abd6d28767665d8df86554bf8372f`.
The service is 300 B / 10 ms / 5e-3 and the physical roof/RF profile was
checked unchanged from v4.

The one-iteration smoke passed. It recorded 10,205 environment transitions,
5,342 learning rows, 60 optimizer steps, nonzero participation by all three
densities and all nine actions, and a hash-verified checkpoint restore.
Its checkpoint SHA-256 is
`c824adb860ff075d786619554b8a00a256ac6ead408af9029c5ceaf51da3c209`.
The smoke checkpoint is **not** used to initialize the pilot.

The fresh pilot completed nine iterations and 297,266 environment
transitions, with 259,254 learning transitions and 2,570 optimizer steps.
It stopped with `insufficient_budget_for_balanced_round`: another complete
round would exceed the 300,000-transition cap, leaving 2,734 transitions
unused. The last checkpoint SHA-256 is
`77e409b80e990deb8efd80cf962b9c38c4513b6f023c034cfb1407ab94de440c`.
The final training-window misses are not a policy-comparison result, and its
small terminal batch is not interpreted as convergence.

## Matched development result

The deterministic evaluator checked all nine frozen pilot checkpoints on
three 16-frame validation-000 windows at each density (48 frames/density).
The PPO and causal packet-tape fingerprints and packet counts matched for
every window. Each policy retained its own sequential action/feedback history;
the same RF contention and endpoint service model was recomputed. The
machine-readable [result](../artifacts/evaluations/roof_ppo_5e3_v5/development/result.json)
and its manifest record the exact provenance. Their SHA-256 digests are
`ca81cc1f9bee2c4167b3711e7d1deb5a81f80bbe5d53b26a16f2464d8e815759`
and `41cf16bfbe4767b0fb505075146a58ce966a3753fcb85252a0f11f687d16cb33`,
respectively. These generated artifacts are local and Git-ignored; the
essential numbers are repeated here for the tracked research record. The
test split was **not** opened.

`ppo-005` is *descriptively* best only because it has the smallest worst-density
miss among the nine checkpoints. It is not an eligible policy. `ppo-009` is the
last checkpoint, shown to expose the end-of-pilot action collapse. Miss is the
mean conditional deadline-miss probability, not the sampled-miss fraction.

| Density | Policy | Conditional miss | Sampled misses / packets | RF reservations / packet | Total normalized cost / packet |
| --- | --- | ---: | ---: | ---: | ---: |
| 10 | Frozen roof causal | 0.000705 | 6 / 7,938 | 3.158 | 12.158 |
| 10 | PPO-005 | 0.007725 | 53 / 7,938 | 2.274 | 2.428 |
| 10 | PPO-009 | 0.008169 | 59 / 7,938 | 2.044 | 2.198 |
| 20 | Frozen roof causal | 0.002240 | 61 / 23,204 | 2.495 | 11.495 |
| 20 | PPO-005 | 0.043025 | 978 / 23,204 | 2.377 | 2.567 |
| 20 | PPO-009 | 0.045137 | 1,050 / 23,204 | 2.064 | 2.254 |
| 30 | Frozen roof causal | 0.003472 | 138 / 38,484 | 2.160 | 11.160 |
| 30 | PPO-005 | 0.086503 | 3,292 / 38,484 | 2.311 | 2.514 |
| 30 | PPO-009 | 0.087795 | 3,317 / 38,484 | 2.069 | 2.271 |

For completeness, every checkpoint's conditional miss vector and
equal-density mean RF reservations/packet is below. The result JSON contains
all nine checkpoints' per-density costs, sampled misses, and action counts.

| Checkpoint | Miss d10 | Miss d20 | Miss d30 | Equal-density mean RF/packet |
| --- | ---: | ---: | ---: | ---: |
| PPO-001 | 0.009774 | 0.046457 | 0.090494 | 2.382 |
| PPO-002 | 0.008275 | 0.044858 | 0.088306 | 2.180 |
| PPO-003 | 0.008074 | 0.044273 | 0.086603 | 2.209 |
| PPO-004 | 0.007953 | 0.044577 | 0.088400 | 2.175 |
| PPO-005 | 0.007725 | 0.043025 | 0.086503 | 2.321 |
| PPO-006 | 0.008215 | 0.045383 | 0.088179 | 2.096 |
| PPO-007 | 0.008000 | 0.044960 | 0.087780 | 2.080 |
| PPO-008 | 0.008740 | 0.046032 | 0.088294 | 2.082 |
| PPO-009 | 0.008169 | 0.045137 | 0.087795 | 2.059 |

All nine checkpoints missed the `0.005` reliability ceiling at **every**
density. Their worst-density miss values range from `0.086503` to `0.090494`.
All nine passed the equal-density 5% RF-saving check; two (`ppo-001`,
`ppo-005`) also exceeded the allowed per-density RF increase. `ppo-005`
saved 10.9% of equal-density RF reservations, but its density-30 miss was
17.3 times the permitted ceiling. These resource savings are therefore **not**
a reliability-constrained PPO advantage. The complete per-checkpoint gate
flags and measurements are retained in the result JSON.

The frozen causal rule chose only VLC and DUP-4, activating VLC on every
packet. `ppo-005` chose mostly RF-2/RF-3; `ppo-009` chose RF-2 on 7,633/7,938,
22,013/23,204, and 36,525/38,484 packets at densities 10/20/30. Its
remaining optical activations came from 136/490/865 DUP-4 actions; it chose
zero direct VLC. This explains the low cost and poor reliability, not a
restriction of available actions: the training diagnostic reports all nine
actions available at all densities.

The training dual multipliers started at 10 and ended at 10.016/10.026/10.039
for densities 10/20/30. With a 9-unit optical activation cost and a
`0.05 * (miss estimate - budget)` per-iteration dual update, constraint
pressure changed little during the bounded run. This is a plausible
mechanism behind the RF-only preference, **not** a demonstrated unique cause
or proof that roof-VLC PPO cannot work. A new, separately frozen study would
have to test reward/constraint scaling and a causal optical-risk input or
teacher-guided initialization; none is changed retroactively here. The
predeclared stop rule prevents extending this run or trying another seed
because the pilot failed.
