# Step 1 — causal VLC admission error audit

Original VLC, 300 B / 10 ms; the unchanged scientific target and optical admission threshold are `1e-4`. The comparison benchmark is `5e-4` mean end-to-end deadline miss. No model was fitted, no threshold was tuned, and no PPO was started or resumed. The paused PPO source/configuration manifest was verified unchanged.

These are the same nine validation windows (16 frames each) as the earlier preflight, not fresh test evidence or a rare-event reliability certificate. Temporal and spatial dependence are retained. Conditional probabilities are simulator risk estimates; sampled miss counts are a separate statistic.

The baseline runs its own causal trajectory. Its context-only predictions receive no channel truth. Both baseline and oracle aggregate risks, sampled outcomes and action counts reproduce the earlier matched comparison. Truth-assisted repairs below are diagnostics, not deployable policies or a globally optimal oracle.

## Matched repairs (RF population load recomputed)

`Unsafe only` replaces falsely admitted VLC with DUP-4. `Missed only` releases safe but rejected optical packets to VLC. `Both` is the original threshold oracle, including the same missing-observation fallback. Every case retains optical service, RF contention, half-duplex and propagation.

| Density | Packets | Causal | Unsafe only | Missed only | Both / oracle | Causal sampled misses |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 7938 | 4.559291e-03 | 4.151146e-04 | 4.288564e-03 | 1.376494e-04 | 37 |
| 20 | 23204 | 2.277876e-03 | 8.214340e-04 | 1.787267e-03 | 3.252371e-04 | 55 |
| 30 | 38484 | 1.519140e-03 | 5.920488e-04 | 1.142673e-03 | 2.102626e-04 | 65 |

## Additive causal risk budget

Contributions divide risk sums by ALL packets at that density, not by subgroup size. Groups are disjoint; they sum to the causal mean. An unsafe admission exceeds the optical threshold, not necessarily a sampled failure.

| Density | Decision group | Packets | Contribution to mean miss | Sampled misses |
|---:|---|---:|---:|---:|
| 10 | safe_admission | 1969 | 2.480474e-16 | 0 |
| 10 | unsafe_admission | 33 | 4.157218e-03 | 33 |
| 10 | missed_offload | 1716 | 1.369521e-12 | 0 |
| 10 | needed_backup | 4084 | 3.987656e-04 | 4 |
| 10 | missing_observation | 136 | 3.307113e-06 | 0 |
| 20 | safe_admission | 12777 | 5.506378e-16 | 0 |
| 20 | unsafe_admission | 34 | 1.465265e-03 | 34 |
| 20 | missed_offload | 3520 | 1.423524e-11 | 0 |
| 20 | needed_backup | 6383 | 7.589847e-04 | 19 |
| 20 | missing_observation | 490 | 5.362632e-05 | 2 |
| 30 | safe_admission | 26854 | 6.977965e-16 | 0 |
| 30 | unsafe_admission | 36 | 9.354537e-04 | 36 |
| 30 | missed_offload | 3876 | 3.305047e-11 | 0 |
| 30 | needed_backup | 6853 | 5.096369e-04 | 24 |
| 30 | missing_observation | 865 | 7.404887e-05 | 5 |

## How much of the causal–oracle gap belongs to each error?

Average the two possible repair orders (two-factor Shapley allocation). Signed contributions sum exactly to causal minus oracle mean miss; interactions through RF load are shared equally. Negative values are allowed, not clipped. This is diagnostic accounting, not a guaranteed gain from a realizable classifier.

| Density | Unsafe-admission gap share | Missed-offload gap share | Causal RF attempts/packet | Oracle RF attempts/packet |
|---:|---:|---:|---:|---:|
| 10 | 4.147546e-03 | 2.740961e-04 | 2.9912 | 2.1431 |
| 20 | 1.459236e-03 | 4.934030e-04 | 1.7916 | 1.1907 |
| 30 | 9.297504e-04 | 3.791265e-04 | 1.2051 | 0.8059 |

## RF-backup mechanisms

Within the causal ledger, Shapley-average all six orderings of collision, half-duplex and decoding in `p_optical × [1 − (1−c)(1−h)(1−d)]^4`. These three shares sum to DUP-4 risk, including missing-observation fallback. This does NOT rerun a world without these mechanisms and does not justify removing them.

| Density | VLC-only contribution | RF collision share | RF half-duplex share | RF decoding share | Optical service denials |
|---:|---:|---:|---:|---:|---:|
| 10 | 4.157218e-03 | 2.191609e-04 | 1.829118e-04 | 2.468198e-18 | 0 |
| 20 | 1.465265e-03 | 4.845124e-04 | 2.088300e-04 | 1.192686e-04 | 0 |
| 30 | 9.354537e-04 | 4.349278e-04 | 1.487580e-04 | 2.591598e-18 | 0 |

## Optical causes among unsafe VLC-only admissions

Labels follow the channel's geometry-first order: occlusion, FOV, beam, decoding. They do not establish which additional observation will predict the error. Building and vehicle occlusion are not separated here.

| Density | Cause | Unsafe admissions | Contribution to mean miss |
|---:|---|---:|---:|
| 10 | occlusion | 3 | 3.779289e-04 |
| 10 | outside_fov | 7 | 8.818342e-04 |
| 10 | beam_miss | 23 | 2.897455e-03 |
| 10 | decoding | 0 | 0.000000e+00 |
| 20 | occlusion | 5 | 2.154801e-04 |
| 20 | outside_fov | 3 | 1.292881e-04 |
| 20 | beam_miss | 26 | 1.120496e-03 |
| 20 | decoding | 0 | 0.000000e+00 |
| 30 | occlusion | 8 | 2.078786e-04 |
| 30 | outside_fov | 1 | 2.598482e-05 |
| 30 | beam_miss | 27 | 7.015903e-04 |
| 30 | decoding | 0 | 0.000000e+00 |

## Prediction calibration diagnostic

Bins compare the frozen estimator's prediction with conditional optical truth for usable observations. No fitting or bin-driven threshold selection was performed. These are not independent empirical calibration guarantees.

| Density | Predicted-risk upper bound | Packets | Mean prediction | Mean optical truth |
|---:|---:|---:|---:|---:|
| 10 | 1e-06 | 487 | 5.197065e-07 | 1.000000e-15 |
| 10 | 1e-05 | 966 | 3.675932e-06 | 1.000000e-15 |
| 10 | 1e-04 | 549 | 3.515183e-05 | 6.010929e-02 |
| 10 | 5e-04 | 315 | 2.713372e-04 | 1.746032e-01 |
| 10 | 1e-03 | 142 | 7.124687e-04 | 1.971831e-01 |
| 10 | 1e-02 | 610 | 3.859925e-03 | 2.348169e-01 |
| 10 | 1e-01 | 636 | 3.981555e-02 | 2.902370e-01 |
| 10 | 1e+00 | 4097 | 8.339068e-01 | 8.918353e-01 |
| 20 | 1e-06 | 3552 | 5.163069e-07 | 1.407658e-03 |
| 20 | 1e-05 | 6505 | 3.579326e-06 | 6.149116e-04 |
| 20 | 1e-04 | 2754 | 3.228932e-05 | 9.077705e-03 |
| 20 | 5e-04 | 948 | 2.349945e-04 | 7.911392e-02 |
| 20 | 1e-03 | 312 | 7.194085e-04 | 1.570472e-01 |
| 20 | 1e-02 | 1126 | 3.670710e-03 | 2.429682e-01 |
| 20 | 1e-01 | 1206 | 4.045111e-02 | 3.081186e-01 |
| 20 | 1e+00 | 6311 | 8.013630e-01 | 8.804391e-01 |
| 30 | 1e-06 | 7383 | 5.359401e-07 | 1.000000e-15 |
| 30 | 1e-05 | 14089 | 3.525293e-06 | 1.419547e-04 |
| 30 | 1e-04 | 5418 | 3.048556e-05 | 6.275378e-03 |
| 30 | 5e-04 | 1283 | 2.324227e-04 | 6.079501e-02 |
| 30 | 1e-03 | 369 | 7.204480e-04 | 1.768869e-01 |
| 30 | 1e-02 | 1182 | 3.914235e-03 | 2.566234e-01 |
| 30 | 1e-01 | 1316 | 3.814804e-02 | 3.458639e-01 |
| 30 | 1e+00 | 6579 | 7.846939e-01 | 8.964977e-01 |

## Scope and next gate

This audit diagnoses the frozen context-only comparator, not the paused PPO policy and not an irreducible causal information floor. It does not test RF-1/2/3 or DUP-1/2/3: RF-4 is already present as the backup leg of DUP-4. No hardware, deadline, retransmission or road-model change was made.

The next authorized phase would fit/calibrate candidate causal estimators using training traces, then evaluate their own sequential decisions and population load on grouped validation data. Success must be demonstrated, not inferred from the oracle repairs. Full PPO remains paused.

Machine-readable results: `artifacts/evaluations/causal_admission_audit/summary.json`; compressed pair-level windows are alongside it.
Preflight SHA-256: `533b43ead46fb3be02d55faa72bdf3c99ab4a913c85fa157559309bc2a04621d`.
