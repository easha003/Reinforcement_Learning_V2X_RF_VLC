# Causal-controller reliability gate

Verdict: **HOLD**. PPO was not resumed or launched.

This is an engineering gate for considering a separate bounded PPO pilot, not certification of real-world or rare-event reliability. Original VLC, 300 B / 10 ms, contention, half-duplex, four RF attempts and finite optical service are retained. The scientific reference remains 1e-4; the gate benchmark is 5e-4.

Frozen selected controller: `optical-history-mlp-calibrated-t2-DUP-4`.

Fit, calibration and controller selection used disjoint entire training trajectories (replicas 000, 001, 002). Each role covers early/middle/late windows. Models optimize unweighted-by-class probability cross-entropy, with equal total weight per training trace. Raw and monotone-calibrated versions were screened on selection training traces; finalists and all backup variants were evaluated with their own sequential feedback. The selected controller was frozen before expanded and fresh validation. No test traces were opened.

## Fresh validation (three independent mobility realizations per density)

| Density | Packets | Conditional mean | Trace-bootstrap upper 95% | Worst trace mean | Sampled miss rate | Original causal mean | VLC-only fraction | Gate |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 10 | 23503 | 1.006249e-03 | 1.082927e-03 | 1.145095e-03 | 9.360507e-04 | 2.076104e-03 | 33.532% | HOLD |
| 20 | 69554 | 1.583853e-03 | 1.686349e-03 | 1.785512e-03 | 1.610260e-03 | 2.301853e-03 | 60.317% | HOLD |
| 30 | 114958 | 1.560147e-03 | 1.687832e-03 | 1.722328e-03 | 1.452704e-03 | 1.784071e-03 | 73.366% | HOLD |

Whole traces are resampled together, preserving dependence within each trace. With only three trace replicates per density, this bootstrap is exploratory and cannot establish a distribution-free 5e-4 bound. Zero observed misses are not proof of zero risk. These are bounded 16-frame windows, not full-trajectory certification.

## Per-density failed checks

- Density 10: conditional_mean, conditional_bootstrap_upper, worst_trace_mean, sampled_mean.
- Density 20: conditional_mean, conditional_bootstrap_upper, worst_trace_mean, sampled_mean.
- Density 30: conditional_mean, conditional_bootstrap_upper, worst_trace_mean, sampled_mean.

## Sequential RF-backup comparison on selection training traces

These are selection diagnostics, not independent validation. Every controller can choose VLC or its listed backup; this compares all nine canonical actions across the policy family, not a learned dynamic nine-way selector. History-aware policies request DUP-4 when optical feedback is missing or older than 250 ms.

| Backup | d10 miss | d20 miss | d30 miss | Mean cost (equal density weight) |
|---|---:|---:|---:|---:|
| DUP-4 | 1.228331e-03 | 2.081522e-03 | 2.557342e-03 | 2.9300 |
| RF-1 | 1.309335e-02 | 1.164752e-02 | 8.547820e-03 | 1.9554 |
| RF-2 | 2.841853e-03 | 3.776952e-03 | 3.605439e-03 | 2.2055 |
| RF-3 | 1.569502e-03 | 2.506315e-03 | 2.814789e-03 | 2.4556 |
| RF-4 | 1.285349e-03 | 2.162877e-03 | 2.605735e-03 | 2.7057 |
| DUP-1 | 1.394974e-02 | 1.263862e-02 | 9.188393e-03 | 1.8757 |
| DUP-2 | 2.903785e-03 | 3.895135e-03 | 3.678288e-03 | 2.2271 |
| DUP-3 | 1.538678e-03 | 2.473879e-03 | 2.795747e-03 | 2.5786 |

## Interpretation and next authority

PASS means every density met the predeclared conditional mean, bootstrap, worst-trace and sampled-mean checks, with at least 10% optical-only offload, no regression against the original causal comparator and reduced RF reservations. HOLD means at least one check failed: do not restart PPO on the assumption that the reliability problem is solved. No threshold or model is retuned from these fresh results. A later campaign must preserve these results and declare new evaluation data. Even PASS does not authorize resuming the paused roof-profile full run.

Machine-readable decision and action counts: `artifacts/evaluations/causal_reliability_gate/reliability-gate.json`.
