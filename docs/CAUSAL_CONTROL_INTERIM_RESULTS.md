# Causal-control campaign: completed selection and expanded validation

Historical interim snapshot. The fresh-validation campaign has since finished
with a **HOLD** verdict; see `CAUSAL_RELIABILITY_GATE_RESULTS.md` for the final
result. The figures below remain selection and expanded-validation diagnostics.

Checkpoint: 2026-10-18 02:15 UTC / 2026-10-17 22:15 EDT.

Steps 2–4 are complete. Expanded validation is complete; fresh-mobility
validation and the final gate are still running. This report records completed,
immutable artifacts only and does not change the running experiment. PPO
remains paused. No final reliability-gate verdict is claimed here.

## What was selected

The frozen controller is `optical-history-mlp-calibrated-t2-DUP-4`:

- Estimate optical failure risk from causal context and delayed optical
  feedback, using the calibrated history MLP.
- Admit VLC-only when predicted optical risk is at most `1e-3`; otherwise
  use DUP-4. Missing observations or missing/stale optical history trigger
  DUP-4 fallback/probing instead of an invented optical observation.
- Retain the original VLC profile, 300-byte payload, 10-ms deadline,
  contention, half-duplex, finite optical service and four RF attempts.

The `1e-3` threshold is a candidate admission rule, **not** a new end-to-end
target. The gate remains `5e-4`; the scientific reference remains `1e-4`.
An optical prediction threshold alone cannot guarantee aggregate reliability.

## Step 2: fitting and calibration

Each role contains three entire training traces, one per density, covering
eight-frame windows at starts 0, 4492 and 8984. Replica 000 was used for fitting
(40,064 rows), replica 001 for calibration (40,170), and replica 002 for
selection (40,069). There is no random row split and no validation fitting.

All candidates used probability cross-entropy rather than the old regression
on clipped logits, with equal total fitting weight per trace. These screening
metrics use fixed-DUP-4 collection histories; they are **not** end-to-end
policy performance. Lower values are better.

| Candidate | Mean trace log loss | Mean trace Brier score |
|---|---:|---:|
| Context linear, raw | 0.201405 | 0.056073 |
| Context linear, calibrated | 0.199081 | 0.055750 |
| Context MLP, raw | 0.109052 | 0.029154 |
| Context MLP, calibrated | 0.103407 | 0.028892 |
| Optical-history MLP, raw | 0.041884 | 0.010505 |
| Optical-history MLP, calibrated | 0.041304 | 0.010376 |

History improves average prediction quality substantially in this screen.
This does not establish calibration in the rare-event tail: the calibrated
history candidate still admitted 22 unsafe optical cases at threshold `1e-3`
in the screening data. At `1e-4` and `5e-4`, it admitted none of the optical
cases, including safe ones. Better average scores do not automatically solve
the safe-offloading/reliability trade-off.

## Steps 3–4: sequential controller and backup selection

The calibrated context and history finalists each ran at three thresholds,
using their own sequential feedback. None of these six candidates met `5e-4`
at all densities on the selection traces. The predeclared fallback ranking
therefore selected the lowest worst-density conditional miss: the history
model at `1e-3` with DUP-4. It was not selected because it had passed the gate.

The same history model and threshold then ran with all eight backup choices.
Each row covers 24 frames per density (4,808 / 13,862 / 22,891 packet decisions
at densities 10 / 20 / 30). These are **training-selection results**, not
independent validation. Values are mean conditional deadline-miss probability.

| Nominal backup | Density 10 | Density 20 | Density 30 |
|---|---:|---:|---:|
| RF-1 | 1.309335e-2 | 1.164752e-2 | 8.547820e-3 |
| RF-2 | 2.841853e-3 | 3.776952e-3 | 3.605439e-3 |
| RF-3 | 1.569502e-3 | 2.506315e-3 | 2.814789e-3 |
| RF-4 | 1.285349e-3 | 2.162877e-3 | 2.605735e-3 |
| DUP-1 | 1.394974e-2 | 1.263862e-2 | 9.188393e-3 |
| DUP-2 | 2.903785e-3 | 3.895135e-3 | 3.678288e-3 |
| DUP-3 | 1.538678e-3 | 2.473879e-3 | 2.795747e-3 |
| DUP-4 | 1.228331e-3 | 2.081522e-3 | 2.557342e-3 |

RF-3/4 and DUP-3/4 **do help** compared with one or two attempts in this
controller family. They do not reach `5e-4`, much less `1e-4`, in these
selection windows. DUP-4 has the lowest worst-density miss in the comparison.
Every variant still uses DUP-4 for missing/stale history; rows are not pure
fixed-RF-k or fixed-DUP-k policies. RF-only backups generate less optical
feedback and consequently require more DUP-4 probes. Thus RF-versus-DUP
differences include the effect of policy-dependent feedback and population
load, not only the extra optical copy on a single packet. This is a comparison
across fixed-backup controller variants, not a learned nine-way action policy.

## Step 5: completed expanded validation

These are two additional 32-frame windows (starts 2250 and 6742) on the
original validation-000 trace at each density, 64 frames per density. The
controller was frozen beforehand. They are not new independent mobility
replicates, and they are not the fresh traces used for the final gate.

Both comparators are recomputed on the same physical frames, with their own
joint RF load and optical-service decisions. The old causal comparator uses
context only; the chosen history controller consumes its own feedback.

| Density | Packets | Old causal miss | New causal miss | Relative reduction | Fixed DUP-4 miss | VLC-only fraction |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 15,783 | 1.400645e-3 | 1.189253e-3 | 15.09% | 1.003786e-3 | 37.30% |
| 20 | 41,678 | 2.630750e-3 | 1.481742e-3 | 43.68% | 1.021258e-2 | 59.26% |
| 30 | 69,315 | 2.625455e-3 | 1.478155e-3 | 43.70% | 2.004867e-2 | 70.92% |

The new causal controller improves over the old causal controller at every
density in these matched windows. It also substantially improves over fixed
DUP-4 at densities 20 and 30, but is worse than fixed DUP-4 at density 10.
The conditional means remain approximately 2.38–2.96 times the `5e-4`
benchmark. These improvements must not be described as achieving the target.

| Density | Sampled misses / packets | Sampled miss rate | Mean RF reservations / packet | Unsafe VLC-only admissions | Optical service denials |
|---:|---:|---:|---:|---:|---:|
| 10 | 16 / 15,783 | 1.013749e-3 | 2.5080 | 15 | 0 |
| 20 | 71 / 41,678 | 1.703537e-3 | 1.6295 | 29 | 0 |
| 30 | 112 / 69,315 | 1.615812e-3 | 1.1630 | 28 | 0 |

Here "unsafe" means an admitted VLC packet has simulated optical miss risk
above `1e-4`; it is an outcome diagnostic, not information supplied to the
controller. Conditional and sampled miss measures are reported separately.

The stored per-action risk sums divide the aggregate conditional mean into:

| Density | VLC-only contribution | DUP-4 contribution | Total |
|---:|---:|---:|---:|
| 10 | 9.503897e-4 | 2.388629e-4 | 1.189253e-3 |
| 20 | 6.958107e-4 | 7.859313e-4 | 1.481742e-3 |
| 30 | 4.039530e-4 | 1.074202e-3 | 1.478155e-3 |

Each contribution uses **all** packet decisions as its denominator. This is
an accounting decomposition under the executed policy, not the result of
repairing one action class. Repairing admissions would change RF load and
the other class's risk. In these windows, unsafe optical admission remains
important at density 10, while DUP-4 backup contributes more at density 30.
Optical-service capacity is not causing failures in these particular windows.

## What remains before returning to PPO

Finish fresh validation on replicas 101–103 at all three densities, with
three 16-frame windows per trace. Then calculate the predeclared per-density
conditional mean, whole-trace bootstrap, worst-trace mean, sampled miss,
offload and RF-reservation checks. No fresh result may be used to retune this
controller or relax the gate.

The campaign writes `docs/CAUSAL_RELIABILITY_GATE_RESULTS.md` and
`artifacts/evaluations/causal_reliability_gate/reliability-gate.json` after
complete coverage and preservation checks. A HOLD is a completed scientific
outcome, not an infrastructure error. A PASS is only evidence for considering
a separate bounded pilot, not rare-event certification or permission to
resume the old roof-profile PPO run. Hourly monitoring is logged locally;
it does not send automatic chat messages.

## Evidence

- `artifacts/evaluations/causal_reliability_gate/estimators.json`
- `artifacts/evaluations/causal_reliability_gate/selected-controller.json`
- `artifacts/evaluations/causal_reliability_gate/step5-expanded-validation/`
- `configs/evaluation/causal_reliability_gate.json`
- `docs/CAUSAL_CONTROL_WORK_PLAN.md`

All numbers above come from the completed artifacts. The running scripts,
declaration, estimators, selected controller and simulation sources were not
modified to prepare this report.
