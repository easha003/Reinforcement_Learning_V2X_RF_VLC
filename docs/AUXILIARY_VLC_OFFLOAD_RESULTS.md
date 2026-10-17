# Auxiliary VLC offload: AV0–AV8 results

The declared validation study is complete. No evaluated configuration meets the all-density mean target.

Measured auxiliary hardware and a deployable admission/coordination policy remain unvalidated. AV3 provides an explicit physical-model sensitivity, not new calibration. AV7 provides an ideal centralized reservation diagnostic, not a full MAC. PPO training is not authorized by this result; the test split remains closed.

## Stage closure

| Stage | Outcome |
|---|---|
| AV0 | complete |
| AV1 | complete-reconciled |
| AV2 | complete |
| AV3 | model-complete-calibration-unavailable |
| AV4 | fail |
| AV5 | complete-oracle-selective-offload |
| AV6 | complete-explicit-demand-bounds |
| AV7 | complete-centralized-scheduling-bound |
| AV8 | no-all-density-survivor |

## AV1: baseline and difficult states

All nine windows / 144 frames use the same validation scenes and RF channel draws. The matched DUP-4 baseline reproduces the frozen VD1 results.

| Density | Pair-frame rows | Matched DUP-4 mean miss | Rows with RF-4 propagation risk ≥ 1e-4 | Building-blocked roof rays among those rows |
|---:|---:|---:|---:|---:|
| 10 | 7938 | 8.577271e-04 | 0 | 0 |
| 20 | 23204 | 7.473536e-03 | 3 | 3 |
| 30 | 38484 | 1.326707e-02 | 0 | 0 |

Rows are repeated observations of the same mobility traces; counts are not independent rare-event samples. A building-blocked direct path cannot be recovered by merely rotating an emitter, widening a detector, or moving the equipment to the vehicle roof. The clear-roof ideal bound isolates that remaining obstruction.

## AV2–AV4: optical architecture screen

Four auxiliary designs reuse the same modeled intensity envelope and original per-emitter intensity. Bumper and roof designs use four declared receiver directions; added emitter activations are counted, but receiver hardware cost is not calibrated. Shared-scene blockers and buildings are retained. The diagnostic clear-roof bound is excluded from physical candidate selection.

| Profile | d10 propagation miss | d20 propagation miss | d30 propagation miss | Worst standalone VLC miss |
|---|---:|---:|---:|---:|
| control | 5.241469e-61 | 1.182919e-04 | 1.795014e-61 | 5.241469e-01 |
| building-aware-control | 5.241469e-61 | 1.182919e-04 | 1.795014e-61 | 5.241469e-01 |
| front-sides | 4.680275e-61 | 1.182919e-04 | 1.520623e-61 | 4.680275e-01 |
| cardinal-sectors | 5.145593e-61 | 1.182919e-04 | 1.757422e-61 | 5.145593e-01 |
| roof-cardinal | 4.845011e-61 | 1.182919e-04 | 1.592939e-61 | 4.845011e-01 |
| roof-eight-sectors | 4.590688e-61 | 1.182919e-04 | 1.438568e-61 | 4.590688e-01 |
| clear-roof-ideal-bound | 3.968134e-62 | 1.182919e-04 | 2.459583e-62 | 3.968134e-02 |

Selected diagnostic candidate: `roof-eight-sectors`. Rule: smallest propagation survivor; if none, lowest worst hybrid risk, then lowest worst standalone VLC miss, then emitter count.

Propagation is an optimistic lower bound with no RF access losses. A failure here cannot be repaired by collision coordination or adding carriers while keeping the same propagation paths and RF attempt limit. A passing propagation screen alone does not establish end-to-end feasibility.

The very small density-10/30 propagation numbers reflect the numerical channel model on these sampled scenes; they are not measured rare-event probabilities. All four auxiliary designs and even the clear-roof ideal bound leave the density-20 floor at 1.182919e-4. Three observations of one pair account for this floor: the roof path is building-blocked in each observation. This is a limit of the evaluated direct-path designs and four-attempt RF model, not a universal impossibility result for hybrid RF/VLC.

## AV5–AV8: selective offload and actual reservations

Each row below uses one common threshold/attempt setting across all densities. The nominal RF attempt count applies to usable rows; unavailable observations retain DUP-4. Admission uses current channel truth and is an oracle bound.

| Profile / access | Offload threshold | Nominal RF attempts | d10 | d20 | d30 |
|---|---:|---:|---:|---:|---:|
| control/scheduled | 0.001 | 2 | 1.981593e-07 | 7.147997e-03 | 1.127824e-02 |
| control/unscheduled | 0.001 | 4 | 1.375182e-04 | 3.251992e-04 | 2.098165e-04 |
| roof-eight-sectors/scheduled | 0.0001 | 2 | 3.460431e-08 | 5.112595e-04 | 2.012761e-03 |
| roof-eight-sectors/unscheduled | 0.0001 | 4 | 8.237915e-05 | 2.302357e-04 | 1.258729e-04 |

Here, best means minimum worst-density risk within the declared finite grid, not the globally optimal policy. The unscheduled rows retain the existing statistical RF access model. The scheduled rows impose explicit service inside a synchronized 10-ms window, including unserved attempts. This changes the access and timing model, not just the collision probability. Higher scheduled miss at densities 20/30 therefore does not establish that scheduling itself is harmful.

### Separating offload gains from auxiliary hardware gains

This matched comparison fixes the offload threshold at 1e-4 and the nominal RF attempt count at four. All columns use the existing statistical RF access model and the same scenes; only the admission rule and then the optical hardware model change.

| Density | Fixed DUP-4, original VLC | Selective offload, original VLC | Selective offload, roof eight sectors | Auxiliary reduction relative to original-VLC offload |
|---:|---:|---:|---:|---:|
| 10 | 8.577271e-04 | 1.376494e-04 | 8.237915e-05 | 40.15% |
| 20 | 7.473536e-03 | 3.252371e-04 | 2.302357e-04 | 29.21% |
| 30 | 1.326707e-02 | 2.102626e-04 | 1.258729e-04 | 40.14% |

Most of the improvement over fixed DUP-4 is already available in this oracle comparison with the original VLC hardware: admitting suitable packets to VLC-only removes RF load for other packets. The auxiliary model provides a further improvement, not the entire gain. The earlier RR joint-risk search returned heuristic candidates, not certified global optima; these better offload assignments show that its candidates were not an achievable-reliability floor. The separate propagation lower bound remains valid within its assumptions.

The frozen fixed-DUP-4 density-30 baseline is 1.326707e-2. The earlier RR mixed-DUP-3/4 candidate was 1.303173e-2; these are different action assignments and must not be treated as the same baseline.

For the selected candidate's best scheduled setting:

| Density | VLC-only fraction | Requested RF attempts/packet | Served RF attempts/packet | Mean local utilization (100 ms) | Frames failing endpoint demand bound | Frames failing clique demand bound |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 52.72% | 0.9798 | 0.8476 | 0.1161 | 30/48 | 24/48 |
| 20 | 75.24% | 0.5375 | 0.3900 | 0.1846 | 30/48 | 35/48 |
| 30 | 83.34% | 0.3782 | 0.2243 | 0.2173 | 30/48 | 27/48 |

Five 2-ms slots and four complete RF carriers are used inside the 10-ms deadline. Every reservation is checked against the 200-m conflict graph and shared endpoint constraints. Unserved RF attempts are counted in the miss calculation. Bounds certify that a requested reservation set cannot fit, not that every alternative packet-level policy must fail. Greedy allocation failure alone is inconclusive.

The previous claim that neighborhood utilization above one necessarily prevents collision-free scheduling was too strong. The historical quantity averages over 100 ms, and a neighborhood need not be a clique. Explicit conflicts, deadlines, endpoint constraints, and admission losses determine scheduling feasibility.

## RF-3/RF-4 versus DUP-3/DUP-4

These are fixed-action propagation risks for the selected auxiliary model. Access risk and scheduling are reported separately above; changing action frequency in PPO cannot defeat a failed propagation lower bound.

| Density | RF-3 | RF-4 | DUP-3 | DUP-4 |
|---:|---:|---:|---:|---:|
| 10 | 1.000000e-45 | 1.000000e-60 | 4.590688e-46 | 4.590688e-61 |
| 20 | 1.207451e-04 | 1.182919e-04 | 1.207451e-04 | 1.182919e-04 |
| 30 | 1.000000e-45 | 1.000000e-60 | 1.438568e-46 | 1.438568e-61 |

At the selected model's 1e-4 offload threshold, increasing the nominal repetition count helps in the statistical RF access model:

| Nominal RF attempts on non-offloaded usable rows | d10 | d20 | d30 |
|---:|---:|---:|---:|
| 1 | 8.846704e-03 | 5.842013e-03 | 4.083407e-03 |
| 2 | 9.789809e-04 | 8.762953e-04 | 6.221892e-04 |
| 3 | 2.243453e-04 | 3.384705e-04 | 2.132121e-04 |
| 4 | 8.237915e-05 | 2.302357e-04 | 1.258729e-04 |

These evaluated residual actions are DUP-n, not a learned RF-only action mixture. RF-3/4 and DUP-3/4 can lower risk when repeated opportunities remain useful, but do not remove this building-blocked tail. Under explicit reservations, additional requested repetitions need not become additional served repetitions; at the selected threshold, the best scheduled mean is unchanged from nominal two through four attempts in these scenes.

## Decision and next research question

The AV0–AV8 numerical study is closed with a negative all-density feasibility verdict. AV3 hardware calibration remains open; no physical prototype, causal policy, or PPO result is claimed. The eight-sector design is a diagnostic coverage choice, not a demonstrated cost-optimal architecture.

For the existing system, the most directly supported next question is how much of the original-VLC selective-offload gain a causal policy can retain. For the strict all-density 1e-4 objective, another direct lamp orientation is not supported by this screen. A next feasibility study would need a path around the building (for example, a relay or infrastructure path with both optical legs, latency, availability, and cost modeled), or a justified change to the RF propagation/attempt model. Neither option is validated here. Keep the Manhattan scene, collision effects, and half-duplex constraints; removing them would change the research question rather than demonstrate the required reliability.

## Claim limits

- Existing non-Lambertian regulatory envelope reused; auxiliary hardware unmeasured.
- Four-carrier, independent-ideal two-antenna RF remains an inherited sensitivity.
- Selection uses minimum branch miss without independent decoding gain.
- Auxiliary rays include buildings and same-scene vehicle/self blockage.
- Optical cross-user interference and switching overhead are not modeled.
- Admission uses channel truth; no causal policy or learning claim.
- Scheduling is centralized with zero control overhead and the declared 200 m graph.
- Failed greedy schedules do not prove optimal scheduling impossible.
- No measured rare-event or held-out reliability certification.
- Additional emitter cost is reported in normalized activation units; receiver hardware and electrical energy have not been calibrated.
- The optical phase requires 4.8 ms per packet for an auxiliary design. Multiple packets sharing one emitter can create optical scheduling/interference constraints not included in this optimistic comparison.

## Evidence and reproduction

The full numerical artifacts and PNG/PDF figures remain local under `artifacts/evaluations/auxiliary_vlc/`; the readable report and implementation are version controlled. Reproduction uses `PYTHONPATH=src` and the project Python.

```sh
PYTHONPATH=src ../.venv/bin/python scripts/run_auxiliary_vlc_study.py capture --trace-root /path/to/artifacts/traces
PYTHONPATH=src ../.venv/bin/python scripts/run_auxiliary_vlc_study.py evaluate
PYTHONPATH=src ../.venv/bin/python scripts/plot_auxiliary_vlc_results.py
PYTHONPATH=src ../.venv/bin/python scripts/report_auxiliary_vlc_study.py
```

Source/code drift is rejected for resumption; preserve any existing output directory before a fresh capture with changed source code.

| Artifact | SHA-256 |
|---|---|
| snapshot_manifest.json | `5f13ec7c7a32a50d9c232c9e2d4670bce25b0d1896c973ba05753992f959d42e` |
| hard_states.json | `ebb3449d0e0cf8970c6c490a28acefa90ec6a3ad89fb2980f342c1daa26f50dc` |
| propagation.json | `48cb8917ba6d6ff1f34074e480cbe32e1d159741532f8f8ca301f2a200a31a6f` |
| resources.json | `d0ad7e706d2cf704aae7e2b98544142cabd90bfc9fe71f972ee925ce618be8ca` |
| study.json | `e6b5506dbb7d24c2a607c4141c9282beb8e80465b1067b30ece228fe78564253` |

Architecture rationale and full assumptions: [model contract](AUXILIARY_VLC_MODEL_CONTRACT.md). Executed checks: [verification record](AUXILIARY_VLC_VERIFICATION.md).
