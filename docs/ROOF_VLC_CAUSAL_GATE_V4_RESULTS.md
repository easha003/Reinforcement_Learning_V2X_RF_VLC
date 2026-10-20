# Roof-VLC causal-information gate v4: development results

Status: observation, predictor, sequential quantile grid, and fixed-risk
cutoff follow-up complete. The PPO gate failed; no PPO training has begun
and the test split remains unopened.
All miss values below are simulator **conditional end-to-end deadline-miss
probabilities**, not field packet-delivery measurements or confidence bounds.
The service is 300 bytes / 10 ms. The roof profile has independently modeled
parallel optical chains, four endpoint service slots, and optical activation
cost 9. Every compared policy owns its sequential feedback history; packet
tapes and mobility frames are matched.

Machine-readable local artifacts: [observation capture](../artifacts/evaluations/roof_causal_observation_v4/result.json),
[predictor audit](../artifacts/evaluations/roof_causal_predictor_v4/result.json),
[sequential grid](../artifacts/evaluations/roof_causal_control_v4/result.json), and
[fixed-cutoff follow-up](../artifacts/evaluations/roof_causal_cutoff_v4/result.json).
All four record `test_split_opened=false` and `ppo_training_started=false`.

## Causal observation and predictor check

The fixed-DUP-4 measurement capture used one early/middle/late 16-frame
window on each of three independent training traces per density and the
frozen three validation windows of replicate 000 per density. The train
capture supplied 68,204 usable actor rows; validation supplied 68,135 usable
rows out of 69,626 total packets. Unusable rows are not silently removed from
the reliability denominator. The captured validation fixed-DUP-4 risk and
packet tapes match the frozen v3 preflight. Private optical truth labeled
training/evaluation rows but was never passed to a causal controller.

The full-actor 64×64 MLP fitted on training replicates 000/001 and selected
its epoch on training replicate 002 (best epoch 28). The frozen 11-feature
ridge estimator was the prespecified comparator. The table shows examples of
the validation **optical-only miss contribution per all packets** at matched
training-selection quantiles; it omits RF fallback misses and is not a
controller result.

| Density | Quantile | Ridge optical contribution | Full-actor MLP optical contribution |
| ---: | ---: | ---: | ---: |
| 10 | 0.2 | 1.7864e-2 | 3.7793e-4 |
| 20 | 0.5 | 2.3948e-3 | 1.7238e-4 |
| 30 | 0.7 | 5.5586e-3 | 3.6355e-4 |

This is evidence that actor observations contain better optical-ranking
information than the old ridge extracted, under fixed-DUP-4 measurement
histories. It does not prove calibrated risk or that the ranking survives a
changed action/feedback distribution; the sequential checks address that.

## Matched sequential control grid

The four offload quantiles (0.2, 0.4, 0.6, 0.8) were frozen before the
sequential result. The training-selection score threshold is density-specific
even when the quantile is shared. The controller chooses VLC below the
threshold and DUP-4 otherwise. It receives only pre-action actor values.

| Density | Quantile | Miss probability | RF attempts/packet | Normalized total cost/packet | VLC / DUP-4 packets |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.2 | 7.8426e-4 | 3.4200 | 12.4200 | 1,151 / 6,787 |
| 10 | 0.4 | 7.8461e-4 | 2.6939 | 11.6939 | 2,592 / 5,346 |
| 10 | 0.6 | 2.0046e-2 | 2.0121 | 11.0121 | 3,945 / 3,993 |
| 10 | 0.8 | 4.9297e-2 | 1.7758 | 10.7758 | 4,414 / 3,524 |
| 20 | 0.2 | 5.2281e-3 | 3.7378 | 12.7378 | 1,521 / 21,683 |
| 20 | 0.4 | 4.6103e-3 | 3.4649 | 12.4649 | 3,104 / 20,100 |
| 20 | 0.6 | 9.0016e-4 | 1.6401 | 10.6401 | 13,690 / 9,514 |
| 20 | 0.8 | 1.4423e-2 | 1.0002 | 10.0002 | 17,402 / 5,802 |
| 30 | 0.2 | 9.4994e-3 | 3.7937 | 12.7937 | 1,985 / 36,499 |
| 30 | 0.4 | 8.6770e-3 | 3.5814 | 12.5814 | 4,027 / 34,457 |
| 30 | 0.6 | 5.6678e-3 | 2.6959 | 11.6959 | 12,547 / 25,937 |
| 30 | 0.8 | 1.2976e-3 | 0.8847 | 9.8847 | 29,972 / 8,512 |

The best grid point for each density was identified *after* reading
validation and is therefore an exploratory envelope, not one prospective
all-density policy. No shared quantile met the 1e-3 pilot-near gate, and no
point met the 5e-4 goal. The abrupt deterioration at larger optical offload
quantiles indicates that optical admission errors remain costly.

For context, frozen v3 fixed DUP-4 misses were 7.6780e-4, 6.0072e-3,
and 1.0544e-2 at densities 10/20/30 with four RF attempts/packet. The old
roof causal rule missed 2.0636e-2, 1.1652e-2, and 7.9359e-3. The
truth-assisted diagnostic missed 8.2379e-5, 2.3024e-4, and 1.2587e-4,
but sees private optical truth and is not a deployable comparator. The
primary-VLC causal rule missed 4.5593e-3, 2.2779e-3, and 1.5191e-3 with
substantially cheaper optical hardware. Roof-versus-primary conclusions
must account for that cost difference.

## Fixed predicted-risk cutoff: exploratory follow-up

The follow-up used the same train-fitted actor-only MLP with one fixed rule:
VLC if its predicted optical failure probability is at most `1e-4`, DUP-4
otherwise. The cutoff appeared in the predictor declaration before fitting,
but its evaluation as a policy was chosen after the quantile-grid results;
this is exploratory development analysis, not confirmatory evidence.

| Density | Miss probability | RF attempts/packet | Normalized cost/packet | VLC / DUP-4 packets |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 7.0516e-4 | 3.1580 | 12.1580 | 1,671 / 6,267 |
| 20 | 2.2397e-3 | 2.4954 | 11.4954 | 8,728 / 14,476 |
| 30 | 3.4724e-3 | 2.1598 | 11.1598 | 17,705 / 20,779 |

This rule reduces miss and RF reservations versus fixed DUP-4 at each
density, but fails the `5e-4` goal at all three densities and the `1e-3`
near-pilot screen at densities 20 and 30. At density 30, the older primary
causal policy is both more reliable (1.5191e-3) and far cheaper (2.2051
normalized units/packet) than the roof cutoff point (3.4724e-3, 11.1598).
At density 20 the roof cutoff is only marginally more reliable than primary
(2.2397e-3 versus 2.2779e-3) at a much higher cost. At density 10 roof
cutoff is more reliable than primary, but costs about three times as much.

## Interpretation and PPO decision

The MLP gives a substantial improvement over the old roof causal rule and
proves that the current actor vector contains useful optical-ranking signal.
It does **not** yield a controller sufficiently close to the `5e-4` goal at
all densities. The frozen grid has no single quantile meeting the `1e-3`
pilot screen; the fixed-risk rule reaches only 7.0516e-4, 2.2397e-3,
and 3.4724e-3. Accordingly, the v4 gate says **do not launch a full roof
PPO run or represent PPO as likely to achieve 5e-4 under this contract**.
No training configuration was changed and no pilot or full PPO run began.

This is a decision about evidence and CPU investment, not a theorem of
impossibility. The truth-assisted v3 diagnostic is below `5e-4` at every
density, showing a favorable action combination exists in the model when
private current optical risk is known. The gap is causal admission under
policy-owned feedback; lower RF reservations can help contention but do not
replace reliable optical selection. A future attempt would need a genuinely
stronger causal controller and independent confirmation before reopening the
PPO gate. Density-specific operating points selected from these validation
results are hypothesis-generating only; they are not an established
all-density policy or a reason to claim target attainment.
