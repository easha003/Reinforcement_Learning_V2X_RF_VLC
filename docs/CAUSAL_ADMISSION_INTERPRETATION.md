# Interpreting the causal admission audit

This note explains the diagnostic, without changing the controller or claiming
that its errors are an irreducible observation limit. Numerical completion is
recorded in [the audit report](CAUSAL_ADMISSION_ERROR_AUDIT.md). The study uses
original VLC, 300 B, 10 ms, and the unchanged physical/access models.

## A small number of wrong VLC-only decisions can dominate

The completed density-10 windows contain 7,938 packet decisions. The frozen
causal controller admits 2,002 packets to VLC alone. Of those, 33 have optical
miss probability one: 23 are outside the transmitter beam envelope, seven
outside the receiver FOV, and three occluded. These 33 decisions contribute
`4.157218e-3` to the overall `4.559291e-3` mean deadline-miss probability.

Giving just those wrongly admitted packets DUP-4 backup, while recomputing RF
load, lowers the mean to `4.151146e-4` in these windows. This is an oracle-assisted
diagnostic: the causal controller cannot currently identify those exact 33
packets. It is evidence of a consequential decision error, **not an achieved
causal result** or evidence that a classifier can correct them without other
mistakes.

## The estimator's output is not automatically a calibrated probability

The frozen `SupervisedOpticalRiskEstimator.fit` implementation in
`src/hybrid_v2x_rl/mean_field/baselines.py` clips optical-risk targets to
`[1e-6, 1-1e-6]`, transforms them into logits, and performs linear ridge
regression. Prediction applies a sigmoid to the fitted value. There is no
separate probability-calibration stage.

Regression of transformed targets is not the same objective as estimating
the conditional mean of the original failure probability. An illustrative
case makes the difference clear: suppose indistinguishable feature rows have
90% zero-risk optical outcomes and 10% unit-risk optical outcomes. Their true
average risk is `0.1`. Averaging the clipped logits and applying a sigmoid
gives approximately `1.584869e-5`—which would pass the current `1e-4`
admission threshold. This example explains a limitation of the fitting
objective; it is not an assertion that the real rows are indistinguishable or
that this example quantitatively explains every observed error.

The audit measures an actual mismatch at density 10: among the 549 decisions
with predicted risk in `(1e-5, 1e-4]`, mean prediction is `3.515183e-5` while
mean conditional optical truth is `6.010929e-2`. Both safe and failed optical
states occupy that prediction bin. This is a diagnostic on reused validation
data, not independent calibration certification.

Consequently, treating the existing numeric score as a proven `1e-4` risk
bound is unjustified. Step 2 needs to investigate the prediction objective
and calibration as well as feature quality. Merely changing PPO rewards does
not address this baseline-estimator issue. The audit does not establish that
the paused PPO has the same failure mechanism.

## Receiver alignment does not establish transmitter coverage

The causal observation builder computes pair bearing and receiver FOV margin
from degraded tracked vehicle positions/headings. The hidden physical channel
computes the lamp-to-photodiode ray using endpoint offsets and the transmitter
beam's horizontal and vertical coverage. The baseline's 11 selected features
do not explicitly include transmitter beam margin, receiver vehicle length,
optical endpoint path length, or delayed optical link feedback.

A positive observed receiver FOV margin therefore does not guarantee that
the physical transmitter illuminates the receiver. The largest density-10
unsafe errors include positive observed FOV margins despite true beam loss.
This is a representational and observation-quality concern to investigate,
not proof that the geometry code is wrong or that an additional feature will
resolve every error. No observation or geometry implementation is changed in
Step 1.

## Missed offloads can harm other packets

At density 10, 1,716 safe optical opportunities remain on DUP-4 under the
causal controller. Their own conditional misses are nearly zero because VLC
already succeeds, but their RF reservations contribute to population load.
Correcting only those decisions reduces mean RF attempts per packet from
`2.9912` to `2.1265`, and overall miss from `4.559291e-3` to `4.288564e-3`.
The gain is not found by summing those packets' own original risks.

The audit therefore evaluates complete joint-action ledgers for each repair,
not isolated per-packet substitutions at a fixed RF collision probability.
Repairing both types of error recovers the existing density-10 threshold
oracle's `1.376494e-4` mean in the evaluated windows. Population effects make
the two corrections interact.

Density 20 demonstrates why both error types matter. Correcting unsafe
admissions alone lowers mean miss from `2.277876e-3` to `8.214340e-4`, still
above `5e-4`. Correcting both unsafe admissions and missed offloads reaches
the existing threshold oracle's `3.252371e-4`. Its 3,520 missed offloads have
almost no direct packet risk, but retaining their RF reservations materially
affects other packets. Even predictions at or below `1e-6` contain five
unit-risk optical cases among 3,552 decisions; simply trusting extremely
small scores is not supported by this validation sample.

## Density-30 closure and overall conclusion

The final three windows are complete. Density 30 has 36 unsafe VLC-only
admissions among 38,484 packet decisions: 27 beam misses, eight occlusions,
and one receiver-FOV loss. These account for about 61.6% of its causal miss
risk. Correcting unsafe admissions alone gives `5.920488e-4`; correcting both
admission errors gives `2.102626e-4`. There are 3,876 missed safe offloads.

Across densities 10/20/30, the truth-assisted two-error correction gives
`1.376494e-4`, `3.252371e-4`, and `2.102626e-4`, respectively. These fall below
the `5e-4` benchmark in the reused validation windows, but the causal
controller does not. No original-VLC optical service requests were denied in
these windows. This supports studying causal decision quality before adding
another physical-model change; it does not establish causal attainability.

## Next work and limits

The next work is a causal estimator/controller study on properly grouped
training and validation traces, followed by its own sequential evaluation.
Do not remove contention or half-duplex, assume additional retransmissions
alone will solve an optical-only admission error, or start another full PPO
run based on oracle-assisted numbers. DUP-4 already provides four RF attempts
when the current comparator decides to request backup.
