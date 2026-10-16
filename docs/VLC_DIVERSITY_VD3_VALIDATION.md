# VD3 VLC Diversity Implementation Validation

## Outcome

VD3 implements the receiver-only portion of the frozen physical contract and
connects it to the authoritative population rollout. A selected VLC profile is
evaluated before action selection as hidden physical truth, is visible only to
an explicitly non-deployable oracle, and supplies the same aggregate
`VLCChannelResult` interface used by packet outcomes and joint
counterfactuals. No observation feature was added.

The implementation adds branch-resolved placement, orientation, FOV,
FOV-consistent concentrator gain, vertical endpoint height, scene-shared
blocker geometry, deterministic branch randomness, and selection decoding.
Receiver branches share one transmitted waveform and do not sum optical
power. Their conditional miss probabilities combine only after the shared
geometric state of each branch is resolved.

For matched policy comparisons, each branch is evaluated diagnostically with
its identity-addressed draw. The exact selection-decoding risk is collapsed to
one equivalent Bernoulli result using the historical primary VLC draw. This is
an inverse-CDF coupling of the same aggregate risk, not an extra transmission;
it preserves the existing VLC and RF tape values across candidates and makes
the aggregate result compatible with the established packet-outcome validator.

## Invariants proved

- `B0` reproduces the current single 60-degree rear receiver exactly for
  received power, SNR, conditional miss risk, and sampled outcome.
- Each 30-degree branch receives its own ideal concentrator gain of 9.0 versus
  3.0 for the 60-degree control. No wide-FOV/narrow-gain combination exists.
- The three fixed yaw branches exercise their declared angular union.
- Shared blockage is a conservative two-placement limit; scene-correlated
  blockage uses the same blocker set with distinct elevated paths.
- A blocker tall enough to cut both rays leaves unit optical miss probability,
  regardless of receiver count.
- C3 independent blockage and D1 auxiliary transmission raise before channel
  evaluation and cannot enter rollout, joint feasibility, or PPO.
- The four Stage-A durations remain one coded block and the 9.6 ms case plus
  0.1 ms predecision lead fits the 10 ms service deadline.
- Generating diversity draws is deterministic and does not change any existing
  RF or primary VLC matched-tape draw.
- Receiver-only profiles preserve all nine action resource meanings and charge
  one VLC activation.
- A real integrated rollout sends branch truth to an oracle, sends `None` to a
  causal policy, passes the aggregate result through packet outcomes, and is
  replay-identical. Its matched-tape fingerprint is identical to the
  single-branch control.

## Validation commands

```bash
PYTHONPATH=src .venv/bin/pytest -q \
  tests/unit/test_vlc_diversity_physics.py \
  tests/unit/test_vlc_diversity_contract.py \
  tests/unit/test_deterministic_rollout.py \
  tests/unit/test_packet_outcomes.py \
  tests/unit/test_vlc_channel_model.py
```

Static checks use Ruff and strict mypy on the new module and its modified
interfaces. At final closure, the broader regression produced 1,650 passes and
30 skips. Four historical structural tests could not run because the isolated
worktree lacks their ignored trace/evidence stores at the default relative
paths; none implicated the VD3 implementation. All targeted VD2--VD4 tests
pass.

## Claim boundary

These tests establish implementation integrity, not `1e-4` feasibility. The
upper receiver is a declared synthetic sensitivity, the optical pattern is a
modeled regulatory construction rather than a measurement, and the current
traces contain ordinary vehicles tall enough to block both receiver heights in
many direct-path geometries. VD4 measures whether the declared candidates
actually remove enough RF-weighted optical risk.
