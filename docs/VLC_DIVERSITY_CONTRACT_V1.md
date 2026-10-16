# VLC Diversity Physical Contract V1

## Verdict

VD2 closes the ambiguity between a receiver-side sensitivity and a new optical
transmitter. The machine-readable contract is
`configs/evaluation/vlc_diversity_contract_v1.yaml`. Its validator opens no
trace frames, uses no actor or checkpoint, performs no training, and leaves the
test split closed.

Receiver-only diversity preserves environment contract `1.0.0`: the canonical
nine actions retain their RF-attempt counts, `VLC` and every `DUP-n` action
activate VLC once, and normalized VLC activation cost remains `1.0`. The number
of receiver branches is reported as hardware complexity, but does not create
extra optical transmit power. An auxiliary transmitter would change both
radiant coverage and resource meaning; it is therefore blocked until a pattern
artifact and a versioned, separately costed action contract exist.

## Frozen physical choices

The current control is one rear-center, rear-facing BPW34-compatible receiver
at 0.55 m with a 60-degree FOV semi-angle. The angular candidate is a bank of
three co-located 30-degree branches with boresight offsets of -60, 0, and +60
degrees. Every branch recomputes concentrator gain from its own FOV; the bank
cannot combine the 60-degree acceptance of one device with the gain of a
30-degree device.

The spatial candidate adds an explicitly synthetic upper-rear-window receiver
at 1.20 m, 0.8 vehicle lengths behind the stored front-bumper position. It is a
sensitivity, not a measured production placement. Its endpoint controls its
own incidence, FOV, beam coverage, and blocker intersections.

All receiver branches observe the same transmitted waveform and the same road
scene. The initial combiner is selection decoding: the packet succeeds if any
declared branch decodes. Optical power is never summed and optical MRC is not
claimed. Conditional branch PERs may multiply only for branch-specific
receiver-electronics noise after shared geometry and shared failures have been
applied.

## Blockage correlation

Four profiles are frozen:

1. the current single direct path;
2. a conservative two-placement control in which both branches inherit the
   primary path's blockage state;
3. a scene-correlated physical sensitivity in which both paths intersect the
   same observed blocker set using their own endpoints;
4. an independent-blockage calculation used only as a non-realizable optimistic
   bound.

The independent case may not be sampled, passed to the joint feasibility
frontier, or exposed to PPO. No undeclared correlation coefficient or fresh
blockage draw is permitted inside the 10 ms packet interval.

## Timing and deterministic randomness

Stage A remains one coded optical block per activation at 2.4, 4.8, 7.2, or
9.6 ms. It is not modeled as repeated transmissions and uses one decoding draw
per branch. The predecision lead plus airtime must fit the 10 ms deadline.

The existing primary VLC draw and all four RF draws keep the exact matched-tape
V1 identities. Additional receiver branches use the separate namespace
`hybrid-rf-vlc-rl.vlc-diversity-tape.v1`, addressed by root seed, trace ID,
pair-episode ID, packet index, branch ID, and decoding mechanism. Thus adding a
branch cannot alter an RF draw or make randomness depend on the selected
action.

## Stage authorization

Stages A, B, and physical C profiles are authorized for VD3 implementation and
validation. C3 is analysis-only. D0 is the unchanged single-headlamp control.
D1 is blocked because the repository has no measured or calibrated auxiliary
transmitter pattern and no separately accounted transmitter activation. The
existing primary pattern is itself a modeled regulatory construction, not a
measured lamp, and the contract labels it accordingly.

This closure does not claim that any candidate reaches `1e-4`. It only makes
the candidates reproducible and prevents reliability from being manufactured
by false independence, double-counted gain, extra optical power, or hidden
resource cost. Physical evaluation begins in VD3/VD4.

## Reproduction

Run:

```bash
.venv/bin/python scripts/validate_vlc_diversity_contract.py
```

The expected closure is five receiver branches, eight named candidate
profiles, four blockage profiles, nine unchanged actions, zero evaluated
channel frames, and an explicitly unauthorized auxiliary transmitter.
