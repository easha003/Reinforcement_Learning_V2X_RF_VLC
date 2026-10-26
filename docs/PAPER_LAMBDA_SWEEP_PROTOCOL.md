# Fixed-penalty (lambda) sweep: development protocol

Status: frozen before any sweep training, 2026-10-24. Development-only. It does
not reopen, amend, or reinterpret the completed three-arm independent test.

## Why this experiment exists

In every completed paper PPO run the per-density Lagrange multipliers started
at 10 and ended at about 10.02. With learning rate 0.05 and violations near
`1e-3`, the projected dual update moves lambda by roughly `5e-5` per
iteration, so over a 300,000-transition run the arms behaved as **fixed-penalty
PPO with lambda ~= 10**, not as an adaptively constrained learner. At that
penalty, saving one RF reservation is worth up to 0.1 conditional miss
probability, and the independent-test trade ratios (RF saved per unit of extra
miss versus the causal rule: about 7-10 at density 10, 55 at 20, 150 at 30)
are consistent with a policy that took every trade priced above 10.

The question is therefore not "can PPO be made to win" but: **across penalty
strengths, does PPO's miss-versus-RF operating curve lie below the calibrated
causal rule?** This makes the negative (or positive) comparison robust to the
penalty scale instead of resting on one accidental value.

## The single change

Everything is the frozen unguided three-arm configuration
(`campaign_config(arm="unguided", seed=1101)`): primary-serial-v1 VLC,
300 B / 10 ms, densities 10/20/30, pair-local contention, endpoint half-duplex,
finite optical service, nine actions, 37-column causal actor, the same nine
training traces, 300,000-transition cap, curriculum, optimizer, architecture,
reward, and random-stream convention. No teacher guidance.

Only the three density multipliers change: `initial_value = maximum = lambda`
and `learning_rate = 1e-12`. The projection clips any upward step back to
lambda, and a downward step is below `1e-11`, so lambda is fixed for practical
purposes. The same lambda applies at all three densities.

- Lambda grid: **30, 100, 300**, one run each, policy seed **1101**.
- Reference point lambda ~= 10: the existing `unguided-seed1101` run and its
  completed development windows, reused read-only. Same seed, so lambda is
  the only difference.
- Comparator: the frozen `causal-t4-DUP-2` development windows, reused
  read-only.

The grid brackets the penalty implied by the independent-test trade ratios.
It is fixed now and is not extended or refined after seeing results.

## Training and evaluation

1. Smoke: one iteration at lambda 300 (largest cost pressure) with the frozen
   smoke settings; require a hash-verified restorable checkpoint.
2. Train the three lambda runs from fresh weights in new output directories.
3. Evaluate **every** checkpoint of every run on the same 12 previously
   examined validation traces (four per density), three eight-frame windows
   each (starts 0/4492/8984), policy seed 1001, matched packet tapes, and
   policy-owned sequential feedback. Every window's tape fingerprint must equal
   the reference causal window; any mismatch aborts.
4. Per run, apply the frozen three-arm selection rule (lowest equal-density RF
   among checkpoints meeting 0.005 at every density; otherwise smallest maximum
   relative excess). Report the selected and the final checkpoint.

No validation-000 retuning, no independent test trace, no new seed, no
additional lambda, and no change to the causal rule.

## Reading the result

Plot per-density conditional miss against RF reservations per eligible packet
for the four lambda values, the causal rule, and every evaluated checkpoint.

- **PPO on or above the causal frontier at every lambda** (more RF at equal or
  higher miss): the negative comparison holds across penalty strengths.
- **Some lambda meets 0.005 at all densities with fewer equal-density RF
  reservations than causal (1.151552):** a development-only PPO advantage that
  would require a separately preregistered fresh-trace confirmation and more
  seeds before any paper claim.
- **Miss falls with lambda but RF rises above causal at matched miss:** PPO
  responds to the price but allocates worse than the calibrated rule.

These are synthetic-model conditional deadline-miss probabilities on reused
development traces, not field reliability or independent confirmation.
