# Reliability Recovery RR1 Risk-Kernel Validation

## Result

RR1 passed on 2026-10-16. The counterfactual probability transform is isolated
in `src/hybrid_v2x_rl/agents/reliability_recovery_risk.py`; the environment,
policy action contract, channel models, rollout, and PPO code are unchanged.

The kernel applies the frozen factors as follows:

```text
p_collision' = p_collision * collision_residual_factor
p_half_duplex' = p_half_duplex * half_duplex_residual_factor
p_rf_attempt' = 1 - (1-p_collision')
                    (1-p_half_duplex')
                    (1-p_decoding)
p_vlc' = p_vlc_primary * auxiliary_residual_miss_factor
```

The existing action contract then remains exact:

- `RF-n`: `(p_rf_attempt')^n`
- `VLC`: `p_vlc'`
- `DUP-n`: `(p_rf_attempt')^n * p_vlc'`

## Verified invariants

- The identity cell reproduces current collision, half-duplex, decoding, VLC,
  and DUP probability composition.
- Removing collision and half duplex leaves RF decoding failure unchanged.
- The perfect auxiliary bound makes VLC-containing actions zero risk but does
  not alter RF-only risk.
- Stronger optical rescue or RF coordination cannot increase action risk.
- RF retry exponentiation and DUP multiplication still follow the unchanged
  nine-action resource contract.
- Action ranking uses conditional risk first and the existing activation cost
  only as a tie-breaker.
- Invalid, non-finite, or out-of-range factors fail closed.
- Production environment and training modules do not import the diagnostic
  kernel, and every intervention reports `training_authorized = false`.

Focused validation: 19 tests passed, Ruff passed, and strict mypy passed for
the RR0/RR1 modules. No channel frame, actor, checkpoint, training session, or
test-split row was used.

The next task is RR2: connect this kernel to a propagation-only executor and
evaluate the six frozen optical levels on the validation split.
