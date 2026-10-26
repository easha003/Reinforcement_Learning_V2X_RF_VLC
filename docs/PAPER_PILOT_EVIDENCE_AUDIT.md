# P0 paper evidence audit: stopped causal-teacher PPO pilot

Status: complete, 2026-10-19. Source: the immutable development-only
`artifacts/evaluations/causal_teacher_t3/result.json`; the T3 declaration and
evaluator remain untracked local files and are not altered here. All figures
below are conditional end-to-end miss probabilities from **previously examined
validation windows**, not held-out test estimates. The frozen T3 decision is
`STOP_AFTER_T3`; fresh confirmation and full training were not authorized.
Result SHA-256: `17674613c4d85956b64ec212229e3e0f11cfa4194679fc08956135c433f914fb`.

| Policy | d10 miss / RF reservations | d20 miss / RF reservations | d30 miss / RF reservations |
| --- | ---: | ---: | ---: |
| Frozen causal VLC/DUP-4 | 0.000852 / 2.709 | 0.001834 / 1.743 | 0.002270 / 1.258 |
| Best unguided PPO checkpoint 009 | 0.004690 / 1.575 | 0.005371 / 0.929 | 0.003567 / 0.619 |
| Descriptive best guided PPO checkpoint 001 | 0.004480 / 1.762 | 0.005343 / 1.145 | 0.004120 / 0.827 |

The equal-density mean misses are 0.001652 (causal), 0.004542 (unguided), and
0.004648 (guided). Unguided PPO uses about 45% fewer RF reservations than the
frozen causal rule on an equal-density average, **while accepting about 2.75×
its miss probability**. This is a trade-off, not a matched-reliability PPO win.
At `5e-3`, unguided PPO passes densities 10 and 30 but misses density 20 by
about 7.4%; guided PPO also misses density 20. The causal controller is below
`5e-3` at all three densities, so density-20 PPO failure is not a physical
feasibility bound. The RF cost of the best *causal* controller at that looser
budget is not yet known; P1 must establish it.

The pilot used one seed and at most 300,000 environment transitions per PPO
arm. The guided arm did not pass its predeclared T3 superiority gate against
unguided and causal control. No convergence, independent-test performance,
`5e-4`/`1e-4` achievement, or field reliability follows from these data.
The causal rule uses only VLC and DUP-4, while PPO can choose all nine actions;
P1 must test stronger non-RL alternatives before publication claims.

Reproduce the numeric inventory without rerunning the simulator:

```sh
jq '{development_only, verdict:.decision.verdict,
  policies:(.results | with_entries(
    select(.key=="causal" or .key=="guided-001" or .key=="unguided-009") |
    .value |= with_entries(.value |= {conditional_miss,rf_reservations,packets})
  ))}' artifacts/evaluations/causal_teacher_t3/result.json
```

Paper-safe present claim: **In a single-seed development pilot, PPO identifies
lower-RF-reservation operating points, but those points have higher miss
probability than the frozen causal controller. Whether PPO improves the
matched-risk frontier is unresolved.**
