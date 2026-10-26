# P2 protocol: matched development comparison

Status: frozen before the five-finalist P2 rollout, 2026-10-19. P2 uses only
previously examined validation-000 and validation-101..103 traces at densities
10, 20, and 30. It does not open test, generate fresh confirmation traces,
or train PPO. All results are exploratory development evidence.

## Frozen policies and frames

The [P1 audit](PAPER_CAUSAL_FRONTIER_P1_RESULTS.md) froze the union of the
predeclared shortlist across `3e-3`, `5e-3`, and `1e-2`:
`causal-t4-DUP-3`, `causal-t3-DUP-4`, `causal-t4-RF-3`,
`causal-t4-DUP-2`, and `causal-t4-RF-2`. These five use the same training-fitted
optical-history estimator and physical profile as P1; only their preselected
admission threshold and backup action differ.

The comparators are the frozen nine unguided and nine guided PPO checkpoints,
the original frozen causal controller, fixed DUP-4, and imitation-only policy
from T3. Their existing policy-owned validation rollouts are reused after
provenance, frame-coverage, and matched-tape checks. The stopped guided arm
remains descriptive; P2 cannot reverse its predeclared T3 stop verdict.

Every policy is measured on the same 12 validation traces and three eight-frame
windows per trace. Each policy still receives its *own* sequential feedback;
the random packet tapes are matched, but the policy-dependent RF load and
optical service are recomputed. Any tape, trace, manifest, observer, or
normalization mismatch aborts P2.

## Analysis and decision boundary

The primary axes are conditional end-to-end deadline-miss probability and mean
reserved RF attempts per eligible packet, separately at all three densities.
Also retain sampled misses, total normalized activation cost, optical service
denials, and nine-action counts. `5e-3` is an exploratory resource-comparison
budget; `3e-3` and `1e-2` are sensitivity points, not new standards targets.

At each budget, first identify policies whose miss is at or below the budget
at **every density**. Among those, compare the lowest equal-density RF
reservation use of (i) the frozen causal family plus original causal rule and
(ii) unguided PPO. Guided PPO is tabulated separately as a stopped descriptive
pilot. If either group has no all-density-feasible policy, report no matched
resource-saving percentage. If both are feasible, report their per-density
miss and RF values, the equal-density RF difference, and paired whole-trace
uncertainty. A development-only advantage is a reason to design independent
confirmation, not a publication claim.

The P2 diagnostic must specifically inspect density 20, where the previously
selected unguided checkpoint missed `5e-3`. If PPO remains infeasible or is
dominated by a causal point, document which actions, optical decisions, and
resource allocations explain the gap before proposing one bounded new PPO
hypothesis. P2 does **not** itself authorize P3 training. No retuning on the
unopened test split is permitted.

Run without simulation to check the frozen inputs:

```sh
PYTHONPATH=src:scripts ../.venv/bin/python scripts/run_paper_causal_development.py
```

Run the five causal development rollouts (resumable through verified windows):

```sh
PYTHONPATH=src:scripts ../.venv/bin/python scripts/run_paper_causal_development.py --run-development
```
