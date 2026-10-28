# Addendum 1 to the final test protocol: steady-state primary analysis

Status: decided by the author on 2026-10-27 and committed before any final-test
outcome was read. At that time the workers had evaluated 11 of the 45 policies;
none of their outputs had been opened. `docs/PAPER_FINAL_TEST_PROTOCOL.md` and
`scripts/run_paper_final_test.py` are unchanged, because the running workers
verify both.

## Reason (development data only)

- Each evaluation window lasts 8 periods (0.8 s), and every pair starts it with
  no link history. In the first period the calibrated rules send every packet as
  DUP-4 to probe the optical path (4.00 RF reservations per packet at every
  density).
- When all pairs probe at once, the local RF load reaches about 2.6 times the
  pool capacity at density 30. That period's miss probability is about
  1.4×10⁻² for the primary rule. It holds 13% of the packets but 58% of the
  rule's misses at density 30 (34% at density 20, 5% at density 10).
- In the traces, natural cold starts are rare. Tagged pairs last a median of
  17–39 s, and only 0.3–0.5% of packets are a pair's first packet. Pairs form in
  small local clusters: the 90th percentile is 4–8 other pairs starting in the
  same period within 200 m, which adds about 0.16 to the local load at density 30.
  The window protocol forces simultaneous cold starts on about 13% of packets,
  25–40 times the natural rate.
- On development traces, excluding the first period reverses the PPO-versus-rule
  comparison at density 30 in all six feasible PPO runs evaluated so far.

## Change

- **Primary analysis (steady state).** Every metric, statistic, verdict, figure
  and table of the final comparison uses periods 2–8 of each window: the first
  period of every window is excluded for every policy. Pairs that form during
  periods 2–8 keep their natural cold start.
- **Secondary analysis.** The full-window analysis of the frozen protocol is
  reported alongside, unchanged.
- **Robustness.** The comparison is also reported with the first two periods
  excluded.
- **Headline lambda.** The frozen rule (the lambda whose five-seed development
  mean meets 5×10⁻³ at every density with the fewest equal-density RF
  reservations) is applied to steady-state development means. The full-window
  choice is reported as well.

## Unchanged

- Roster, fresh test traces, window starts, evaluation policy seed, matched
  random tapes, budget, bootstrap (2,000 replicates, seed 20261026, whole traces
  stratified by density, paired, seeds averaged) and the verdict rule.
- Primary comparator `causal-t4-DUP-2`. It also has the fewest steady-state
  development RF reservations among the rule variants that meet 5×10⁻³ at every
  density (0.722 per packet; all five variants meet it).
- PPO checkpoint selection on full development windows. On development,
  re-selecting with steady-state metrics would change the checkpoint in one of
  the six feasible runs evaluated so far, and would change its steady-state RF
  reservations by 0.5%.

## Implementation and limits

- `scripts/analyze_paper_final_steady_state.py` recomputes everything from the
  stored per-period window records; no new simulation is needed.
- Action maps (Fig. 4) and stale-history diagnostics are accumulated over whole
  windows and cannot exclude the first period. They are reported as full-window
  diagnostics.
- Periods 2–3 still have partially filled link-history buffers; the
  two-period robustness check covers this.
