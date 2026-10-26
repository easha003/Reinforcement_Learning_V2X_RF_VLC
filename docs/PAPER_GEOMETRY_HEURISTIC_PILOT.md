# Geometry heuristic pilot (development only)

This is a diagnostic snapshot taken while the full 36-window geometry-heuristic development evaluation and independent **mobility-only** test-trace generation were in progress. It uses the first eight-frame window of validation trace `000` at each density, with policy seed 1001. The heuristic (`geometry-vlc-rf2`) and strong causal comparator (`causal-t4-DUP-2`) have identical exogenous-tape fingerprints for each matched window and use their own sequential feedback. No test outcomes were opened. The frozen heuristic was not adjusted after this pilot.

| Density | Packets | Heuristic conditional miss | Heuristic sampled misses | Heuristic RF/packet | Causal conditional miss | Causal sampled misses | Causal RF/packet |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 1,088 | 0.002498 | 1 | 2.175 | 0.004171 | 4 | 1.353 |
| 20 | 3,920 | 0.008734 | 43 | 1.736 | 0.000950 | 6 | 0.903 |
| 30 | 6,920 | 0.009091 | 63 | 1.388 | 0.000798 | 8 | 0.663 |

Here, *conditional miss* is the average of the simulator's conditional packet-miss probabilities, not the realized sampled-miss fraction. RF/packet counts reservations, not successful transmissions. The heuristic selected VLC / RF-2 / DUP-4 as follows: density 10: 41 / 911 / 136; density 20: 1,007 / 2,423 / 490; density 30: 2,984 / 3,071 / 865. DUP-4 is the common no-observation fallback on the first frame, not an explicit heuristic choice.

This one-trace-per-density pilot is too small to support a comparative conclusion or a paper claim. It suggests that the simple geometry rule can be a meaningful weak baseline, especially at densities 20 and 30, but the complete 36-window development evaluation and independent test must determine the reported comparison. The `5e-3` exploratory budget is exceeded by the heuristic in the density-20 and density-30 pilot windows; no threshold is being retuned on that evidence.

Subsequent status: the [complete matched development audit](PAPER_GEOMETRY_HEURISTIC_DEVELOPMENT_RESULTS.md) is now available and supersedes this diagnostic snapshot. Across all four development traces per density, the heuristic exceeds `5e-3` at **all three** densities. Do not quote the pilot as the final development result.

Source windows: `artifacts/evaluations/paper_geometry_development_v1/windows/geometry-vlc-rf2/synthetic-d{10,20,30}-validation-000--0.json` and the corresponding `artifacts/evaluations/paper_three_arm_development_v1/windows/causal-t4-DUP-2/` records.
