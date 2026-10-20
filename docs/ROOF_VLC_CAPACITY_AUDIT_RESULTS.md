# Roof-VLC two-slot capacity audit

Status: completed, development-only, 2026-10-20. The old 4.8-ms roof bundle
fits two complete optical blocks into the unchanged 10-ms deadline. The audit
replayed the frozen validation replicate 000 at densities 10/20/30, with
three 16-frame windows per density (144 total physical frames). All packets
requested roof optical service, matching the frozen fixed-DUP-4, causal, and
oracle preflight request counts. The original rotating greedy allocator's
denials exactly reproduce the [old preflight](OPTIMISTIC_VLC_PPO_PREFLIGHT.md):
136, 289, and 577. No PPO, packet-risk, or test-split evaluation occurred.

| Density | Optical requests | Old greedy denials | Capacity-unavoidable denials | Greedy-avoidable denials | Maximum endpoint degree |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 7,938 | 136 | 53 | 83 (61.0%) | 3 |
| 20 | 23,204 | 289 | 164 | 125 (43.3%) | 3 |
| 30 | 38,484 | 577 | 371 | 206 (35.7%) | 4 |

The counterfactual uses exact maximum bipartite endpoint-capacity matching:
each transmitter and receiver bank admits at most two optical copies per
frame, and each packet can be chosen once. A two-slot schedule exists for any
selected bipartite subgraph with endpoint degree at most two; the maximum
matching thus separates avoidable *assignment* loss from requests that exceed
the stated endpoint capacity. It is an all-optical capacity bound, not an
end-to-end reliability result. The capacity-unavoidable subset needs optical
admission/RF fallback or a declared capacity change; a better scheduler alone
cannot serve it all at 10 ms.

The implemented `roof-eight-capacity-v2` service exactly attains the
capacity-unavoidable denial counts above in all 144 audited frames. It uses
only pair requests and endpoint IDs and preserves the 4.8-ms bundle, two
finite banks, 10-ms deadline, 9-unit optical activation cost, and all old
physical/channel assumptions. The original v1 allocator and old run remain
unchanged. The separate [packet preflight](ROOF_CAPACITY_V2_PREFLIGHT_RESULTS.md)
shows the end-to-end effect and why this profile did not pass the PPO gate.
Reproduce the capacity audit with:

```sh
PYTHONPATH=src:scripts ../.venv/bin/python scripts/audit_roof_vlc_capacity.py \
  --trace-root /Users/eashraque/Documents/RL_Hybrid/Hybrid_RF_VLC_RL/artifacts/traces
```
