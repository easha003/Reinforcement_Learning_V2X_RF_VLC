# VLC Diversity VD0 Structural Validation

Date completed: 2026-10-15

Status: **PASS — declaration and zero-frame dry run complete**

## Scope

VD0 freezes the provenance, baseline identity, candidate order, validation
windows, gates, and output paths for the VLC-diversity side project. It does
not implement a new optical path, evaluate a channel frame, open the test
split, or authorize PPO.

Work was completed in the isolated `vlc-diversity-frontier` worktree after
merging `main` commit `e9ebae0`. The active exploratory PPO run remained in the
original `main` worktree; no source, configuration, trace, checkpoint, or log
used by that process was changed.

## Frozen declaration

- Path: `configs/evaluation/vlc_diversity_frontier.yaml`
- Schema: `hybrid-rf-vlc-rl.vlc-diversity-frontier-declaration.v1`
- SHA-256: `771ee8e8d264c48851118940b9a9f44ad7ab52d357f8f14364d03c7198333e24`
- Service target: 300 B / 10 ms / conditional deadline-miss probability
  `<= 1e-4` at each density 10, 20, and 30 vehicles/lane-km
- Environment seed: `20260728`
- Frozen validation windows: 9, three per density, 16 frames each
- Declared validation frames: 144
- Test split: closed

The declaration pins five source artifacts by path, schema, and SHA-256:

1. state-regime validation windows;
2. matched global/local accounting A/B;
3. propagation-tail decomposition;
4. combined receiver/block frontier; and
5. the nominal exploratory joint baseline.

It also pins the ordered ten-layer 10-ms baseline configuration. Its resolved
configuration hash is
`f654d1e573d905b369aeaf8e3a127fc77be0112d440d820b57a661f07bd39513`.

## Candidate-order boundary

The frozen stage order is `A -> B -> C -> D -> E`.

| Stage | Candidate count | VD0 status |
|---|---:|---|
| A — coding duration | 4 | Values frozen |
| B — angular receiver diversity | 2 | Blocked pending VD2 physical contract |
| C — spatial receiver diversity | 4 | Blocked pending VD2 physical contract |
| D — transmitter coverage | 2 | Blocked pending VD2 contract and pattern evidence |
| E — minimal combination | 1 | Deterministic survivor-selection rule |

Stage A contains one control and three longer-single-codeword sensitivities:
2.4, 4.8, 7.2, and 9.6 ms. Each uses exactly one decoding draw. Geometry and
blockage remain shared for the whole coded block; the declaration explicitly
forbids treating extra duration as independently redrawn retransmission
diversity.

Stages B--D have predeclared IDs and order, but VD0 does not supply favorable
placement, FOV, blockage independence, transmitter power, or cost assumptions.
Their status is fail-closed until VD2 freezes those properties in a versioned
physical contract before any outcome is observed.

## Dry-run command and result

```bash
PYTHONPATH=src .venv/bin/python scripts/validate_vlc_diversity_frontier.py
```

Observed result:

| Check | Result |
|---|---:|
| Baseline artifacts verified | 5 |
| Configuration layers verified | 10 |
| Validation windows resolved | 9 |
| Validation frames declared | 144 |
| Channel frames evaluated | 0 |
| Training performed | false |
| Test split opened | false |
| Physical-candidate execution authorized | false |
| Training authorized | false |
| Structural dry run | PASS |

The validator reads only YAML, the five small frozen JSON artifacts, and the
resolved configuration. It does not instantiate a mobility-frame reader or a
channel evaluator.

## Verification

```text
8 passed in 1.52s
Ruff: all checks passed
Mypy --strict: success, no issues in 2 source files
git diff --check: pass
```

The targeted tests prove that the exact reliability target cannot be relaxed
in place, source hashes and candidate order cannot drift, Stage A cannot gain
false retransmission diversity, and VD0 cannot authorize physical execution or
training.

## Decision and next task

VD0 is complete. This is structural evidence only and makes no new reliability
claim. The next task is VD1: reproduce the frozen 10-ms VLC/RF/DUP baseline and
decompose VLC failure and RF-weighted complementarity before implementing any
new optical candidate.
