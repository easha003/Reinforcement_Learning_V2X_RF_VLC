#!/usr/bin/env python3
"""RF reservations relative to the primary rule, in percent, with paired 95% intervals.

Reuses the frozen final-test bootstrap exactly (same seed, same trace draws, same
interval rule) and only changes the statistic: (policy RF - rule RF) / rule RF * 100
per density, recomputed inside every replicate rather than dividing the stored
absolute interval by the point estimate. Before reporting, it reproduces the stored
absolute intervals so any drift from the frozen analysis is caught.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from analyze_paper_final_steady_state import load_windows, per_trace
from run_causal_teacher_t3 import sha256
from run_paper_final_test import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    DENSITIES,
    OUTPUT,
    PRIMARY_RULE,
    _density,
    _interval,
    _point,
    trace_ids,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/results/relative_rf.json"
SECOND = "causal-t3-DUP-4"
VIEWS = {"steady_state": (1, "analysis_steady_state.json", "steady_state"),
         "full_windows": (0, "analysis.json", "groups")}


def groups(output: Path) -> dict[str, list[str]]:
    members: dict[str, list[str]] = {PRIMARY_RULE: [PRIMARY_RULE], SECOND: [SECOND]}
    for entry in json.loads((output / "roster-rf.json").read_text(encoding="utf-8")):
        members.setdefault(f"rf-lambda{entry['lambda']}", []).append(entry["name"])
    return members


def main() -> None:
    output = ROOT / OUTPUT
    digest = sha256(output / "manifest.json")
    members = groups(output)
    windows = {n: load_windows(ROOT, n, digest) for ms in members.values() for n in ms}
    ids = {d: [t for t in trace_ids() if _density(t) == d] for d in DENSITIES}
    report: dict[str, Any] = {"bootstrap": {"replicates": BOOTSTRAP_REPLICATES,
                                            "seed": BOOTSTRAP_SEED},
                              "statistic": "(policy RF - primary-rule RF) / primary-rule RF, %"}
    for view, (skip, stored_file, stored_key) in VIEWS.items():
        tables = {n: per_trace(w, skip) for n, w in windows.items()}
        stored = json.loads((output / stored_file).read_text(encoding="utf-8"))[stored_key]
        rng = random.Random(BOOTSTRAP_SEED)
        draws = [{d: [rng.choice(ids[d]) for _ in ids[d]] for d in DENSITIES}
                 for _ in range(BOOTSTRAP_REPLICATES)]
        reference = [tables[PRIMARY_RULE]]
        rows = {}
        for label, names in members.items():
            if label == PRIMARY_RULE:
                continue
            own_tables = [tables[n] for n in names]
            saved = {d: [] for d in DENSITIES}
            percent = {d: [] for d in DENSITIES}
            for draw in draws:
                for d in DENSITIES:
                    own, ref = _point(own_tables, draw[d])[1], _point(reference, draw[d])[1]
                    saved[d].append(ref - own)
                    percent[d].append(100 * (own - ref) / ref)
            check = [_interval(saved[d]) for d in DENSITIES]
            expected = stored[label]["vs_primary_rule"]["rf_saved_95"]
            if any(abs(a - b) > 1e-12 for c, e in zip(check, expected) for a, b in zip(c, e)):
                raise ValueError(f"bootstrap does not reproduce the stored analysis: {view} {label}")
            points = []
            for d in DENSITIES:
                own, ref = _point(own_tables, ids[d])[1], _point(reference, ids[d])[1]
                points.append(100 * (own - ref) / ref)
            rows[label] = {"percent": points, "percent_95": [_interval(percent[d]) for d in DENSITIES]}
        report[view] = rows
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for view in VIEWS:
        print(view)
        for label, row in report[view].items():
            cells = [f"{p:+6.1f} [{lo:+6.1f}, {hi:+6.1f}]"
                     for p, (lo, hi) in zip(row["percent"], row["percent_95"])]
            print(f"  {label:16s} " + " | ".join(cells))
    print(OUT)


if __name__ == "__main__":
    main()
