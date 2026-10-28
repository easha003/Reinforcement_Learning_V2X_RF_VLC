#!/usr/bin/env python3
"""Steady-state primary analysis of the final test (docs/PAPER_FINAL_TEST_ADDENDUM_1.md).

Recomputes the frozen protocol's metrics, bootstrap and verdicts from the stored
per-period window records, excluding the first period (primary) or the first two
periods (robustness) of every window. Refuses to run until all roster policies
are complete. The frozen evaluator and protocol are imported, never modified.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import run_paper_rf_only_ppo as rf
from run_causal_teacher_t3 import sha256
from run_paper_final_test import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    BUDGET,
    DENSITIES,
    FAMILIES,
    OUTPUT,
    PRIMARY_RULE,
    VLC_PRICES,
    WINDOW_STARTS,
    _density,
    _interval,
    _point,
    trace_ids,
)

ROOT = Path(__file__).resolve().parents[1]
ADDENDUM = Path("docs/PAPER_FINAL_TEST_ADDENDUM_1.md")
SCHEMA = "hybrid-rf-vlc-rl.paper-final-test.steady-state.v1"
WINDOWS_PER_POLICY = 36 * len(WINDOW_STARTS)


def per_trace(windows: list[dict[str, Any]], skip: int) -> dict[str, dict[str, float]]:
    """Per-trace totals over each window's periods after the first `skip` ones."""

    totals: dict[str, dict[str, float]] = {}
    for window in windows:
        row = totals.setdefault(window["trace_id"], {"risk": 0.0, "packets": 0, "rf": 0,
                                                     "vlc_uses": 0, "misses": 0})
        for frame in window["frames"]:
            if frame["frame_index"] < window["start"] + skip:
                continue
            row["risk"] += frame["risk_sum"]
            row["packets"] += frame["packets"]
            row["rf"] += frame["rf_reservations"]
            row["misses"] += frame["misses"]
            row["vlc_uses"] += sum(n for a, n in frame["action_counts"].items()
                                   if a == "VLC" or a.startswith("DUP"))
    return totals


def load_windows(root: Path, name: str, digest: str) -> list[dict[str, Any]]:
    paths = sorted((root / OUTPUT / "windows" / name).glob("*.json"))
    windows = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    if len(windows) != WINDOWS_PER_POLICY or any(w["manifest_sha256"] != digest
                                                 for w in windows):
        raise ValueError(f"incomplete or foreign test windows: {name}")
    return windows


def summarize(tables: dict[str, dict[str, dict[str, float]]],
              groups: dict[str, list[str]]) -> dict[str, Any]:
    ids = {d: [t for t in trace_ids() if _density(t) == d] for d in DENSITIES}

    def row(members: list[str]) -> dict[str, Any]:
        points = {d: _point([tables[m] for m in members], ids[d]) for d in DENSITIES}
        vlc = {d: sum(sum(tables[m][t]["vlc_uses"] for t in ids[d])
                      / sum(tables[m][t]["packets"] for t in ids[d]) for m in members)
               / len(members) for d in DENSITIES}
        per_member = {m: {"miss": [_point([tables[m]], ids[d])[0] for d in DENSITIES],
                          "rf": [_point([tables[m]], ids[d])[1] for d in DENSITIES]}
                      for m in members}
        return {
            "members": members,
            "miss": [points[d][0] for d in DENSITIES],
            "rf": [points[d][1] for d in DENSITIES],
            "equal_density_rf": sum(points[d][1] for d in DENSITIES) / 3,
            "vlc_uses": [vlc[d] for d in DENSITIES],
            "cost": {f"{p:g}": [points[d][1] + p * vlc[d] for d in DENSITIES]
                     for p in VLC_PRICES},
            "feasible_at_5e3": all(points[d][0] <= BUDGET for d in DENSITIES),
            "feasible_members": sum(all(per_member[m]["miss"][i] <= BUDGET for i in range(3))
                                    for m in members),
            "per_member": per_member,
        }

    summary = {label: row(members) for label, members in groups.items()}
    rng = random.Random(BOOTSTRAP_SEED)
    draws = [{d: [rng.choice(ids[d]) for _ in ids[d]] for d in DENSITIES}
             for _ in range(BOOTSTRAP_REPLICATES)]
    reference = [tables[PRIMARY_RULE]]
    for label, members in groups.items():
        member_tables = [tables[m] for m in members]
        excess = {d: [] for d in DENSITIES}
        saved = {d: [] for d in DENSITIES}
        equal_saved, exceed = [], {d: 0 for d in DENSITIES}
        for draw in draws:
            total = 0.0
            for d in DENSITIES:
                own = _point(member_tables, draw[d])
                ref = _point(reference, draw[d])
                excess[d].append(own[0] - ref[0])
                saved[d].append(ref[1] - own[1])
                total += ref[1] - own[1]
                exceed[d] += own[0] > BUDGET
            equal_saved.append(total / 3)
        item = summary[label]
        item["vs_primary_rule"] = {
            "excess_miss_95": [_interval(excess[d]) for d in DENSITIES],
            "rf_saved_95": [_interval(saved[d]) for d in DENSITIES],
            "equal_density_rf_saved_95": _interval(equal_saved),
            "equal_density_rf_saved": summary[PRIMARY_RULE]["equal_density_rf"]
            - item["equal_density_rf"],
        }
        item["p_miss_above_budget"] = [exceed[d] / BOOTSTRAP_REPLICATES for d in DENSITIES]
        if label.startswith(("rf-", "p1-", "dual-")):
            verdicts = []
            for i in range(len(DENSITIES)):
                low, high = item["vs_primary_rule"]["rf_saved_95"][i]
                if item["miss"][i] > BUDGET or high < 0:
                    verdicts.append("worse")
                elif low > 0:
                    verdicts.append("better")
                else:
                    verdicts.append("no clear difference")
            item["verdict_vs_primary_rule"] = verdicts
    return summary


def headline_lambda_steady(root: Path) -> dict[str, Any]:
    """The frozen headline rule applied to steady-state development means."""

    rows: dict[int, dict[str, Any]] = {}
    for penalty in rf.LAMBDAS:
        misses, rfs = [], []
        for seed in rf.SEEDS:
            result = json.loads((root / rf.DEVELOPMENT / f"result-lambda{penalty}-seed{seed}.json")
                                .read_text(encoding="utf-8"))
            name = result["selection"]["selected"]
            windows = [json.loads(p.read_text(encoding="utf-8")) for p in
                       sorted((root / rf.DEVELOPMENT / "windows" / name).glob("*.json"))]
            table = per_trace(windows, 1)
            ids = {d: [t for t in table if _density(t) == d] for d in DENSITIES}
            points = [_point([table], ids[d]) for d in DENSITIES]
            misses.append([p[0] for p in points])
            rfs.append(sum(p[1] for p in points) / 3)
        miss = [sum(m[i] for m in misses) / len(misses) for i in range(3)]
        rows[penalty] = {"miss": miss, "equal_density_rf": sum(rfs) / len(rfs),
                         "feasible": all(m <= BUDGET for m in miss),
                         "max_relative_excess": max(m / BUDGET - 1 for m in miss)}
    feasible = [p for p, r in rows.items() if r["feasible"]]
    choice = (min(feasible, key=lambda p: (rows[p]["equal_density_rf"], max(rows[p]["miss"])))
              if feasible else min(rows, key=lambda p: rows[p]["max_relative_excess"]))
    return {"headline_lambda": choice, "development_means": {str(p): r for p, r in rows.items()}}


def analyze(root: Path = ROOT) -> dict[str, Any]:
    output = root / OUTPUT
    digest = sha256(output / "manifest.json")
    entries = [e for family in FAMILIES
               for e in json.loads((output / f"roster-{family}.json").read_text(encoding="utf-8"))]
    for entry in entries:
        if not (output / "results" / f"{entry['name']}.json").is_file():
            raise ValueError(f"final test incomplete: {entry['name']}")
    windows = {e["name"]: load_windows(root, e["name"], digest) for e in entries}
    tapes = {f"{w['trace_id']}--{w['start']}": w["matched_tape_fingerprint"]
             for w in windows[PRIMARY_RULE]}
    for name, items in windows.items():
        if {f"{w['trace_id']}--{w['start']}": w["matched_tape_fingerprint"] for w in items} != tapes:
            raise ValueError(f"matched random tapes differ: {name}")
    groups: dict[str, list[str]] = {}
    for entry in entries:
        family = entry["family"]
        if family == "rf":
            groups.setdefault(f"rf-lambda{entry['lambda']}", []).append(entry["name"])
        elif family == "price1":
            groups.setdefault(f"p1-lambda{entry['lambda']}", []).append(entry["name"])
        elif family == "dual":
            groups.setdefault("dual-lambda10", []).append(entry["name"])
        else:
            groups[entry["name"]] = [entry["name"]]
    payload = {
        "schema": SCHEMA, "manifest_sha256": digest,
        "addendum_sha256": sha256(root / ADDENDUM),
        "primary_rule": PRIMARY_RULE,
        "headline_steady_state": headline_lambda_steady(root),
        "steady_state": summarize({n: per_trace(w, 1) for n, w in windows.items()}, groups),
        "robustness_skip_two": summarize({n: per_trace(w, 2) for n, w in windows.items()},
                                         groups),
        "bootstrap": {"replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED,
                      "unit": "whole test trace, stratified by density, paired, seeds averaged"},
    }
    (output / "analysis_steady_state.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for label, item in payload["steady_state"].items():
        print(f"{label:24} miss " + " ".join(f"{m:.5f}" for m in item["miss"])
              + f" | RF {item['equal_density_rf']:.3f} | feasible {item['feasible_at_5e3']}"
              + (f" | {item['verdict_vs_primary_rule']}" if "verdict_vs_primary_rule" in item
                 else ""), flush=True)
    return payload


if __name__ == "__main__":
    analyze()
