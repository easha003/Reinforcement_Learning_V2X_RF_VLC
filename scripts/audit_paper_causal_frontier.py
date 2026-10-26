#!/usr/bin/env python3
"""Audit the completed P1 selection sweep without rerunning any simulation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from run_causal_teacher_t3 import aggregate, sha256
from run_paper_causal_frontier import (
    DECLARATION,
    OUTPUT,
    ROOT,
    candidate_specs,
    frontier,
    load_inputs,
    metrics,
    selection_sources,
)

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json


def _same_numbers(left: Any, right: Any) -> bool:
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _same_numbers(left[key], right[key]) for key in left
        )
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)
    return bool(left == right)


def audit(root: Path = ROOT) -> dict[str, Any]:
    settings, _, trace_root = load_inputs(root)
    sources = selection_sources(trace_root, settings)
    specs = candidate_specs(settings)
    output = root / OUTPUT
    manifest_path = output / "manifest.json"
    progress_path = output / "progress.json"
    selection_path = output / "selection.json"
    manifest = json.loads(manifest_path.read_text())
    progress = json.loads(progress_path.read_text())
    selection = json.loads(selection_path.read_text())
    expected_manifest = {
        "declaration_sha256": sha256(root / DECLARATION),
        "script_sha256": sha256(root / "scripts/run_paper_causal_frontier.py"),
        "frozen_estimator_sha256": settings["frozen_estimator_source_sha256"],
        "trace_manifest_hashes": {
            source.trace_id: sha256(source.path / "manifest.json") for source in sources
        },
        "scope": "train-002 policy selection only; no PPO, validation, or test",
    }
    if manifest != expected_manifest:
        raise ValueError("P1 manifest differs from frozen inputs")
    manifest_digest = sha256(manifest_path)
    names = [spec["name"] for spec in specs]
    if (
        progress["manifest_sha256"] != manifest_digest
        or progress["completed_policies"] != names
        or progress["total_policies"] != 49
        or progress["test_split_opened"]
        or progress["ppo_training_started"]
        or selection["manifest_sha256"] != manifest_digest
        or selection["test_split_opened"]
        or selection["ppo_training_started"]
        or len(selection["results"]) != 49
    ):
        raise ValueError("P1 completion/provenance flags are inconsistent")

    tape_reference: dict[str, str] = {}
    recomputed: list[dict[str, Any]] = []
    window_count = 0
    for spec, recorded in zip(specs, selection["results"], strict=True):
        if recorded["spec"] != spec:
            raise ValueError("P1 result order/spec differs from the declaration")
        windows: list[dict[str, Any]] = []
        for source in sources:
            for start in settings["selection_window_starts"]:
                key = f"{source.trace_id}--{start}"
                path = output / "windows" / spec["name"] / f"{key}.json"
                window = json.loads(path.read_text())
                if (
                    window["manifest_sha256"] != manifest_digest
                    or window["spec"] != spec
                    or window["trace_id"] != source.trace_id
                    or window["start"] != start
                    or window["own_sequential_feedback"] is not True
                    or [frame["frame_index"] for frame in window["frames"]]
                    != list(range(start, start + settings["selection_frames_per_window"]))
                    or any(
                        frame["trace_id"] != source.trace_id
                        or frame["density"] != source.density
                        for frame in window["frames"]
                    )
                ):
                    raise ValueError(f"P1 window identity/coverage invalid: {path}")
                fingerprint = window["matched_tape_fingerprint"]
                if key in tape_reference and tape_reference[key] != fingerprint:
                    raise ValueError(f"P1 packet tape mismatch: {key}")
                tape_reference[key] = fingerprint
                windows.append(window)
                window_count += 1
        by_density = aggregate(windows)
        rebuilt = {
            "spec": spec,
            "densities": {str(density): row for density, row in by_density.items()},
            "metrics": metrics(by_density),
        }
        if not _same_numbers(recorded, rebuilt):
            raise ValueError(f"P1 aggregate mismatch: {spec['name']}")
        recomputed.append(rebuilt)
    budgets = frontier(
        recomputed,
        settings["budget_points"],
        settings["max_selected_rules_per_budget_for_development"],
    )
    if not _same_numbers(selection["budgets"], budgets):
        raise ValueError("P1 selection frontier does not reproduce")
    finalists = list(dict.fromkeys(
        name
        for budget in settings["budget_points"]
        for name in budgets[str(budget)]["development_shortlist"]
    ))
    return {
        "schema": "hybrid-rf-vlc-rl.paper-p1-audit.v1",
        "selection_sha256": sha256(selection_path),
        "manifest_sha256": manifest_digest,
        "policies_verified": len(recomputed),
        "windows_verified": window_count,
        "matched_tapes_verified": len(tape_reference),
        "development_finalists": finalists,
        "budget_summary": {
            key: {
                "feasible_count": value["feasible_count"],
                "representative": value["representative"],
                "development_shortlist": value["development_shortlist"],
            }
            for key, value in budgets.items()
        },
        "selection_only": True,
        "test_split_opened": False,
        "ppo_training_started": False,
    }


def main() -> None:
    report = audit()
    destination = ROOT / OUTPUT / "p1_audit.json"
    if destination.exists() and json.loads(destination.read_text()) != report:
        raise ValueError("existing P1 audit differs; preserve its provenance")
    atomic_json(destination, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
