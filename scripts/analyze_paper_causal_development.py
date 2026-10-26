#!/usr/bin/env python3
"""Paired, trace-level uncertainty for the completed P2 development screen."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from run_causal_teacher_t3 import OUTPUT as T3_OUTPUT
from run_causal_teacher_t3 import sha256
from run_paper_causal_development import OUTPUT as P2_OUTPUT
from run_paper_causal_development import _check_window, preflight
from run_paper_causal_frontier import ROOT

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json


def _trace_totals(windows: list[dict[str, Any]], density: int) -> dict[str, tuple[float, float, int]]:
    rows = [
        frame for window in windows for frame in window["frames"]
        if frame["density"] == density
    ]
    return {
        trace_id: (
            math.fsum(frame["risk_sum"] for frame in rows if frame["trace_id"] == trace_id),
            math.fsum(frame["rf_reservations"] for frame in rows if frame["trace_id"] == trace_id),
            sum(frame["packets"] for frame in rows if frame["trace_id"] == trace_id),
        )
        for trace_id in sorted({frame["trace_id"] for frame in rows})
    }


def paired_bootstrap(
    ppo_windows: list[dict[str, Any]], causal_windows: list[dict[str, Any]],
    *, replicates: int = 2000, seed: int = 20261019,
) -> dict[str, Any]:
    """Positive RF difference means PPO saves reservations; negative miss means it helps risk."""
    if replicates < 100:
        raise ValueError("too few trace-level bootstrap replicates")
    result: dict[str, Any] = {}
    for density in (10, 20, 30):
        ppo = _trace_totals(ppo_windows, density)
        causal = _trace_totals(causal_windows, density)
        if (
            set(ppo) != set(causal)
            or len(ppo) != 4
            or any(ppo[key][2] != causal[key][2] for key in ppo)
        ):
            raise ValueError(f"P2 policies lack four paired traces at d{density}")
        traces = sorted(ppo)
        rng = np.random.default_rng(seed + density)
        indices = rng.integers(0, len(traces), size=(replicates, len(traces)))
        ppo_values = np.asarray([ppo[key] for key in traces], dtype=float)[indices].sum(axis=1)
        causal_values = np.asarray([causal[key] for key in traces], dtype=float)[indices].sum(axis=1)
        packets = ppo_values[:, 2]
        point_packets = sum(ppo[key][2] for key in traces)
        miss_samples = (ppo_values[:, 0] - causal_values[:, 0]) / packets
        rf_samples = (causal_values[:, 1] - ppo_values[:, 1]) / packets
        result[str(density)] = {
            "ppo_minus_causal_conditional_miss": {
                "point": (sum(ppo[key][0] - causal[key][0] for key in traces) / point_packets),
                "lower95": float(np.quantile(miss_samples, 0.025)),
                "upper95": float(np.quantile(miss_samples, 0.975)),
            },
            "causal_minus_ppo_rf_reservations": {
                "point": (sum(causal[key][1] - ppo[key][1] for key in traces) / point_packets),
                "lower95": float(np.quantile(rf_samples, 0.025)),
                "upper95": float(np.quantile(rf_samples, 0.975)),
            },
            "paired_traces": len(traces),
        }
    return result


def _windows(
    root: Path, *, name: str, p2_names: set[str], checked: dict[str, Any],
    p2_manifest_digest: str,
) -> list[dict[str, Any]]:
    is_p2 = name in p2_names
    parent = root / (P2_OUTPUT if is_p2 else T3_OUTPUT)
    manifest_digest = (
        p2_manifest_digest if is_p2 else checked["manifest"]["t3_manifest_sha256"]
    )
    windows = []
    for source in checked["sources"]:
        for start in checked["settings"]["development_window_starts"]:
            key = f"{source.trace_id}--{start}"
            path = parent / "windows" / name / f"{key}.json"
            window = json.loads(path.read_text())
            _check_window(
                window, manifest_digest=manifest_digest, name=name,
                trace_id=source.trace_id, density=source.density,
                start=start, frames=checked["settings"]["development_frames_per_window"],
            )
            if window["matched_tape_fingerprint"] not in checked["tapes"][key].values():
                raise ValueError(f"P2 analysis tape mismatch: {name} {key}")
            windows.append(window)
    return windows


def analyze(root: Path = ROOT) -> dict[str, Any]:
    checked = preflight(root)
    manifest_path = root / P2_OUTPUT / "manifest.json"
    result_path = root / P2_OUTPUT / "result.json"
    manifest_digest = sha256(manifest_path)
    if json.loads(manifest_path.read_text()) != checked["manifest"]:
        raise ValueError("P2 manifest differs from frozen inputs")
    result = json.loads(result_path.read_text())
    p2_names = set(checked["manifest"]["finalists"])
    if (
        result["manifest_sha256"] != manifest_digest
        or result["development_only"] is not True
        or result["test_split_opened"] is not False
        or result["ppo_training_started"] is not False
        or set(result["causal_finalist_results"]) != p2_names
    ):
        raise ValueError("P2 result is incomplete or changed scope")
    comparisons: dict[str, Any] = {}
    for budget, row in result["analysis"]["budgets"].items():
        causal = row["lowest_rf_feasible"]["causal"]
        unguided = row["lowest_rf_feasible"]["unguided_ppo"]
        if causal is None or unguided is None:
            comparisons[budget] = {
                "causal": causal,
                "unguided_ppo": unguided,
                "paired_bootstrap": None,
                "reason": "No matched-budget comparison: at least one policy group is infeasible at one or more densities.",
            }
            continue
        comparisons[budget] = {
            "causal": causal,
            "unguided_ppo": unguided,
            "paired_bootstrap": paired_bootstrap(
                _windows(root, name=unguided, p2_names=p2_names, checked=checked,
                         p2_manifest_digest=manifest_digest),
                _windows(root, name=causal, p2_names=p2_names, checked=checked,
                         p2_manifest_digest=manifest_digest),
            ),
        }
    return {
        "schema": "hybrid-rf-vlc-rl.paper-causal-development-analysis.v1",
        "p2_result_sha256": sha256(result_path),
        "comparisons": comparisons,
        "development_only": True,
        "test_split_opened": False,
        "uncertainty_caveat": "Four previously examined traces per density; exploratory whole-trace bootstrap only.",
    }


def main() -> None:
    report = analyze()
    destination = ROOT / P2_OUTPUT / "analysis.json"
    if destination.exists() and json.loads(destination.read_text()) != report:
        raise ValueError("P2 analysis artifact differs; preserve the previous output")
    atomic_json(destination, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
