#!/usr/bin/env python3
"""Audit the completed one-time test and compute preregistered trace intervals.

Do not invoke before the independent result exists. This script never selects
checkpoints, trains policies, or changes the simulation.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from run_causal_teacher_t3 import aggregate, sha256
from run_paper_three_arm_independent import (
    OUTPUT,
    ROOT,
    _check_window,
    preflight,
    trace_path,
)
from verify_paper_three_arm_test_freeze import DECLARATION

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json
from hybrid_v2x_rl.mean_field.frames import FrameTraceSource


def _trace_totals(windows: list[dict[str, Any]]) -> dict[int, dict[str, dict[str, float]]]:
    totals: dict[int, dict[str, dict[str, float]]] = defaultdict(
        lambda: defaultdict(lambda: {"risk": 0.0, "rf": 0.0, "packets": 0.0})
    )
    for window in windows:
        for frame in window["frames"]:
            item = totals[int(frame["density"])][frame["trace_id"]]
            item["risk"] += frame["risk_sum"]
            item["rf"] += frame["rf_reservations"]
            item["packets"] += frame["packets"]
    return totals


def paired_intervals(
    totals: dict[str, dict[int, dict[str, dict[str, float]]]],
    *,
    replicates: int,
    seed: int,
    baseline: str = "geometry-vlc-rf2",
) -> dict[str, Any]:
    """Stratified whole-trace bootstrap, paired across all twelve policies."""
    if replicates < 100:
        raise ValueError("too few bootstrap replicates")
    if (
        baseline not in ("geometry-vlc-rf2", "causal-t4-DUP-2")
        or not {"geometry-vlc-rf2", "causal-t4-DUP-2"} <= set(totals)
        or len(totals) != 12
    ):
        raise ValueError("paired intervals need both non-RL controllers and ten PPO policies")
    result: dict[str, Any] = {
        "baseline_policy": baseline, "by_density": {}, "equal_density_rf_saving": {}
    }
    savings: dict[str, list[np.ndarray]] = {"guided": [], "unguided": []}
    for density in (10, 20, 30):
        ids = sorted(totals[baseline][density])
        if len(ids) != 12 or any(set(item[density]) != set(ids) for item in totals.values()):
            raise ValueError("test lacks twelve paired whole traces per density")
        rng = np.random.default_rng(seed + density)
        indices = rng.integers(0, 12, size=(replicates, 12))
        samples: dict[str, dict[str, np.ndarray]] = {}
        point: dict[str, dict[str, float]] = {}
        for name, by_density in totals.items():
            matrix = np.asarray(
                [
                    [by_density[density][trace][key] for key in ("risk", "rf", "packets")]
                    for trace in ids
                ],
                dtype=np.float64,
            )
            if (matrix[:, 2] <= 0).any():
                raise ValueError("test trace has no eligible packets")
            draw = matrix[indices].sum(axis=1)
            samples[name] = {"miss": draw[:, 0] / draw[:, 2], "rf": draw[:, 1] / draw[:, 2]}
            summed = matrix.sum(axis=0)
            point[name] = {"miss": float(summed[0] / summed[2]), "rf": float(summed[1] / summed[2])}
        density_result: dict[str, Any] = {}
        for arm in ("guided", "unguided"):
            names = [name for name in totals if name.startswith(f"{arm}-s")]
            if len(names) != 5:
                raise ValueError(f"five frozen {arm} test policies required")
            arm_miss = np.mean([samples[name]["miss"] for name in names], axis=0)
            arm_rf = np.mean([samples[name]["rf"] for name in names], axis=0)
            miss_delta = arm_miss - samples[baseline]["miss"]
            rf_saving = samples[baseline]["rf"] - arm_rf
            savings[arm].append(rf_saving)
            density_result[arm] = {
                "mean_arm_miss": math.fsum(point[name]["miss"] for name in names) / 5,
                "mean_arm_rf": math.fsum(point[name]["rf"] for name in names) / 5,
                "arm_minus_baseline_miss_95": [
                    float(x) for x in np.quantile(miss_delta, (0.025, 0.975))
                ],
                "baseline_minus_arm_rf_95": [
                    float(x) for x in np.quantile(rf_saving, (0.025, 0.975))
                ],
            }
        density_result["baseline"] = {
            **point[baseline],
            "miss_95": [
                float(x) for x in np.quantile(samples[baseline]["miss"], (0.025, 0.975))
            ],
        }
        result["by_density"][str(density)] = density_result
    for arm in ("guided", "unguided"):
        draw = np.mean(savings[arm], axis=0)
        point_saving = (
            math.fsum(
                result["by_density"][str(density)]["baseline"]["rf"]
                - result["by_density"][str(density)][arm]["mean_arm_rf"]
                for density in (10, 20, 30)
            )
            / 3
        )
        result["equal_density_rf_saving"][arm] = {
            "point": point_saving,
            "lower95": float(np.quantile(draw, 0.025)),
            "upper95": float(np.quantile(draw, 0.975)),
        }
    return result


def claim_gates(
    results: dict[str, dict[str, dict[str, Any]]],
    intervals: dict[str, Any],
    selected_checkpoints: dict[str, dict[str, str]],
    *,
    baseline: str,
    budget: float,
) -> dict[str, Any]:
    """A matched-budget RF claim requires both the simple baseline and PPO to qualify."""
    heuristic_feasible = all(
        results[baseline][str(density)]["conditional_miss"] <= budget
        for density in (10, 20, 30)
    )
    decisions: dict[str, Any] = {}
    for arm in ("guided", "unguided"):
        names_arm = [
            row["policy"]
            for key, row in selected_checkpoints.items()
            if key.startswith(f"{arm}-")
        ]
        if len(names_arm) != 5:
            raise ValueError("claim gate requires five frozen checkpoints per PPO arm")
        feasible_seeds = sum(
            all(
                results[name][str(density)]["conditional_miss"] <= budget
                for density in (10, 20, 30)
            )
            for name in names_arm
        )
        mean_feasible = all(
            intervals["by_density"][str(density)][arm]["mean_arm_miss"] <= budget
            for density in (10, 20, 30)
        )
        saving = intervals["equal_density_rf_saving"][arm]
        decisions[arm] = {
            "heuristic_feasible_all_densities": heuristic_feasible,
            "feasible_seeds": feasible_seeds,
            "five_seed_mean_feasible_all_densities": mean_feasible,
            "positive_exploratory_matched_budget_claim_gate": (
                heuristic_feasible
                and mean_feasible
                and feasible_seeds >= 4
                and saving["point"] > 0
                and saving["lower95"] > 0
            ),
        }
    return decisions


def analyze(root: Path = ROOT) -> dict[str, Any]:
    output = root / OUTPUT
    result_path = output / "result.json"
    if not result_path.exists():
        raise ValueError("independent test result does not exist; do not open test early")
    checked = preflight(root, require_complete=True)
    spec = json.loads((root / DECLARATION).read_text(encoding="utf-8"))
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    result = json.loads(result_path.read_text(encoding="utf-8"))
    digest = sha256(manifest_path)
    names = {
        spec["heuristic_policy"],
        spec["causal_policy"],
        *(row["policy"] for row in spec["selected_checkpoints"].values()),
    }
    if (
        manifest["preregistration_sha256"] != checked["preregistration_sha256"]
        or manifest["execution_code_sha256"] != spec["execution_code_sha256"]
        or manifest["heuristic_policy"] != spec["heuristic_policy"]
        or manifest["heuristic_declaration_sha256"] != spec["heuristic_declaration_sha256"]
        or manifest["heuristic_implementation_sha256"]
        != spec["heuristic_implementation_sha256"]
        or manifest["heuristic_development_manifest_sha256"]
        != spec["heuristic_development_manifest_sha256"]
        or manifest["heuristic_development_result_sha256"]
        != spec["heuristic_development_result_sha256"]
        or manifest["heuristic_development_analysis_sha256"]
        != spec["heuristic_development_analysis_sha256"]
        or manifest["trace_manifest_sha256"]
        != {key: row["manifest_sha256"] for key, row in checked["found_trace_metadata"].items()}
        or result["manifest_sha256"] != digest
        or result["test_outcomes_opened"] is not True
        or result["checkpoint_selection_on_test"] is not False
        or set(result["results"]) != names
    ):
        raise ValueError("independent test result/provenance differs from freeze")
    expected_window_count = len(names) * 3 * 12 * len(spec["window_starts"])
    if len(list((output / "windows").glob("*/*.json"))) != expected_window_count:
        raise ValueError("independent test window roster incomplete")
    tapes: dict[str, str] = {}
    totals: dict[str, dict[int, dict[str, dict[str, float]]]] = {}
    for name in sorted(names):
        windows: list[dict[str, Any]] = []
        for density in spec["densities"]:
            for replicate in spec["replicates_per_density"]:
                source = FrameTraceSource.discover(
                    trace_path(root, spec, density, replicate), expected_split="test"
                )
                for start in spec["window_starts"]:
                    key = f"{source.trace_id}--{start}"
                    path = output / "windows" / name / f"{key}.json"
                    window = json.loads(path.read_text(encoding="utf-8"))
                    _check_window(
                        window,
                        digest=digest,
                        policy=name,
                        source=source,
                        start=start,
                        count=spec["frames_per_window"],
                    )
                    tape = window["matched_tape_fingerprint"]
                    if key in tapes and tapes[key] != tape:
                        raise ValueError("independent test random tapes differ")
                    tapes[key] = tape
                    windows.append(window)
        recomputed = {str(density): row for density, row in aggregate(windows).items()}
        if recomputed != result["results"][name]:
            raise ValueError(f"test aggregate changed: {name}")
        totals[name] = _trace_totals(windows)
    intervals = paired_intervals(
        totals, replicates=spec["bootstrap_replicates"], seed=spec["bootstrap_seed"],
        baseline=spec["heuristic_policy"],
    )
    causal_intervals = paired_intervals(
        totals, replicates=spec["bootstrap_replicates"], seed=spec["bootstrap_seed"],
        baseline=spec["causal_policy"],
    )
    decisions = claim_gates(
        result["results"], intervals, spec["selected_checkpoints"],
        baseline=spec["heuristic_policy"], budget=spec["miss_budget_per_density"],
    )
    return {
        "scope": "one-time independent synthetic test; exploratory intervals",
        "manifest_sha256": digest,
        "policies": len(names),
        "windows": expected_window_count,
        "paired_trace_windows": len(tapes),
        "primary_baseline": spec["heuristic_policy"],
        "calibrated_causal_reference": spec["causal_policy"],
        "bootstrap_vs_heuristic": intervals,
        "bootstrap_vs_causal": causal_intervals,
        "claim_gates": decisions,
        "per_policy_by_density": result["results"],
        "density20_diagnostics": result["density20_diagnostics"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.project_root.expanduser().resolve(strict=True)
    report = analyze(root)
    path = root / OUTPUT / "analysis.json"
    atomic_json(path, report)
    print(path)


if __name__ == "__main__":
    main()
