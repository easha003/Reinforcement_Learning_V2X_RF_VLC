#!/usr/bin/env python3
"""Audit matched geometry/causal/PPO development evidence; never open test."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from run_causal_teacher_t3 import aggregate, sha256
from run_paper_geometry_development import (
    OUTPUT,
    ROOT,
    _check_window,
    _reference_tape,
    preflight,
)
from run_paper_three_arm_development import OUTPUT as REFERENCE_OUTPUT

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _trace_totals(windows: list[dict[str, Any]]) -> dict[int, dict[str, dict[str, float]]]:
    totals: dict[int, dict[str, dict[str, float]]] = defaultdict(
        lambda: defaultdict(lambda: {"risk": 0.0, "rf": 0.0, "packets": 0.0})
    )
    for window in windows:
        for frame in window["frames"]:
            row = totals[int(frame["density"])][frame["trace_id"]]
            row["risk"] += frame["risk_sum"]
            row["rf"] += frame["rf_reservations"]
            row["packets"] += frame["packets"]
    return totals


def paired_intervals(
    totals: dict[str, dict[int, dict[str, dict[str, float]]]],
    *,
    replicates: int = 2000,
    seed: int = 20261022,
) -> dict[str, Any]:
    """Development-only paired bootstrap over four whole traces per density."""
    baseline = "geometry-vlc-rf2"
    causal = "causal-t4-DUP-2"
    if replicates < 100 or baseline not in totals or causal not in totals:
        raise ValueError("geometry and causal results are required")
    arms = {
        "causal": [causal],
        "guided": sorted(name for name in totals if name.startswith("guided-s")),
        "unguided": sorted(name for name in totals if name.startswith("unguided-s")),
    }
    if len(totals) != 12 or any(len(arms[arm]) != 5 for arm in ("guided", "unguided")):
        raise ValueError("need geometry, causal, and ten frozen PPO selections")
    result: dict[str, Any] = {"by_density": {}, "equal_density_rf_saving": {}}
    saving_draws: dict[str, list[np.ndarray]] = {arm: [] for arm in arms}
    for density in (10, 20, 30):
        ids = sorted(totals[baseline][density])
        if len(ids) != 4 or any(set(item[density]) != set(ids) for item in totals.values()):
            raise ValueError("four paired development traces per density required")
        rng = np.random.default_rng(seed + density)
        draw_ids = rng.integers(0, 4, size=(replicates, 4))
        samples: dict[str, dict[str, np.ndarray]] = {}
        points: dict[str, dict[str, float]] = {}
        for name, by_density in totals.items():
            matrix = np.asarray(
                [
                    [by_density[density][trace][key] for key in ("risk", "rf", "packets")]
                    for trace in ids
                ],
                dtype=np.float64,
            )
            if (matrix[:, 2] <= 0).any():
                raise ValueError("empty paired development trace")
            drawn = matrix[draw_ids].sum(axis=1)
            samples[name] = {
                "miss": drawn[:, 0] / drawn[:, 2],
                "rf": drawn[:, 1] / drawn[:, 2],
            }
            summed = matrix.sum(axis=0)
            points[name] = {
                "miss": float(summed[0] / summed[2]),
                "rf": float(summed[1] / summed[2]),
            }
        density_result: dict[str, Any] = {"heuristic": points[baseline]}
        for arm, names in arms.items():
            arm_miss = np.mean([samples[name]["miss"] for name in names], axis=0)
            arm_rf = np.mean([samples[name]["rf"] for name in names], axis=0)
            miss_delta = arm_miss - samples[baseline]["miss"]
            rf_saving = samples[baseline]["rf"] - arm_rf
            saving_draws[arm].append(rf_saving)
            density_result[arm] = {
                "mean_miss": math.fsum(points[name]["miss"] for name in names) / len(names),
                "mean_rf": math.fsum(points[name]["rf"] for name in names) / len(names),
                "arm_minus_heuristic_miss_95": [
                    float(x) for x in np.quantile(miss_delta, (0.025, 0.975))
                ],
                "heuristic_minus_arm_rf_95": [
                    float(x) for x in np.quantile(rf_saving, (0.025, 0.975))
                ],
            }
        result["by_density"][str(density)] = density_result
    for arm in arms:
        draws = np.mean(saving_draws[arm], axis=0)
        point = math.fsum(
            result["by_density"][str(density)]["heuristic"]["rf"]
            - result["by_density"][str(density)][arm]["mean_rf"]
            for density in (10, 20, 30)
        ) / 3
        result["equal_density_rf_saving"][arm] = {
            "point": point,
            "lower95": float(np.quantile(draws, 0.025)),
            "upper95": float(np.quantile(draws, 0.975)),
        }
    return result


def analyze(root: Path = ROOT) -> dict[str, Any]:
    output = root / OUTPUT
    result_path = output / "result.json"
    if not result_path.exists():
        raise ValueError("geometry development result is incomplete")
    checked = preflight(root)
    manifest_path = output / "manifest.json"
    manifest = _read(manifest_path)
    result = _read(result_path)
    if manifest != checked["manifest"] or result["manifest_sha256"] != sha256(manifest_path):
        raise ValueError("geometry development manifest/result changed")
    reference = _read(root / REFERENCE_OUTPUT / "result.json")
    names = {
        "geometry-vlc-rf2",
        "causal-t4-DUP-2",
        *(row["selected"] for row in reference["selections"].values()),
    }
    if len(names) != 12 or result["test_split_opened"] or not result["development_only"]:
        raise ValueError("geometry comparison roster or split changed")
    if len(list((output / "windows").glob("*/*.json"))) != 36:
        raise ValueError("geometry development window roster incomplete")
    totals: dict[str, dict[int, dict[str, dict[str, float]]]] = {}
    by_policy: dict[str, dict[str, Any]] = {}
    for name in sorted(names):
        windows: list[dict[str, Any]] = []
        for source in checked["sources"]:
            for start in checked["starts"]:
                key = f"{source.trace_id}--{start}"
                root_for_policy = output if name == "geometry-vlc-rf2" else root / REFERENCE_OUTPUT
                window = _read(root_for_policy / "windows" / name / f"{key}.json")
                tape = _reference_tape(root, source, start)
                if name == "geometry-vlc-rf2":
                    _check_window(
                        window, digest=sha256(manifest_path), source=source, start=start,
                        frame_count=checked["frames_per_window"], reference_tape=tape,
                    )
                elif (
                    window["policy"] != name
                    or window["trace_id"] != source.trace_id
                    or window["start"] != start
                    or window["matched_tape_fingerprint"] != tape
                    or window["own_sequential_feedback"] is not True
                ):
                    raise ValueError(f"paper reference window changed: {name} {key}")
                windows.append(window)
        recomputed = {str(density): row for density, row in aggregate(windows).items()}
        recorded = result["by_density"] if name == "geometry-vlc-rf2" else reference["results"][name]
        if recomputed != recorded:
            raise ValueError(f"development aggregate changed: {name}")
        by_policy[name] = recomputed
        totals[name] = _trace_totals(windows)
    intervals = paired_intervals(totals)
    budget = 0.005
    action_percentages = {
        name: {
            density: {
                action: 100 * count / row["packets"]
                for action, count in row["action_counts"].items()
            }
            for density, row in rows.items()
        }
        for name, rows in by_policy.items()
    }
    selected = {key: row["selected"] for key, row in reference["selections"].items()}
    arm_summaries: dict[str, Any] = {}
    for arm in ("guided", "unguided"):
        names_arm = [name for key, name in selected.items() if key.startswith(f"{arm}-")]
        if len(names_arm) != 5:
            raise ValueError("five selected PPO checkpoints per arm required")
        arm_summaries[arm] = {
            density: {
                metric: {
                    "mean": math.fsum(by_policy[name][density][metric] for name in names_arm) / 5,
                    "minimum": min(by_policy[name][density][metric] for name in names_arm),
                    "maximum": max(by_policy[name][density][metric] for name in names_arm),
                }
                for metric in (
                    "conditional_miss", "sampled_miss", "rf_reservations", "mean_cost",
                    "vlc_only_fraction",
                )
            }
            for density in ("10", "20", "30")
        }
    return {
        "scope": "matched, already-examined development only; no independent claim",
        "manifest_sha256": sha256(manifest_path),
        "policies": len(names),
        "matched_windows_per_policy": 36,
        "budget_per_density": budget,
        "heuristic_feasible_all_densities": all(
            by_policy["geometry-vlc-rf2"][str(d)]["conditional_miss"] <= budget
            for d in (10, 20, 30)
        ),
        "by_policy": by_policy,
        "action_percentages": action_percentages,
        "arm_summaries": arm_summaries,
        "budget_met_all_densities_by_policy": {
            name: all(rows[str(d)]["conditional_miss"] <= budget for d in (10, 20, 30))
            for name, rows in by_policy.items()
        },
        "paired_whole_trace_bootstrap": intervals,
        "ppo_selected_checkpoint_names": selected,
        "test_split_opened": False,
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
