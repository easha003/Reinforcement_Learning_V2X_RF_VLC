#!/usr/bin/env python3
"""Read-only provenance audit and five-seed summary of the paper development run.

This script never evaluates a policy or opens the independent test split.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from run_causal_teacher_t3 import aggregate, sha256
from run_paper_three_arm_development import (
    OUTPUT,
    ROOT,
    development_inputs,
    select_checkpoint,
)


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _density_summary(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if set(rows) != {"10", "20", "30"}:
        raise ValueError("policy result lacks a density")
    return {
        density: {
            "conditional_miss": rows[density]["conditional_miss"],
            "sampled_miss": rows[density]["sampled_miss"],
            "rf_reservations": rows[density]["rf_reservations"],
            "mean_cost": rows[density]["mean_cost"],
            "vlc_only_fraction": rows[density]["vlc_only_fraction"],
            "optical_service_denied": rows[density]["optical_service_denied"],
        }
        for density in ("10", "20", "30")
    }


def audit(root: Path = ROOT) -> dict[str, Any]:
    """Recompute every aggregate and frozen checkpoint choice from saved windows."""
    inputs = development_inputs(root)
    output = root / OUTPUT
    manifest_path = output / "manifest.json"
    manifest = _read(manifest_path)
    if manifest != inputs["manifest"] or manifest["test_split_opened"]:
        raise ValueError("development manifest drift or test split opened")
    digest = sha256(manifest_path)
    result = _read(output / "result.json")
    progress = _read(output / "progress.json")
    expected_names = {"causal-t4-DUP-2", *inputs["roster"]}
    if (
        result["schema"] != manifest["schema"]
        or result["manifest_sha256"] != digest
        or not result["development_only"]
        or result["test_split_opened"]
        or progress["test_split_opened"]
        or progress["total_policies"] != 101
        or set(progress["completed_policies"]) != expected_names
        or len(progress["completed_policies"]) != 101
        or set(result["results"]) != expected_names
    ):
        raise ValueError("incomplete or changed development result roster")

    starts = manifest["window_starts"]
    frame_count = manifest["frames_per_window"]
    expected_windows = len(expected_names) * len(inputs["sources"]) * len(starts)
    present = list((output / "windows").glob("*/*.json"))
    if len(present) != expected_windows:
        raise ValueError("development window count differs from declaration")

    tape_reference: dict[str, str] = {}
    for name in sorted(expected_names):
        windows: list[dict[str, Any]] = []
        for source in inputs["sources"]:
            for start in starts:
                key = f"{source.trace_id}--{start}"
                path = output / "windows" / name / f"{key}.json"
                window = _read(path)
                frames = window["frames"]
                if (
                    window["manifest_sha256"] != digest
                    or window["policy"] != name
                    or window["trace_id"] != source.trace_id
                    or window["start"] != start
                    or window["own_sequential_feedback"] is not True
                    or len(frames) != frame_count
                    or [frame["frame_index"] for frame in frames]
                    != list(range(start, start + frame_count))
                    or any(
                        frame["trace_id"] != source.trace_id or frame["density"] != source.density
                        for frame in frames
                    )
                    or sum(frame["packets"] for frame in frames) <= 0
                    or any(
                        frame["packets"] < 0
                        or sum(frame["action_counts"].values()) != frame["packets"]
                        for frame in frames
                    )
                ):
                    raise ValueError(f"development window mismatch: {name} {key}")
                tape = window["matched_tape_fingerprint"]
                if not isinstance(tape, str) or not tape:
                    raise ValueError(f"missing matched tape: {name} {key}")
                if key in tape_reference and tape_reference[key] != tape:
                    raise ValueError(f"different random tape: {name} {key}")
                tape_reference[key] = tape
                windows.append(window)
        recomputed = {str(density): row for density, row in aggregate(windows).items()}
        if recomputed != result["results"][name]:
            raise ValueError(f"development aggregate changed: {name}")

    selections: dict[str, dict[str, Any]] = {}
    for arm in ("guided", "unguided"):
        for seed in (1101, 1102, 1103, 1104, 1105):
            key = f"{arm}-{seed}"
            prefix = f"{arm}-s{seed}-i"
            choices = {
                name: {int(density): row for density, row in rows.items()}
                for name, rows in result["results"].items()
                if name.startswith(prefix)
            }
            if len(choices) != 10:
                raise ValueError(f"expected ten checkpoints for {key}")
            choice = select_checkpoint(choices, budget=manifest["budget"])
            if choice != result["selections"][key]:
                raise ValueError(f"checkpoint selection changed: {key}")
            selections[key] = {
                **choice,
                "by_density": _density_summary(result["results"][choice["selected"]]),
            }
    if set(result["selections"]) != set(selections):
        raise ValueError("unexpected selection key")

    arm_summaries: dict[str, Any] = {}
    for arm in ("guided", "unguided"):
        selected = [selections[f"{arm}-{seed}"] for seed in (1101, 1102, 1103, 1104, 1105)]
        arm_summaries[arm] = {
            "feasible_seeds_at_5e3": sum(item["feasible_at_5e3"] for item in selected),
            "mean_equal_density_rf": math.fsum(item["equal_density_rf"] for item in selected) / 5,
            "mean_conditional_miss_by_density": {
                density: math.fsum(
                    item["by_density"][density]["conditional_miss"] for item in selected
                )
                / 5
                for density in ("10", "20", "30")
            },
        }
    paired = {
        str(seed): {
            density: {
                "guided_minus_unguided_conditional_miss": (
                    selections[f"guided-{seed}"]["by_density"][density]["conditional_miss"]
                    - selections[f"unguided-{seed}"]["by_density"][density]["conditional_miss"]
                ),
                "guided_minus_unguided_rf": (
                    selections[f"guided-{seed}"]["by_density"][density]["rf_reservations"]
                    - selections[f"unguided-{seed}"]["by_density"][density]["rf_reservations"]
                ),
            }
            for density in ("10", "20", "30")
        }
        for seed in (1101, 1102, 1103, 1104, 1105)
    }
    return {
        "scope": "development-only; test unopened",
        "manifest_sha256": digest,
        "policies": len(expected_names),
        "windows": expected_windows,
        "matched_tape_windows": len(tape_reference),
        "causal": _density_summary(result["results"]["causal-t4-DUP-2"]),
        "selections": selections,
        "arm_summaries": arm_summaries,
        "paired_seed_differences": paired,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True))
