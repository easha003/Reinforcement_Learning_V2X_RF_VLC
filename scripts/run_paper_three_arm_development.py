#!/usr/bin/env python3
"""Evaluate frozen paper checkpoints on examined development traces only."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
from run_causal_teacher_t3 import (
    FrozenPPOPolicy,
    ScreenObserver,
    aggregate,
    development_sources,
    sha256,
)
from run_causal_teacher_t3 import settings as t3_settings
from run_paper_causal_frontier import candidate_specs, load_inputs, policy_for
from run_paper_three_arm_training import ARMS, EVIDENCE, campaign_config, declaration

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json
from hybrid_v2x_rl.agents.checkpointing import restore_training_checkpoint
from hybrid_v2x_rl.agents.optimistic_vlc_ppo import load_profile
from hybrid_v2x_rl.mean_field.deterministic_rollout import run_policy_rollout_with_state
from hybrid_v2x_rl.mean_field.normalization import ObservationNormalizer

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("artifacts/evaluations/paper_three_arm_development_v1")
T3_MANIFEST = Path("artifacts/evaluations/causal_teacher_t3/manifest.json")
BUDGET = 0.005


def verify_checkpoint_provenance(
    report: dict[str, Any], checkpoint: Path, *, ordinal: int
) -> None:
    """Validate a one-based checkpoint filename against its zero-based report index."""

    record = report["checkpoint"]
    if (
        report["iteration"] != ordinal - 1
        or Path(record["path"]).resolve() != checkpoint.resolve()
        or sha256(checkpoint) != record["sha256"]
    ):
        raise ValueError("paper checkpoint provenance mismatch")


def checkpoint_roster(root: Path) -> dict[str, dict[str, object]]:
    settings = declaration(root)
    roster: dict[str, dict[str, object]] = {}
    for seed in settings["policy_seeds"]:
        for arm in ARMS:
            summary_path = root / EVIDENCE / f"train-{arm}-seed{seed}.json"
            if not summary_path.is_file():
                raise ValueError(f"paper training arm is incomplete: {arm} {seed}")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if (
                summary["arm"] != arm or summary["seed"] != seed
                or summary["transitions"] < 290_000
                or summary["stop_reason"] not in (
                    "configured_transition_budget_reached",
                    "insufficient_budget_for_balanced_round",
                )
            ):
                raise ValueError(f"paper training completion invalid: {arm} {seed}")
            run = root / f"artifacts/logs/paper-three-arm-{arm}-seed{seed}"
            reports = sorted((run / "iterations").glob("iteration-*.json"))
            if len(reports) < 2:
                raise ValueError("paper training has too few checkpoints")
            for index, report_path in enumerate(reports, start=1):
                report = json.loads(report_path.read_text(encoding="utf-8"))
                checkpoint = run / "checkpoints" / f"checkpoint-iteration-{index:06d}.pt"
                record = report["checkpoint"]
                verify_checkpoint_provenance(report, checkpoint, ordinal=index)
                name = f"{arm}-s{seed}-i{index:03d}"
                roster[name] = {
                    "arm": arm, "seed": seed, "iteration": index,
                    "path": checkpoint, "sha256": record["sha256"],
                }
            if summary["checkpoint_sha256"] != roster[
                f"{arm}-s{seed}-i{len(reports):03d}"
            ]["sha256"]:
                raise ValueError("final checkpoint differs from training summary")
    return roster


def select_checkpoint(
    rows: dict[str, dict[int, dict[str, Any]]], *, budget: float = BUDGET
) -> dict[str, object]:
    if not rows or not 0 < budget < 1:
        raise ValueError("checkpoint selection needs rows and a probability budget")
    scored: list[tuple[str, bool, float, float, int]] = []
    for name, by_density in rows.items():
        if set(by_density) != {10, 20, 30}:
            raise ValueError("checkpoint selection requires all three densities")
        misses = [by_density[density]["conditional_miss"] for density in (10, 20, 30)]
        rf = [by_density[density]["rf_reservations"] for density in (10, 20, 30)]
        if any(not 0 <= value <= 1 or not math.isfinite(value) for value in misses):
            raise ValueError("invalid conditional miss probability")
        if any(value < 0 or not math.isfinite(value) for value in rf):
            raise ValueError("invalid RF reservation count")
        iteration = int(name.rsplit("-i", 1)[1])
        excess = max(max(0.0, miss / budget - 1) for miss in misses)
        scored.append((name, excess == 0.0, excess, math.fsum(rf) / 3, iteration))
    feasible = [row for row in scored if row[1]]
    chosen = (
        min(feasible, key=lambda row: (row[3], row[4], row[0]))
        if feasible
        else min(scored, key=lambda row: (row[2], row[3], row[4], row[0]))
    )
    return {
        "selected": chosen[0], "feasible_at_5e3": chosen[1],
        "maximum_relative_excess": chosen[2], "equal_density_rf": chosen[3],
        "feasible_checkpoint_count": len(feasible),
    }


def development_inputs(root: Path) -> dict[str, Any]:
    roster = checkpoint_roster(root)
    t3 = json.loads((root / T3_MANIFEST).read_text(encoding="utf-8"))
    trace_root = Path(t3["trace_root"]).resolve(strict=True)
    historical_root = Path(t3["historical_root"]).resolve(strict=True)
    existing = t3_settings(root)
    sources = development_sources(trace_root, historical_root, existing)
    causal_settings, selected, _ = load_inputs(root)
    causal_spec = next(
        spec for spec in candidate_specs(causal_settings)
        if spec["name"] == "causal-t4-DUP-2"
    )
    manifest = {
        "schema": "hybrid-rf-vlc-rl.paper-three-arm-development.v1",
        "scope": "previously examined validation only; no independent test",
        "script_sha256": sha256(Path(__file__)),
        "training_smoke_sha256": sha256(root / EVIDENCE / "smoke.json"),
        "training_summaries_sha256": {
            f"{arm}-{seed}": sha256(root / EVIDENCE / f"train-{arm}-seed{seed}.json")
            for seed in declaration(root)["policy_seeds"] for arm in ARMS
        },
        "checkpoint_sha256": {name: item["sha256"] for name, item in roster.items()},
        "causal_spec": causal_spec,
        "causal_frontier_declaration_sha256": sha256(
            root / "configs/evaluation/paper_causal_frontier_v1.json"
        ),
        "development_trace_hashes": {
            source.trace_id: sha256(source.path / "manifest.json") for source in sources
        },
        "window_starts": existing["window_starts"],
        "frames_per_window": existing["frames_per_window"],
        "evaluation_policy_seed": 1001,
        "budget": BUDGET,
        "test_split_opened": False,
    }
    return {
        "roster": roster, "sources": sources, "causal_spec": causal_spec,
        "causal_settings": causal_settings, "causal_selected": selected,
        "window_starts": existing["window_starts"],
        "frames_per_window": existing["frames_per_window"],
        "manifest": manifest,
    }


def run(root: Path = ROOT) -> None:
    torch.set_num_threads(1)
    inputs = development_inputs(root)
    output = root / OUTPUT
    manifest_path = output / "manifest.json"
    manifest = inputs["manifest"]
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("paper development provenance changed")
    else:
        atomic_json(manifest_path, manifest)
    digest = sha256(manifest_path)
    sources = inputs["sources"]
    causal_config = load_profile(root, profile="primary-serial-v1")
    causal_policy = policy_for(
        inputs["causal_spec"], inputs["causal_selected"], inputs["causal_settings"]
    )
    policies: list[tuple[str, Any, Any, Any]] = [
        ("causal-t4-DUP-2", causal_policy, causal_config,
         ObservationNormalizer.from_config(causal_config).freeze())
    ]
    for name, item in sorted(inputs["roster"].items()):
        config = campaign_config(root, arm=item["arm"], seed=item["seed"])
        restored = restore_training_checkpoint(
            item["path"], config=config, expected_sha256=item["sha256"],
            restore_global_rng=False,
        )
        restored.updater.actor.eval()
        policies.append((
            name, FrozenPPOPolicy(restored.updater.actor, name),
            config, restored.normalizer.freeze(),
        ))
    all_results: dict[str, dict[int, dict[str, Any]]] = {}
    tape_reference: dict[str, str] = {}
    for index, (name, policy, config, normalization) in enumerate(policies, start=1):
        windows: list[dict[str, Any]] = []
        for source in sources:
            for start in inputs["window_starts"]:
                key = f"{source.trace_id}--{start}"
                path = output / "windows" / name / f"{key}.json"
                if path.exists():
                    window = json.loads(path.read_text(encoding="utf-8"))
                    if window["manifest_sha256"] != digest:
                        raise ValueError("cached development window provenance changed")
                else:
                    observer = ScreenObserver()
                    rollout = run_policy_rollout_with_state(
                        config, source, policy=policy,
                        start_frame_index=start,
                        max_frames=inputs["frames_per_window"],
                        policy_seed=1001,
                        normalization_state=normalization,
                        frame_observer=observer,
                    )
                    if (
                        rollout.normalization_state != normalization
                        or len(observer.frames) != inputs["frames_per_window"]
                        or not math.isclose(
                            math.fsum(frame["risk_sum"] for frame in observer.frames),
                            rollout.report.conditional_risk_sum,
                            rel_tol=1e-12, abs_tol=1e-12,
                        )
                    ):
                        raise ValueError("development observer/rollout mismatch")
                    window = {
                        "manifest_sha256": digest, "policy": name,
                        "trace_id": source.trace_id, "start": start,
                        "frames": observer.frames,
                        "matched_tape_fingerprint": rollout.report.matched_tape_fingerprint,
                        "own_sequential_feedback": True,
                    }
                    atomic_json(path, window)
                if (
                    window["policy"] != name or window["trace_id"] != source.trace_id
                    or window["start"] != start
                    or not window["own_sequential_feedback"]
                    or [frame["frame_index"] for frame in window["frames"]]
                    != list(range(start, start + inputs["frames_per_window"]))
                ):
                    raise ValueError("development window identity/coverage changed")
                tape = window["matched_tape_fingerprint"]
                if key in tape_reference and tape_reference[key] != tape:
                    raise ValueError("development packet tapes differ")
                tape_reference[key] = tape
                windows.append(window)
        all_results[name] = aggregate(windows)
        atomic_json(output / "progress.json", {
            "completed_policies": list(all_results),
            "total_policies": len(policies), "test_split_opened": False,
        })
        print(f"development policy {index}/{len(policies)}: {name}", flush=True)
    selections = {
        f"{arm}-{seed}": select_checkpoint({
            name: result for name, result in all_results.items()
            if name.startswith(f"{arm}-s{seed}-i")
        })
        for seed in declaration(root)["policy_seeds"] for arm in ARMS
    }
    atomic_json(output / "result.json", {
        "schema": manifest["schema"], "manifest_sha256": digest,
        "results": all_results, "selections": selections,
        "development_only": True, "test_split_opened": False,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.project_root.expanduser().resolve(strict=True))


if __name__ == "__main__":
    main()
