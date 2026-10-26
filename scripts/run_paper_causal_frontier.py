#!/usr/bin/env python3
"""Select a paper causal frontier on train-002 only; never open test or train PPO."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
from causal_risk_models import RiskModel
from run_causal_reliability_gate import CausalController, action_named
from run_causal_teacher_t3 import ScreenObserver, aggregate, sha256

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json
from hybrid_v2x_rl.agents.optimistic_vlc_ppo import load_profile
from hybrid_v2x_rl.mean_field.baselines import FixedActionBaseline
from hybrid_v2x_rl.mean_field.deterministic_rollout import run_policy_rollout_with_state
from hybrid_v2x_rl.mean_field.frames import FrameTraceSource
from hybrid_v2x_rl.mean_field.normalization import ObservationNormalizer

ROOT = Path(__file__).resolve().parents[1]
DECLARATION = Path("configs/evaluation/paper_causal_frontier_v1.json")
OUTPUT = Path("artifacts/evaluations/paper_causal_frontier_v1")
T3_MANIFEST = Path("artifacts/evaluations/causal_teacher_t3/manifest.json")


def load_inputs(root: Path) -> tuple[dict[str, Any], dict[str, Any], Path]:
    settings: dict[str, Any] = json.loads((root / DECLARATION).read_text())
    if (
        settings["schema"] != "hybrid-rf-vlc-rl.paper-causal-frontier.v1"
        or settings["profile"] != "primary-serial-v1"
        or settings["payload_bytes"] != 300
        or settings["deadline_s"] != 0.01
        or settings["densities"] != [10, 20, 30]
        or settings["selection_split"] != "train"
        or settings["selection_replicate"] != 2
        or settings["stale_history_probe_action"] != "DUP-4"
        or settings["test_split_authorized"]
        or settings["automatic_ppo_training_authorized"]
    ):
        raise ValueError("paper frontier declaration changed its safety/profile contract")
    source = root / settings["frozen_estimator_source"]
    if sha256(source) != settings["frozen_estimator_source_sha256"]:
        raise ValueError("frozen causal estimator source changed")
    selected: dict[str, Any] = json.loads(source.read_text())["selected"]
    if (
        selected["model"]["kind"] != settings["frozen_estimator_kind"]
        or selected["calibrated"] is not settings["calibrated"]
        or settings["history_max_age_s"] != 0.25
    ):
        raise ValueError("frozen estimator does not match the declaration")
    old_manifest = json.loads((root / T3_MANIFEST).read_text())
    trace_root = Path(old_manifest["trace_root"]).resolve(strict=True)
    return settings, selected, trace_root


def candidate_specs(settings: dict[str, Any]) -> list[dict[str, Any]]:
    specs = [
        {"name": f"causal-t{index}-{backup}", "kind": "causal", "threshold": threshold, "backup": backup}
        for index, threshold in enumerate(settings["optical_admission_thresholds"])
        for backup in settings["backup_actions"]
    ]
    specs += [
        {"name": f"fixed-{action}", "kind": "fixed", "action": action}
        for action in settings["fixed_action_baselines"]
    ]
    if len(specs) != 49 or len({s["name"] for s in specs}) != len(specs):
        raise ValueError("candidate roster must have 40 causal and nine fixed policies")
    for spec in specs:
        label = spec["backup"] if spec["kind"] == "causal" else spec["action"]
        if action_named(label).label != label:
            raise ValueError("invalid action label")
    return specs


def selection_sources(trace_root: Path, settings: dict[str, Any]) -> tuple[FrameTraceSource, ...]:
    sources = tuple(
        FrameTraceSource.discover(
            trace_root / f"synthetic-d{density}-train-{settings['selection_replicate']:03d}",
            expected_split="train",
        )
        for density in settings["densities"]
    )
    if {source.density for source in sources} != set(settings["densities"]):
        raise ValueError("selection density coverage incomplete")
    return sources


def policy_for(spec: dict[str, Any], selected: dict[str, Any], settings: dict[str, Any]) -> Any:
    if spec["kind"] == "fixed":
        return FixedActionBaseline(action_named(spec["action"]), spec["name"])
    return CausalController(
        RiskModel.from_dict(selected["model"]),
        selected["calibrated"],
        spec["threshold"],
        action_named(spec["backup"]),
        settings["history_max_age_s"],
        name=spec["name"],
    )


def metrics(densities: dict[int, dict[str, Any]]) -> dict[str, float]:
    rows = [densities[d] for d in (10, 20, 30)]
    return {
        "worst_density_miss": max(row["conditional_miss"] for row in rows),
        "equal_density_miss": math.fsum(row["conditional_miss"] for row in rows) / 3,
        "equal_density_rf": math.fsum(row["rf_reservations"] for row in rows) / 3,
        "equal_density_cost": math.fsum(row["mean_cost"] for row in rows) / 3,
    }


def frontier(results: list[dict[str, Any]], budgets: list[float],
             max_finalists: int = 3) -> dict[str, Any]:
    if not results or max_finalists < 1:
        raise ValueError("frontier requires candidates and a positive finalist limit")
    selection: dict[str, Any] = {}
    for budget in budgets:
        feasible = [row for row in results if row["metrics"]["worst_density_miss"] <= budget]
        pareto = [
            row for row in feasible
            if not any(
                other is not row
                and all(
                    other["metrics"][key] <= row["metrics"][key]
                    for key in ("worst_density_miss", "equal_density_rf", "equal_density_cost")
                )
                and any(
                    other["metrics"][key] < row["metrics"][key]
                    for key in ("worst_density_miss", "equal_density_rf", "equal_density_cost")
                )
                for other in feasible
            )
        ]
        ranked = sorted(
            pareto,
            key=lambda row: (
                row["metrics"]["equal_density_rf"],
                row["metrics"]["equal_density_cost"],
                row["spec"]["name"],
            ),
        )
        shortlist: list[str] = []
        for key in ("equal_density_rf", "worst_density_miss", "equal_density_cost"):
            if not ranked or len(shortlist) == max_finalists:
                break
            choice = min(ranked, key=lambda row: (row["metrics"][key], row["spec"]["name"]))["spec"]["name"]
            if choice not in shortlist:
                shortlist.append(choice)
        selection[str(budget)] = {
            "feasible_count": len(feasible),
            "non_dominated": [row["spec"]["name"] for row in ranked],
            "representative": ranked[0]["spec"]["name"] if ranked else None,
            "development_shortlist": shortlist,
            "minimum_worst_miss_diagnostic": min(
                results,
                key=lambda row: (row["metrics"]["worst_density_miss"], row["spec"]["name"]),
            )["spec"]["name"],
        }
    return selection


def run_selection(root: Path, settings: dict[str, Any], selected: dict[str, Any],
                  sources: tuple[FrameTraceSource, ...], specs: list[dict[str, Any]]) -> None:
    config = load_profile(root, profile=settings["profile"])
    if config.service.payload_bytes != 300 or config.service.deadline_s != 0.01:
        raise ValueError("physical service profile changed")
    normalization = ObservationNormalizer.from_config(config).freeze()
    output = root / OUTPUT
    manifest = {
        "declaration_sha256": sha256(root / DECLARATION),
        "script_sha256": sha256(Path(__file__)),
        "frozen_estimator_sha256": settings["frozen_estimator_source_sha256"],
        "trace_manifest_hashes": {
            src.trace_id: sha256(src.path / "manifest.json") for src in sources
        },
        "scope": "train-002 policy selection only; no PPO, validation, or test",
    }
    path = output / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("selection provenance drift; preserve existing output")
    atomic_json(path, manifest)
    manifest_hash = sha256(path)
    results = []
    tape_reference: dict[str, str] = {}
    for index, spec in enumerate(specs, start=1):
        print(f"P1 selection {index}/{len(specs)}: {spec['name']}", flush=True)
        policy = policy_for(spec, selected, settings)
        windows = []
        for src in sources:
            for start in settings["selection_window_starts"]:
                destination = output / "windows" / spec["name"] / f"{src.trace_id}--{start}.json"
                if destination.exists():
                    window = json.loads(destination.read_text())
                    if window["manifest_sha256"] != manifest_hash:
                        raise ValueError("cached selection window provenance drift")
                else:
                    observer = ScreenObserver()
                    rollout = run_policy_rollout_with_state(
                        config, src, policy=policy,
                        start_frame_index=start,
                        max_frames=settings["selection_frames_per_window"],
                        policy_seed=settings["policy_seed"],
                        normalization_state=normalization,
                        frame_observer=observer,
                    )
                    if len(observer.frames) != settings["selection_frames_per_window"]:
                        raise ValueError("incomplete selection window")
                    if rollout.normalization_state != normalization or not math.isclose(
                        math.fsum(frame["risk_sum"] for frame in observer.frames),
                        rollout.report.conditional_risk_sum,
                        rel_tol=1e-12, abs_tol=1e-12,
                    ):
                        raise ValueError("rollout/observer or normalization mismatch")
                    window = {
                        "manifest_sha256": manifest_hash,
                        "spec": spec,
                        "trace_id": src.trace_id,
                        "start": start,
                        "frames": observer.frames,
                        "matched_tape_fingerprint": rollout.report.matched_tape_fingerprint,
                        "own_sequential_feedback": True,
                    }
                    atomic_json(destination, window)
                if (window["spec"] != spec or window["trace_id"] != src.trace_id
                        or window["start"] != start or not window["own_sequential_feedback"]):
                    raise ValueError("cached selection window identity changed")
                if [frame["frame_index"] for frame in window["frames"]] != list(
                    range(start, start + settings["selection_frames_per_window"])
                ):
                    raise ValueError("selection window frame coverage incomplete")
                tape_key = f"{src.trace_id}--{start}"
                tape = window["matched_tape_fingerprint"]
                if tape_key in tape_reference and tape_reference[tape_key] != tape:
                    raise ValueError("selection policies did not receive matched packet tapes")
                tape_reference[tape_key] = tape
                windows.append(window)
        by_density = aggregate(windows)
        results.append({"spec": spec, "densities": by_density, "metrics": metrics(by_density)})
        atomic_json(output / "progress.json", {
            "manifest_sha256": manifest_hash,
            "completed_policies": [row["spec"]["name"] for row in results],
            "total_policies": len(specs),
            "test_split_opened": False,
            "ppo_training_started": False,
        })
    atomic_json(output / "selection.json", {
        "manifest_sha256": manifest_hash,
        "results": results,
        "budgets": frontier(results, settings["budget_points"],
                            settings["max_selected_rules_per_budget_for_development"]),
        "test_split_opened": False,
        "ppo_training_started": False,
    })
    print(f"P1 training-selection results: {output / 'selection.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-selection", action="store_true", help="run the bounded CPU selection sweep")
    args = parser.parse_args()
    torch.set_num_threads(1)
    settings, selected, trace_root = load_inputs(ROOT)
    sources = selection_sources(trace_root, settings)
    specs = candidate_specs(settings)
    print({
        "candidate_policies": len(specs),
        "train_selection_traces": [s.trace_id for s in sources],
        "windows_per_policy": len(sources) * len(settings["selection_window_starts"]),
        "frames_per_window": settings["selection_frames_per_window"],
        "test_split_opened": False,
        "automatic_ppo_training_authorized": False,
    }, flush=True)
    if args.run_selection:
        run_selection(ROOT, settings, selected, sources, specs)


if __name__ == "__main__":
    main()
