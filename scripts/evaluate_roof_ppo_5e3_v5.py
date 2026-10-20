#!/usr/bin/env python3
"""Matched development screen of every fresh roof-VLC PPO pilot checkpoint."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from run_roof_ppo_5e3_v5 import OUTPUT as PILOT_OUTPUT
from run_roof_ppo_5e3_v5 import V4_RESULT, pilot_config, settings, source_hashes

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json, sha256
from hybrid_v2x_rl.agents.checkpointing import restore_training_checkpoint
from hybrid_v2x_rl.agents.masked_categorical import MaskedCategorical, SharedCategoricalActor
from hybrid_v2x_rl.config.hashing import config_hash
from hybrid_v2x_rl.core.policy_actions import POLICY_ACTION_ORDER, PolicyAction
from hybrid_v2x_rl.mean_field.deterministic_rollout import run_policy_rollout_with_state
from hybrid_v2x_rl.mean_field.frames import TraceCatalog
from hybrid_v2x_rl.mean_field.policy_interface import (
    OracleChannelTruth,
    PolicyProposal,
    PopulationPolicyFrame,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/evaluations/roof_ppo_5e3_v5/development"
V4_WINDOWS = Path("artifacts/evaluations/roof_causal_cutoff_v4/windows")


@dataclass(frozen=True)
class FrozenPPOPolicy:
    actor: SharedCategoricalActor
    name: str
    requires_oracle_truth: bool = False

    def select_actions(self, decision: PopulationPolicyFrame, *,
                       channel_truth: OracleChannelTruth | None) -> tuple[PolicyProposal, ...]:
        if channel_truth is not None or decision.frame.split != "validation":
            raise ValueError("PPO evaluation must use only causal validation observations")
        usable = [index for index, row in enumerate(decision.actor_frame.rows) if row.usable]
        proposals: list[PolicyProposal] = [None] * decision.population_size
        if usable:
            observations = torch.as_tensor(
                decision.observation.actor_observations[usable], dtype=torch.float32,
            )
            masks = torch.as_tensor(decision.observation.action_masks[usable], dtype=torch.bool)
            with torch.inference_mode():
                actions = MaskedCategorical(self.actor(observations), masks).select(
                    deterministic=True,
                ).actions
            for row_index, action in zip(usable, actions.tolist(), strict=True):
                proposals[row_index] = PolicyAction(int(action))
        return tuple(proposals)


def _read(path: Path) -> dict[str, Any]:
    value: dict[str, Any] = json.loads(path.read_text())
    return value


def _roster(pilot: dict[str, Any]) -> dict[str, tuple[Path, str]]:
    reports = pilot["iteration_report_paths"]
    if not reports or len(reports) > 12:
        raise ValueError("roof PPO pilot checkpoint roster is empty or exceeds the bound")
    result: dict[str, tuple[Path, str]] = {}
    for index, entry in enumerate(reports, start=1):
        report = _read(Path(entry))
        checkpoint = Path(report["checkpoint"]["path"])
        digest = report["checkpoint"]["sha256"]
        if sha256(checkpoint) != digest:
            raise ValueError("roof PPO checkpoint changed after training")
        result[f"ppo-{index:03d}"] = (checkpoint, digest)
    if (str(result[f"ppo-{len(reports):03d}"][0]) != pilot["latest_checkpoint_path"]
            or result[f"ppo-{len(reports):03d}"][1] != pilot["latest_checkpoint_sha256"]):
        raise ValueError("roof PPO pilot final checkpoint differs from roster")
    return result


def _aggregate(windows: list[dict[str, Any]], density: int) -> dict[str, Any]:
    reports = [item["report"] for item in windows if item["density"] == density]
    if len(reports) != 3:
        raise ValueError("roof PPO development density roster is incomplete")
    packets = sum(report["transitions"] for report in reports)
    counts = [sum(report["action_counts"][index] for report in reports)
              for index in range(len(POLICY_ACTION_ORDER))]
    if packets <= 0 or sum(counts) != packets:
        raise ValueError("roof PPO action counts do not reconcile")
    rf = sum(report["reserved_rf_attempts"] for report in reports)
    optical = sum(report["vlc_activations"] for report in reports)
    return {"density": density, "frames": 48, "packets": packets,
            "mean_miss": math.fsum(report["conditional_risk_sum"] for report in reports) / packets,
            "sampled_misses": sum(report["misses"] for report in reports),
            "mean_rf_attempts": rf / packets,
            "mean_cost": (rf + 9 * optical) / packets,
            "action_counts": {name: counts[index]
                              for index, name in enumerate(POLICY_ACTION_ORDER) if counts[index]}}


def pilot_gate(rows: dict[str, list[dict[str, Any]]], baseline: list[dict[str, Any]],
               declared: dict[str, Any]) -> dict[str, Any]:
    by_density = {row["density"]: row for row in baseline}
    if set(by_density) != set(declared["densities"]):
        raise ValueError("roof causal density roster changed")
    causal_rf = math.fsum(by_density[d]["mean_rf_attempts"] for d in declared["densities"]) / 3
    checks: dict[str, dict[str, Any]] = {}
    eligible = []
    for name, current in rows.items():
        candidate = {row["density"]: row for row in current}
        if set(candidate) != set(by_density):
            raise ValueError("roof PPO checkpoint density roster changed")
        mean_rf = math.fsum(candidate[d]["mean_rf_attempts"] for d in declared["densities"]) / 3
        flags = {
            "all_density_miss_within_limit": all(
                candidate[d]["mean_miss"] <= declared["miss_limit"] for d in declared["densities"]
            ),
            "equal_density_rf_saving_at_least_5pct": mean_rf <= causal_rf * (
                1 - declared["minimum_equal_density_rf_reduction"]
            ),
            "per_density_rf_increase_at_most_5pct": all(
                candidate[d]["mean_rf_attempts"] <= by_density[d]["mean_rf_attempts"] * (
                    1 + declared["maximum_per_density_rf_increase"]
                ) for d in declared["densities"]
            ),
            "per_density_total_cost_increase_at_most_5pct": all(
                candidate[d]["mean_cost"] <= by_density[d]["mean_cost"] * (
                    1 + declared["maximum_per_density_total_cost_increase"]
                ) for d in declared["densities"]
            ),
        }
        checks[name] = {"checks": flags, "equal_density_mean_rf": mean_rf,
                        "worst_density_miss": max(candidate[d]["mean_miss"]
                                                  for d in declared["densities"])}
        if all(flags.values()):
            eligible.append(name)
    selected = min(eligible, key=lambda name: (checks[name]["equal_density_mean_rf"], name)) \
        if eligible else None
    feasible = [name for name in rows if checks[name]["checks"]["all_density_miss_within_limit"]]
    descriptive = min(feasible, key=lambda name: (checks[name]["equal_density_mean_rf"], name)) \
        if feasible else min(rows, key=lambda name: (checks[name]["worst_density_miss"], name))
    return {"verdict": "PILOT_SCREEN_PASS" if selected else "STOP_AFTER_PILOT",
            "selected_checkpoint": selected,
            "descriptive_best_checkpoint": descriptive,
            "causal_equal_density_mean_rf": causal_rf,
            "checks_by_checkpoint": checks,
            "fresh_confirmation_authorized": bool(selected),
            "automatic_full_training_authorized": False,
            "test_split_opened": False}


def run() -> dict[str, Any]:
    declared = settings()
    config = pilot_config()
    pre = _read(PILOT_OUTPUT / "preflight.json")
    pilot = _read(PILOT_OUTPUT / "pilot.json")
    v4_root = Path(pre["v4_root"])
    baseline_path = v4_root / V4_RESULT
    if (sha256(baseline_path) != declared["frozen_causal_result_sha256"]
            or pre["source_hashes"] != source_hashes()
            or pilot["config_hash"] != config_hash(config)
            or pilot["preflight_sha256"] != sha256(PILOT_OUTPUT / "preflight.json")
            or pilot["development_evaluation_authorized"] is not True
            or pilot["test_split_opened"] is not False):
        raise ValueError("roof PPO development provenance changed")
    baseline = _read(baseline_path)
    roster = _roster(pilot)
    catalog = TraceCatalog.from_splits(Path(pre["trace_root"]), config.environment.splits)
    manifest = {"schema": declared["schema"], "phase": "development-screen",
                "declaration_sha256": sha256(ROOT / "configs/evaluation/roof_ppo_5e3_v5.json"),
                "evaluation_script_sha256": sha256(Path(__file__).resolve()),
                "preflight_sha256": sha256(PILOT_OUTPUT / "preflight.json"),
                "pilot_sha256": sha256(PILOT_OUTPUT / "pilot.json"),
                "causal_result_sha256": sha256(baseline_path),
                "checkpoints": {name: digest for name, (_, digest) in roster.items()},
                "test_split_opened": False}
    manifest_path = OUTPUT / "manifest.json"
    if manifest_path.exists():
        if _read(manifest_path) != manifest:
            raise ValueError("roof PPO development cache provenance changed")
    else:
        atomic_json(manifest_path, manifest)
    all_rows: dict[str, list[dict[str, Any]]] = {}
    for name, (checkpoint, digest) in roster.items():
        restored = restore_training_checkpoint(checkpoint, config=config,
                                               expected_sha256=digest,
                                               restore_global_rng=False)
        actor = restored.updater.actor
        actor.eval()
        policy = FrozenPPOPolicy(actor, name)
        normalizer = restored.normalizer.freeze()
        windows: list[dict[str, Any]] = []
        for density in declared["densities"]:
            trace_id = f"synthetic-d{density}-validation-{declared['development_replicate']:03d}"
            source = catalog.source(trace_id)
            if source.split != "validation":
                raise ValueError("roof PPO development source is not validation")
            for start in declared["development_window_starts"]:
                reference = _read(v4_root / V4_WINDOWS / f"{trace_id}--{start}.json")
                destination = OUTPUT / "windows" / name / f"{trace_id}--{start}.json"
                if destination.exists():
                    cached = _read(destination)
                    if cached["manifest_sha256"] != sha256(manifest_path):
                        raise ValueError("roof PPO cached window provenance changed")
                else:
                    rollout = run_policy_rollout_with_state(
                        config, source, policy=policy, start_frame_index=start,
                        max_frames=declared["development_frames_per_window"],
                        policy_seed=declared["policy_seed"],
                        normalization_state=normalizer,
                    )
                    if rollout.normalization_state != normalizer:
                        raise ValueError("roof PPO validation normalizer was not frozen")
                    cached = {"manifest_sha256": sha256(manifest_path),
                              "checkpoint": name, "report": rollout.report.as_dict()}
                    atomic_json(destination, cached)
                report = cached["report"]
                if (report["matched_tape_fingerprint"]
                        != reference["report"]["matched_tape_fingerprint"]
                        or report["transitions"] != reference["report"]["transitions"]
                        or report["split"] != "validation"):
                    raise ValueError("roof PPO and causal comparator packet tapes do not match")
                windows.append({"density": density, "start": start, "report": report})
                print(f"evaluated {name} {trace_id} start={start}", flush=True)
        all_rows[name] = [_aggregate(windows, density) for density in declared["densities"]]
    decision = pilot_gate(all_rows, baseline["rows"], declared)
    result = {"schema": declared["schema"], "phase": "development-screen",
              "manifest_sha256": sha256(manifest_path),
              "causal_rows": baseline["rows"], "ppo_rows": all_rows,
              "decision": decision, "development_only": True,
              "test_split_opened": False}
    atomic_json(OUTPUT / "result.json", result)
    return result


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    result = run()
    print(json.dumps(result["decision"], indent=2), flush=True)


if __name__ == "__main__":
    main()
