#!/usr/bin/env python3
"""Capture causal actor rows and private optical-risk labels under fixed DUP-4."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json, sha256
from hybrid_v2x_rl.agents.roof_parallel_v3 import load_parallel_profile
from hybrid_v2x_rl.config.hashing import config_hash, scope_hash
from hybrid_v2x_rl.core.policy_actions import PolicyAction
from hybrid_v2x_rl.mean_field.deterministic_rollout import run_policy_rollout_with_state
from hybrid_v2x_rl.mean_field.frames import TraceCatalog
from hybrid_v2x_rl.mean_field.normalization import ObservationNormalizer
from hybrid_v2x_rl.mean_field.policy_interface import (
    OracleChannelTruth,
    PolicyProposal,
    PopulationPolicyFrame,
)

ROOT = Path(__file__).resolve().parents[1]
DECLARATION = ROOT / "configs/evaluation/roof_vlc_causal_observation_v4.json"
OUTPUT = ROOT / "artifacts/evaluations/roof_causal_observation_v4"
V3_RESULT = Path("artifacts/evaluations/roof_parallel_v3_preflight/result.json")
V3_WINDOWS = Path("artifacts/evaluations/roof_parallel_v3_preflight/windows")


@dataclass
class LabelCollector:
    """Truth sees only the label recorder; the fixed action does not use it."""

    split: str
    columns: tuple[str, ...] = ()
    pair_ids: list[str] = field(default_factory=list)
    observations: list[tuple[float, ...]] = field(default_factory=list)
    targets: list[float] = field(default_factory=list)
    name: str = "fixed-dup4-private-optical-label-capture"
    requires_oracle_truth: bool = True

    def select_actions(self, decision: PopulationPolicyFrame, *,
                       channel_truth: OracleChannelTruth | None) -> tuple[PolicyProposal, ...]:
        if decision.frame.split != self.split or channel_truth is None:
            raise ValueError("label capture split or private channel truth is wrong")
        if self.columns and self.columns != decision.columns:
            raise ValueError("actor observation columns changed within capture window")
        self.columns = decision.columns
        choices: list[PolicyProposal] = []
        for row in decision.actor_frame.rows:
            choices.append(PolicyAction.DUP_4 if row.usable else None)
            if row.values is None:
                continue
            self.pair_ids.append(row.pair_id)
            self.observations.append(row.values)
            self.targets.append(channel_truth[row.pair_id].vlc_result.total_failure_probability)
        return tuple(choices)


def _settings() -> dict[str, Any]:
    settings: dict[str, Any] = json.loads(DECLARATION.read_text())
    if settings != {
        "schema": "hybrid-rf-vlc-rl.roof-causal-observation.v4",
        "profile": "roof-eight-parallel-v3", "payload_bytes": 300,
        "deadline_s": 0.01, "densities": [10, 20, 30],
        "train_replicates": [0, 1, 2],
        "train_window_starts": [0, 4492, 8984],
        "train_frames_per_window": 16,
        "validation_replicate": 0,
        "validation_window_starts": [0, 4492, 8984],
        "validation_frames_per_window": 16,
        "measurement_policy": "fixed-dup4", "policy_seed": 1001,
        "frozen_v3_preflight_sha256": "1a4860af7f89f2dad2906c6604f792cba27a24602d19771314084f757b15f1b7",
        "test_split_authorized": False, "ppo_training_authorized": False,
    }:
        raise ValueError("causal observation capture declaration changed")
    return settings


def _source_hashes() -> dict[str, str]:
    paths = sorted((ROOT / "src/hybrid_v2x_rl").rglob("*.py"))
    paths.extend((ROOT / "configs/channel/vlc_roof_parallel_v3.yaml", DECLARATION,
                  Path(__file__).resolve()))
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths}


def run(trace_root: Path, v3_root: Path) -> dict[str, Any]:
    settings = _settings()
    if sha256(v3_root / V3_RESULT) != settings["frozen_v3_preflight_sha256"]:
        raise ValueError("frozen roof v3 preflight changed")
    config = load_parallel_profile(ROOT)
    if (config.service.payload_bytes != settings["payload_bytes"]
            or not math.isclose(config.service.deadline_s, settings["deadline_s"])
            or config.vlc.execution_profile != settings["profile"]):
        raise ValueError("capture service profile changed")
    catalog = TraceCatalog.from_splits(trace_root, config.environment.splits)
    hashes = _source_hashes()
    provenance = {
        "schema": settings["schema"], "declaration_sha256": sha256(DECLARATION),
        "source_hashes": hashes, "config_hash": config_hash(config),
        "mobility_scope_hash": scope_hash(config, "mobility_trace"),
        "frozen_v3_preflight_sha256": settings["frozen_v3_preflight_sha256"],
        "trace_root": str(trace_root.resolve()), "v3_root": str(v3_root.resolve()),
    }
    windows: list[dict[str, Any]] = []
    for split in ("train", "validation"):
        for density in settings["densities"]:
            replicates = (settings["train_replicates"] if split == "train"
                          else [settings["validation_replicate"]])
            for replicate in replicates:
                trace_id = f"synthetic-d{density}-{split}-{replicate:03d}"
                source = catalog.source(trace_id)
                if source.split != split:
                    raise ValueError("capture trace split changed")
                starts = (settings["train_window_starts"] if split == "train"
                          else settings["validation_window_starts"])
                # One early/middle/late window per training trace, but all
                # three frozen windows of validation replicate 000.
                if split == "train":
                    starts = [starts[replicate]]
                for start in starts:
                    count = (settings["train_frames_per_window"] if split == "train"
                             else settings["validation_frames_per_window"])
                    destination = OUTPUT / split / f"{trace_id}--{start}.json"
                    if destination.exists():
                        cached: dict[str, Any] = json.loads(destination.read_text())
                        if cached["provenance"] != provenance:
                            raise ValueError("captured observation provenance changed")
                    else:
                        collector = LabelCollector(split)
                        normalizer = (None if split == "train"
                                      else ObservationNormalizer.from_config(config).freeze())
                        rollout = run_policy_rollout_with_state(
                            config, source, policy=collector, start_frame_index=start,
                            max_frames=count, policy_seed=settings["policy_seed"],
                            normalization_state=normalizer,
                        )
                        cached = {
                            "provenance": provenance, "split": split, "density": density,
                            "replicate": replicate, "trace_id": trace_id,
                            "start_frame_index": start, "columns": collector.columns,
                            "pair_ids": collector.pair_ids,
                            "observations": collector.observations,
                            "targets": collector.targets,
                            "fixed_rollout": rollout.report.as_dict(),
                        }
                        atomic_json(destination, cached)
                    if (cached["split"] != split or cached["trace_id"] != trace_id
                            or cached["start_frame_index"] != start
                            or len(cached["observations"]) != len(cached["targets"])):
                        raise ValueError("captured observation row identity changed")
                    if split == "validation":
                        reference_path = (v3_root / V3_WINDOWS
                                          / f"roof-eight-parallel-v3--{trace_id}--{start}.json")
                        reference = json.loads(reference_path.read_text())
                        report = cached["fixed_rollout"]
                        if (report["matched_tape_fingerprint"]
                                != reference["fixed_rollout"]["matched_tape_fingerprint"]
                                or not math.isclose(report["conditional_risk_sum"],
                                                    reference["fixed_rollout"]["conditional_risk_sum"],
                                                    rel_tol=1e-12, abs_tol=1e-12)):
                            raise ValueError("validation capture did not match frozen v3 fixed rollout")
                    windows.append({"split": split, "density": density,
                                    "replicate": replicate, "start": start,
                                    "rows": len(cached["targets"]),
                                    "packets": cached["fixed_rollout"]["transitions"],
                                    "path": str(destination.relative_to(ROOT))})
                    print(f"captured {split} {trace_id} start={start} rows={len(cached['targets'])}",
                          flush=True)
    if _source_hashes() != hashes:
        raise ValueError("capture source changed during run")
    result = {"schema": settings["schema"], "provenance": provenance,
              "windows": windows, "development_only": True,
              "test_split_opened": False, "ppo_training_started": False}
    atomic_json(OUTPUT / "result.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-root", required=True, type=Path)
    parser.add_argument("--v3-root", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.trace_root, args.v3_root)
    print(json.dumps({"windows": result["windows"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
