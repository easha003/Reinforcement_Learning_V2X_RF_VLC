#!/usr/bin/env python3
"""Preflight, smoke, and run the fresh bounded 5e-3 roof PPO pilot."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json, sha256
from hybrid_v2x_rl.agents.checkpointing import restore_training_checkpoint
from hybrid_v2x_rl.agents.multi_training import run_joint_density_training
from hybrid_v2x_rl.agents.roof_parallel_v3 import load_parallel_profile
from hybrid_v2x_rl.config.hashing import config_hash, scope_hash
from hybrid_v2x_rl.config.loader import exploratory_ppo_config_layers, load_config
from hybrid_v2x_rl.config.models import ProjectConfig
from hybrid_v2x_rl.config.validation import validate_project_config
from hybrid_v2x_rl.core.policy_actions import PolicyAction
from hybrid_v2x_rl.mean_field.frames import TraceCatalog
from hybrid_v2x_rl.mean_field.optical_execution import validate_optical_execution

ROOT = Path(__file__).resolve().parents[1]
DECLARATION = ROOT / "configs/evaluation/roof_ppo_5e3_v5.json"
LAYER = ROOT / "configs/training/roof_ppo_5e3_v5.yaml"
ROOF_LAYER = ROOT / "configs/channel/vlc_roof_parallel_v3.yaml"
OUTPUT = ROOT / "artifacts/evaluations/roof_ppo_5e3_v5"
SMOKE_LOG = ROOT / "artifacts/logs/roof-ppo-5e3-v5-smoke-seed1001"
PILOT_LOG = ROOT / "artifacts/logs/roof-ppo-5e3-v5-pilot-seed1001"
V4_RESULT = Path("artifacts/evaluations/roof_causal_cutoff_v4/result.json")


def settings() -> dict[str, Any]:
    value: dict[str, Any] = json.loads(DECLARATION.read_text())
    if value != {
        "schema": "hybrid-rf-vlc-rl.roof-ppo-5e-3.v5",
        "profile": "roof-eight-parallel-v3", "payload_bytes": 300,
        "deadline_s": 0.01, "miss_limit": 0.005,
        "densities": [10, 20, 30], "policy_seed": 1001,
        "pilot_transition_limit": 300000,
        "smoke_iterations": 1, "smoke_rollout_packets": 4096,
        "smoke_max_frames_per_trace": 3,
        "development_replicate": 0,
        "development_window_starts": [0, 4492, 8984],
        "development_frames_per_window": 16,
        "minimum_equal_density_rf_reduction": 0.05,
        "maximum_per_density_rf_increase": 0.05,
        "maximum_per_density_total_cost_increase": 0.05,
        "frozen_causal_result_sha256": "c42423d539b247c2163020b1ce5e4761ce1abd6d28767665d8df86554bf8372f",
        "frozen_causal_branch_commit": "c6f8e6f",
        "test_split_authorized": False,
        "fresh_confirmation_authorized": False,
        "automatic_full_training_authorized": False,
    }:
        raise ValueError("roof PPO pilot declaration changed")
    return value


def pilot_config() -> ProjectConfig:
    config = load_config(
        (*exploratory_ppo_config_layers(ROOT), ROOF_LAYER, LAYER),
        project_root=ROOT,
    )
    validate_project_config(config)
    validate_optical_execution(config)
    declared = settings()
    if (config.vlc.execution_profile != declared["profile"]
            or config.service.payload_bytes != declared["payload_bytes"]
            or not math.isclose(config.service.deadline_s, declared["deadline_s"])
            or not math.isclose(config.service.miss_budget, declared["miss_limit"])
            or config.training.total_transitions_per_seed != declared["pilot_transition_limit"]
            or list(config.training.policy_seeds) != [declared["policy_seed"]]
            or [stage.miss_budget for stage in config.training.curriculum]
            != [0.02, 0.01, 0.005]):
        raise ValueError("resolved roof PPO pilot differs from declaration")
    original = load_parallel_profile(ROOT)
    if (config.rf != original.rf or config.vlc != original.vlc
            or config.environment != original.environment
            or config.cost != original.cost
            or config.service.payload_bytes != original.service.payload_bytes
            or config.service.deadline_s != original.service.deadline_s):
        raise ValueError("roof PPO pilot changed the physical environment")
    return config


def source_hashes() -> dict[str, str]:
    paths = sorted((ROOT / "src/hybrid_v2x_rl").rglob("*.py"))
    paths.extend((*exploratory_ppo_config_layers(ROOT), ROOF_LAYER, LAYER,
                  DECLARATION, Path(__file__).resolve()))
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths}


def _read(path: Path) -> dict[str, Any]:
    value: dict[str, Any] = json.loads(path.read_text())
    return value


def preflight(trace_root: Path, v4_root: Path) -> dict[str, Any]:
    declared = settings()
    config = pilot_config()
    baseline_path = v4_root / V4_RESULT
    if sha256(baseline_path) != declared["frozen_causal_result_sha256"]:
        raise ValueError("frozen roof causal comparator changed")
    baseline = _read(baseline_path)
    if (baseline["test_split_opened"] is not False
            or baseline["ppo_training_started"] is not False
            or {row["density"] for row in baseline["rows"]} != set(declared["densities"])
            or any(row["mean_miss"] > declared["miss_limit"] for row in baseline["rows"])):
        raise ValueError("roof causal comparator does not meet the 5e-3 pilot limit")
    catalog = TraceCatalog.from_splits(trace_root, config.environment.splits)
    training = catalog.for_split("train")
    expected = {(density, replicate) for density in declared["densities"]
                for replicate in (0, 1, 2)}
    if {(source.density, source.replicate) for source in training} != expected:
        raise ValueError("pilot requires the nine frozen training traces")
    for density in declared["densities"]:
        source = catalog.source(f"synthetic-d{density}-validation-000")
        if source.split != "validation":
            raise ValueError("pilot development trace roster changed")
    original = load_parallel_profile(ROOT)
    if scope_hash(config, "mobility_trace") != scope_hash(original, "mobility_trace"):
        raise ValueError("pilot mobility trace scope changed")
    result = {
        "schema": declared["schema"], "phase": "preflight",
        "declaration_sha256": sha256(DECLARATION),
        "source_hashes": source_hashes(),
        "config_hash": config_hash(config),
        "mobility_scope_hash": scope_hash(config, "mobility_trace"),
        "trace_root": str(trace_root.resolve()),
        "v4_root": str(v4_root.resolve()),
        "frozen_causal_result_sha256": sha256(baseline_path),
        "causal_rows": baseline["rows"],
        "pilot_authorized_after_smoke": False,
        "test_split_opened": False,
    }
    destination = OUTPUT / "preflight.json"
    atomic_json(destination, result)
    atomic_json(OUTPUT / "resolved-config.json", config.model_dump(mode="json"))
    return result


def verified_preflight() -> tuple[dict[str, Any], ProjectConfig]:
    result = _read(OUTPUT / "preflight.json")
    config = pilot_config()
    if (result["schema"] != settings()["schema"]
            or result["declaration_sha256"] != sha256(DECLARATION)
            or result["source_hashes"] != source_hashes()
            or result["config_hash"] != config_hash(config)
            or result["test_split_opened"] is not False
            or sha256(Path(result["v4_root"]) / V4_RESULT)
            != result["frozen_causal_result_sha256"]):
        raise ValueError("roof PPO preflight provenance changed")
    return result, config


def smoke() -> dict[str, Any]:
    pre, config = verified_preflight()
    declared = settings()
    catalog = TraceCatalog.from_splits(Path(pre["trace_root"]), config.environment.splits)
    result = run_joint_density_training(
        config, catalog.for_split("train"), output_root=SMOKE_LOG,
        policy_seed=declared["policy_seed"],
        max_iterations=declared["smoke_iterations"],
        rollout_packets=declared["smoke_rollout_packets"],
        max_frames_per_trace=declared["smoke_max_frames_per_trace"],
    )
    checkpoint = result.latest_checkpoint
    restored = restore_training_checkpoint(
        checkpoint.path, config=config, expected_sha256=checkpoint.sha256,
        restore_global_rng=False,
    )
    metrics = _read(result.iteration_report_paths[-1])
    if (restored.policy_seed != declared["policy_seed"]
            or restored.counters.completed_iterations != declared["smoke_iterations"]
            or metrics["learning_rows"] <= 0
            or set(metrics["density_rollout_transitions"]) != {"10", "20", "30"}
            or any(value <= 0 for value in metrics["density_rollout_transitions"].values())
            or set(metrics["action_counts"]) != {action.label for action in PolicyAction}
            or any(value <= 0 for value in metrics["action_counts"].values())
            or metrics["training_iteration"]["ppo"]["minibatch_updates"] <= 0):
        raise ValueError("roof PPO smoke did not pass learning/action/checkpoint gates")
    record = {"schema": declared["schema"], "phase": "smoke",
              "preflight_sha256": sha256(OUTPUT / "preflight.json"),
              "config_hash": config_hash(config),
              "checkpoint_path": str(checkpoint.path),
              "checkpoint_sha256": checkpoint.sha256,
              "restored_counters": restored.counters.as_dict(),
              "iteration_report": metrics,
              "pilot_authorized": True, "test_split_opened": False}
    atomic_json(OUTPUT / "smoke.json", record)
    return record


def pilot() -> dict[str, Any]:
    pre, config = verified_preflight()
    smoke_record = _read(OUTPUT / "smoke.json")
    if (smoke_record["schema"] != settings()["schema"]
            or smoke_record["preflight_sha256"] != sha256(OUTPUT / "preflight.json")
            or smoke_record["config_hash"] != config_hash(config)
            or smoke_record["checkpoint_sha256"]
            != sha256(Path(smoke_record["checkpoint_path"]))
            or smoke_record["pilot_authorized"] is not True
            or smoke_record["test_split_opened"] is not False):
        raise ValueError("roof PPO pilot smoke gate changed")
    catalog = TraceCatalog.from_splits(Path(pre["trace_root"]), config.environment.splits)
    result = run_joint_density_training(
        config, catalog.for_split("train"), output_root=PILOT_LOG,
        policy_seed=settings()["policy_seed"],
    )
    checkpoint = result.latest_checkpoint
    record = {"schema": settings()["schema"], "phase": "pilot",
              "preflight_sha256": sha256(OUTPUT / "preflight.json"),
              "smoke_sha256": sha256(OUTPUT / "smoke.json"),
              "config_hash": config_hash(config),
              "session_report_path": str(result.session_report_path),
              "iteration_report_paths": [str(path) for path in result.iteration_report_paths],
              "latest_checkpoint_path": str(checkpoint.path),
              "latest_checkpoint_sha256": checkpoint.sha256,
              "development_evaluation_authorized": True,
              "full_training_authorized": False,
              "test_split_opened": False}
    atomic_json(OUTPUT / "pilot.json", record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "smoke", "pilot"))
    parser.add_argument("--trace-root", type=Path)
    parser.add_argument("--v4-root", type=Path)
    args = parser.parse_args()
    if args.phase == "preflight":
        if args.trace_root is None or args.v4_root is None:
            parser.error("preflight requires --trace-root and --v4-root")
        result = preflight(args.trace_root, args.v4_root)
    elif args.phase == "smoke":
        result = smoke()
    else:
        result = pilot()
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ("iteration_report", "causal_rows", "source_hashes")},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
