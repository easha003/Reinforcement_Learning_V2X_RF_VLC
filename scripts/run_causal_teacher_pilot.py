#!/usr/bin/env python3
"""Prepare, smoke-test and run the bounded causal teacher PPO pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from hybrid_v2x_rl.agents.causal_teacher import (
    GUIDANCE_DECAY_TRANSITIONS,
    GUIDANCE_INITIAL_WEIGHT,
    GUIDED_PILOT_EXPERIMENT,
    IMITATION_PROBABILITY_THRESHOLD,
    TRAIN_TRACE_IDS,
)
from hybrid_v2x_rl.agents.multi_training import run_joint_density_training
from hybrid_v2x_rl.agents.optimistic_vlc_ppo import load_profile
from hybrid_v2x_rl.config import config_hash
from hybrid_v2x_rl.config.models import CurriculumStageConfig, ProjectConfig
from hybrid_v2x_rl.config.validation import validate_project_config
from hybrid_v2x_rl.mean_field.frames import FrameTraceSource

DECLARATION = Path("configs/training/causal_teacher_pilot.json")
PROTOCOL = Path("docs/CAUSAL_TEACHER_PPO_PROTOCOL.md")
EVIDENCE = Path("artifacts/evaluations/causal_teacher_pilot")
UNGUIDED_PILOT_EXPERIMENT = "causal-teacher-unguided-pilot-v1"
SCHEMA = "hybrid-rf-vlc-rl.causal-teacher-pilot-inputs.v1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def declaration(root: Path) -> dict[str, Any]:
    settings: dict[str, Any] = json.loads((root / DECLARATION).read_text(encoding="utf-8"))
    expected = {
        "schema": "hybrid-rf-vlc-rl.causal-teacher-pilot.v1",
        "profile": "primary-serial-v1",
        "payload_bytes": 300,
        "deadline_s": 0.01,
        "densities": [10, 20, 30],
        "train_replicates": [0, 1, 2],
        "policy_seed": 1001,
        "transition_budget_per_policy": 300_000,
        "curriculum": [
            {"fraction": 0.1, "miss_budget": 0.01},
            {"fraction": 0.2, "miss_budget": 0.005},
            {"fraction": 0.7, "miss_budget": 0.003},
        ],
        "guidance_initial_weight": GUIDANCE_INITIAL_WEIGHT,
        "guidance_decay_transitions": GUIDANCE_DECAY_TRANSITIONS,
        "imitation_probability_threshold": IMITATION_PROBABILITY_THRESHOLD,
        "smoke_rollout_packets": 2048,
        "smoke_max_frames_per_trace": 3,
        "smoke_max_iterations": 1,
        "monitor_interval_s": 3600,
        "test_split_authorized": False,
        "automatic_full_authorized": False,
    }
    if settings != expected:
        raise ValueError("pilot declaration differs from the frozen protocol")
    return settings


def pilot_config(root: Path, *, guided: bool) -> ProjectConfig:
    settings = declaration(root)
    base = load_profile(root, profile="primary-serial-v1")
    stages = tuple(CurriculumStageConfig(**row) for row in settings["curriculum"])
    training = base.training.model_copy(update={
        "total_transitions_per_seed": settings["transition_budget_per_policy"],
        "policy_seeds": (settings["policy_seed"],),
        "curriculum": stages,
    })
    experiment = GUIDED_PILOT_EXPERIMENT if guided else UNGUIDED_PILOT_EXPERIMENT
    project = base.project.model_copy(update={
        "experiment": experiment,
        "description": "Primary-VLC 300B/10ms fixed-budget causal teacher PPO pilot",
    })
    config = base.model_copy(update={"training": training, "project": project})
    validate_project_config(config)
    if config.vlc.execution_profile != "primary-serial-v1":
        raise ValueError("pilot did not resolve the primary optical execution profile")
    if config.service.payload_bytes != 300 or config.service.deadline_s != 0.01:
        raise ValueError("pilot service profile changed")
    return config


def train_sources(trace_root: Path) -> tuple[FrameTraceSource, ...]:
    sources = tuple(
        FrameTraceSource.discover(trace_root / trace_id, expected_split="train")
        for trace_id in sorted(TRAIN_TRACE_IDS)
    )
    for source in sources:
        if not source.path.is_dir() or not (source.path / "manifest.json").is_file():
            raise ValueError(f"missing declared training trace: {source.trace_id}")
    return sources


def input_manifest(root: Path, trace_root: Path) -> dict[str, object]:
    settings = declaration(root)
    guided = pilot_config(root, guided=True)
    unguided = pilot_config(root, guided=False)
    sources = train_sources(trace_root)
    source_files = tuple(sorted((root / "src/hybrid_v2x_rl").rglob("*.py")))
    source_files += (
        root / DECLARATION,
        root / PROTOCOL,
        Path(__file__).resolve(),
    )
    return {
        "schema": SCHEMA,
        "trace_root": str(trace_root.resolve(strict=True)),
        "code_and_contract_sha256": {
            str(path.relative_to(root)): sha256(path) for path in source_files
        },
        "train_trace_manifest_sha256": {
            source.trace_id: sha256(source.path / "manifest.json") for source in sources
        },
        "guided_config_sha256": config_hash(guided),
        "unguided_config_sha256": config_hash(unguided),
        "pilot_transition_budget_per_policy": settings["transition_budget_per_policy"],
        "test_split_opened": False,
        "full_training_authorized": False,
    }


def write_new_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def run_smoke(root: Path, trace_root: Path) -> dict[str, object]:
    inputs = input_manifest(root, trace_root)
    settings = declaration(root)
    sources = train_sources(trace_root)
    reports: dict[str, object] = {}
    for guided in (True, False):
        name = "guided" if guided else "unguided"
        config = pilot_config(root, guided=guided)
        result = run_joint_density_training(
            config,
            sources,
            output_root=root / f"artifacts/logs/causal-teacher-ppo-smoke-{name}-seed1001",
            policy_seed=1001,
            rollout_packets=settings["smoke_rollout_packets"],
            max_frames_per_trace=settings["smoke_max_frames_per_trace"],
            max_iterations=settings["smoke_max_iterations"],
            teacher_guidance=guided,
        )
        reports[name] = {
            "checkpoint": str(result.latest_checkpoint.path),
            "checkpoint_sha256": result.latest_checkpoint.sha256,
            "transitions": result.latest_checkpoint.counters.environment_transitions,
            "learning_rows": result.latest_checkpoint.counters.learning_transitions,
        }
    payload: dict[str, object] = {"inputs": inputs, "smoke": reports, "scope": "smoke only"}
    write_new_json(root / EVIDENCE / "smoke.json", payload)
    return payload


def run_pilot(root: Path, trace_root: Path) -> dict[str, object]:
    smoke_path = root / EVIDENCE / "smoke.json"
    if not smoke_path.is_file():
        raise ValueError("both smoke runs must pass before the bounded pilot")
    smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
    inputs = input_manifest(root, trace_root)
    if smoke.get("inputs") != inputs or set(smoke.get("smoke", {})) != {"guided", "unguided"}:
        raise ValueError("smoke provenance differs from the pilot inputs")
    sources = train_sources(trace_root)
    reports: dict[str, object] = {}
    for guided in (True, False):
        name = "guided" if guided else "unguided"
        config = pilot_config(root, guided=guided)
        result = run_joint_density_training(
            config,
            sources,
            output_root=root / f"artifacts/logs/causal-teacher-ppo-pilot-{name}-seed1001",
            policy_seed=1001,
            teacher_guidance=guided,
        )
        reports[name] = {
            "checkpoint": str(result.latest_checkpoint.path),
            "checkpoint_sha256": result.latest_checkpoint.sha256,
            "transitions": result.latest_checkpoint.counters.environment_transitions,
            "stop_reason": result.stop_reason,
        }
    payload: dict[str, object] = {"inputs": inputs, "pilot": reports, "scope": "bounded 300k pilot"}
    write_new_json(root / EVIDENCE / "pilot.json", payload)
    return payload


def status(root: Path) -> dict[str, object]:
    result: dict[str, object] = {}
    for phase in ("smoke", "pilot"):
        for name in ("guided", "unguided"):
            run = root / f"artifacts/logs/causal-teacher-ppo-{phase}-{name}-seed1001"
            reports = sorted((run / "iterations").glob("iteration-*.json"))
            if not reports:
                continue
            latest = json.loads(reports[-1].read_text(encoding="utf-8"))
            result[f"{phase}-{name}"] = {
                "iterations": len(reports),
                "transitions": latest["cumulative_counters"]["environment_transitions"],
                "target": 300_000,
                "miss_by_density": {
                    str(row["density_veh_per_lane_km"]): row["conditional_miss_estimate"]
                    for row in latest["training_iteration"]["densities"]
                },
                "checkpoint": latest["checkpoint"]["path"],
            }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("manifest", "smoke", "pilot", "status"))
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--trace-root", type=Path)
    args = parser.parse_args()
    root = args.project_root.expanduser().resolve(strict=True)
    if args.phase == "status":
        output = status(root)
    else:
        if args.trace_root is None:
            parser.error("manifest/smoke/pilot require --trace-root")
        trace_root = args.trace_root.expanduser().resolve(strict=True)
        if args.phase == "manifest":
            output = input_manifest(root, trace_root)
        elif args.phase == "smoke":
            output = run_smoke(root, trace_root)
        else:
            output = run_pilot(root, trace_root)
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
