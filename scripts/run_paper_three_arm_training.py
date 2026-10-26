#!/usr/bin/env python3
"""Run the separately declared fixed-budget paper PPO comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from run_causal_teacher_pilot import train_sources

from hybrid_v2x_rl.agents.causal_teacher import (
    GUIDANCE_DECAY_TRANSITIONS,
    GUIDANCE_INITIAL_WEIGHT,
    GUIDED_PAPER_EXPERIMENT,
)
from hybrid_v2x_rl.agents.multi_training import run_joint_density_training
from hybrid_v2x_rl.agents.optimistic_vlc_ppo import load_profile
from hybrid_v2x_rl.config import config_hash
from hybrid_v2x_rl.config.models import CurriculumStageConfig, ProjectConfig
from hybrid_v2x_rl.config.validation import validate_project_config

DECLARATION = Path("configs/training/paper_three_arm_v1.json")
PROTOCOL = Path("docs/PAPER_THREE_ARM_PROTOCOL.md")
EVIDENCE = Path("artifacts/evaluations/paper_three_arm_v1")
UNGUIDED_EXPERIMENT = "paper-three-arm-unguided-v1"
ARMS = ("guided", "unguided")
SCHEMA = "hybrid-rf-vlc-rl.paper-three-arm-inputs.v1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def declaration(root: Path) -> dict[str, Any]:
    settings: dict[str, Any] = json.loads((root / DECLARATION).read_text(encoding="utf-8"))
    expected: dict[str, Any] = {
        "schema": "hybrid-rf-vlc-rl.paper-three-arm.v1",
        "profile": "primary-serial-v1",
        "payload_bytes": 300,
        "deadline_s": 0.01,
        "densities": [10, 20, 30],
        "train_replicates": [0, 1, 2],
        "policy_seeds": [1101, 1102, 1103, 1104, 1105],
        "transition_budget_per_policy_seed": 300_000,
        "curriculum": [
            {"fraction": 0.1, "miss_budget": 0.01},
            {"fraction": 0.9, "miss_budget": 0.005},
        ],
        "evaluation_miss_budget": 0.005,
        "guidance_initial_weight": GUIDANCE_INITIAL_WEIGHT,
        "guidance_decay_transitions": GUIDANCE_DECAY_TRANSITIONS,
        "smoke_rollout_packets": 2048,
        "smoke_max_frames_per_trace": 3,
        "smoke_max_iterations": 1,
        "monitor_interval_s": 3600,
        "test_split_authorized": False,
    }
    if settings != expected:
        raise ValueError("paper declaration differs from the frozen protocol")
    return settings


def campaign_config(root: Path, *, arm: str, seed: int) -> ProjectConfig:
    settings = declaration(root)
    if arm not in ARMS or seed not in settings["policy_seeds"]:
        raise ValueError("undeclared paper arm or seed")
    base = load_profile(root, profile=settings["profile"])
    stages = tuple(CurriculumStageConfig(**row) for row in settings["curriculum"])
    training = base.training.model_copy(update={
        "total_transitions_per_seed": settings["transition_budget_per_policy_seed"],
        "policy_seeds": (seed,),
        "curriculum": stages,
    })
    experiment = GUIDED_PAPER_EXPERIMENT if arm == "guided" else UNGUIDED_EXPERIMENT
    project = base.project.model_copy(update={
        "experiment": experiment,
        "description": "Primary-VLC 300B/10ms paper three-arm fixed-budget comparison",
    })
    config = base.model_copy(update={"training": training, "project": project})
    validate_project_config(config)
    if config.vlc.execution_profile != "primary-serial-v1":
        raise ValueError("paper physical profile changed")
    if config.service.payload_bytes != 300 or config.service.deadline_s != 0.01:
        raise ValueError("paper service profile changed")
    return config


def input_manifest(root: Path, trace_root: Path) -> dict[str, object]:
    settings = declaration(root)
    sources = train_sources(trace_root)
    source_files = tuple(sorted((root / "src/hybrid_v2x_rl").rglob("*.py")))
    config_files = tuple(sorted(path for path in (root / "configs").rglob("*") if path.is_file()))
    contract_files = (
        root / PROTOCOL,
        root / "scripts/run_paper_three_arm_training.py",
        root / "scripts/run_causal_teacher_pilot.py",
    )
    files = (*source_files, *config_files, *contract_files)
    return {
        "schema": SCHEMA,
        "trace_root": str(trace_root.resolve(strict=True)),
        "code_and_contract_sha256": {
            str(path.relative_to(root)): sha256(path) for path in files
        },
        "train_trace_manifest_sha256": {
            source.trace_id: sha256(source.path / "manifest.json") for source in sources
        },
        "config_sha256": {
            f"{arm}-{seed}": config_hash(campaign_config(root, arm=arm, seed=seed))
            for seed in settings["policy_seeds"] for arm in ARMS
        },
        "evaluation_miss_budget": settings["evaluation_miss_budget"],
        "test_split_opened": False,
    }


def write_new_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def run_root(root: Path, *, arm: str, seed: int, smoke: bool = False) -> Path:
    if arm not in ARMS or seed not in declaration(root)["policy_seeds"]:
        raise ValueError("undeclared paper arm or seed")
    qualifier = "smoke-" if smoke else ""
    return root / f"artifacts/logs/paper-three-arm-{qualifier}{arm}-seed{seed}"


def run_smoke(root: Path, trace_root: Path) -> dict[str, object]:
    settings = declaration(root)
    seed = settings["policy_seeds"][0]
    inputs = input_manifest(root, trace_root)
    sources = train_sources(trace_root)
    reports: dict[str, object] = {}
    for arm in ARMS:
        result = run_joint_density_training(
            campaign_config(root, arm=arm, seed=seed), sources,
            output_root=run_root(root, arm=arm, seed=seed, smoke=True),
            policy_seed=seed,
            rollout_packets=settings["smoke_rollout_packets"],
            max_frames_per_trace=settings["smoke_max_frames_per_trace"],
            max_iterations=settings["smoke_max_iterations"],
            teacher_guidance=arm == "guided",
        )
        reports[arm] = {
            "checkpoint": str(result.latest_checkpoint.path),
            "checkpoint_sha256": result.latest_checkpoint.sha256,
            "transitions": result.latest_checkpoint.counters.environment_transitions,
            "learning_rows": result.latest_checkpoint.counters.learning_transitions,
        }
    payload: dict[str, object] = {"inputs": inputs, "smoke": reports, "scope": "smoke only"}
    write_new_json(root / EVIDENCE / "smoke.json", payload)
    return payload


def run_train(root: Path, trace_root: Path, *, arm: str, seed: int) -> dict[str, object]:
    smoke_path = root / EVIDENCE / "smoke.json"
    if not smoke_path.is_file():
        raise ValueError("both paper smoke checks must pass before training")
    smoke: dict[str, object] = json.loads(smoke_path.read_text(encoding="utf-8"))
    inputs = input_manifest(root, trace_root)
    smoke_report = smoke.get("smoke")
    if (
        smoke.get("inputs") != inputs
        or not isinstance(smoke_report, dict)
        or set(smoke_report) != set(ARMS)
    ):
        raise ValueError("source, configuration or training trace changed since smoke")
    result = run_joint_density_training(
        campaign_config(root, arm=arm, seed=seed), train_sources(trace_root),
        output_root=run_root(root, arm=arm, seed=seed),
        policy_seed=seed, teacher_guidance=arm == "guided",
    )
    payload: dict[str, object] = {
        "inputs": inputs,
        "arm": arm,
        "seed": seed,
        "checkpoint": str(result.latest_checkpoint.path),
        "checkpoint_sha256": result.latest_checkpoint.sha256,
        "transitions": result.latest_checkpoint.counters.environment_transitions,
        "stop_reason": result.stop_reason,
        "scope": "fixed-budget training, not test evaluation",
    }
    write_new_json(root / EVIDENCE / f"train-{arm}-seed{seed}.json", payload)
    return payload


def status(root: Path) -> dict[str, object]:
    settings = declaration(root)
    runs: dict[str, object] = {}
    for seed in settings["policy_seeds"]:
        for arm in ARMS:
            run = run_root(root, arm=arm, seed=seed)
            reports = sorted((run / "iterations").glob("iteration-*.json"))
            if not reports:
                continue
            latest = json.loads(reports[-1].read_text(encoding="utf-8"))
            runs[f"{arm}-{seed}"] = {
                "iterations": len(reports),
                "transitions": latest["cumulative_counters"]["environment_transitions"],
                "target": settings["transition_budget_per_policy_seed"],
                "stage_miss_budget": latest["curriculum"]["miss_budget"],
                "miss_by_density": {
                    str(row["density_veh_per_lane_km"]): row["conditional_miss_estimate"]
                    for row in latest["training_iteration"]["densities"]
                },
                "checkpoint": latest["checkpoint"]["path"],
            }
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("manifest", "smoke", "train", "status"))
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--trace-root", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    root = args.project_root.expanduser().resolve(strict=True)
    if args.phase == "status":
        output = status(root)
    else:
        if args.trace_root is None:
            parser.error("manifest/smoke/train require --trace-root")
        trace_root = args.trace_root.expanduser().resolve(strict=True)
        if args.phase == "manifest":
            output = input_manifest(root, trace_root)
        elif args.phase == "smoke":
            output = run_smoke(root, trace_root)
        else:
            if args.arm is None or args.seed is None:
                parser.error("train requires --arm and --seed")
            output = run_train(root, trace_root, arm=args.arm, seed=args.seed)
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
