#!/usr/bin/env python3
"""Fail-closed runner for the frozen exploratory 10-ms PPO profile."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from hybrid_v2x_rl.agents.multi_training import run_joint_density_training
from hybrid_v2x_rl.config import config_hash, load_exploratory_ppo_config
from hybrid_v2x_rl.config.models import ProjectConfig
from hybrid_v2x_rl.mean_field.frames import TraceCatalog


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy-seed", type=int, default=1001)
    parser.add_argument("--max-iterations", type=int)
    parser.add_argument("--rollout-packets", type=int)
    parser.add_argument("--max-frames-per-trace", type=int)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--expected-checkpoint-sha256")
    return parser


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"exploratory PPO profile drift: {message}")


def _validate_profile(root: Path) -> ProjectConfig:
    config = load_exploratory_ppo_config(root)
    receive = config.rf.receive_diversity
    _require(config.project.experiment == "exploratory-ppo-300B-10ms-1e-4", "experiment")
    _require(config.service.payload_bytes == 300, "payload")
    _require(math.isclose(config.service.deadline_s, 0.010), "deadline")
    _require(math.isclose(config.service.miss_budget, 1e-4), "scientific target")
    _require(config.rf.modulation == "qpsk", "RF modulation")
    _require(math.isclose(config.rf.timing.airtime_s, 0.002), "RF attempt airtime")
    _require(config.rf.full_carrier_resources == 4, "full-carrier resources")
    _require(config.rf.sensing_band == "nominal", "sensing band")
    _require(receive.antenna_count == 2, "receive antenna count")
    _require(receive.combining_rule == "maximum-ratio-combining", "combining rule")
    _require(math.isclose(receive.branch_correlation, 0.0), "branch correlation")
    _require(math.isclose(receive.implementation_loss_db, 0.0), "MRC loss")
    _require(math.isclose(config.vlc.receiver_fov_deg, 60.0), "optical receiver")
    _require(config.environment.no_observation_fallback_action == "DUP-4", "fallback")
    _require(
        config.training.constraint_claim == "exploratory_policy_behavior",
        "training claim boundary",
    )
    _require(
        tuple(stage.miss_budget for stage in config.training.curriculum)
        == (0.05, 0.03, 0.02),
        "exploratory curriculum",
    )

    evidence_path = root / "artifacts/evaluations/phase8_exploratory_joint_override.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    decision = evidence.get("decision", {})
    _require(decision.get("exploratory_training_authorized") is True, "authorization")
    _require(decision.get("exact_feasibility_claim_allowed") is False, "claim boundary")
    _require(
        decision.get("nominal_training_cell_id")
        == "rf-capacity-4x__wide-60deg__nominal__contract-dup4",
        "nominal source cell",
    )
    _require(decision.get("test_split_opened") is False, "test split")
    return config


def main() -> None:
    args = _parser().parse_args()
    root = args.project_root.expanduser().resolve()
    config = _validate_profile(root)
    output = args.output if args.output.is_absolute() else root / args.output
    resume = args.resume_checkpoint
    if resume is not None and not resume.is_absolute():
        resume = root / resume
    catalog = TraceCatalog.from_splits(config.paths.trace_root, config.environment.splits)

    print(
        json.dumps(
            {
                "event": "exploratory_ppo_start",
                "config_hash": config_hash(config),
                "output": str(output),
                "policy_seed": args.policy_seed,
                "scientific_miss_budget": config.service.miss_budget,
                "training_curriculum": [
                    stage.miss_budget for stage in config.training.curriculum
                ],
                "claim": config.training.constraint_claim,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    result = run_joint_density_training(
        config,
        catalog.for_split("train"),
        output_root=output,
        policy_seed=args.policy_seed,
        resume_checkpoint=resume,
        expected_checkpoint_sha256=args.expected_checkpoint_sha256,
        rollout_packets=args.rollout_packets,
        max_frames_per_trace=args.max_frames_per_trace,
        max_iterations=args.max_iterations,
    )
    print(json.dumps(dict(result.report), indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
