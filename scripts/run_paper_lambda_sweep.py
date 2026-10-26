#!/usr/bin/env python3
"""Fixed-penalty (lambda) sweep of unguided paper PPO, development traces only.

See docs/PAPER_LAMBDA_SWEEP_PROTOCOL.md. Only the density multipliers differ
from the frozen unguided three-arm seed-1101 configuration.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
from run_causal_teacher_pilot import train_sources
from run_causal_teacher_t3 import (
    FrozenPPOPolicy,
    ScreenObserver,
    aggregate,
    development_sources,
    sha256,
)
from run_causal_teacher_t3 import settings as t3_settings
from run_paper_three_arm_development import select_checkpoint, verify_checkpoint_provenance
from run_paper_three_arm_training import campaign_config, declaration

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json
from hybrid_v2x_rl.agents.checkpointing import restore_training_checkpoint
from hybrid_v2x_rl.agents.multi_training import run_joint_density_training
from hybrid_v2x_rl.config import config_hash
from hybrid_v2x_rl.config.models import ProjectConfig
from hybrid_v2x_rl.config.validation import validate_project_config
from hybrid_v2x_rl.mean_field.deterministic_rollout import run_policy_rollout_with_state

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = Path("docs/PAPER_LAMBDA_SWEEP_PROTOCOL.md")
EVIDENCE = Path("artifacts/evaluations/paper_lambda_sweep_v1")
DEVELOPMENT = EVIDENCE / "development"
REFERENCE = Path("artifacts/evaluations/paper_three_arm_development_v1")
T3_MANIFEST = Path("artifacts/evaluations/causal_teacher_t3/manifest.json")
LAMBDAS = (30, 100, 300)
SMOKE_LAMBDA = 300
SEED = 1101
DUAL_LEARNING_RATE = 1e-12
BASE_LAMBDA = 10.0
BASE_DUAL_LEARNING_RATE = 0.05
BUDGET = 0.005
CAUSAL = "causal-t4-DUP-2"
REFERENCE_PREFIX = f"unguided-s{SEED}-i"
SCHEMA = "hybrid-rf-vlc-rl.paper-lambda-sweep.v1"


def sweep_config(root: Path, penalty: int) -> ProjectConfig:
    """Return the frozen unguided seed-1101 config with lambda pinned to ``penalty``."""

    if penalty not in LAMBDAS:
        raise ValueError(f"undeclared lambda: {penalty}")
    base = campaign_config(root, arm="unguided", seed=SEED)
    multipliers = base.training.density_multipliers
    if [m.density_veh_per_lane_km for m in multipliers] != [10.0, 20.0, 30.0] or any(
        m.initial_value != BASE_LAMBDA or m.learning_rate != BASE_DUAL_LEARNING_RATE
        for m in multipliers
    ):
        raise ValueError("base unguided multipliers differ from the frozen campaign")
    pinned = tuple(
        m.model_copy(update={
            "initial_value": float(penalty),
            "maximum": float(penalty),
            "learning_rate": DUAL_LEARNING_RATE,
        })
        for m in multipliers
    )
    training = base.training.model_copy(update={"density_multipliers": pinned})
    project = base.project.model_copy(update={
        "experiment": f"paper-lambda-sweep-unguided-v1-lambda{penalty}",
        "description": f"Paper unguided PPO with fixed lambda {penalty} (sweep)",
    })
    config = base.model_copy(update={"training": training, "project": project})
    validate_project_config(config)
    return config


def run_root(root: Path, penalty: int, *, smoke: bool = False) -> Path:
    qualifier = "smoke-" if smoke else ""
    return root / f"artifacts/logs/paper-lambda-sweep-{qualifier}lambda{penalty}-seed{SEED}"


def input_manifest(root: Path, trace_root: Path) -> dict[str, object]:
    files = (
        *sorted((root / "src/hybrid_v2x_rl").rglob("*.py")),
        *sorted(path for path in (root / "configs").rglob("*") if path.is_file()),
        root / PROTOCOL,
        Path(__file__).resolve(),
        root / "scripts/run_paper_three_arm_training.py",
        root / "scripts/run_causal_teacher_pilot.py",
    )
    return {
        "schema": SCHEMA,
        "trace_root": str(trace_root.resolve(strict=True)),
        "code_and_contract_sha256": {str(path.relative_to(root)): sha256(path) for path in files},
        "train_trace_manifest_sha256": {
            source.trace_id: sha256(source.path / "manifest.json")
            for source in train_sources(trace_root)
        },
        "config_sha256": {
            f"lambda{penalty}": config_hash(sweep_config(root, penalty)) for penalty in LAMBDAS
        },
        "lambdas": list(LAMBDAS),
        "policy_seed": SEED,
        "dual_learning_rate": DUAL_LEARNING_RATE,
        "test_split_opened": False,
    }


def write_new_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def run_smoke(root: Path, trace_root: Path) -> dict[str, object]:
    settings = declaration(root)
    inputs = input_manifest(root, trace_root)
    config = sweep_config(root, SMOKE_LAMBDA)
    result = run_joint_density_training(
        config, train_sources(trace_root),
        output_root=run_root(root, SMOKE_LAMBDA, smoke=True),
        policy_seed=SEED,
        rollout_packets=settings["smoke_rollout_packets"],
        max_frames_per_trace=settings["smoke_max_frames_per_trace"],
        max_iterations=settings["smoke_max_iterations"],
        teacher_guidance=False,
    )
    restored = restore_training_checkpoint(
        result.latest_checkpoint.path, config=config,
        expected_sha256=result.latest_checkpoint.sha256, restore_global_rng=False,
    )
    report = json.loads(
        sorted((run_root(root, SMOKE_LAMBDA, smoke=True) / "iterations").glob("*.json"))[-1]
        .read_text(encoding="utf-8")
    )
    duals = [row["dual_after"] for row in report["training_iteration"]["densities"]]
    if any(not math.isclose(value, SMOKE_LAMBDA, rel_tol=1e-9) for value in duals):
        raise ValueError(f"smoke lambda drifted: {duals}")
    payload: dict[str, object] = {
        "inputs": inputs,
        "smoke": {
            "lambda": SMOKE_LAMBDA,
            "checkpoint": str(result.latest_checkpoint.path),
            "checkpoint_sha256": result.latest_checkpoint.sha256,
            "transitions": result.latest_checkpoint.counters.environment_transitions,
            "learning_rows": result.latest_checkpoint.counters.learning_transitions,
            "restored_transitions": restored.counters.environment_transitions,
            "dual_after": duals,
        },
        "scope": "smoke only",
    }
    write_new_json(root / EVIDENCE / "smoke.json", payload)
    return payload


def checked_smoke(root: Path, trace_root: Path) -> None:
    path = root / EVIDENCE / "smoke.json"
    if not path.is_file():
        raise ValueError("lambda-sweep smoke must pass before training")
    smoke = json.loads(path.read_text(encoding="utf-8"))
    if smoke.get("inputs") != input_manifest(root, trace_root):
        raise ValueError("source, configuration or training traces changed since smoke")


def run_train(root: Path, trace_root: Path, penalty: int) -> dict[str, object]:
    checked_smoke(root, trace_root)
    result = run_joint_density_training(
        sweep_config(root, penalty), train_sources(trace_root),
        output_root=run_root(root, penalty), policy_seed=SEED, teacher_guidance=False,
    )
    payload: dict[str, object] = {
        "inputs": input_manifest(root, trace_root),
        "lambda": penalty,
        "seed": SEED,
        "checkpoint": str(result.latest_checkpoint.path),
        "checkpoint_sha256": result.latest_checkpoint.sha256,
        "transitions": result.latest_checkpoint.counters.environment_transitions,
        "stop_reason": result.stop_reason,
        "scope": "fixed-lambda training, development evaluation only",
    }
    write_new_json(root / EVIDENCE / f"train-lambda{penalty}.json", payload)
    return payload


def roster(root: Path, penalty: int) -> dict[str, dict[str, object]]:
    summary_path = root / EVIDENCE / f"train-lambda{penalty}.json"
    if not summary_path.is_file():
        raise ValueError(f"lambda {penalty} training is incomplete")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary["transitions"] < 290_000 or summary["stop_reason"] not in (
        "configured_transition_budget_reached", "insufficient_budget_for_balanced_round",
    ):
        raise ValueError(f"lambda {penalty} training completion invalid")
    run = run_root(root, penalty)
    reports = sorted((run / "iterations").glob("iteration-*.json"))
    entries: dict[str, dict[str, object]] = {}
    for index, report_path in enumerate(reports, start=1):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        checkpoint = run / "checkpoints" / f"checkpoint-iteration-{index:06d}.pt"
        verify_checkpoint_provenance(report, checkpoint, ordinal=index)
        entries[f"lambda{penalty}-s{SEED}-i{index:03d}"] = {
            "lambda": penalty, "iteration": index,
            "path": checkpoint, "sha256": report["checkpoint"]["sha256"],
        }
    if not entries or summary["checkpoint_sha256"] != entries[
        f"lambda{penalty}-s{SEED}-i{len(reports):03d}"
    ]["sha256"]:
        raise ValueError("final checkpoint differs from training summary")
    return entries


def reference_window(root: Path, policy: str, key: str) -> dict[str, Any]:
    path = root / REFERENCE / "windows" / policy / f"{key}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def development_setup(root: Path) -> tuple[tuple[Any, ...], list[int], int]:
    t3 = json.loads((root / T3_MANIFEST).read_text(encoding="utf-8"))
    existing = t3_settings(root)
    sources = development_sources(
        Path(t3["trace_root"]).resolve(strict=True),
        Path(t3["historical_root"]).resolve(strict=True),
        existing,
    )
    reference = json.loads((root / REFERENCE / "manifest.json").read_text(encoding="utf-8"))
    hashes = {source.trace_id: sha256(source.path / "manifest.json") for source in sources}
    if hashes != reference["development_trace_hashes"]:
        raise ValueError("development traces differ from the three-arm reference")
    return sources, existing["window_starts"], existing["frames_per_window"]


def evaluate(root: Path, penalty: int) -> dict[str, Any]:
    """Evaluate every checkpoint of one lambda run on the development windows."""

    torch.set_num_threads(1)
    entries = roster(root, penalty)
    sources, starts, frames = development_setup(root)
    output = root / DEVELOPMENT
    manifest_path = output / f"manifest-lambda{penalty}.json"
    manifest = {
        "schema": SCHEMA + ".development",
        "scope": "previously examined validation only; no independent test",
        "script_sha256": sha256(Path(__file__)),
        "training_summary_sha256": sha256(root / EVIDENCE / f"train-lambda{penalty}.json"),
        "checkpoint_sha256": {name: item["sha256"] for name, item in entries.items()},
        "reference_manifest_sha256": sha256(root / REFERENCE / "manifest.json"),
        "window_starts": starts, "frames_per_window": frames,
        "evaluation_policy_seed": 1001, "budget": BUDGET, "test_split_opened": False,
    }
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("lambda-sweep development provenance changed")
    else:
        atomic_json(manifest_path, manifest)
    digest = sha256(manifest_path)
    config = sweep_config(root, penalty)
    results: dict[str, dict[int, dict[str, Any]]] = {}
    for count, (name, item) in enumerate(sorted(entries.items()), start=1):
        restored = restore_training_checkpoint(
            item["path"], config=config, expected_sha256=item["sha256"],
            restore_global_rng=False,
        )
        restored.updater.actor.eval()
        policy = FrozenPPOPolicy(restored.updater.actor, name)
        normalization = restored.normalizer.freeze()
        windows: list[dict[str, Any]] = []
        for source in sources:
            for start in starts:
                key = f"{source.trace_id}--{start}"
                path = output / "windows" / name / f"{key}.json"
                if path.exists():
                    window = json.loads(path.read_text(encoding="utf-8"))
                    if window["manifest_sha256"] != digest:
                        raise ValueError("cached lambda-sweep window provenance changed")
                else:
                    observer = ScreenObserver()
                    rollout = run_policy_rollout_with_state(
                        config, source, policy=policy, start_frame_index=start,
                        max_frames=frames, policy_seed=1001,
                        normalization_state=normalization, frame_observer=observer,
                    )
                    if (
                        rollout.normalization_state != normalization
                        or len(observer.frames) != frames
                        or not math.isclose(
                            math.fsum(frame["risk_sum"] for frame in observer.frames),
                            rollout.report.conditional_risk_sum,
                            rel_tol=1e-12, abs_tol=1e-12,
                        )
                    ):
                        raise ValueError("lambda-sweep observer/rollout mismatch")
                    window = {
                        "manifest_sha256": digest, "policy": name,
                        "trace_id": source.trace_id, "start": start,
                        "frames": observer.frames,
                        "matched_tape_fingerprint": rollout.report.matched_tape_fingerprint,
                        "own_sequential_feedback": True,
                    }
                    atomic_json(path, window)
                expected_tape = reference_window(root, CAUSAL, key)["matched_tape_fingerprint"]
                if (
                    window["policy"] != name or window["trace_id"] != source.trace_id
                    or window["start"] != start
                    or [frame["frame_index"] for frame in window["frames"]]
                    != list(range(start, start + frames))
                    or window["matched_tape_fingerprint"] != expected_tape
                ):
                    raise ValueError(f"lambda-sweep window identity/tape mismatch: {name} {key}")
                windows.append(window)
        results[name] = aggregate(windows)
        atomic_json(output / f"progress-lambda{penalty}.json", {
            "completed": list(results), "total": len(entries), "test_split_opened": False,
        })
        print(f"lambda {penalty}: checkpoint {count}/{len(entries)} {name}", flush=True)
    payload = {
        "manifest_sha256": digest, "lambda": penalty, "results": results,
        "selection": select_checkpoint(results), "development_only": True,
        "test_split_opened": False,
    }
    atomic_json(output / f"result-lambda{penalty}.json", payload)
    return payload


def _row(result: dict[Any, dict[str, Any]]) -> dict[str, Any]:
    by = {int(density): row for density, row in result.items()}
    misses = [by[d]["conditional_miss"] for d in (10, 20, 30)]
    rf = [by[d]["rf_reservations"] for d in (10, 20, 30)]
    return {
        "miss": misses, "rf": rf, "equal_density_rf": math.fsum(rf) / 3,
        "feasible_at_5e3": all(value <= BUDGET for value in misses),
        "vlc_only_fraction": [by[d]["vlc_only_fraction"] for d in (10, 20, 30)],
        "action_counts": {str(d): by[d]["action_counts"] for d in (10, 20, 30)},
    }


def analyze(root: Path) -> dict[str, Any]:
    reference = json.loads((root / REFERENCE / "result.json").read_text(encoding="utf-8"))
    causal = _row(reference["results"][CAUSAL])
    lambda10 = {
        name: {int(density): row for density, row in res.items()}
        for name, res in reference["results"].items()
        if name.startswith(REFERENCE_PREFIX)
    }
    points: dict[str, Any] = {"10": {
        "source": "existing unguided-seed1101 run (lambda drifted 10.00 -> ~10.02)",
        "selection": select_checkpoint(lambda10),
        "final": max(lambda10),
        "checkpoints": {name: _row(res) for name, res in sorted(lambda10.items())},
    }}
    for penalty in LAMBDAS:
        path = root / DEVELOPMENT / f"result-lambda{penalty}.json"
        if not path.is_file():
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        points[str(penalty)] = {
            "source": f"fixed lambda {penalty}",
            "selection": result["selection"],
            "final": max(result["results"]),
            "checkpoints": {name: _row(res) for name, res in sorted(result["results"].items())},
        }
    summary = {
        "schema": SCHEMA + ".analysis",
        "causal": causal,
        "lambdas": points,
        "development_only": True,
        "test_split_opened": False,
    }
    atomic_json(root / EVIDENCE / "analysis.json", summary)
    lines = [f"causal: miss {causal['miss']} rf {causal['equal_density_rf']:.4f}"]
    for penalty, point in points.items():
        for label in ("selection", "final"):
            name = point["selection"]["selected"] if label == "selection" else point["final"]
            row = point["checkpoints"][name]
            lines.append(
                f"lambda {penalty:>4} {label:9} {name}: miss "
                + " ".join(f"{value:.6f}" for value in row["miss"])
                + f" rf {row['equal_density_rf']:.4f} feasible {row['feasible_at_5e3']}"
            )
    print("\n".join(lines), flush=True)
    return summary


def status(root: Path) -> dict[str, object]:
    runs: dict[str, object] = {}
    for penalty in LAMBDAS:
        reports = sorted((run_root(root, penalty) / "iterations").glob("iteration-*.json"))
        progress_path = root / DEVELOPMENT / f"progress-lambda{penalty}.json"
        entry: dict[str, object] = {"iterations": len(reports)}
        if reports:
            latest = json.loads(reports[-1].read_text(encoding="utf-8"))
            entry["transitions"] = latest["cumulative_counters"]["environment_transitions"]
            entry["training_miss"] = [
                round(row["conditional_miss_estimate"], 5)
                for row in latest["training_iteration"]["densities"]
            ]
            entry["lambda"] = [
                row["dual_after"] for row in latest["training_iteration"]["densities"]
            ]
        if progress_path.is_file():
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
            entry["evaluated_checkpoints"] = f"{len(progress['completed'])}/{progress['total']}"
        runs[f"lambda{penalty}"] = entry
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("manifest", "smoke", "train", "evaluate", "analyze", "status")
    )
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--trace-root", type=Path)
    parser.add_argument("--lambda", dest="penalty", type=int, choices=LAMBDAS)
    args = parser.parse_args()
    root = args.project_root.expanduser().resolve(strict=True)
    output: object
    if args.phase == "status":
        output = status(root)
    elif args.phase == "analyze":
        output = analyze(root)
        return
    elif args.phase == "evaluate":
        if args.penalty is None:
            parser.error("evaluate requires --lambda")
        output = evaluate(root, args.penalty)["selection"]
    else:
        if args.trace_root is None:
            parser.error(f"{args.phase} requires --trace-root")
        trace_root = args.trace_root.expanduser().resolve(strict=True)
        if args.phase == "manifest":
            output = input_manifest(root, trace_root)
        elif args.phase == "smoke":
            output = run_smoke(root, trace_root)
        else:
            if args.penalty is None:
                parser.error("train requires --lambda")
            output = run_train(root, trace_root, args.penalty)
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False, default=str), flush=True)


if __name__ == "__main__":
    main()
