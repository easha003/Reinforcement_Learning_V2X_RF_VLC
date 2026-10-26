#!/usr/bin/env python3
"""Retrain paper PPO with the RF-only resource metric; development traces only.

See docs/PAPER_RF_ONLY_PPO_PROTOCOL.md. Relative to the lambda sweeps, the only
change is the VLC activation price (1.0 -> 0.01). Earlier campaign evidence is
read through ``artifacts/evaluations`` links and is never written.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import run_paper_lambda_sweep as v1
import torch
from run_causal_teacher_pilot import train_sources
from run_causal_teacher_t3 import FrozenPPOPolicy, ScreenObserver, aggregate, sha256
from run_paper_three_arm_development import select_checkpoint, verify_checkpoint_provenance
from run_paper_three_arm_training import campaign_config, declaration

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json
from hybrid_v2x_rl.agents.checkpointing import restore_training_checkpoint
from hybrid_v2x_rl.agents.multi_training import run_joint_density_training
from hybrid_v2x_rl.config import config_hash
from hybrid_v2x_rl.config.models import ProjectConfig
from hybrid_v2x_rl.config.validation import validate_project_config
from hybrid_v2x_rl.mean_field.deterministic_rollout import run_policy_rollout_with_state
from hybrid_v2x_rl.mean_field.optical_execution import (
    RF_ONLY_VLC_ACTIVATION_PRICE,
    validate_optical_execution,
)

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = Path("docs/PAPER_RF_ONLY_PPO_PROTOCOL.md")
EVIDENCE = Path("artifacts/evaluations/paper_rf_only_ppo_v1")
DEVELOPMENT = EVIDENCE / "development"
EVALUATIONS = Path("artifacts/evaluations")
SCHEMA = "hybrid-rf-vlc-rl.paper-rf-only-ppo.v1"
LAMBDAS = (10, 30, 100)
SEEDS = (1101, 1102, 1103, 1104, 1105)
RUNS: dict[str, tuple[int, int]] = {
    f"lambda{penalty}-seed{seed}": (penalty, seed) for penalty in LAMBDAS for seed in SEEDS
}
SMOKE_RUN = "lambda30-seed1101"
TRANSITIONS = 300_000
BASE_VLC_PRICE = 1.0
VLC_PRICE = RF_ONLY_VLC_ACTIVATION_PRICE
BUDGET = 0.005
SENSITIVITY_PRICES = (0.0, 0.3, 0.5, 1.0)
RULES = ("causal-t3-DUP-4", "causal-t4-DUP-2", "causal-t4-DUP-3", "causal-t4-RF-2",
         "causal-t4-RF-3")
RULE_WINDOWS = EVALUATIONS / "paper_causal_development_v1" / "windows"
PRICE1_RESULTS = {
    "lambda30-seed1101": EVALUATIONS / "paper_lambda_sweep_v1/development/result-lambda30.json",
    "lambda100-seed1101": EVALUATIONS / "paper_lambda_sweep_v1/development/result-lambda100.json",
    "lambda300-seed1101": EVALUATIONS / "paper_lambda_sweep_v1/development/result-lambda300.json",
    **{
        run: EVALUATIONS / f"paper_lambda_sweep_v2/development/result-{run}.json"
        for run in ("lambda30-seed1102", "lambda30-seed1103",
                    "lambda100-seed1102", "lambda100-seed1103")
    },
}
# Price-1 dual-ascent runs (lambda stayed near 10) from the three-arm development evaluation.
THREE_ARM_RESULT = EVALUATIONS / "paper_three_arm_development_v1/result.json"


def run_config(root: Path, run: str) -> ProjectConfig:
    """Frozen unguided campaign config with pinned lambda and the RF-only price."""

    if run not in RUNS:
        raise ValueError(f"undeclared run: {run}")
    penalty, seed = RUNS[run]
    base = campaign_config(root, arm="unguided", seed=seed)
    multipliers = base.training.density_multipliers
    if [m.density_veh_per_lane_km for m in multipliers] != [10.0, 20.0, 30.0] or any(
        m.initial_value != v1.BASE_LAMBDA or m.learning_rate != v1.BASE_DUAL_LEARNING_RATE
        for m in multipliers
    ):
        raise ValueError("base unguided multipliers differ from the frozen campaign")
    if base.cost.vlc_activation != BASE_VLC_PRICE or base.cost.rf_activation != 1.0:
        raise ValueError("base resource prices differ from the frozen campaign")
    if base.training.total_transitions_per_seed != TRANSITIONS:
        raise ValueError("base transition budget differs from the frozen campaign")
    pinned = tuple(
        m.model_copy(update={
            "initial_value": float(penalty),
            "maximum": float(penalty),
            "learning_rate": v1.DUAL_LEARNING_RATE,
        })
        for m in multipliers
    )
    training = base.training.model_copy(update={"density_multipliers": pinned})
    cost = base.cost.model_copy(update={"vlc_activation": VLC_PRICE})
    project = base.project.model_copy(update={
        "experiment": f"paper-rf-only-ppo-v1-{run}",
        "description": f"Paper unguided PPO, fixed lambda {penalty}, seed {seed}, "
                       f"RF-only resource metric (VLC price {VLC_PRICE})",
    })
    config = base.model_copy(update={"training": training, "cost": cost, "project": project})
    validate_project_config(config)
    validate_optical_execution(config)
    return config


def run_root(root: Path, run: str, *, smoke: bool = False) -> Path:
    qualifier = "smoke-" if smoke else ""
    return root / f"artifacts/logs/paper-rf-only-ppo-{qualifier}{run}"


def input_manifest(root: Path, trace_root: Path) -> dict[str, object]:
    files = (
        *sorted((root / "src/hybrid_v2x_rl").rglob("*.py")),
        *sorted(path for path in (root / "configs").rglob("*") if path.is_file()),
        root / PROTOCOL,
        Path(__file__).resolve(),
        root / "scripts/run_paper_lambda_sweep.py",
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
        "config_sha256": {run: config_hash(run_config(root, run)) for run in RUNS},
        "lambdas": list(LAMBDAS),
        "seeds": list(SEEDS),
        "vlc_activation_price": VLC_PRICE,
        "dual_learning_rate": v1.DUAL_LEARNING_RATE,
        "test_split_opened": False,
    }


def run_smoke(root: Path, trace_root: Path) -> dict[str, object]:
    settings = declaration(root)
    inputs = input_manifest(root, trace_root)
    penalty, seed = RUNS[SMOKE_RUN]
    config = run_config(root, SMOKE_RUN)
    result = run_joint_density_training(
        config, train_sources(trace_root),
        output_root=run_root(root, SMOKE_RUN, smoke=True),
        policy_seed=seed,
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
        sorted((run_root(root, SMOKE_RUN, smoke=True) / "iterations").glob("*.json"))[-1]
        .read_text(encoding="utf-8")
    )
    duals = [row["dual_after"] for row in report["training_iteration"]["densities"]]
    if any(not math.isclose(value, penalty, rel_tol=1e-9) for value in duals):
        raise ValueError(f"smoke lambda drifted: {duals}")
    payload: dict[str, object] = {
        "inputs": inputs,
        "smoke": {
            "run": SMOKE_RUN,
            "checkpoint": str(result.latest_checkpoint.path),
            "checkpoint_sha256": result.latest_checkpoint.sha256,
            "transitions": result.latest_checkpoint.counters.environment_transitions,
            "learning_rows": result.latest_checkpoint.counters.learning_transitions,
            "restored_transitions": restored.counters.environment_transitions,
            "dual_after": duals,
            "vlc_activation_price": config.cost.vlc_activation,
        },
        "scope": "smoke only",
    }
    v1.write_new_json(root / EVIDENCE / "smoke.json", payload)
    return payload


def checked_smoke(root: Path, trace_root: Path) -> None:
    path = root / EVIDENCE / "smoke.json"
    if not path.is_file():
        raise ValueError("RF-only smoke must pass before training")
    smoke = json.loads(path.read_text(encoding="utf-8"))
    if smoke.get("inputs") != input_manifest(root, trace_root):
        raise ValueError("source, configuration or training traces changed since smoke")


def run_train(root: Path, trace_root: Path, run: str) -> dict[str, object]:
    checked_smoke(root, trace_root)
    penalty, seed = RUNS[run]
    result = run_joint_density_training(
        run_config(root, run), train_sources(trace_root),
        output_root=run_root(root, run), policy_seed=seed, teacher_guidance=False,
    )
    payload: dict[str, object] = {
        "inputs": input_manifest(root, trace_root),
        "run": run, "lambda": penalty, "seed": seed,
        "checkpoint": str(result.latest_checkpoint.path),
        "checkpoint_sha256": result.latest_checkpoint.sha256,
        "transitions": result.latest_checkpoint.counters.environment_transitions,
        "stop_reason": result.stop_reason,
        "scope": "fixed-lambda RF-only training, development evaluation only",
    }
    v1.write_new_json(root / EVIDENCE / f"train-{run}.json", payload)
    return payload


def roster(root: Path, run: str) -> dict[str, dict[str, object]]:
    summary_path = root / EVIDENCE / f"train-{run}.json"
    if not summary_path.is_file():
        raise ValueError(f"{run} training is incomplete")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary["transitions"] < 290_000 or summary["stop_reason"] not in (
        "configured_transition_budget_reached", "insufficient_budget_for_balanced_round",
    ):
        raise ValueError(f"{run} training completion invalid")
    directory = run_root(root, run)
    reports = sorted((directory / "iterations").glob("iteration-*.json"))
    entries: dict[str, dict[str, object]] = {}
    for index, report_path in enumerate(reports, start=1):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        checkpoint = directory / "checkpoints" / f"checkpoint-iteration-{index:06d}.pt"
        verify_checkpoint_provenance(report, checkpoint, ordinal=index)
        entries[f"rf-{run}-i{index:03d}"] = {
            "run": run, "iteration": index,
            "path": checkpoint, "sha256": report["checkpoint"]["sha256"],
        }
    if not entries or summary["checkpoint_sha256"] != entries[
        f"rf-{run}-i{len(reports):03d}"
    ]["sha256"]:
        raise ValueError("final checkpoint differs from training summary")
    return entries


def evaluate_development(root: Path, run: str) -> dict[str, Any]:
    """Evaluate every checkpoint of one run on the frozen development windows."""

    torch.set_num_threads(1)
    entries = roster(root, run)
    sources, starts, frames = v1.development_setup(root)
    output = root / DEVELOPMENT
    manifest_path = output / f"manifest-{run}.json"
    manifest = {
        "schema": SCHEMA + ".development",
        "scope": "previously examined validation only; no test trace",
        "script_sha256": sha256(Path(__file__)),
        "training_summary_sha256": sha256(root / EVIDENCE / f"train-{run}.json"),
        "checkpoint_sha256": {name: item["sha256"] for name, item in entries.items()},
        "reference_manifest_sha256": sha256(root / v1.REFERENCE / "manifest.json"),
        "window_starts": starts, "frames_per_window": frames,
        "evaluation_policy_seed": 1001, "budget": BUDGET, "test_split_opened": False,
    }
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("RF-only development provenance changed")
    else:
        atomic_json(manifest_path, manifest)
    digest = sha256(manifest_path)
    config = run_config(root, run)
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
                        raise ValueError("cached RF-only window provenance changed")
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
                        raise ValueError("RF-only observer/rollout mismatch")
                    window = {
                        "manifest_sha256": digest, "policy": name,
                        "trace_id": source.trace_id, "start": start,
                        "frames": observer.frames,
                        "matched_tape_fingerprint": rollout.report.matched_tape_fingerprint,
                        "own_sequential_feedback": True,
                    }
                    atomic_json(path, window)
                expected_tape = v1.reference_window(root, v1.CAUSAL, key)[
                    "matched_tape_fingerprint"
                ]
                if (
                    window["policy"] != name or window["trace_id"] != source.trace_id
                    or window["start"] != start
                    or [frame["frame_index"] for frame in window["frames"]]
                    != list(range(start, start + frames))
                    or window["matched_tape_fingerprint"] != expected_tape
                ):
                    raise ValueError(f"RF-only window identity/tape mismatch: {name} {key}")
                windows.append(window)
        results[name] = aggregate(windows)
        atomic_json(output / f"progress-{run}.json", {
            "completed": list(results), "total": len(entries), "test_split_opened": False,
        })
        print(f"{run}: checkpoint {count}/{len(entries)} {name}", flush=True)
    payload = {
        "manifest_sha256": digest, "run": run, "results": results,
        "selection": select_checkpoint(results), "development_only": True,
        "test_split_opened": False,
    }
    atomic_json(output / f"result-{run}.json", payload)
    return payload


def priced_costs(result: dict[Any, dict[str, Any]]) -> dict[str, Any]:
    """Resource cost per packet at each sensitivity VLC price, from action counts."""

    by = {int(density): row for density, row in result.items()}
    per_density: dict[str, dict[str, float]] = {}
    for density in (10, 20, 30):
        row = by[density]
        counts = Counter(row["action_counts"])
        packets = row["packets"]
        vlc = sum(n for action, n in counts.items() if action == "VLC" or action.startswith("DUP"))
        per_density[str(density)] = {
            "rf": row["rf_reservations"],
            "vlc_uses": vlc / packets,
            **{f"cost_at_{price:g}": row["rf_reservations"] + price * vlc / packets
               for price in SENSITIVITY_PRICES},
        }
    equal = {
        f"cost_at_{price:g}": math.fsum(
            per_density[str(d)][f"cost_at_{price:g}"] for d in (10, 20, 30)
        ) / 3
        for price in SENSITIVITY_PRICES
    }
    return {"per_density": per_density, "equal_density": equal}


def _windows_result(directory: Path) -> dict[int, dict[str, Any]]:
    windows = [json.loads(path.read_text(encoding="utf-8"))
               for path in sorted(directory.glob("*.json"))]
    if len(windows) != 36:
        raise ValueError(f"expected 36 development windows in {directory}")
    return aggregate(windows)


def _summary(result: dict[Any, dict[str, Any]]) -> dict[str, Any]:
    return {**v1._row(result), "priced": priced_costs(result)}


def analyze(root: Path) -> dict[str, Any]:
    """Descriptive development comparison under the protocol's frozen rules."""

    runs: dict[str, Any] = {}
    for run in RUNS:
        path = root / DEVELOPMENT / f"result-{run}.json"
        if not path.is_file():
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        selected = result["selection"]["selected"]
        runs[run] = {
            "selection": result["selection"],
            "selected": _summary(result["results"][selected]),
            "checkpoints": {name: v1._row(res) for name, res in sorted(result["results"].items())},
        }
    seed_means: dict[str, Any] = {}
    for penalty in LAMBDAS:
        chosen = [runs[f"lambda{penalty}-seed{seed}"]["selected"] for seed in SEEDS
                  if f"lambda{penalty}-seed{seed}" in runs]
        if len(chosen) == len(SEEDS):
            seed_means[str(penalty)] = {
                "miss": [math.fsum(row["miss"][i] for row in chosen) / len(chosen)
                         for i in range(3)],
                "rf": [math.fsum(row["rf"][i] for row in chosen) / len(chosen) for i in range(3)],
                "equal_density_rf": math.fsum(row["equal_density_rf"] for row in chosen)
                / len(chosen),
                "feasible_seeds": sum(row["feasible_at_5e3"] for row in chosen),
            }
    rules = {rule: _summary(_windows_result(root / RULE_WINDOWS / rule)) for rule in RULES}
    price1: dict[str, Any] = {}
    for run, path in PRICE1_RESULTS.items():
        result = json.loads((root / path).read_text(encoding="utf-8"))
        selected = result["selection"]["selected"]
        price1[run] = {"checkpoint": selected, **_summary(result["results"][selected])}
    three_arm = json.loads((root / THREE_ARM_RESULT).read_text(encoding="utf-8"))
    for seed in SEEDS:
        selected = three_arm["selections"][f"unguided-{seed}"]["selected"]
        price1[f"lambda10dual-seed{seed}"] = {
            "checkpoint": selected, **_summary(three_arm["results"][selected])
        }
    summary = {
        "schema": SCHEMA + ".analysis",
        "main_metric": "rf_reservations_per_eligible_packet",
        "rf_only_runs": runs,
        "rf_only_seed_means": seed_means,
        "rule_family": rules,
        "price1_ppo": price1,
        "development_only": True,
        "test_split_opened": False,
    }
    atomic_json(root / EVIDENCE / "analysis.json", summary)
    lines = []
    for label, group in (("rule", rules), ("price-1 PPO", price1),
                         ("RF-only PPO", {r: v["selected"] for r, v in runs.items()})):
        for name, row in group.items():
            lines.append(
                f"{label:12} {name:22} miss " + " ".join(f"{m:.5f}" for m in row["miss"])
                + f" | RF {row['equal_density_rf']:.3f} | cost@0.5 "
                + f"{row['priced']['equal_density']['cost_at_0.5']:.3f} cost@1 "
                + f"{row['priced']['equal_density']['cost_at_1']:.3f}"
                + f" | feasible {row['feasible_at_5e3']}"
            )
    print("\n".join(lines), flush=True)
    return summary


def status(root: Path) -> dict[str, object]:
    runs: dict[str, object] = {}
    for run in RUNS:
        reports = sorted((run_root(root, run) / "iterations").glob("iteration-*.json"))
        progress_path = root / DEVELOPMENT / f"progress-{run}.json"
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
        runs[run] = entry
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("manifest", "smoke", "train", "evaluate", "analyze", "status")
    )
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--trace-root", type=Path)
    parser.add_argument("--run", choices=tuple(RUNS))
    args = parser.parse_args()
    root = args.project_root.expanduser().resolve(strict=True)
    output: object
    if args.phase == "status":
        output = status(root)
    elif args.phase == "analyze":
        analyze(root)
        return
    elif args.phase == "evaluate":
        if args.run is None:
            parser.error("evaluate requires --run")
        output = evaluate_development(root, args.run)["selection"]
    else:
        if args.trace_root is None:
            parser.error(f"{args.phase} requires --trace-root")
        trace_root = args.trace_root.expanduser().resolve(strict=True)
        if args.phase == "manifest":
            output = input_manifest(root, trace_root)
        elif args.phase == "smoke":
            output = run_smoke(root, trace_root)
        else:
            if args.run is None:
                parser.error("train requires --run")
            output = run_train(root, trace_root, args.run)
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False, default=str), flush=True)


if __name__ == "__main__":
    main()
