#!/usr/bin/env python3
"""Lambda sweep v2: extra seeds, a 1M lambda-30 run, and test-trace confirmation.

See docs/PAPER_LAMBDA_SWEEP_V2_PROTOCOL.md. v1 artifacts are read-only inputs.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import run_paper_lambda_sweep as v1
import torch
from run_causal_teacher_pilot import train_sources
from run_causal_teacher_t3 import FrozenPPOPolicy, ScreenObserver, aggregate, sha256
from run_paper_three_arm_development import select_checkpoint, verify_checkpoint_provenance
from run_paper_three_arm_independent import IndependentObserver, trace_path
from run_paper_three_arm_training import campaign_config, declaration

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json
from hybrid_v2x_rl.agents.checkpointing import restore_training_checkpoint
from hybrid_v2x_rl.agents.multi_training import run_joint_density_training
from hybrid_v2x_rl.artifacts.store import verify_artifact
from hybrid_v2x_rl.config import config_hash
from hybrid_v2x_rl.config.models import ProjectConfig
from hybrid_v2x_rl.config.validation import validate_project_config
from hybrid_v2x_rl.mean_field.deterministic_rollout import run_policy_rollout_with_state
from hybrid_v2x_rl.mean_field.frames import FrameTraceSource

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = Path("docs/PAPER_LAMBDA_SWEEP_V2_PROTOCOL.md")
EVIDENCE = Path("artifacts/evaluations/paper_lambda_sweep_v2")
DEVELOPMENT = EVIDENCE / "development"
TEST = EVIDENCE / "test"
INDEPENDENT = Path("artifacts/evaluations/paper_three_arm_independent_v1")
INDEPENDENT_DECLARATION = Path("configs/evaluation/paper_three_arm_independent_v1.json")
V1_DEVELOPMENT = Path("artifacts/evaluations/paper_lambda_sweep_v1/development")
SCHEMA = "hybrid-rf-vlc-rl.paper-lambda-sweep.v2"
RUNS: dict[str, tuple[int, int, int]] = {
    "lambda30-seed1102": (30, 1102, 300_000),
    "lambda30-seed1103": (30, 1103, 300_000),
    "lambda100-seed1102": (100, 1102, 300_000),
    "lambda100-seed1103": (100, 1103, 300_000),
    "long-lambda30-seed1101": (30, 1101, 1_000_000),
}
LONG = "long-lambda30-seed1101"
LONG_SUBSET = (5, 10, 15, 20, 25, 30)
V1_TEST_RUNS = ("lambda30-seed1101", "lambda100-seed1101", "lambda300-seed1101")
CAUSAL = "causal-t4-DUP-2"
COMPARATORS = ("causal-t4-DUP-2", "geometry-vlc-rf2", "unguided-s1101-i010")
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261025
BUDGET = 0.005


def run_config(root: Path, run: str) -> ProjectConfig:
    """Pinned-lambda unguided config for a v2 run (v1 runs use ``v1.sweep_config``)."""

    penalty, seed, transitions = RUNS[run]
    base = campaign_config(root, arm="unguided", seed=seed)
    pinned = tuple(
        m.model_copy(update={
            "initial_value": float(penalty), "maximum": float(penalty),
            "learning_rate": v1.DUAL_LEARNING_RATE,
        })
        for m in base.training.density_multipliers
    )
    training = base.training.model_copy(update={
        "density_multipliers": pinned, "total_transitions_per_seed": transitions,
    })
    project = base.project.model_copy(update={
        "experiment": f"paper-lambda-sweep-unguided-v2-{run}",
        "description": f"Paper unguided PPO, fixed lambda {penalty}, seed {seed}, "
                       f"{transitions} transitions (sweep v2)",
    })
    config = base.model_copy(update={"training": training, "project": project})
    validate_project_config(config)
    return config


def run_root(root: Path, run: str, *, smoke: bool = False) -> Path:
    qualifier = "smoke-" if smoke else ""
    return root / f"artifacts/logs/paper-lambda-sweep-v2-{qualifier}{run}"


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
        "code_and_contract_sha256": {str(p.relative_to(root)): sha256(p) for p in files},
        "train_trace_manifest_sha256": {
            s.trace_id: sha256(s.path / "manifest.json") for s in train_sources(trace_root)
        },
        "config_sha256": {run: config_hash(run_config(root, run)) for run in RUNS},
        "runs": {run: list(spec) for run, spec in RUNS.items()},
        "long_run_evaluated_iterations": [*LONG_SUBSET, "final"],
        "test_split_reused": True,
    }


def _lambda_of_latest(run_dir: Path) -> list[float]:
    report = json.loads(
        sorted((run_dir / "iterations").glob("*.json"))[-1].read_text(encoding="utf-8")
    )
    return [row["dual_after"] for row in report["training_iteration"]["densities"]]


def run_smoke(root: Path, trace_root: Path) -> dict[str, object]:
    settings = declaration(root)
    config = run_config(root, LONG)
    output = run_root(root, LONG, smoke=True)
    result = run_joint_density_training(
        config, train_sources(trace_root), output_root=output, policy_seed=RUNS[LONG][1],
        rollout_packets=settings["smoke_rollout_packets"],
        max_frames_per_trace=settings["smoke_max_frames_per_trace"],
        max_iterations=settings["smoke_max_iterations"], teacher_guidance=False,
    )
    restore_training_checkpoint(
        result.latest_checkpoint.path, config=config,
        expected_sha256=result.latest_checkpoint.sha256, restore_global_rng=False,
    )
    duals = _lambda_of_latest(output)
    if any(not math.isclose(value, 30.0, rel_tol=1e-9) for value in duals):
        raise ValueError(f"smoke lambda drifted: {duals}")
    payload: dict[str, object] = {
        "inputs": input_manifest(root, trace_root),
        "smoke": {"run": LONG, "checkpoint_sha256": result.latest_checkpoint.sha256,
                  "transitions": result.latest_checkpoint.counters.environment_transitions,
                  "dual_after": duals},
        "scope": "smoke only",
    }
    v1.write_new_json(root / EVIDENCE / "smoke.json", payload)
    return payload


def run_train(root: Path, trace_root: Path, run: str) -> dict[str, object]:
    smoke = json.loads((root / EVIDENCE / "smoke.json").read_text(encoding="utf-8"))
    inputs = input_manifest(root, trace_root)
    if smoke.get("inputs") != inputs:
        raise ValueError("source, configuration or training traces changed since smoke")
    penalty, seed, _ = RUNS[run]
    result = run_joint_density_training(
        run_config(root, run), train_sources(trace_root),
        output_root=run_root(root, run), policy_seed=seed, teacher_guidance=False,
    )
    duals = _lambda_of_latest(run_root(root, run))
    if any(not math.isclose(value, penalty, rel_tol=1e-9) for value in duals):
        raise ValueError(f"lambda drifted during {run}: {duals}")
    payload: dict[str, object] = {
        "inputs": inputs, "run": run, "lambda": penalty, "seed": seed,
        "checkpoint": str(result.latest_checkpoint.path),
        "checkpoint_sha256": result.latest_checkpoint.sha256,
        "transitions": result.latest_checkpoint.counters.environment_transitions,
        "stop_reason": result.stop_reason,
        "scope": "fixed-lambda training; development then test evaluation",
    }
    v1.write_new_json(root / EVIDENCE / f"train-{run}.json", payload)
    return payload


def roster(root: Path, run: str) -> dict[str, dict[str, object]]:
    summary = json.loads((root / EVIDENCE / f"train-{run}.json").read_text(encoding="utf-8"))
    cap = RUNS[run][2]
    if summary["transitions"] < 0.96 * cap or summary["stop_reason"] not in (
        "configured_transition_budget_reached", "insufficient_budget_for_balanced_round",
    ):
        raise ValueError(f"{run} training completion invalid")
    directory = run_root(root, run)
    reports = sorted((directory / "iterations").glob("iteration-*.json"))
    final = len(reports)
    wanted = set(range(1, final + 1)) if run != LONG else {
        *(i for i in LONG_SUBSET if i <= final), final,
    }
    entries: dict[str, dict[str, object]] = {}
    for index, report_path in enumerate(reports, start=1):
        if index not in wanted:
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        checkpoint = directory / "checkpoints" / f"checkpoint-iteration-{index:06d}.pt"
        verify_checkpoint_provenance(report, checkpoint, ordinal=index)
        entries[f"{run}-i{index:03d}"] = {
            "iteration": index, "path": checkpoint, "sha256": report["checkpoint"]["sha256"],
        }
    if summary["checkpoint_sha256"] != entries[f"{run}-i{final:03d}"]["sha256"]:
        raise ValueError("final checkpoint differs from training summary")
    return entries


def _restore(path: Path, config: ProjectConfig, digest: str, name: str, split: str) -> Any:
    restored = restore_training_checkpoint(
        path, config=config, expected_sha256=digest, restore_global_rng=False,
    )
    restored.updater.actor.eval()
    return FrozenPPOPolicy(restored.updater.actor, name, allowed_split=split), \
        restored.normalizer.freeze()


def _rollout_window(config: Any, source: Any, policy: Any, normalization: Any, *,
                    start: int, frames: int, observer: Any) -> Any:
    rollout = run_policy_rollout_with_state(
        config, source, policy=policy, start_frame_index=start, max_frames=frames,
        policy_seed=1001, normalization_state=normalization, frame_observer=observer,
    )
    if (
        rollout.normalization_state != normalization
        or len(observer.frames) != frames
        or not math.isclose(
            math.fsum(frame["risk_sum"] for frame in observer.frames),
            rollout.report.conditional_risk_sum, rel_tol=1e-12, abs_tol=1e-12,
        )
    ):
        raise ValueError("observer/rollout mismatch")
    return rollout


def evaluate_development(root: Path, run: str) -> dict[str, Any]:
    torch.set_num_threads(1)
    entries = roster(root, run)
    sources, starts, frames = v1.development_setup(root)
    output = root / DEVELOPMENT
    manifest = {
        "schema": SCHEMA + ".development", "run": run,
        "script_sha256": sha256(Path(__file__)),
        "training_summary_sha256": sha256(root / EVIDENCE / f"train-{run}.json"),
        "checkpoint_sha256": {name: item["sha256"] for name, item in entries.items()},
        "reference_manifest_sha256": sha256(root / v1.REFERENCE / "manifest.json"),
        "window_starts": starts, "frames_per_window": frames,
        "evaluation_policy_seed": 1001, "budget": BUDGET,
    }
    manifest_path = output / f"manifest-{run}.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("v2 development provenance changed")
    else:
        atomic_json(manifest_path, manifest)
    digest = sha256(manifest_path)
    config = run_config(root, run)
    results: dict[str, dict[int, dict[str, Any]]] = {}
    for count, (name, item) in enumerate(sorted(entries.items()), start=1):
        policy, normalization = _restore(item["path"], config, item["sha256"], name, "validation")
        windows = []
        for source in sources:
            for start in starts:
                key = f"{source.trace_id}--{start}"
                path = output / "windows" / name / f"{key}.json"
                if path.exists():
                    window = json.loads(path.read_text(encoding="utf-8"))
                    if window["manifest_sha256"] != digest:
                        raise ValueError("cached v2 development window provenance changed")
                else:
                    observer = ScreenObserver()
                    rollout = _rollout_window(config, source, policy, normalization,
                                              start=start, frames=frames, observer=observer)
                    window = {
                        "manifest_sha256": digest, "policy": name,
                        "trace_id": source.trace_id, "start": start, "frames": observer.frames,
                        "matched_tape_fingerprint": rollout.report.matched_tape_fingerprint,
                        "own_sequential_feedback": True,
                    }
                    atomic_json(path, window)
                expected = v1.reference_window(root, CAUSAL, key)["matched_tape_fingerprint"]
                if window["matched_tape_fingerprint"] != expected or window["policy"] != name:
                    raise ValueError(f"v2 development window mismatch: {name} {key}")
                windows.append(window)
        results[name] = aggregate(windows)
        atomic_json(output / f"progress-{run}.json", {
            "completed": list(results), "total": len(entries),
        })
        print(f"{run}: development checkpoint {count}/{len(entries)} {name}", flush=True)
    payload = {
        "manifest_sha256": digest, "run": run, "results": results,
        "selection": select_checkpoint(_renamed(results)), "development_only": True,
    }
    atomic_json(output / f"result-{run}.json", payload)
    return payload


def _renamed(results: dict[str, Any]) -> dict[str, Any]:
    """``select_checkpoint`` parses the iteration from a trailing ``-iNNN``."""

    return {name: {int(d): row for d, row in res.items()} for name, res in results.items()}


def test_roster(root: Path) -> dict[str, dict[str, Any]]:
    """Development-selected checkpoints for all eight runs; computed, never hand-picked."""

    roster_: dict[str, dict[str, Any]] = {}
    for run in V1_TEST_RUNS:
        penalty = int(run.split("-")[0].removeprefix("lambda"))
        result = json.loads(
            (root / V1_DEVELOPMENT / f"result-lambda{penalty}.json").read_text(encoding="utf-8")
        )
        name = result["selection"]["selected"]
        entry = v1.roster(root, penalty)[name]
        roster_[run] = {
            "policy": f"{run}-i{entry['iteration']:03d}", "lambda": penalty, "seed": 1101,
            "path": entry["path"], "sha256": entry["sha256"],
            "config": v1.sweep_config(root, penalty), "trained": 300_000,
        }
    for run, (penalty, seed, _) in RUNS.items():
        result = json.loads((root / DEVELOPMENT / f"result-{run}.json").read_text())
        name = result["selection"]["selected"]
        entries = roster(root, run)
        roster_[run] = {
            "policy": name, "lambda": penalty, "seed": seed,
            "path": entries[name]["path"], "sha256": entries[name]["sha256"],
            "config": run_config(root, run), "trained": RUNS[run][2],
        }
    return roster_


def test_sources(root: Path) -> list[FrameTraceSource]:
    spec = json.loads((root / INDEPENDENT_DECLARATION).read_text(encoding="utf-8"))
    recorded = json.loads(
        (root / INDEPENDENT / "manifest.json").read_text(encoding="utf-8")
    )["trace_manifest_sha256"]
    sources = []
    for density in spec["densities"]:
        for replicate in spec["replicates_per_density"]:
            source = FrameTraceSource.discover(
                trace_path(root, spec, density, replicate), expected_split="test"
            )
            verify_artifact(source.path, expected_artifact_type="mobility_trace",
                            expected_artifact_id=source.trace_id)
            if sha256(source.path / "manifest.json") != recorded[source.trace_id]:
                raise ValueError(f"test trace differs from the independent test: {source.trace_id}")
            sources.append(source)
    if len(sources) != 36:
        raise ValueError("test roster must contain 36 traces")
    return sources


def evaluate_test(root: Path) -> dict[str, Any]:
    torch.set_num_threads(1)
    spec = json.loads((root / INDEPENDENT_DECLARATION).read_text(encoding="utf-8"))
    starts, frames = spec["window_starts"], spec["frames_per_window"]
    entries = test_roster(root)
    sources = test_sources(root)
    output = root / TEST
    manifest = {
        "schema": SCHEMA + ".test",
        "disclosure": "second use of the three-arm independent test traces",
        "script_sha256": sha256(Path(__file__)),
        "selected_checkpoints": {
            run: {"policy": item["policy"], "sha256": item["sha256"]}
            for run, item in entries.items()
        },
        "independent_manifest_sha256": sha256(root / INDEPENDENT / "manifest.json"),
        "window_starts": starts, "frames_per_window": frames, "evaluation_policy_seed": 1001,
    }
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("v2 test manifest drifted")
    else:
        atomic_json(manifest_path, manifest)
    digest = sha256(manifest_path)
    results: dict[str, Any] = {}
    for count, (run, item) in enumerate(sorted(entries.items()), start=1):
        name = item["policy"]
        policy, normalization = _restore(item["path"], item["config"], item["sha256"], name, "test")
        windows = []
        for source in sources:
            for start in starts:
                key = f"{source.trace_id}--{start}"
                path = output / "windows" / name / f"{key}.json"
                if path.exists():
                    window = json.loads(path.read_text(encoding="utf-8"))
                    if window["manifest_sha256"] != digest:
                        raise ValueError("cached v2 test window provenance changed")
                else:
                    observer = IndependentObserver()
                    rollout = _rollout_window(item["config"], source, policy, normalization,
                                              start=start, frames=frames, observer=observer)
                    window = {
                        "manifest_sha256": digest, "policy": name,
                        "trace_id": source.trace_id, "start": start, "frames": observer.frames,
                        "matched_tape_fingerprint": rollout.report.matched_tape_fingerprint,
                        "own_sequential_feedback": True,
                    }
                    atomic_json(path, window)
                reference = json.loads(
                    (root / INDEPENDENT / "windows" / CAUSAL / f"{key}.json").read_text()
                )
                if window["matched_tape_fingerprint"] != reference["matched_tape_fingerprint"]:
                    raise ValueError(f"v2 test tape mismatch: {name} {key}")
                windows.append(window)
        results[run] = {"policy": name, "aggregate": aggregate(windows)}
        atomic_json(output / "progress.json", {"completed": list(results), "total": len(entries)})
        print(f"test policy {count}/{len(entries)}: {run} {name}", flush=True)
    payload = {"manifest_sha256": digest, "results": results, "test_split_reused": True}
    atomic_json(output / "result.json", payload)
    return payload


def _per_trace(directory: Path, policy: str) -> dict[str, dict[str, float]]:
    totals: dict[str, dict[str, float]] = {}
    for path in sorted((directory / policy).glob("*.json")):
        window = json.loads(path.read_text(encoding="utf-8"))
        row = totals.setdefault(window["trace_id"], {"risk": 0.0, "packets": 0.0, "rf": 0.0})
        for frame in window["frames"]:
            row["risk"] += frame["risk_sum"]
            row["packets"] += frame["packets"]
            row["rf"] += frame["rf_reservations"]
    if len(totals) != 36:
        raise ValueError(f"{policy}: expected 36 test traces, found {len(totals)}")
    return totals


def _density(trace_id: str) -> int:
    return int(trace_id.split("-")[1].removeprefix("d"))


def _point(per_trace: list[dict[str, dict[str, float]]], traces: dict[int, list[str]]
           ) -> dict[int, tuple[float, float]]:
    """Seed-averaged (miss, RF) per density over the given trace draw."""

    point = {}
    for density, ids in traces.items():
        misses, rfs = [], []
        for table in per_trace:
            packets = sum(table[t]["packets"] for t in ids)
            misses.append(sum(table[t]["risk"] for t in ids) / packets)
            rfs.append(sum(table[t]["rf"] for t in ids) / packets)
        point[density] = (sum(misses) / len(misses), sum(rfs) / len(rfs))
    return point


def analyze(root: Path) -> dict[str, Any]:
    development = {}
    for run in RUNS:
        result = json.loads((root / DEVELOPMENT / f"result-{run}.json").read_text())
        selected = result["selection"]["selected"]
        development[run] = {
            "selection": result["selection"],
            "selected_row": v1._row(result["results"][selected]),
            "checkpoints": {n: v1._row(r) for n, r in sorted(result["results"].items())},
        }
    test = json.loads((root / TEST / "result.json").read_text())
    test_dir = root / TEST / "windows"
    reference_dir = root / INDEPENDENT / "windows"
    tables = {run: _per_trace(test_dir, item["policy"]) for run, item in test["results"].items()}
    comparators = {name: _per_trace(reference_dir, name) for name in COMPARATORS}
    groups = {
        "lambda10 (s1101, existing)": [comparators["unguided-s1101-i010"]],
        "lambda30 (3 seeds, 300k)": [tables[r] for r in
                                     ("lambda30-seed1101", "lambda30-seed1102", "lambda30-seed1103")],
        "lambda30 long (s1101, 1M)": [tables[LONG]],
        "lambda100 (3 seeds, 300k)": [tables[r] for r in
                                      ("lambda100-seed1101", "lambda100-seed1102", "lambda100-seed1103")],
        "lambda300 (s1101)": [tables["lambda300-seed1101"]],
    }
    all_ids = sorted(comparators[CAUSAL])
    traces = {d: [t for t in all_ids if _density(t) == d] for d in (10, 20, 30)}
    causal_point = _point([comparators[CAUSAL]], traces)
    summary: dict[str, Any] = {
        "causal": {str(d): causal_point[d] for d in traces},
        "geometry-vlc-rf2": {str(d): v for d, v in _point([comparators["geometry-vlc-rf2"]],
                                                         traces).items()},
        "groups": {}, "runs": {},
    }
    for run, table in tables.items():
        point = _point([table], traces)
        summary["runs"][run] = {
            "policy": test["results"][run]["policy"],
            "miss": [point[d][0] for d in (10, 20, 30)],
            "rf": [point[d][1] for d in (10, 20, 30)],
            "equal_density_rf": sum(point[d][1] for d in (10, 20, 30)) / 3,
            "feasible_at_5e3": all(point[d][0] <= BUDGET for d in (10, 20, 30)),
        }
    rng = random.Random(BOOTSTRAP_SEED)
    draws = [
        {d: [rng.choice(ids) for _ in ids] for d, ids in traces.items()}
        for _ in range(BOOTSTRAP_REPLICATES)
    ]
    for label, members in groups.items():
        point = _point(members, traces)
        diffs = {d: ([], []) for d in (10, 20, 30)}
        equal = []
        for draw in draws:
            ppo = _point(members, draw)
            ref = _point([comparators[CAUSAL]], draw)
            for d in (10, 20, 30):
                diffs[d][0].append(ppo[d][0] - ref[d][0])
                diffs[d][1].append(ref[d][1] - ppo[d][1])
            equal.append(sum(ref[d][1] - ppo[d][1] for d in (10, 20, 30)) / 3)

        def interval(values: list[float]) -> list[float]:
            ordered = sorted(values)
            return [ordered[int(0.025 * len(ordered))], ordered[int(0.975 * len(ordered)) - 1]]

        summary["groups"][label] = {
            "members": len(members),
            "miss": [point[d][0] for d in (10, 20, 30)],
            "rf": [point[d][1] for d in (10, 20, 30)],
            "equal_density_rf": sum(point[d][1] for d in (10, 20, 30)) / 3,
            "feasible_at_5e3": all(point[d][0] <= BUDGET for d in (10, 20, 30)),
            "excess_miss_vs_causal_95": {str(d): interval(diffs[d][0]) for d in diffs},
            "rf_saved_vs_causal_95": {str(d): interval(diffs[d][1]) for d in diffs},
            "equal_density_rf_saved_vs_causal_95": interval(equal),
        }
    payload = {
        "schema": SCHEMA + ".analysis", "development": development, "test": summary,
        "test_split_reused": True,
        "bootstrap": {"replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED,
                      "unit": "whole test trace, stratified by density, paired"},
    }
    atomic_json(root / EVIDENCE / "analysis.json", payload)
    print(f"causal test: {summary['causal']}")
    for label, row in summary["groups"].items():
        print(f"{label}: miss {[round(x, 6) for x in row['miss']]} "
              f"rf {row['equal_density_rf']:.4f} feasible {row['feasible_at_5e3']} "
              f"rf saved 95% {[round(x, 4) for x in row['equal_density_rf_saved_vs_causal_95']]}")
    return payload


def status(root: Path) -> dict[str, object]:
    runs: dict[str, object] = {}
    for run in RUNS:
        reports = sorted((run_root(root, run) / "iterations").glob("iteration-*.json"))
        entry: dict[str, object] = {"iterations": len(reports)}
        if reports:
            latest = json.loads(reports[-1].read_text(encoding="utf-8"))
            entry["transitions"] = latest["cumulative_counters"]["environment_transitions"]
            entry["lambda"] = [r["dual_after"] for r in latest["training_iteration"]["densities"]]
        progress = root / DEVELOPMENT / f"progress-{run}.json"
        if progress.is_file():
            data = json.loads(progress.read_text())
            entry["development_evaluated"] = f"{len(data['completed'])}/{data['total']}"
        runs[run] = entry
    progress = root / TEST / "progress.json"
    if progress.is_file():
        data = json.loads(progress.read_text())
        runs["test"] = f"{len(data['completed'])}/{data['total']} policies"
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=(
        "manifest", "smoke", "train", "evaluate-development", "evaluate-test", "analyze", "status",
    ))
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
    elif args.phase == "evaluate-test":
        output = {run: item["policy"] for run, item in evaluate_test(root)["results"].items()}
    elif args.phase == "evaluate-development":
        if args.run is None:
            parser.error("evaluate-development requires --run")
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
