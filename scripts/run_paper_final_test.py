#!/usr/bin/env python3
"""Final paper comparison on fresh, never-examined test traces.

See docs/PAPER_FINAL_TEST_PROTOCOL.md. `roster` resolves policies from development
selections only. `run` evaluates roster policies on the test windows and refuses to
start unless the protocol and this script are committed and unmodified; workers
share the roster through per-policy locks. No test outcome is read back by `run`.
`analyze` refuses to run until every declared policy is complete.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import random
import subprocess
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import run_paper_lambda_sweep as v1
import run_paper_lambda_sweep_v2 as v2
import run_paper_rf_only_ppo as rf
import torch
from causal_risk_models import RiskModel
from paper_geometry_heuristic import policy_from_declaration
from run_causal_reliability_gate import CausalController, action_named
from run_causal_teacher_t3 import FrozenPPOPolicy, ScreenObserver, aggregate, sha256
from run_paper_causal_frontier import candidate_specs, load_inputs, policy_for
from run_paper_three_arm_development import select_checkpoint
from run_paper_three_arm_training import campaign_config

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json
from hybrid_v2x_rl.agents.checkpointing import restore_training_checkpoint
from hybrid_v2x_rl.agents.optimistic_vlc_ppo import CausalOpticalOffload, load_profile
from hybrid_v2x_rl.artifacts.store import verify_artifact
from hybrid_v2x_rl.core.pair_geometry import pair_geometry
from hybrid_v2x_rl.core.policy_actions import PolicyAction
from hybrid_v2x_rl.mean_field.baselines import FixedActionBaseline, SupervisedOpticalRiskEstimator
from hybrid_v2x_rl.mean_field.deterministic_rollout import run_policy_rollout_with_state
from hybrid_v2x_rl.mean_field.frames import FrameTraceSource
from hybrid_v2x_rl.mean_field.normalization import ObservationNormalizer

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = Path("docs/PAPER_FINAL_TEST_PROTOCOL.md")
OUTPUT = Path("artifacts/evaluations/paper_final_test_v1")
TRACES = OUTPUT / "fresh/traces"
TRACE_RECORD = OUTPUT / "fresh/traces_manifest.json"
ORIGINAL_ESTIMATOR = Path("artifacts/evaluations/optimistic_vlc_ppo/estimator-primary-serial-v1.json")
WATCH = Path("artifacts/logs/paper-final-watch")
SCHEMA = "hybrid-rf-vlc-rl.paper-final-test.v1"
DENSITIES = (10, 20, 30)
REPLICATES = tuple(range(201, 213))
WINDOW_STARTS = (0, 4492, 8984)
FRAMES = 8
POLICY_SEED = 1001
BUDGET = 0.005
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261026
VLC_PRICES = (0.0, 0.3, 0.5, 1.0)
PRIMARY_RULE = "causal-t4-DUP-2"
RULES = ("causal-t3-DUP-4", "causal-t4-DUP-2", "causal-t4-DUP-3", "causal-t4-RF-2",
         "causal-t4-RF-3")
FIXED = ("VLC", "RF-1", "RF-2", "RF-3", "RF-4", "DUP-1", "DUP-2", "DUP-3", "DUP-4")
ORACLES = (("oracle-t4-DUP-2", 0.01, "DUP-2"), ("oracle-t1-DUP-2", 0.001, "DUP-2"))
PRICE1_RUNS = tuple(f"lambda{p}-seed{s}" for p in (30, 100) for s in (1101, 1102, 1103))
DUAL_SEEDS = (1101, 1102, 1103, 1104, 1105)
# Evaluation order: references first, then the price-1 sensitivity, then RF-only PPO.
FAMILIES = ("rules", "fixed", "heuristic", "original", "uncalibrated", "oracle", "price1",
            "dual", "rf")
MAP_BIN_M = 5.0
MAP_EXTENT_M = 200.0
HISTORY_MAX_AGE_S = 0.25


@dataclass
class OracleOpticalAdmission:
    """Perfect optical knowledge: VLC-only when the true optical miss is at most the threshold."""

    threshold: float
    backup: PolicyAction
    name: str
    requires_oracle_truth: bool = True

    def select_actions(self, decision: Any, *, channel_truth: Any) -> tuple[PolicyAction, ...]:
        if channel_truth is None:
            raise ValueError("oracle admission needs channel truth")
        return tuple(
            PolicyAction.VLC
            if channel_truth[pair.pair_id].vlc_result.total_failure_probability <= self.threshold
            else self.backup
            for pair in decision.frame.pairs
        )


@dataclass
class FinalObserver(ScreenObserver):
    """Screen metrics plus per-action risk, stale-history counts and the action map."""

    frames: list[dict[str, Any]] = field(default_factory=list)
    action_map: dict[str, Counter[str]] = field(default_factory=dict)

    def observe_frame(self, *, decision: Any, actions: Any, outcomes: Any, boundary: Any,
                      final_observation: Any) -> None:
        super().observe_frame(decision=decision, actions=actions, outcomes=outcomes,
                              boundary=boundary, final_observation=final_observation)
        rows = decision.actor_frame.rows
        packets = outcomes.pair_outcomes
        pairs = decision.frame.pairs
        if not len(rows) == len(actions) == len(packets) == len(pairs):
            raise ValueError("final observer pair alignment changed")
        age_index = decision.columns.index("vlc_quality_age")
        stale: Counter[str] = Counter()
        risk: dict[str, float] = {}
        for pair, row, action, packet in zip(pairs, rows, actions, packets, strict=True):
            if row.values is None or not 0 <= row.values[age_index] <= HISTORY_MAX_AGE_S:
                stale[action.label] += 1
            risk[action.label] = risk.get(action.label, 0.0) + packet.conditional_miss_probability
            geometry = pair_geometry(pair.transmitter, pair.receiver)
            x = geometry.separation_m * math.cos(geometry.relative_bearing_rad)
            y = geometry.separation_m * math.sin(geometry.relative_bearing_rad)
            if abs(x) < MAP_EXTENT_M and abs(y) < MAP_EXTENT_M:
                key = (f"{math.floor((x + MAP_EXTENT_M) / MAP_BIN_M)},"
                       f"{math.floor((y + MAP_EXTENT_M) / MAP_BIN_M)}")
                self.action_map.setdefault(action.label, Counter())[key] += 1
        self.frames[-1]["stale_history_action_counts"] = dict(stale)
        self.frames[-1]["action_risk_sum"] = risk
        self.frames[-1]["vlc_only_optical_risk_above_0p01"] = sum(
            packet.action == PolicyAction.VLC and packet.vlc_miss_probability is not None
            and packet.vlc_miss_probability > 0.01
            for packet in packets
        )


def trace_ids() -> tuple[str, ...]:
    return tuple(f"synthetic-d{d}-test-{r:03d}" for d in DENSITIES for r in REPLICATES)


def _committed(root: Path, path: Path) -> bool:
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(path)], cwd=root,
                             capture_output=True).returncode == 0
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(path)], cwd=root,
                           capture_output=True).returncode == 0
    return tracked and clean


def resolve_family(root: Path, family: str) -> list[dict[str, Any]]:
    """Development-selected roster entries for one family; metadata only."""

    if family == "rules":
        return [{"name": name, "family": family} for name in RULES]
    if family == "fixed":
        return [{"name": f"fixed-{action}", "family": family, "action": action}
                for action in FIXED]
    if family == "heuristic":
        return [{"name": "geometry-vlc-rf2", "family": family}]
    if family == "original":
        return [{"name": "original-estimator-dup4", "family": family, "threshold": 1e-4,
                 "estimator_sha256": sha256(root / ORIGINAL_ESTIMATOR)}]
    if family == "uncalibrated":
        return [{"name": "uncalibrated-t4-DUP-2", "family": family, "threshold": 0.01,
                 "backup": "DUP-2"}]
    if family == "oracle":
        return [{"name": name, "family": family, "threshold": threshold, "backup": backup}
                for name, threshold, backup in ORACLES]
    if family == "price1":
        entries = []
        for run in PRICE1_RUNS:
            penalty, seed = int(run.split("-")[0][6:]), int(run.split("seed")[1])
            if seed == 1101:
                result = json.loads((root / v1.DEVELOPMENT / f"result-lambda{penalty}.json")
                                    .read_text(encoding="utf-8"))
                item = v1.roster(root, penalty)[result["selection"]["selected"]]
            else:
                result = json.loads((root / v2.DEVELOPMENT / f"result-{run}.json")
                                    .read_text(encoding="utf-8"))
                item = v2.roster(root, run)[result["selection"]["selected"]]
            entries.append({"name": f"p1-{run}-i{item['iteration']:03d}", "family": family,
                            "run": run, "lambda": penalty, "seed": seed,
                            "path": str(item["path"]), "sha256": item["sha256"]})
        return entries
    if family == "dual":
        reference = root / v1.REFERENCE
        result = json.loads((reference / "result.json").read_text(encoding="utf-8"))
        hashes = json.loads((reference / "manifest.json").read_text(encoding="utf-8"))[
            "checkpoint_sha256"]
        entries = []
        for seed in DUAL_SEEDS:
            selected = result["selections"][f"unguided-{seed}"]["selected"]
            iteration = int(selected.rsplit("-i", 1)[1])
            path = (root / f"artifacts/logs/paper-three-arm-unguided-seed{seed}/checkpoints"
                    / f"checkpoint-iteration-{iteration:06d}.pt")
            entries.append({"name": f"dual-seed{seed}-i{iteration:03d}", "family": family,
                            "seed": seed, "path": str(path), "sha256": hashes[selected]})
        return entries
    if family == "rf":
        entries = []
        for run, (penalty, seed) in rf.RUNS.items():
            path = root / rf.DEVELOPMENT / f"result-{run}.json"
            if not path.is_file():
                raise ValueError(f"RF-only development selection missing: {run}")
            result = json.loads(path.read_text(encoding="utf-8"))
            if result["selection"] != select_checkpoint(
                {name: {int(d): row for d, row in res.items()}
                 for name, res in result["results"].items()}
            ):
                raise ValueError(f"RF-only selection does not follow the frozen rule: {run}")
            name = result["selection"]["selected"]
            item = rf.roster(root, run)[name]
            entries.append({"name": name, "family": family, "run": run, "lambda": penalty,
                            "seed": seed, "path": str(item["path"]), "sha256": item["sha256"],
                            "development_feasible": result["selection"]["feasible_at_5e3"]})
        return entries
    raise ValueError(f"unknown family: {family}")


def build(root: Path, entry: dict[str, Any]) -> tuple[Any, Any, Any]:
    """Policy, evaluation config and frozen normalization for one roster entry."""

    family = entry["family"]
    if family in ("price1", "dual", "rf"):
        if family == "rf":
            config = rf.run_config(root, entry["run"])
        elif family == "dual":
            config = campaign_config(root, arm="unguided", seed=entry["seed"])
        elif entry["seed"] == 1101:
            config = v1.sweep_config(root, entry["lambda"])
        else:
            config = v2.run_config(root, entry["run"])
        restored = restore_training_checkpoint(Path(entry["path"]), config=config,
                                               expected_sha256=entry["sha256"],
                                               restore_global_rng=False)
        restored.updater.actor.eval()
        policy = FrozenPPOPolicy(restored.updater.actor, entry["name"], allowed_split="test")
        return policy, config, restored.normalizer.freeze()
    config = load_profile(root, profile="primary-serial-v1")
    normalization = ObservationNormalizer.from_config(config).freeze()
    settings, selected, _ = load_inputs(root)
    if family == "rules":
        spec = next(s for s in candidate_specs(settings) if s["name"] == entry["name"])
        policy = policy_for(spec, selected, settings)
    elif family == "fixed":
        policy = FixedActionBaseline(action_named(entry["action"]), entry["name"])
    elif family == "heuristic":
        policy = policy_from_declaration(root)
    elif family == "original":
        estimator = json.loads((root / ORIGINAL_ESTIMATOR).read_text(encoding="utf-8"))["estimator"]
        policy = CausalOpticalOffload(SupervisedOpticalRiskEstimator.from_dict(estimator),
                                      threshold=entry["threshold"], name=entry["name"])
    elif family == "uncalibrated":
        policy = CausalController(RiskModel.from_dict(selected["model"]), False,
                                  entry["threshold"], action_named(entry["backup"]),
                                  settings["history_max_age_s"], name=entry["name"])
    elif family == "oracle":
        policy = OracleOpticalAdmission(entry["threshold"], action_named(entry["backup"]),
                                        entry["name"])
    else:
        raise ValueError(f"unknown family: {family}")
    return policy, config, normalization


def test_sources(root: Path) -> list[FrameTraceSource]:
    record = json.loads((root / TRACE_RECORD).read_text(encoding="utf-8"))
    if set(record["traces"]) != set(trace_ids()) or record["outcomes_opened"]:
        raise ValueError("fresh test trace record does not match the declared roster")
    sources = []
    for trace_id in trace_ids():
        path = root / TRACES / trace_id
        if sha256(path / "manifest.json") != record["traces"][trace_id]["manifest_sha256"]:
            raise ValueError(f"fresh test trace changed after generation: {trace_id}")
        verify_artifact(path, expected_artifact_type="mobility_trace",
                        expected_artifact_id=trace_id)
        source = FrameTraceSource.discover(path, expected_split="test")
        if source.trace_id != trace_id:
            raise ValueError("fresh test trace identity changed")
        sources.append(source)
    return sources


def manifest(root: Path) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "protocol_sha256": sha256(root / PROTOCOL),
        "script_sha256": sha256(Path(__file__).resolve()),
        "trace_record_sha256": sha256(root / TRACE_RECORD),
        "window_starts": list(WINDOW_STARTS), "frames_per_window": FRAMES,
        "evaluation_policy_seed": POLICY_SEED, "budget": BUDGET,
        "primary_rule": PRIMARY_RULE, "families": list(FAMILIES),
        "test_best_selection_forbidden": True,
    }


def frozen_roster(root: Path, family: str) -> list[dict[str, Any]]:
    path = root / OUTPUT / f"roster-{family}.json"
    entries = resolve_family(root, family)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != entries:
            raise ValueError(f"resolved {family} roster drifted")
    else:
        atomic_json(path, entries)
    return entries


def _windows(root: Path, entry: dict[str, Any], sources: list[FrameTraceSource],
             digest: str) -> list[dict[str, Any]]:
    policy, config, normalization = build(root, entry)
    windows = []
    for source in sources:
        for start in WINDOW_STARTS:
            key = f"{source.trace_id}--{start}"
            path = root / OUTPUT / "windows" / entry["name"] / f"{key}.json"
            if path.exists():
                window = json.loads(path.read_text(encoding="utf-8"))
            else:
                observer = FinalObserver()
                rollout = run_policy_rollout_with_state(
                    config, source, policy=policy, start_frame_index=start,
                    max_frames=FRAMES, policy_seed=POLICY_SEED,
                    normalization_state=normalization, frame_observer=observer,
                )
                if (rollout.normalization_state != normalization
                        or len(observer.frames) != FRAMES
                        or not math.isclose(
                            math.fsum(f["risk_sum"] for f in observer.frames),
                            rollout.report.conditional_risk_sum, rel_tol=1e-12, abs_tol=1e-12)):
                    raise ValueError("final observer/rollout mismatch")
                window = {
                    "manifest_sha256": digest, "policy": entry["name"],
                    "trace_id": source.trace_id, "start": start, "frames": observer.frames,
                    "matched_tape_fingerprint": rollout.report.matched_tape_fingerprint,
                    "own_sequential_feedback": True,
                    "action_map": {label: dict(c) for label, c in observer.action_map.items()},
                }
                atomic_json(path, window)
            frames = window["frames"]
            if (window["manifest_sha256"] != digest or window["policy"] != entry["name"]
                    or window["trace_id"] != source.trace_id or window["start"] != start
                    or [f["frame_index"] for f in frames] != list(range(start, start + FRAMES))
                    or any(sum(f["action_counts"].values()) != f["packets"] for f in frames)
                    or any(not math.isclose(math.fsum(f["action_risk_sum"].values()),
                                            f["risk_sum"], rel_tol=1e-12, abs_tol=1e-12)
                           for f in frames)):
                raise ValueError(f"test window identity/coverage changed: {entry['name']} {key}")
            windows.append(window)
    return windows


def _policy_result(entry: dict[str, Any], windows: list[dict[str, Any]],
                   digest: str) -> dict[str, Any]:
    per_trace: dict[str, dict[str, float]] = {}
    stale: dict[int, Counter[str]] = {d: Counter() for d in DENSITIES}
    risk: dict[int, dict[str, float]] = {d: {} for d in DENSITIES}
    unsafe = Counter()
    maps: dict[int, dict[str, Counter[str]]] = {d: {} for d in DENSITIES}
    for window in windows:
        row = per_trace.setdefault(window["trace_id"], {"risk": 0.0, "packets": 0, "rf": 0,
                                                        "vlc_uses": 0, "misses": 0})
        density = window["frames"][0]["density"]
        for frame in window["frames"]:
            row["risk"] += frame["risk_sum"]
            row["packets"] += frame["packets"]
            row["rf"] += frame["rf_reservations"]
            row["misses"] += frame["misses"]
            row["vlc_uses"] += sum(n for a, n in frame["action_counts"].items()
                                   if a == "VLC" or a.startswith("DUP"))
            stale[density].update(frame["stale_history_action_counts"])
            for action, value in frame["action_risk_sum"].items():
                risk[density][action] = risk[density].get(action, 0.0) + value
            unsafe[density] += frame["vlc_only_optical_risk_above_0p01"]
        for label, cells in window["action_map"].items():
            maps[density].setdefault(label, Counter()).update(cells)
    return {
        "schema": SCHEMA + ".policy", "manifest_sha256": digest, "entry": entry,
        "aggregate": aggregate(windows), "per_trace": per_trace,
        "stale_history_action_counts": {str(d): dict(stale[d]) for d in DENSITIES},
        "action_risk_sum": {str(d): risk[d] for d in DENSITIES},
        "vlc_only_optical_risk_above_0p01": {str(d): unsafe[d] for d in DENSITIES},
        "action_map": {str(d): {a: dict(c) for a, c in maps[d].items()} for d in DENSITIES},
        "action_map_bin_m": MAP_BIN_M, "action_map_extent_m": MAP_EXTENT_M,
        "tapes": {f"{w['trace_id']}--{w['start']}": w["matched_tape_fingerprint"]
                  for w in windows},
    }


def run(root: Path, families: list[str], tag: str, *, authorize_test: bool) -> None:
    """Evaluate every unclaimed policy of the given families; resumable and shareable."""

    if not authorize_test:
        raise ValueError("final test evaluation needs --authorize-test")
    if not (_committed(root, PROTOCOL) and _committed(root, Path("scripts/run_paper_final_test.py"))):
        raise ValueError("protocol and evaluator must be committed before any test outcome")
    torch.set_num_threads(1)
    state_path = root / WATCH / f"test-{tag}" / "state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {"pid": os.getpid(), "running": True, "completed": [],
                             "current": None, "families": families,
                             "started_unix": time.time()}
    atomic_json(state_path, state)
    try:
        output = root / OUTPUT
        (output / "results").mkdir(parents=True, exist_ok=True)
        (output / "locks").mkdir(parents=True, exist_ok=True)
        expected = manifest(root)
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != expected:
                raise ValueError("final test manifest drifted; preserve existing output")
        else:
            atomic_json(manifest_path, expected)
        digest = sha256(manifest_path)
        sources = test_sources(root)
        for family in families:
            for entry in frozen_roster(root, family):
                result_path = output / "results" / f"{entry['name']}.json"
                if result_path.exists():
                    continue
                with (output / "locks" / f"{entry['name']}.lock").open("a+b") as lock:
                    try:
                        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if result_path.exists():
                        continue
                    state.update({"current": entry["name"], "current_started_unix": time.time()})
                    atomic_json(state_path, state)
                    windows = _windows(root, entry, sources, digest)
                    atomic_json(result_path, _policy_result(entry, windows, digest))
                    state["completed"].append(entry["name"])
                    state["current"] = None
                    atomic_json(state_path, state)
                    print(f"test policy complete: {entry['name']}", flush=True)
    except Exception as error:
        state.update({"running": False, "failed": state.get("current") or "setup",
                      "error": repr(error), "finished_unix": time.time()})
        atomic_json(state_path, state)
        raise
    state.update({"running": False, "current": None, "exit_code": 0,
                  "finished_unix": time.time()})
    atomic_json(state_path, state)


# ---------------------------------------------------------------- analysis


def _density(trace_id: str) -> int:
    return int(trace_id.split("-")[1][1:])


def _point(tables: list[dict[str, dict[str, float]]], ids: list[str]) -> tuple[float, float]:
    """Seed-averaged (miss, RF reservations per packet) over the given trace draw."""

    misses, rfs = [], []
    for table in tables:
        packets = sum(table[t]["packets"] for t in ids)
        misses.append(sum(table[t]["risk"] for t in ids) / packets)
        rfs.append(sum(table[t]["rf"] for t in ids) / packets)
    return sum(misses) / len(misses), sum(rfs) / len(rfs)


def _interval(values: list[float]) -> list[float]:
    ordered = sorted(values)
    return [ordered[int(0.025 * len(ordered))], ordered[int(0.975 * len(ordered)) - 1]]


def analyze(root: Path) -> dict[str, Any]:
    output = root / OUTPUT
    digest = sha256(output / "manifest.json")
    entries = [e for family in FAMILIES
               for e in json.loads((output / f"roster-{family}.json").read_text())]
    results = {}
    for entry in entries:
        path = output / "results" / f"{entry['name']}.json"
        if not path.is_file():
            raise ValueError(f"final test incomplete: {entry['name']}")
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["manifest_sha256"] != digest or result["entry"] != entry:
            raise ValueError(f"final test result provenance changed: {entry['name']}")
        results[entry["name"]] = result
    reference_tapes = results[PRIMARY_RULE]["tapes"]
    if len(reference_tapes) != len(trace_ids()) * len(WINDOW_STARTS):
        raise ValueError("reference rule does not cover every test window")
    for name, result in results.items():
        if result["tapes"] != reference_tapes:
            raise ValueError(f"matched random tapes differ: {name}")
    tables = {name: r["per_trace"] for name, r in results.items()}
    ids = {d: [t for t in trace_ids() if _density(t) == d] for d in DENSITIES}

    def row(members: list[str]) -> dict[str, Any]:
        points = {d: _point([tables[m] for m in members], ids[d]) for d in DENSITIES}
        vlc = {d: sum(sum(tables[m][t]["vlc_uses"] for t in ids[d])
                      / sum(tables[m][t]["packets"] for t in ids[d]) for m in members)
               / len(members) for d in DENSITIES}
        per_seed = {m: {"miss": [_point([tables[m]], ids[d])[0] for d in DENSITIES],
                        "rf": [_point([tables[m]], ids[d])[1] for d in DENSITIES]}
                    for m in members}
        return {
            "members": members,
            "miss": [points[d][0] for d in DENSITIES],
            "rf": [points[d][1] for d in DENSITIES],
            "equal_density_rf": sum(points[d][1] for d in DENSITIES) / 3,
            "vlc_uses": [vlc[d] for d in DENSITIES],
            "cost": {f"{p:g}": [points[d][1] + p * vlc[d] for d in DENSITIES]
                     for p in VLC_PRICES},
            "feasible_at_5e3": all(points[d][0] <= BUDGET for d in DENSITIES),
            "feasible_members": sum(
                all(per_seed[m]["miss"][i] <= BUDGET for i in range(3)) for m in members),
            "per_member": per_seed,
        }

    groups: dict[str, list[str]] = {}
    for entry in entries:
        family = entry["family"]
        if family == "rf":
            groups.setdefault(f"rf-lambda{entry['lambda']}", []).append(entry["name"])
        elif family == "price1":
            groups.setdefault(f"p1-lambda{entry['lambda']}", []).append(entry["name"])
        elif family == "dual":
            groups.setdefault("dual-lambda10", []).append(entry["name"])
        else:
            groups[entry["name"]] = [entry["name"]]
    summary = {label: row(members) for label, members in groups.items()}
    rng = random.Random(BOOTSTRAP_SEED)
    draws = [{d: [rng.choice(ids[d]) for _ in ids[d]] for d in DENSITIES}
             for _ in range(BOOTSTRAP_REPLICATES)]
    reference = [tables[PRIMARY_RULE]]
    for label, members in groups.items():
        member_tables = [tables[m] for m in members]
        excess = {d: [] for d in DENSITIES}
        saved = {d: [] for d in DENSITIES}
        equal_saved, exceed = [], {d: 0 for d in DENSITIES}
        for draw in draws:
            total = 0.0
            for d in DENSITIES:
                own = _point(member_tables, draw[d])
                ref = _point(reference, draw[d])
                excess[d].append(own[0] - ref[0])
                saved[d].append(ref[1] - own[1])
                total += ref[1] - own[1]
                exceed[d] += own[0] > BUDGET
            equal_saved.append(total / 3)
        summary[label]["vs_primary_rule"] = {
            "excess_miss_95": [_interval(excess[d]) for d in DENSITIES],
            "rf_saved_95": [_interval(saved[d]) for d in DENSITIES],
            "equal_density_rf_saved_95": _interval(equal_saved),
            "equal_density_rf_saved": summary[PRIMARY_RULE]["equal_density_rf"]
            - summary[label]["equal_density_rf"],
        }
        summary[label]["p_miss_above_budget"] = [exceed[d] / BOOTSTRAP_REPLICATES
                                                 for d in DENSITIES]
    for label, item in summary.items():
        if label.startswith(("rf-", "p1-", "dual-")):
            verdicts = []
            for i in range(len(DENSITIES)):
                low, high = item["vs_primary_rule"]["rf_saved_95"][i]
                if item["miss"][i] > BUDGET or high < 0:
                    verdicts.append("worse")
                elif low > 0:
                    verdicts.append("better")
                else:
                    verdicts.append("no clear difference")
            item["verdict_vs_primary_rule"] = verdicts
    headline = json.loads((output / "headline.json").read_text(encoding="utf-8"))
    diagnostics = {
        name: {
            "stale_history_share": [
                sum(r["stale_history_action_counts"][str(d)].values())
                / r["aggregate"][str(d)]["packets"] for d in DENSITIES],
            "vlc_only_optical_risk_above_0p01": [r["vlc_only_optical_risk_above_0p01"][str(d)]
                                                 for d in DENSITIES],
            "action_shares": [{a: n / r["aggregate"][str(d)]["packets"]
                               for a, n in r["aggregate"][str(d)]["action_counts"].items()}
                              for d in DENSITIES],
        }
        for name, r in results.items()
    }
    payload = {
        "schema": SCHEMA + ".analysis", "manifest_sha256": digest,
        "primary_rule": PRIMARY_RULE, "headline_lambda": headline["headline_lambda"],
        "groups": summary, "diagnostics": diagnostics,
        "bootstrap": {"replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED,
                      "unit": "whole test trace, stratified by density, paired, seeds averaged"},
        "test_split": "fresh, used once",
    }
    atomic_json(output / "analysis.json", payload)
    for label, item in summary.items():
        print(f"{label:24} miss " + " ".join(f"{m:.5f}" for m in item["miss"])
              + f" | RF {item['equal_density_rf']:.3f} | feasible {item['feasible_at_5e3']}"
              + f" ({item['feasible_members']}/{len(item['members'])})", flush=True)
    return payload


def headline_lambda(root: Path) -> dict[str, Any]:
    """Step 2: pick the headline lambda from development five-seed means, once."""

    rows: dict[int, dict[str, Any]] = {}
    for penalty in rf.LAMBDAS:
        chosen = []
        for seed in rf.SEEDS:
            path = root / rf.DEVELOPMENT / f"result-lambda{penalty}-seed{seed}.json"
            result = json.loads(path.read_text(encoding="utf-8"))
            chosen.append(v1._row(result["results"][result["selection"]["selected"]]))
        miss = [sum(r["miss"][i] for r in chosen) / len(chosen) for i in range(3)]
        rows[penalty] = {
            "miss": miss,
            "equal_density_rf": sum(r["equal_density_rf"] for r in chosen) / len(chosen),
            "feasible": all(m <= BUDGET for m in miss),
            "max_relative_excess": max(m / BUDGET - 1 for m in miss),
        }
    feasible = [p for p, r in rows.items() if r["feasible"]]
    choice = (min(feasible, key=lambda p: (rows[p]["equal_density_rf"], max(rows[p]["miss"])))
              if feasible else min(rows, key=lambda p: rows[p]["max_relative_excess"]))
    payload = {"headline_lambda": choice,
               "development_means": {str(p): r for p, r in rows.items()},
               "rule": "feasible five-seed development mean with fewest equal-density RF",
               "test_outcomes_read": False}
    path = root / OUTPUT / "headline.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != payload:
            raise ValueError("headline lambda drifted")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(path, payload)
    return payload


def status(root: Path) -> dict[str, Any]:
    output = root / OUTPUT
    done = sorted(p.stem for p in (output / "results").glob("*.json")) if (
        output / "results").exists() else []
    windows = {p.name: len(list(p.glob("*.json"))) for p in sorted((output / "windows").glob("*"))
               } if (output / "windows").exists() else {}
    return {"completed_policies": len(done), "windows_per_policy": windows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("roster", "preflight", "run", "headline", "analyze",
                                            "status"))
    parser.add_argument("--families", default=",".join(FAMILIES))
    parser.add_argument("--tag", default="worker")
    parser.add_argument("--authorize-test", action="store_true")
    args = parser.parse_args()
    families = [f for f in args.families.split(",") if f]
    if any(f not in FAMILIES for f in families):
        parser.error(f"families must be among {FAMILIES}")
    if args.command == "roster":
        print(json.dumps({f: resolve_family(ROOT, f) for f in families}, indent=2,
                         sort_keys=True, default=str))
    elif args.command == "preflight":
        sources = test_sources(ROOT)
        print(json.dumps({"traces": len(sources), "manifest": manifest(ROOT),
                          "protocol_committed": _committed(ROOT, PROTOCOL)}, indent=2))
    elif args.command == "run":
        run(ROOT, families, args.tag, authorize_test=args.authorize_test)
    elif args.command == "headline":
        print(json.dumps(headline_lambda(ROOT), indent=2))
    elif args.command == "analyze":
        analyze(ROOT)
    else:
        print(json.dumps(status(ROOT), indent=2))


if __name__ == "__main__":
    main()
