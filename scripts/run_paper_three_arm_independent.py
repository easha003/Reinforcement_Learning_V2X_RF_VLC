#!/usr/bin/env python3
"""Frozen one-time test evaluator; preflight reads metadata, never outcomes.

`preflight` is read-only. `prepare-traces` generates only the preregistered new
mobility traces. `run` needs an explicit flag and is not invoked automatically.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import yaml
from paper_geometry_heuristic import policy_from_declaration
from run_causal_teacher_t3 import FrozenPPOPolicy, ScreenObserver, aggregate, sha256
from run_paper_causal_frontier import candidate_specs, load_inputs, policy_for
from run_paper_three_arm_training import campaign_config
from verify_paper_three_arm_test_freeze import DECLARATION, verify

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json
from hybrid_v2x_rl.agents.checkpointing import restore_training_checkpoint
from hybrid_v2x_rl.agents.optimistic_vlc_ppo import load_profile
from hybrid_v2x_rl.artifacts.store import verify_artifact
from hybrid_v2x_rl.config.hashing import scope_hash
from hybrid_v2x_rl.core.policy_actions import PolicyAction
from hybrid_v2x_rl.core.randomness import derive_seed
from hybrid_v2x_rl.mean_field.deterministic_rollout import run_policy_rollout_with_state
from hybrid_v2x_rl.mean_field.frames import FrameTraceSource
from hybrid_v2x_rl.mean_field.normalization import ObservationNormalizer
from hybrid_v2x_rl.mobility.pipeline import GridTracePipeline, TraceCampaignPlan

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("artifacts/evaluations/paper_three_arm_independent_v1")
SCRIPT_DEPENDENCIES = (
    "scripts/run_paper_three_arm_independent.py",
    "scripts/analyze_paper_three_arm_independent.py",
    "scripts/run_paper_three_arm_development.py",
    "scripts/analyze_paper_three_arm_development.py",
    "scripts/run_paper_three_arm_training.py",
    "scripts/verify_paper_three_arm_test_freeze.py",
    "scripts/run_causal_teacher_t3.py",
    "scripts/run_causal_teacher_pilot.py",
    "scripts/run_paper_causal_frontier.py",
    "scripts/run_causal_reliability_gate.py",
    "scripts/causal_risk_models.py",
)


def code_fingerprint(root: Path) -> str:
    """Bind policy/environment code and configuration, excluding this declaration."""
    source = root / "src/hybrid_v2x_rl"
    files = sorted(source.rglob("*.py"))
    files.extend(root / name for name in SCRIPT_DEPENDENCIES)
    files.extend(
        path
        for path in sorted((root / "configs").rglob("*"))
        if path.is_file() and path != root / DECLARATION
    )
    files.append(root / "docs/PAPER_THREE_ARM_PROTOCOL.md")
    checksums = {str(path.relative_to(root)): sha256(path) for path in files}
    payload = json.dumps(checksums, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def trace_path(root: Path, spec: dict[str, Any], density: int, replicate: int) -> Path:
    trace_id = f"synthetic-d{density}-test-{replicate:03d}"
    if replicate in spec["existing_replicates"]:
        return Path(spec["existing_trace_root"]) / trace_id
    if replicate in spec["new_replicates"]:
        return root / str(spec["new_trace_root"]) / trace_id
    raise ValueError("trace replicate outside preregistered roster")


def inspect_trace_metadata(
    path: Path,
    *,
    trace_id: str,
    mobility_scope: str,
    root_seed: int,
    new_code_version: str | None,
) -> dict[str, Any]:
    """Read only manifest and archived config; never mobility rows or outcomes."""
    manifest_path = path / "manifest.json"
    config_path = path / "resolved_config.yaml"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    archived = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    expected_seed = derive_seed(root_seed, "mobility", trace_id=trace_id) % (2**63)
    if (
        manifest["artifact_id"] != trace_id
        or manifest["artifact_type"] != "mobility_trace"
        or scope_hash(archived, "mobility_trace") != mobility_scope
        or manifest["random_seeds"]["mobility"] != expected_seed
        or (new_code_version is not None and manifest["code_version"] != new_code_version)
    ):
        raise ValueError(f"test mobility metadata incompatible: {trace_id}")
    source = FrameTraceSource.discover(path, expected_split="test")
    if source.trace_id != trace_id:
        raise ValueError("test trace identity changed")
    return {
        "trace_id": trace_id,
        "manifest_sha256": sha256(manifest_path),
        "mobility_seed": expected_seed,
        "code_version": manifest["code_version"],
    }


def preflight(root: Path = ROOT, *, require_complete: bool = False) -> dict[str, Any]:
    """Verify frozen development evidence and test *metadata* only."""
    frozen = verify(root)
    spec = json.loads((root / DECLARATION).read_text(encoding="utf-8"))
    if spec.get("execution_code_sha256") != code_fingerprint(root):
        raise ValueError("test evaluation implementation drifted after freeze")
    base = load_profile(root, profile="primary-serial-v1")
    mobility_scope = scope_hash(base, "mobility_trace")
    found: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    seeds: set[int] = set()
    for density in spec["densities"]:
        for replicate in spec["replicates_per_density"]:
            trace_id = f"synthetic-d{density}-test-{replicate:03d}"
            path = trace_path(root, spec, density, replicate)
            if not path.exists():
                if replicate in spec["existing_replicates"]:
                    raise ValueError(f"existing preregistered test trace missing: {trace_id}")
                missing.append(trace_id)
                continue
            item = inspect_trace_metadata(
                path,
                trace_id=trace_id,
                mobility_scope=mobility_scope,
                root_seed=base.training.root_seed,
                new_code_version=(
                    spec["new_trace_code_version"] if replicate in spec["new_replicates"] else None
                ),
            )
            if item["mobility_seed"] in seeds:
                raise ValueError("two test identities have the same mobility seed")
            seeds.add(item["mobility_seed"])
            found[trace_id] = item
    if require_complete and missing:
        raise ValueError(f"{len(missing)} preregistered test mobility traces are missing")
    outcome_windows_exist = any((root / OUTPUT / "windows").glob("*/*.json"))
    return {
        **frozen,
        "mobility_replay_scope_sha256": mobility_scope,
        "found_trace_metadata": found,
        "missing_trace_ids": missing,
        "test_outcomes_opened": outcome_windows_exist or (root / OUTPUT / "result.json").exists(),
    }


def prepare_traces(root: Path = ROOT, *, authorize_generation: bool = False) -> dict[str, Any]:
    """Generate only the frozen new mobility IDs; no policy/outcome evaluation."""
    if not authorize_generation:
        raise ValueError("new test mobility generation needs --authorize-generation")
    if (root / OUTPUT / "manifest.json").exists():
        raise ValueError("test evaluation has already started; do not regenerate its inputs")
    checked = preflight(root)
    if not checked["missing_trace_ids"]:
        return checked
    spec = json.loads((root / DECLARATION).read_text(encoding="utf-8"))
    base = load_profile(root, profile="primary-serial-v1")
    test_ids = tuple(
        f"synthetic-d{density}-test-{replicate:03d}"
        for density in spec["densities"]
        for replicate in spec["replicates_per_density"]
    )
    splits = base.environment.splits.model_copy(update={"test": test_ids})
    config = base.model_copy(
        update={"environment": base.environment.model_copy(update={"splits": splits})}
    )
    if scope_hash(config, "mobility_trace") != checked["mobility_replay_scope_sha256"]:
        raise ValueError("extending the trace roster changed the mobility physics")
    plan = TraceCampaignPlan(
        root / OUTPUT / "fresh",
        code_version=spec["new_trace_code_version"],
        validation_sample_period_s=1.0,
    )
    generator = GridTracePipeline(config, plan)
    for density in spec["densities"]:
        for replicate in spec["new_replicates"]:
            trace_id = f"synthetic-d{density}-test-{replicate:03d}"
            if trace_id not in checked["missing_trace_ids"]:
                continue
            if shutil.disk_usage(root).free < 15 * 1024**3:
                raise ValueError("fewer than 15 GiB free before test mobility generation")
            path = trace_path(root, spec, density, replicate)
            if path.exists():
                raise ValueError(f"unrecorded test mobility trace exists: {trace_id}")
            generated = generator.run_density(density, split="test", replicate=replicate)
            if not generated.passed:
                raise ValueError(f"new test mobility validation failed: {trace_id}")
            print(f"generated mobility only: {trace_id}", flush=True)
    return preflight(root, require_complete=True)


@dataclass
class IndependentObserver(ScreenObserver):
    """Development metrics plus density-20 optical-history diagnostics."""

    frames: list[dict[str, Any]] = field(default_factory=list)

    def observe_frame(
        self,
        *,
        decision: Any,
        actions: Any,
        outcomes: Any,
        boundary: Any,
        final_observation: Any,
    ) -> None:
        super().observe_frame(
            decision=decision,
            actions=actions,
            outcomes=outcomes,
            boundary=boundary,
            final_observation=final_observation,
        )
        rows = decision.actor_frame.rows
        packets = outcomes.pair_outcomes
        if len(rows) != len(actions) or len(actions) != len(packets):
            raise ValueError("test observer pair alignment changed")
        age_index = decision.columns.index("vlc_quality_age")
        stale: Counter[str] = Counter()
        action_risk: dict[str, float] = {}
        for row, action, packet in zip(rows, actions, packets, strict=True):
            if row.values is None or not 0 <= row.values[age_index] <= 0.25:
                stale[action.label] += 1
            action_risk[action.label] = (
                action_risk.get(action.label, 0.0) + packet.conditional_miss_probability
            )
        self.frames[-1]["stale_history_action_counts"] = dict(stale)
        self.frames[-1]["action_risk_sum"] = action_risk
        self.frames[-1]["vlc_only_optical_risk_above_0p01"] = sum(
            packet.action == PolicyAction.VLC
            and packet.vlc_miss_probability is not None
            and packet.vlc_miss_probability > 0.01
            for packet in packets
        )


def _check_window(
    window: dict[str, Any],
    *,
    digest: str,
    policy: str,
    source: FrameTraceSource,
    start: int,
    count: int,
) -> None:
    frames = window["frames"]
    if (
        window["manifest_sha256"] != digest
        or window["policy"] != policy
        or window["trace_id"] != source.trace_id
        or window["start"] != start
        or window["own_sequential_feedback"] is not True
        or len(frames) != count
        or [frame["frame_index"] for frame in frames] != list(range(start, start + count))
        or any(
            frame["trace_id"] != source.trace_id or frame["density"] != source.density
            for frame in frames
        )
        or any(sum(frame["action_counts"].values()) != frame["packets"] for frame in frames)
        or any(
            not math.isclose(
                math.fsum(frame["action_risk_sum"].values()),
                frame["risk_sum"],
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
            for frame in frames
        )
    ):
        raise ValueError(
            f"test window identity/coverage changed: {policy} {source.trace_id} {start}"
        )


def _diagnostics(windows: list[dict[str, Any]], density: int) -> dict[str, Any]:
    frames = [
        frame for window in windows for frame in window["frames"] if frame["density"] == density
    ]
    stale: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    risks: dict[str, float] = {}
    for frame in frames:
        stale.update(frame["stale_history_action_counts"])
        counts.update(frame["action_counts"])
        for action, value in frame["action_risk_sum"].items():
            risks[action] = risks.get(action, 0.0) + value
    return {
        "stale_history_packets": sum(stale.values()),
        "stale_history_action_counts": dict(sorted(stale.items())),
        "action_conditional_miss": {
            action: risks[action] / count for action, count in sorted(counts.items()) if count
        },
        "vlc_only_optical_risk_above_0p01": sum(
            frame["vlc_only_optical_risk_above_0p01"] for frame in frames
        ),
    }


def _policies(root: Path, spec: dict[str, Any]) -> list[tuple[str, Any, Any, Any]]:
    causal_settings, selected, _ = load_inputs(root)
    causal_spec = next(
        item for item in candidate_specs(causal_settings) if item["name"] == spec["causal_policy"]
    )
    causal_config = load_profile(root, profile=spec["profile"])
    if spec["heuristic_policy"] != "geometry-vlc-rf2":
        raise ValueError("independent heuristic identity changed")
    policies: list[tuple[str, Any, Any, Any]] = [
        (
            spec["heuristic_policy"],
            policy_from_declaration(root),
            causal_config,
            ObservationNormalizer.from_config(causal_config).freeze(),
        ),
        (
            spec["causal_policy"],
            policy_for(causal_spec, selected, causal_settings),
            causal_config,
            ObservationNormalizer.from_config(causal_config).freeze(),
        )
    ]
    for key, item in sorted(spec["selected_checkpoints"].items()):
        arm, seed_text = key.split("-", 1)
        seed = int(seed_text)
        name = item["policy"]
        iteration = int(name.rsplit("-i", 1)[1])
        checkpoint = (
            root
            / f"artifacts/logs/paper-three-arm-{arm}-seed{seed}/checkpoints/checkpoint-iteration-{iteration:06d}.pt"
        )
        config = campaign_config(root, arm=arm, seed=seed)
        restored = restore_training_checkpoint(
            checkpoint,
            config=config,
            expected_sha256=item["sha256"],
            restore_global_rng=False,
        )
        restored.updater.actor.eval()
        policies.append(
            (
                name,
                FrozenPPOPolicy(restored.updater.actor, name, allowed_split="test"),
                config,
                restored.normalizer.freeze(),
            )
        )
    if len(policies) != 12:
        raise ValueError("test policy roster must contain heuristic, causal, and ten PPO checkpoints")
    return policies


def run(root: Path = ROOT, *, authorize_test: bool = False) -> Path:
    """Execute once/resume only with explicit authorization and a frozen roster."""
    if not authorize_test:
        raise ValueError("independent test execution needs --authorize-test")
    if (root / OUTPUT / "result.json").exists():
        raise ValueError("independent test already completed; never reopen to select a result")
    torch.set_num_threads(1)
    checked = preflight(root, require_complete=True)
    spec = json.loads((root / DECLARATION).read_text(encoding="utf-8"))
    output = root / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        sources = [
            FrameTraceSource.discover(
                trace_path(root, spec, density, replicate), expected_split="test"
            )
            for density in spec["densities"]
            for replicate in spec["replicates_per_density"]
        ]
        for source in sources:
            verify_artifact(
                source.path,
                expected_artifact_type="mobility_trace",
                expected_artifact_id=source.trace_id,
            )
        manifest = {
            "schema": "hybrid-rf-vlc-rl.paper-four-controller-independent-evaluation.v1",
            "preregistration_sha256": checked["preregistration_sha256"],
            "execution_code_sha256": spec["execution_code_sha256"],
            "trace_manifest_sha256": {
                name: item["manifest_sha256"]
                for name, item in checked["found_trace_metadata"].items()
            },
            "selected_checkpoints": spec["selected_checkpoints"],
            "heuristic_policy": spec["heuristic_policy"],
            "heuristic_declaration_sha256": spec["heuristic_declaration_sha256"],
            "heuristic_implementation_sha256": spec["heuristic_implementation_sha256"],
            "heuristic_development_manifest_sha256": spec["heuristic_development_manifest_sha256"],
            "heuristic_development_result_sha256": spec["heuristic_development_result_sha256"],
            "heuristic_development_analysis_sha256": spec["heuristic_development_analysis_sha256"],
            "causal_estimator_sha256": spec["causal_estimator_sha256"],
            "window_starts": spec["window_starts"],
            "frames_per_window": spec["frames_per_window"],
            "evaluation_policy_seed": spec["evaluation_policy_seed"],
            "test_best_selection_forbidden": True,
        }
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("one-time test manifest drifted; preserve existing output")
        else:
            atomic_json(manifest_path, manifest)
        digest = sha256(manifest_path)
        policies = _policies(root, spec)
        all_results: dict[str, dict[int, dict[str, Any]]] = {}
        density20: dict[str, dict[str, Any]] = {}
        tapes: dict[str, str] = {}
        total_windows = len(policies) * len(sources) * len(spec["window_starts"])
        completed_windows = 0
        for name, policy, config, normalization in policies:
            windows: list[dict[str, Any]] = []
            for source in sources:
                for start in spec["window_starts"]:
                    key = f"{source.trace_id}--{start}"
                    path = output / "windows" / name / f"{key}.json"
                    if path.exists():
                        window = json.loads(path.read_text(encoding="utf-8"))
                    else:
                        observer = IndependentObserver()
                        rollout = run_policy_rollout_with_state(
                            config,
                            source,
                            policy=policy,
                            start_frame_index=start,
                            max_frames=spec["frames_per_window"],
                            policy_seed=spec["evaluation_policy_seed"],
                            normalization_state=normalization,
                            frame_observer=observer,
                        )
                        if (
                            rollout.normalization_state != normalization
                            or len(observer.frames) != spec["frames_per_window"]
                            or not math.isclose(
                                math.fsum(frame["risk_sum"] for frame in observer.frames),
                                rollout.report.conditional_risk_sum,
                                rel_tol=1e-12,
                                abs_tol=1e-12,
                            )
                        ):
                            raise ValueError("test observer/rollout mismatch")
                        window = {
                            "manifest_sha256": digest,
                            "policy": name,
                            "trace_id": source.trace_id,
                            "start": start,
                            "frames": observer.frames,
                            "matched_tape_fingerprint": rollout.report.matched_tape_fingerprint,
                            "own_sequential_feedback": True,
                        }
                        atomic_json(path, window)
                    _check_window(
                        window,
                        digest=digest,
                        policy=name,
                        source=source,
                        start=start,
                        count=spec["frames_per_window"],
                    )
                    tape = window["matched_tape_fingerprint"]
                    if key in tapes and tapes[key] != tape:
                        raise ValueError(f"matched test random tapes differ: {key}")
                    tapes[key] = tape
                    windows.append(window)
                    completed_windows += 1
                    atomic_json(
                        output / "progress.json",
                        {
                            "completed_windows": completed_windows,
                            "total_windows": total_windows,
                            "current_policy": name,
                            "test_outcomes_opened": True,
                        },
                    )
                    print(
                        f"test window {completed_windows}/{total_windows}: {name} {key}", flush=True
                    )
            all_results[name] = aggregate(windows)
            density20[name] = _diagnostics(windows, 20)
        atomic_json(
            output / "result.json",
            {
                "schema": manifest["schema"],
                "manifest_sha256": digest,
                "results": all_results,
                "density20_diagnostics": density20,
                "test_outcomes_opened": True,
                "checkpoint_selection_on_test": False,
            },
        )
        return output / "result.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("preflight", help="metadata-only; missing new traces are listed")
    generate = sub.add_parser("prepare-traces", help="generate only new mobility traces")
    generate.add_argument("--authorize-generation", action="store_true")
    evaluate = sub.add_parser("run", help="open independent outcomes exactly once/resumably")
    evaluate.add_argument("--authorize-test", action="store_true")
    args = parser.parse_args()
    root = args.project_root.expanduser().resolve(strict=True)
    if args.command == "preflight":
        print(json.dumps(preflight(root), indent=2, sort_keys=True))
    elif args.command == "prepare-traces":
        print(
            json.dumps(
                prepare_traces(root, authorize_generation=args.authorize_generation),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "run":
        print(run(root, authorize_test=args.authorize_test))


if __name__ == "__main__":
    main()
