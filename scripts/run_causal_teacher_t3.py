#!/usr/bin/env python3
"""Matched, development-only screen of the completed causal-teacher PPO pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from causal_risk_models import RiskModel
from run_causal_reliability_gate import CausalController, action_named
from run_causal_teacher_pilot import pilot_config, train_sources

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json
from hybrid_v2x_rl.agents.causal_teacher import (
    OpticalImitationPolicy,
    collect_fixed_dup4_teacher_samples,
    fit_optical_imitation,
    imitation_artifact_payload,
    restore_imitation_artifact,
)
from hybrid_v2x_rl.agents.checkpointing import restore_training_checkpoint
from hybrid_v2x_rl.agents.masked_categorical import MaskedCategorical, SharedCategoricalActor
from hybrid_v2x_rl.core.enums import FailureCause
from hybrid_v2x_rl.core.policy_actions import PolicyAction, action_resources
from hybrid_v2x_rl.mean_field.baselines import FixedActionBaseline
from hybrid_v2x_rl.mean_field.deterministic_rollout import run_policy_rollout_with_state
from hybrid_v2x_rl.mean_field.frames import FrameTraceSource
from hybrid_v2x_rl.mean_field.normalization import (
    ObservationNormalizationState,
    ObservationNormalizer,
)
from hybrid_v2x_rl.mean_field.policy_interface import (
    OracleChannelTruth,
    PolicyProposal,
    PopulationPolicyFrame,
)

ROOT = Path(__file__).resolve().parents[1]
DECLARATION = Path("configs/evaluation/causal_teacher_t3.json")
PROTOCOL = Path("docs/CAUSAL_TEACHER_PPO_PROTOCOL.md")
PILOT = Path("artifacts/evaluations/causal_teacher_pilot/pilot.json")
SELECTED = Path("artifacts/evaluations/causal_reliability_gate/selected-controller.json")
OUTPUT = Path("artifacts/evaluations/causal_teacher_t3")
EXPECTED_SELECTED_SHA256 = "cf9a66913401cdc810efbac2015473203478d57493e5a72684dda3d037617ada"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def settings(root: Path) -> dict[str, Any]:
    value: dict[str, Any] = json.loads((root / DECLARATION).read_text(encoding="utf-8"))
    expected = {
        "schema": "hybrid-rf-vlc-rl.causal-teacher-t3.v1",
        "profile": "primary-serial-v1",
        "densities": [10, 20, 30],
        "development_replicates": [0, 101, 102, 103],
        "window_starts": [0, 4492, 8984],
        "frames_per_window": 8,
        "imitation_train_starts": [0, 4492, 8984],
        "imitation_train_frames": 8,
        "imitation_seed": 1001,
        "imitation_epochs": 40,
        "imitation_batch_size": 1024,
        "imitation_learning_rate": 0.001,
        "bootstrap_replicates": 2000,
        "bootstrap_seed": 20261019,
        "minimum_causal_improvement": 0.1,
        "maximum_density_regression": 0.1,
        "maximum_resource_increase": 0.05,
        "test_split_authorized": False,
        "fresh_confirmation_authorized": False,
        "automatic_full_training_authorized": False,
    }
    if value != expected:
        raise ValueError("T3 declaration differs from the frozen development screen")
    return value


def development_sources(
    trace_root: Path, historical_root: Path, declaration: dict[str, Any]
) -> tuple[FrameTraceSource, ...]:
    sources = []
    for density in declaration["densities"]:
        for replicate in declaration["development_replicates"]:
            trace_id = f"synthetic-d{density}-validation-{replicate:03d}"
            parent = trace_root if replicate == 0 else historical_root
            source = FrameTraceSource.discover(parent / trace_id, expected_split="validation")
            if (
                source.trace_id != trace_id
                or source.density != density
                or source.replicate != replicate
            ):
                raise ValueError("T3 development trace identity changed")
            sources.append(source)
    return tuple(sources)


def checkpoint_roster(root: Path) -> dict[str, tuple[Path, str]]:
    pilot = json.loads((root / PILOT).read_text(encoding="utf-8"))
    if pilot.get("scope") != "bounded 300k pilot" or set(pilot.get("pilot", {})) != {
        "guided",
        "unguided",
    }:
        raise ValueError("both completed bounded pilot arms are required")
    roster: dict[str, tuple[Path, str]] = {}
    for arm in ("guided", "unguided"):
        directory = root / f"artifacts/logs/causal-teacher-ppo-pilot-{arm}-seed1001"
        reports = sorted((directory / "iterations").glob("iteration-*.json"))
        if len(reports) != 9:
            raise ValueError("T3 requires all nine pilot checkpoints per arm")
        for index, report_path in enumerate(reports, start=1):
            report = json.loads(report_path.read_text(encoding="utf-8"))
            checkpoint = directory / "checkpoints" / f"checkpoint-iteration-{index:06d}.pt"
            recorded = report["checkpoint"]
            if (
                Path(recorded["path"]).resolve() != checkpoint.resolve()
                or sha256(checkpoint) != recorded["sha256"]
            ):
                raise ValueError("pilot checkpoint provenance mismatch")
            roster[f"{arm}-{index:03d}"] = (checkpoint, recorded["sha256"])
        if pilot["pilot"][arm]["checkpoint_sha256"] != roster[f"{arm}-009"][1]:
            raise ValueError("final pilot checkpoint differs from completion record")
    return roster


@dataclass(slots=True)
class FrozenPPOPolicy:
    actor: SharedCategoricalActor
    name: str
    allowed_split: Literal["validation", "test"] = "validation"
    requires_oracle_truth: bool = False

    def __post_init__(self) -> None:
        if self.allowed_split not in ("validation", "test"):
            raise ValueError("frozen PPO accepts only validation or test evaluation splits")

    def select_actions(
        self, decision: PopulationPolicyFrame, *, channel_truth: OracleChannelTruth | None
    ) -> tuple[PolicyProposal, ...]:
        if channel_truth is not None or decision.frame.split != self.allowed_split:
            raise ValueError(
                f"frozen PPO evaluation accepts causal {self.allowed_split} decisions only"
            )
        usable = [index for index, row in enumerate(decision.actor_frame.rows) if row.usable]
        proposals: list[PolicyProposal] = [None] * decision.population_size
        if usable:
            observations = torch.as_tensor(
                decision.observation.actor_observations[usable], dtype=torch.float32
            )
            masks = torch.as_tensor(decision.observation.action_masks[usable], dtype=torch.bool)
            with torch.inference_mode():
                actions = (
                    MaskedCategorical(self.actor(observations), masks)
                    .select(deterministic=True)
                    .actions
                )
            for row_index, action in zip(usable, actions.tolist(), strict=True):
                proposals[row_index] = PolicyAction(int(action))
        return tuple(proposals)


@dataclass(slots=True)
class ScreenObserver:
    frames: list[dict[str, Any]] = field(default_factory=list)

    def observe_frame(
        self, *, decision: Any, actions: Any, outcomes: Any, boundary: Any, final_observation: Any
    ) -> None:
        packets = outcomes.pair_outcomes
        counts = Counter(action.label for action in actions)
        self.frames.append(
            {
                "trace_id": decision.frame.trace_id,
                "frame_index": decision.frame.index,
                "density": decision.frame.density,
                "packets": len(packets),
                "risk_sum": math.fsum(packet.conditional_miss_probability for packet in packets),
                "misses": sum(packet.sampled_miss_cost for packet in packets),
                "cost_sum": -math.fsum(packet.reward for packet in packets),
                "rf_reservations": sum(
                    action_resources(action).reserved_rf_attempts for action in actions
                ),
                "action_counts": dict(counts),
                "optical_service_denied": sum(
                    packet.vlc_result is not None
                    and packet.vlc_result.failure_cause == FailureCause.DECODING_LATE
                    for packet in packets
                ),
            }
        )


def aggregate(windows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    rows = [frame for window in windows for frame in window["frames"]]
    result: dict[int, dict[str, Any]] = {}
    for density in (10, 20, 30):
        frames = [frame for frame in rows if frame["density"] == density]
        packets = sum(frame["packets"] for frame in frames)
        if not frames or packets <= 0:
            raise ValueError("T3 density has no evaluation packets")
        counts: Counter[str] = Counter()
        for frame in frames:
            counts.update(frame["action_counts"])
        if sum(counts.values()) != packets:
            raise ValueError("T3 action counts do not reconcile")
        result[density] = {
            "packets": packets,
            "frames": len(frames),
            "traces": len({frame["trace_id"] for frame in frames}),
            "conditional_miss": math.fsum(frame["risk_sum"] for frame in frames) / packets,
            "sampled_miss": sum(frame["misses"] for frame in frames) / packets,
            "sampled_misses": sum(frame["misses"] for frame in frames),
            "mean_cost": math.fsum(frame["cost_sum"] for frame in frames) / packets,
            "rf_reservations": sum(frame["rf_reservations"] for frame in frames) / packets,
            "vlc_only_fraction": counts["VLC"] / packets,
            "optical_service_denied": sum(frame["optical_service_denied"] for frame in frames),
            "action_counts": dict(sorted(counts.items())),
        }
    return result


def equal_density_miss(result: dict[int, dict[str, Any]]) -> float:
    return math.fsum(result[density]["conditional_miss"] for density in (10, 20, 30)) / 3


def screen(
    results: dict[str, dict[int, dict[str, Any]]], declaration: dict[str, Any]
) -> dict[str, Any]:
    guided = sorted(name for name in results if name.startswith("guided-"))
    unguided = sorted(name for name in results if name.startswith("unguided-"))
    if (
        len(guided) != 9
        or len(unguided) != 9
        or not {"imitation", "causal", "fixed-dup4"} <= set(results)
    ):
        raise ValueError("T3 comparison roster is incomplete")
    strongest_unguided = min(unguided, key=lambda name: (equal_density_miss(results[name]), name))
    causal = results["causal"]
    eligible: list[str] = []
    checks: dict[str, dict[str, bool]] = {}
    for name in guided:
        candidate = results[name]
        mean = equal_density_miss(candidate)
        checks[name] = {
            "below_best_unguided": mean < equal_density_miss(results[strongest_unguided]),
            "below_imitation": mean < equal_density_miss(results["imitation"]),
            "causal_improvement_10pct": mean
            <= (1 - declaration["minimum_causal_improvement"]) * equal_density_miss(causal),
            "no_density_regression_over_10pct": all(
                candidate[d]["conditional_miss"]
                <= (1 + declaration["maximum_density_regression"]) * causal[d]["conditional_miss"]
                for d in (10, 20, 30)
            ),
            "rf_reservations_within_5pct": all(
                candidate[d]["rf_reservations"]
                <= (1 + declaration["maximum_resource_increase"]) * causal[d]["rf_reservations"]
                for d in (10, 20, 30)
            ),
            "activation_cost_within_5pct": all(
                candidate[d]["mean_cost"]
                <= (1 + declaration["maximum_resource_increase"]) * causal[d]["mean_cost"]
                for d in (10, 20, 30)
            ),
        }
        if all(checks[name].values()):
            eligible.append(name)
    selected = (
        min(eligible, key=lambda name: (equal_density_miss(results[name]), name))
        if eligible
        else None
    )
    descriptive_best = min(guided, key=lambda name: (equal_density_miss(results[name]), name))
    return {
        "verdict": "PROCEED_TO_T4" if selected else "STOP_AFTER_T3",
        "selected_guided_checkpoint": selected,
        "descriptive_best_guided_checkpoint": descriptive_best,
        "strongest_unguided_checkpoint": strongest_unguided,
        "checks_by_guided_checkpoint": checks,
        "equal_density_miss": {name: equal_density_miss(value) for name, value in results.items()},
        "fresh_confirmation_authorized": bool(selected),
        "automatic_full_training_authorized": False,
        "test_split_opened": False,
    }


def paired_trace_bootstrap(
    left: list[dict[str, Any]], right: list[dict[str, Any]], *, replicates: int, seed: int
) -> dict[int, dict[str, float]]:
    """Resample entire paired mobility traces, never individual packets."""
    rng = np.random.default_rng(seed)
    out: dict[int, dict[str, float]] = {}
    for density in (10, 20, 30):

        def trace_totals(
            windows: list[dict[str, Any]], density: int
        ) -> dict[str, tuple[float, int]]:
            frames = [
                frame
                for window in windows
                for frame in window["frames"]
                if frame["density"] == density
            ]
            ids = sorted({frame["trace_id"] for frame in frames})
            return {
                trace_id: (
                    math.fsum(
                        frame["risk_sum"] for frame in frames if frame["trace_id"] == trace_id
                    ),
                    sum(frame["packets"] for frame in frames if frame["trace_id"] == trace_id),
                )
                for trace_id in ids
            }

        a, b = trace_totals(left, density), trace_totals(right, density)
        if set(a) != set(b) or len(a) != 4 or any(a[key][1] != b[key][1] for key in a):
            raise ValueError("paired T3 traces or packet counts differ")
        traces = sorted(a)
        indices = rng.integers(0, len(traces), size=(replicates, len(traces)))
        a_risk = np.asarray([a[key][0] for key in traces])[indices].sum(axis=1)
        b_risk = np.asarray([b[key][0] for key in traces])[indices].sum(axis=1)
        n = np.asarray([a[key][1] for key in traces])[indices].sum(axis=1)
        difference = (a_risk - b_risk) / n
        out[density] = {
            "point_difference": (
                sum(item[0] for item in a.values()) - sum(item[0] for item in b.values())
            )
            / sum(item[1] for item in a.values()),
            "lower95": float(np.quantile(difference, 0.025)),
            "upper95": float(np.quantile(difference, 0.975)),
        }
    return out


def frozen_imitation(
    root: Path, trace_root: Path, declaration: dict[str, Any], manifest: dict[str, Any]
) -> tuple[OpticalImitationPolicy, ObservationNormalizationState]:
    config = pilot_config(root, guided=True)
    destination = root / OUTPUT / "imitation.json"
    hashes = {
        source.trace_id: sha256(source.path / "manifest.json")
        for source in train_sources(trace_root)
    }
    protocol_hash = sha256(root / PROTOCOL)
    if destination.exists():
        payload = json.loads(destination.read_text(encoding="utf-8"))
        network, state = restore_imitation_artifact(
            payload, config=config, train_trace_hashes=hashes, protocol_sha256=protocol_hash
        )
        if manifest["imitation_training"] != {
            "starts": declaration["imitation_train_starts"],
            "frames": declaration["imitation_train_frames"],
            "seed": declaration["imitation_seed"],
            "epochs": declaration["imitation_epochs"],
            "batch_size": declaration["imitation_batch_size"],
            "learning_rate": declaration["imitation_learning_rate"],
        }:
            raise ValueError("imitation training declaration changed")
        return OpticalImitationPolicy(network), state
    state = ObservationNormalizer.from_config(config).snapshot()
    fixed = FixedActionBaseline(PolicyAction.DUP_4, "imitation-normalizer-fixed-dup4")
    sources = train_sources(trace_root)
    for source in sources:
        for start in declaration["imitation_train_starts"]:
            rollout = run_policy_rollout_with_state(
                config,
                source,
                policy=fixed,
                start_frame_index=start,
                max_frames=declaration["imitation_train_frames"],
                policy_seed=1001,
                normalization_state=state,
            )
            state = rollout.normalization_state
    state = ObservationNormalizer.from_state_dict(config, state.as_dict()).freeze()
    samples = tuple(
        sample
        for source in sources
        for start in declaration["imitation_train_starts"]
        for sample in collect_fixed_dup4_teacher_samples(
            config=config,
            source=source,
            normalization_state=state,
            start_frame_index=start,
            max_frames=declaration["imitation_train_frames"],
            policy_seed=1001,
        )
    )
    network = fit_optical_imitation(
        samples,
        seed=declaration["imitation_seed"],
        epochs=declaration["imitation_epochs"],
        batch_size=declaration["imitation_batch_size"],
        learning_rate=declaration["imitation_learning_rate"],
    )
    payload = imitation_artifact_payload(
        network,
        config=config,
        normalization_state=state,
        train_trace_hashes=hashes,
        protocol_sha256=protocol_hash,
    )
    atomic_json(destination, payload)
    return OpticalImitationPolicy(network), state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trace-root", type=Path, required=True, help="existing train and validation-000 traces"
    )
    parser.add_argument(
        "--historical-root",
        type=Path,
        required=True,
        help="previously examined validation-101..103 traces",
    )
    args = parser.parse_args()
    root = ROOT
    torch.set_num_threads(1)
    declaration = settings(root)
    if sha256(root / SELECTED) != EXPECTED_SELECTED_SHA256:
        raise ValueError("frozen causal comparator artifact changed")
    trace_root = args.trace_root.resolve(strict=True)
    historical_root = args.historical_root.resolve(strict=True)
    train = train_sources(trace_root)
    development = development_sources(trace_root, historical_root, declaration)
    roster = checkpoint_roster(root)
    imitation_training = {
        "starts": declaration["imitation_train_starts"],
        "frames": declaration["imitation_train_frames"],
        "seed": declaration["imitation_seed"],
        "epochs": declaration["imitation_epochs"],
        "batch_size": declaration["imitation_batch_size"],
        "learning_rate": declaration["imitation_learning_rate"],
    }
    manifest = {
        "schema": declaration["schema"],
        "declaration_sha256": sha256(root / DECLARATION),
        "protocol_sha256": sha256(root / PROTOCOL),
        "script_sha256": sha256(Path(__file__)),
        "pilot_sha256": sha256(root / PILOT),
        "causal_controller_sha256": sha256(root / SELECTED),
        "trace_root": str(trace_root),
        "historical_root": str(historical_root),
        "train_trace_hashes": {
            source.trace_id: sha256(source.path / "manifest.json") for source in train
        },
        "development_trace_hashes": {
            source.trace_id: sha256(source.path / "manifest.json") for source in development
        },
        "checkpoints": {name: digest for name, (_, digest) in roster.items()},
        "imitation_training": imitation_training,
        "test_split_opened": False,
        "fresh_confirmation_generated": False,
    }
    output = root / OUTPUT
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("T3 provenance changed; preserve the prior screen")
    else:
        atomic_json(manifest_path, manifest)
    imitation, imitation_state = frozen_imitation(root, trace_root, declaration, manifest)
    selected = json.loads((root / SELECTED).read_text(encoding="utf-8"))["selected"]
    causal = CausalController(
        RiskModel.from_dict(selected["model"]),
        selected["calibrated"],
        selected["threshold"],
        action_named(selected["backup"]),
        0.25,
        name="frozen-causal-controller",
    )
    fixed = FixedActionBaseline(PolicyAction.DUP_4, "fixed-dup4")
    policies: list[tuple[str, Any, Any, ObservationNormalizationState]] = []
    for name, (checkpoint, digest) in roster.items():
        config = pilot_config(root, guided=name.startswith("guided-"))
        restored = restore_training_checkpoint(
            checkpoint, config=config, expected_sha256=digest, restore_global_rng=False
        )
        restored.updater.actor.eval()
        policies.append(
            (
                name,
                FrozenPPOPolicy(restored.updater.actor, name),
                config,
                restored.normalizer.freeze(),
            )
        )
    baseline_config = pilot_config(root, guided=True)
    blank_normalization = ObservationNormalizer.from_config(baseline_config).freeze()
    policies.extend(
        (
            ("imitation", imitation, baseline_config, imitation_state),
            ("causal", causal, baseline_config, blank_normalization),
            ("fixed-dup4", fixed, baseline_config, blank_normalization),
        )
    )
    all_windows: dict[str, list[dict[str, Any]]] = {}
    all_results: dict[str, dict[int, dict[str, Any]]] = {}
    tape_reference: dict[str, str] = {}
    for name, policy, config, normalization in policies:
        windows = []
        for source in development:
            for start in declaration["window_starts"]:
                key = f"{source.trace_id}--{start}"
                path = output / "windows" / name / f"{key}.json"
                if path.exists():
                    window = json.loads(path.read_text(encoding="utf-8"))
                    if window["manifest_sha256"] != sha256(manifest_path):
                        raise ValueError("T3 cached window provenance changed")
                else:
                    observer = ScreenObserver()
                    rollout = run_policy_rollout_with_state(
                        config,
                        source,
                        policy=policy,
                        start_frame_index=start,
                        max_frames=declaration["frames_per_window"],
                        policy_seed=1001,
                        normalization_state=normalization,
                        frame_observer=observer,
                    )
                    if (
                        rollout.normalization_state != normalization
                        or len(observer.frames) != declaration["frames_per_window"]
                    ):
                        raise ValueError("T3 frozen-normalization or frame coverage failed")
                    if not math.isclose(
                        math.fsum(frame["risk_sum"] for frame in observer.frames),
                        rollout.report.conditional_risk_sum,
                        rel_tol=1e-12,
                        abs_tol=1e-12,
                    ):
                        raise ValueError("T3 observer and rollout risk differ")
                    window = {
                        "manifest_sha256": sha256(manifest_path),
                        "policy": name,
                        "trace_id": source.trace_id,
                        "start": start,
                        "frames": observer.frames,
                        "matched_tape_fingerprint": rollout.report.matched_tape_fingerprint,
                        "own_sequential_feedback": True,
                    }
                    atomic_json(path, window)
                if (
                    window["policy"] != name
                    or window["trace_id"] != source.trace_id
                    or window["start"] != start
                ):
                    raise ValueError("T3 cached window identity changed")
                tape = window["matched_tape_fingerprint"]
                if key in tape_reference and tape_reference[key] != tape:
                    raise ValueError("T3 policies did not receive matched packet tapes")
                tape_reference[key] = tape
                windows.append(window)
        all_windows[name] = windows
        all_results[name] = aggregate(windows)
        print(
            f"{name}: equal-density conditional miss={equal_density_miss(all_results[name]):.6e}",
            flush=True,
        )
        atomic_json(
            output / "progress.json",
            {
                "complete_policies": list(all_results),
                "total_policies": len(policies),
                "test_split_opened": False,
            },
        )
    decision = screen(all_results, declaration)
    best = decision["selected_guided_checkpoint"] or decision["descriptive_best_guided_checkpoint"]
    decision["paired_trace_bootstrap"] = {
        comparator: paired_trace_bootstrap(
            all_windows[best],
            all_windows[comparator],
            replicates=declaration["bootstrap_replicates"],
            seed=declaration["bootstrap_seed"],
        )
        for comparator in ("causal", decision["strongest_unguided_checkpoint"], "imitation")
    }
    report = {
        "schema": declaration["schema"],
        "manifest_sha256": sha256(manifest_path),
        "decision": decision,
        "results": all_results,
        "window_count_per_policy": len(development) * len(declaration["window_starts"]),
        "development_only": True,
        "test_split_opened": False,
        "uncertainty_caveat": "Four previously examined traces per density; trace bootstrap is exploratory, not rare-event certification.",
    }
    atomic_json(output / "result.json", report)
    print(f"T3 verdict: {decision['verdict']}; results: {output / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
