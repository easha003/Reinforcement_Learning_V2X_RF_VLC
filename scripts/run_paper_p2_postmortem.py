#!/usr/bin/env python3
"""Density-20 packet/state diagnosis of frozen causal and PPO policies; no training."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from causal_risk_models import RiskModel
from run_causal_teacher_pilot import pilot_config
from run_causal_teacher_t3 import FrozenPPOPolicy, checkpoint_roster, sha256
from run_paper_causal_development import OUTPUT as P2_OUTPUT
from run_paper_causal_development import preflight as p2_preflight
from run_paper_causal_frontier import ROOT, load_inputs, policy_for

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json
from hybrid_v2x_rl.agents.checkpointing import restore_training_checkpoint
from hybrid_v2x_rl.agents.optimistic_vlc_ppo import load_profile
from hybrid_v2x_rl.core.policy_actions import action_resources
from hybrid_v2x_rl.mean_field.deterministic_rollout import run_policy_rollout_with_state
from hybrid_v2x_rl.mean_field.normalization import ObservationNormalizer

DECLARATION = Path("configs/evaluation/paper_p2_postmortem_v1.json")
OUTPUT = Path("artifacts/evaluations/paper_p2_postmortem_v1")
REQUIRED_COLUMNS = (
    "vlc_quality_age", "predicted_blockage_probability", "optical_fov_margin",
    "rf_channel_busy_ratio", "neighbor_count", "pair_distance",
)


@dataclass(slots=True)
class DiagnosticObserver:
    model: RiskModel
    settings: dict[str, Any]
    frames: list[dict[str, Any]] = field(default_factory=list)

    def observe_frame(
        self, *, decision: Any, actions: Any, outcomes: Any,
        boundary: Any, final_observation: Any,
    ) -> None:
        del boundary, final_observation
        columns = decision.columns
        if not set(REQUIRED_COLUMNS) <= set(columns):
            raise ValueError("causal diagnostic columns are missing")
        if (
            decision.frame.density != self.settings["density"]
            or decision.frame.split != "validation"
            or decision.actor_frame.pair_ids != outcomes.pair_ids
            or len(actions) != len(outcomes.pair_outcomes)
        ):
            raise ValueError("postmortem frame identity or density changed")
        valid = [row for row in decision.actor_frame.rows if row.values is not None]
        scores = self.model.predict(
            np.asarray([row.values for row in valid], dtype=np.float64),
            columns=columns, calibrated=True,
        ) if valid else np.asarray([], dtype=np.float64)
        predictions = dict(zip((row.pair_id for row in valid), scores, strict=True))
        indexes = {column: columns.index(column) for column in REQUIRED_COLUMNS}
        rows = []
        for actor, action, outcome in zip(
            decision.actor_frame.rows, actions, outcomes.pair_outcomes, strict=True
        ):
            if actor.pair_id != outcome.pair_id or action != outcome.action:
                raise ValueError("postmortem actor/action/outcome alignment changed")
            raw = actor.values
            age = float(raw[indexes["vlc_quality_age"]]) if raw is not None else None
            prediction = float(predictions[actor.pair_id]) if raw is not None else None
            if raw is None:
                state_class = "unusable"
            elif age is None or not 0 <= age <= self.settings["optical_history_max_age_s"]:
                state_class = "missing_or_stale_optical_history"
            elif prediction is not None and prediction <= self.settings["optical_admission_threshold"]:
                state_class = "optical_model_admits"
            else:
                state_class = "optical_model_backs_up"
            blockage = (
                float(raw[indexes["predicted_blockage_probability"]])
                if raw is not None else None
            )
            margin = float(raw[indexes["optical_fov_margin"]]) if raw is not None else None
            busy = float(raw[indexes["rf_channel_busy_ratio"]]) if raw is not None else None
            optical_favorable = (
                blockage is not None and margin is not None
                and blockage < self.settings["predicted_blockage_high_at"]
                and margin > self.settings["fov_favorable_min_margin"]
            )
            busy_bin = "unusable" if busy is None else (
                "low" if busy < self.settings["rf_busy_bins"][0] else
                "medium" if busy < self.settings["rf_busy_bins"][1] else "high"
            )
            rf = outcome.rf_attempt_risk
            rows.append({
                "pair_id": outcome.pair_id,
                "action": action.label,
                "conditional_miss": outcome.conditional_miss_probability,
                "sampled_miss": outcome.sampled_miss_cost,
                "reserved_rf_attempts": action_resources(action).reserved_rf_attempts,
                "state_class": state_class,
                "predicted_optical_risk": prediction,
                "optical_favorable_forecast": optical_favorable,
                "rf_busy_bin": busy_bin,
                "rf_busy_ratio": busy,
                "neighbor_count": (
                    float(raw[indexes["neighbor_count"]]) if raw is not None else None
                ),
                "pair_distance": (
                    float(raw[indexes["pair_distance"]]) if raw is not None else None
                ),
                "rf_packet_miss": outcome.rf_packet_miss_probability,
                "vlc_miss": outcome.vlc_miss_probability,
                "rf_collision_probability": rf.collision_probability if rf is not None else None,
                "rf_half_duplex_probability": rf.half_duplex_probability if rf is not None else None,
                "rf_decoding_failure_probability": (
                    rf.decoding_failure_probability if rf is not None else None
                ),
                "sampled_failure_cause": outcome.failure_cause.value,
                "vlc_failure_cause": (
                    outcome.vlc_result.failure_cause.value
                    if outcome.vlc_result is not None else None
                ),
            })
        self.frames.append({
            "trace_id": decision.frame.trace_id,
            "frame_index": decision.frame.index,
            "density": decision.frame.density,
            "packets": len(rows),
            "risk_sum": math.fsum(row["conditional_miss"] for row in rows),
            "rf_reservations": sum(row["reserved_rf_attempts"] for row in rows),
            "misses": sum(row["sampled_miss"] for row in rows),
            "rows": rows,
        })


def preflight(root: Path = ROOT) -> dict[str, Any]:
    settings = json.loads((root / DECLARATION).read_text())
    expected = {
        "schema": "hybrid-rf-vlc-rl.paper-p2-postmortem.v1",
        "scope": "exploratory density-20 development diagnosis only",
        "profile": "primary-serial-v1", "density": 20,
        "development_replicates": [0, 101, 102, 103],
        "window_starts": [0, 4492, 8984], "frames_per_window": 8,
        "policy_seed": 1001, "causal_policy": "causal-t4-DUP-2",
        "ppo_policy": "unguided-009", "optical_history_max_age_s": 0.25,
        "optical_admission_threshold": 0.01, "fov_favorable_min_margin": 0.0,
        "predicted_blockage_high_at": 0.5, "rf_busy_bins": [0.25, 0.5],
        "bootstrap_replicates": 2000, "bootstrap_seed": 20261019,
        "test_split_authorized": False, "ppo_training_authorized": False,
    }
    if settings != expected:
        raise ValueError("postmortem declaration changed")
    checked = p2_preflight(root)
    p2_manifest_path = root / P2_OUTPUT / "manifest.json"
    p2_result_path = root / P2_OUTPUT / "result.json"
    p2_analysis_path = root / P2_OUTPUT / "analysis.json"
    p2_result = json.loads(p2_result_path.read_text())
    p2_analysis = json.loads(p2_analysis_path.read_text())
    if (
        p2_result["manifest_sha256"] != sha256(p2_manifest_path)
        or p2_result["development_only"] is not True
        or p2_result["test_split_opened"] is not False
        or p2_analysis["p2_result_sha256"] != sha256(p2_result_path)
        or p2_result["analysis"]["budgets"]["0.005"]["lowest_rf_feasible"]["causal"]
        != settings["causal_policy"]
        or p2_result["analysis"]["budgets"]["0.005"]["lowest_rf_feasible"]["unguided_ppo"]
        is not None
    ):
        raise ValueError("postmortem target no longer matches completed P2")
    sources = tuple(
        source for source in checked["sources"] if source.density == settings["density"]
    )
    if (
        len(sources) != 4
        or [source.replicate for source in sources] != settings["development_replicates"]
        or checked["settings"]["development_window_starts"] != settings["window_starts"]
        or checked["settings"]["development_frames_per_window"] != settings["frames_per_window"]
    ):
        raise ValueError("postmortem trace/window roster changed")
    p1_settings, selected, _ = load_inputs(root)
    specs = {spec["name"]: spec for spec in checked["specs"]}
    causal_spec = specs[settings["causal_policy"]]
    if (
        causal_spec["threshold"] != settings["optical_admission_threshold"]
        or causal_spec["backup"] != "DUP-2"
    ):
        raise ValueError("causal diagnostic policy changed")
    checkpoint_path, checkpoint_digest = checkpoint_roster(root)[settings["ppo_policy"]]
    manifest = {
        "schema": settings["schema"],
        "scope": settings["scope"],
        "declaration_sha256": sha256(root / DECLARATION),
        "script_sha256": sha256(Path(__file__)),
        "p2_result_sha256": sha256(p2_result_path),
        "p2_analysis_sha256": sha256(p2_analysis_path),
        "p2_manifest_sha256": sha256(p2_manifest_path),
        "checkpoint_sha256": checkpoint_digest,
        "trace_manifest_hashes": {
            source.trace_id: sha256(source.path / "manifest.json") for source in sources
        },
        "policies": [settings["causal_policy"], settings["ppo_policy"]],
        "test_split_opened": False,
        "ppo_training_started": False,
    }
    return {
        "settings": settings, "sources": sources, "selected": selected,
        "causal_spec": causal_spec, "p1_settings": p1_settings,
        "checkpoint_path": checkpoint_path, "checkpoint_digest": checkpoint_digest,
        "p2_result": p2_result, "p2_analysis": p2_analysis,
        "t3_report": checked["t3_report"],
        "tapes": checked["tapes"], "manifest": manifest,
    }


def _validate_window(
    window: dict[str, Any], *, policy: str, trace_id: str,
    start: int, frames: int, manifest_digest: str,
) -> None:
    if (
        window["manifest_sha256"] != manifest_digest
        or window["policy"] != policy
        or window["trace_id"] != trace_id
        or window["start"] != start
        or window["own_sequential_feedback"] is not True
        or [frame["frame_index"] for frame in window["frames"]]
        != list(range(start, start + frames))
        or any(
            frame["trace_id"] != trace_id or frame["density"] != 20
            or len(frame["rows"]) != frame["packets"]
            or len({row["pair_id"] for row in frame["rows"]}) != frame["packets"]
            or not math.isclose(
                frame["risk_sum"],
                math.fsum(row["conditional_miss"] for row in frame["rows"]),
                rel_tol=1e-12, abs_tol=1e-12,
            )
            for frame in window["frames"]
        )
    ):
        raise ValueError(f"postmortem cached-window identity or accounting failed: {policy} {trace_id} {start}")


def _group_stats(rows: list[dict[str, Any]], key: str, total_packets: int) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(row)
    return {
        label: {
            "packets": len(group),
            "fraction": len(group) / total_packets,
            "conditional_miss_given_group": math.fsum(
                row["conditional_miss"] for row in group
            ) / len(group),
            "risk_contribution_per_total_packet": math.fsum(
                row["conditional_miss"] for row in group
            ) / total_packets,
            "rf_reservations_per_group_packet": sum(
                row["reserved_rf_attempts"] for row in group
            ) / len(group),
        }
        for label, group in sorted(groups.items())
    }


def _policy_summary(windows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [row for window in windows for frame in window["frames"] for row in frame["rows"]]
    n = len(rows)
    if n == 0:
        raise ValueError("empty diagnostic policy")
    rf_rows = [row for row in rows if row["rf_collision_probability"] is not None]
    vlc_rows = [row for row in rows if row["vlc_miss"] is not None]
    return {
        "packets": n,
        "conditional_miss": math.fsum(row["conditional_miss"] for row in rows) / n,
        "sampled_misses": sum(row["sampled_miss"] for row in rows),
        "rf_reservations": sum(row["reserved_rf_attempts"] for row in rows) / n,
        "by_action": _group_stats(rows, "action", n),
        "by_state_class": _group_stats(rows, "state_class", n),
        "by_optical_favorable_forecast": _group_stats(rows, "optical_favorable_forecast", n),
        "by_rf_busy_bin": _group_stats(rows, "rf_busy_bin", n),
        "selected_rf_attempt_components": {
            "packets": len(rf_rows),
            "mean_collision_probability": math.fsum(
                row["rf_collision_probability"] for row in rf_rows
            ) / len(rf_rows) if rf_rows else None,
            "mean_half_duplex_probability": math.fsum(
                row["rf_half_duplex_probability"] for row in rf_rows
            ) / len(rf_rows) if rf_rows else None,
            "mean_decoding_failure_probability": math.fsum(
                row["rf_decoding_failure_probability"] for row in rf_rows
            ) / len(rf_rows) if rf_rows else None,
        },
        "selected_vlc": {
            "packets": len(vlc_rows),
            "mean_vlc_miss_probability": math.fsum(
                row["vlc_miss"] for row in vlc_rows
            ) / len(vlc_rows) if vlc_rows else None,
            "failure_causes_sampled": dict(sorted(Counter(
                row["vlc_failure_cause"] for row in vlc_rows
                if row["sampled_miss"] and row["vlc_failure_cause"] is not None
            ).items())),
        },
    }


def _paired_summary(
    causal_windows: list[dict[str, Any]], ppo_windows: list[dict[str, Any]],
) -> dict[str, Any]:
    def indexed(windows: list[dict[str, Any]]) -> dict[tuple[str, int, str], dict[str, Any]]:
        return {
            (frame["trace_id"], frame["frame_index"], row["pair_id"]): row
            for window in windows for frame in window["frames"] for row in frame["rows"]
        }

    causal = indexed(causal_windows)
    ppo = indexed(ppo_windows)
    if set(causal) != set(ppo):
        raise ValueError("postmortem policies do not cover the same physical packets")
    groups: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for key, left in causal.items():
        right = ppo[key]
        groups[f"{left['action']} -> {right['action']}"].append((left, right))
    n = len(causal)
    action_transitions = {
        label: {
            "packets": len(pairs),
            "fraction": len(pairs) / n,
            "ppo_minus_causal_risk_contribution_per_total_packet": math.fsum(
                right["conditional_miss"] - left["conditional_miss"]
                for left, right in pairs
            ) / n,
            "causal_minus_ppo_rf_contribution_per_total_packet": sum(
                left["reserved_rf_attempts"] - right["reserved_rf_attempts"]
                for left, right in pairs
            ) / n,
        }
        for label, pairs in sorted(groups.items())
    }
    return {
        "matched_packets": n,
        "ppo_minus_causal_conditional_miss": math.fsum(
            right["conditional_miss"] - causal[key]["conditional_miss"]
            for key, right in ppo.items()
        ) / n,
        "causal_minus_ppo_rf_reservations": sum(
            causal[key]["reserved_rf_attempts"] - right["reserved_rf_attempts"]
            for key, right in ppo.items()
        ) / n,
        "action_transitions": action_transitions,
        "interpretation_limit": "Each policy has its own feedback and population load; an action-transition cell is an association, not an isolated local counterfactual.",
    }


def run(root: Path = ROOT) -> None:
    checked = preflight(root)
    settings = checked["settings"]
    model = RiskModel.from_dict(checked["selected"]["model"])
    causal_config = load_profile(root, profile=settings["profile"])
    causal_normalizer = ObservationNormalizer.from_config(causal_config).freeze()
    causal_policy = policy_for(
        checked["causal_spec"], checked["selected"], checked["p1_settings"]
    )
    ppo_config = pilot_config(root, guided=False)
    restored = restore_training_checkpoint(
        checked["checkpoint_path"], config=ppo_config,
        expected_sha256=checked["checkpoint_digest"], restore_global_rng=False,
    )
    restored.updater.actor.eval()
    ppo_policy = FrozenPPOPolicy(restored.updater.actor, settings["ppo_policy"])
    policies = (
        (settings["causal_policy"], causal_policy, causal_config, causal_normalizer),
        (settings["ppo_policy"], ppo_policy, ppo_config, restored.normalizer.freeze()),
    )
    output = root / OUTPUT
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != checked["manifest"]:
            raise ValueError("postmortem manifest changed; preserve existing windows")
    else:
        atomic_json(manifest_path, checked["manifest"])
    manifest_digest = sha256(manifest_path)
    windows_by_policy: dict[str, list[dict[str, Any]]] = {}
    for name, policy, config, normalization in policies:
        print(f"P2 postmortem: {name}", flush=True)
        windows = []
        for source in checked["sources"]:
            for start in settings["window_starts"]:
                key = f"{source.trace_id}--{start}"
                destination = output / "windows" / name / f"{key}.json"
                if destination.exists():
                    window = json.loads(destination.read_text())
                else:
                    observer = DiagnosticObserver(model, settings)
                    rollout = run_policy_rollout_with_state(
                        config, source, policy=policy, start_frame_index=start,
                        max_frames=settings["frames_per_window"],
                        policy_seed=settings["policy_seed"],
                        normalization_state=normalization, frame_observer=observer,
                    )
                    if (
                        rollout.normalization_state != normalization
                        or len(observer.frames) != settings["frames_per_window"]
                        or not math.isclose(
                            math.fsum(frame["risk_sum"] for frame in observer.frames),
                            rollout.report.conditional_risk_sum,
                            rel_tol=1e-12, abs_tol=1e-12,
                        )
                    ):
                        raise ValueError("postmortem rollout/observer accounting mismatch")
                    window = {
                        "manifest_sha256": manifest_digest,
                        "policy": name, "trace_id": source.trace_id, "start": start,
                        "frames": observer.frames,
                        "matched_tape_fingerprint": rollout.report.matched_tape_fingerprint,
                        "own_sequential_feedback": True,
                    }
                    atomic_json(destination, window)
                _validate_window(
                    window, policy=name, trace_id=source.trace_id, start=start,
                    frames=settings["frames_per_window"], manifest_digest=manifest_digest,
                )
                if window["matched_tape_fingerprint"] not in checked["tapes"][key].values():
                    raise ValueError(f"postmortem matched tape mismatch: {name} {key}")
                windows.append(window)
        windows_by_policy[name] = windows
        atomic_json(output / "progress.json", {
            "completed_policies": list(windows_by_policy), "total_policies": 2,
            "test_split_opened": False, "ppo_training_started": False,
        })
    causal_windows = windows_by_policy[settings["causal_policy"]]
    ppo_windows = windows_by_policy[settings["ppo_policy"]]
    causal_summary = _policy_summary(causal_windows)
    ppo_summary = _policy_summary(ppo_windows)
    expected = checked["p2_result"]
    for name, summary, reference in (
        (settings["causal_policy"], causal_summary,
         expected["causal_finalist_results"][settings["causal_policy"]]["20"]),
        (settings["ppo_policy"], ppo_summary,
         checked["t3_report"]["results"][settings["ppo_policy"]]["20"]),
    ):
        if (
            not math.isclose(summary["conditional_miss"], reference["conditional_miss"],
                             rel_tol=1e-12, abs_tol=1e-12)
            or not math.isclose(summary["rf_reservations"], reference["rf_reservations"],
                                rel_tol=1e-12, abs_tol=1e-12)
            or summary["packets"] != reference["packets"]
        ):
            raise ValueError(f"postmortem does not reproduce P2/T3 aggregate: {name}")
    paired = _paired_summary(causal_windows, ppo_windows)
    known_difference = checked["p2_analysis"]["comparisons"]["0.01"]["paired_bootstrap"]["20"]
    if (
        not math.isclose(
            paired["ppo_minus_causal_conditional_miss"],
            known_difference["ppo_minus_causal_conditional_miss"]["point"],
            rel_tol=1e-12, abs_tol=1e-12,
        )
        or not math.isclose(
            paired["causal_minus_ppo_rf_reservations"],
            known_difference["causal_minus_ppo_rf_reservations"]["point"],
            rel_tol=1e-12, abs_tol=1e-12,
        )
    ):
        raise ValueError("postmortem does not reproduce the paired P2 difference")
    atomic_json(output / "result.json", {
        "schema": settings["schema"], "manifest_sha256": manifest_digest,
        "policy_summaries": {
            settings["causal_policy"]: causal_summary,
            settings["ppo_policy"]: ppo_summary,
        },
        "paired": paired,
        "development_only": True,
        "test_split_opened": False,
        "ppo_training_started": False,
        "causal_information_note": "State classes use only pre-action causal observations; RF/VLC outcome diagnostics are logged after each action and were never passed to either policy.",
    })
    print(f"P2 postmortem result: {output / 'result.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-diagnostic", action="store_true", help="run 24 density-20 windows")
    args = parser.parse_args()
    torch.set_num_threads(1)
    checked = preflight()
    print({
        "policies": checked["manifest"]["policies"],
        "traces": [source.trace_id for source in checked["sources"]],
        "windows_per_policy": len(checked["sources"]) * len(checked["settings"]["window_starts"]),
        "test_split_opened": False,
        "ppo_training_started": False,
    }, flush=True)
    if args.run_diagnostic:
        run()


if __name__ == "__main__":
    main()
