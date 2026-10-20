#!/usr/bin/env python3
"""Sequential matched validation of training-frozen causal roof offload rules."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from fit_roof_causal_predictor_v4 import _predict_mlp, load_fitted_mlp
from torch import nn

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json, sha256
from hybrid_v2x_rl.agents.roof_parallel_v3 import load_parallel_profile
from hybrid_v2x_rl.config.hashing import config_hash, scope_hash
from hybrid_v2x_rl.core.policy_actions import POLICY_ACTION_ORDER, PolicyAction
from hybrid_v2x_rl.mean_field.deterministic_rollout import run_policy_rollout_with_state
from hybrid_v2x_rl.mean_field.frames import TraceCatalog
from hybrid_v2x_rl.mean_field.normalization import ObservationNormalizer
from hybrid_v2x_rl.mean_field.policy_interface import (
    OracleChannelTruth,
    PolicyProposal,
    PopulationPolicyFrame,
)

ROOT = Path(__file__).resolve().parents[1]
DECLARATION = ROOT / "configs/evaluation/roof_vlc_causal_control_v4.json"
PREDICTOR_RESULT = ROOT / "artifacts/evaluations/roof_causal_predictor_v4/result.json"
PREDICTOR_MODEL = ROOT / "artifacts/evaluations/roof_causal_predictor_v4/mlp-full-actor.json"
OUTPUT = ROOT / "artifacts/evaluations/roof_causal_control_v4"
V3_SEQUENTIAL = Path("artifacts/evaluations/roof_parallel_v3_sequential_causal/result.json")
V3_FIXED_WINDOWS = Path("artifacts/evaluations/roof_parallel_v3_preflight/windows")


@dataclass(frozen=True)
class FrozenMLPOffload:
    """Use only pre-action actor rows and training-frozen density thresholds."""

    model: nn.Sequential
    mean: np.ndarray
    scale: np.ndarray
    columns: tuple[str, ...]
    thresholds: dict[int, float]
    fraction: float
    requires_oracle_truth: bool = False

    @property
    def name(self) -> str:
        return f"roof-mlp-vlc-else-dup4-q{self.fraction:.1f}"

    def select_actions(self, decision: PopulationPolicyFrame, *,
                       channel_truth: OracleChannelTruth | None) -> tuple[PolicyProposal, ...]:
        if channel_truth is not None or decision.columns != self.columns:
            raise ValueError("causal MLP received private truth or the wrong actor schema")
        valid = [row for row in decision.actor_frame.rows if row.values is not None]
        if valid:
            scores = _predict_mlp(
                self.model, np.asarray([row.values for row in valid], dtype=np.float64),
                self.mean, self.scale,
            )
        else:
            scores = np.asarray([], dtype=np.float64)
        threshold = self.thresholds[int(decision.frame.density)]
        choices = dict(zip((row.pair_id for row in valid), scores, strict=True))
        return tuple(
            None if row.values is None else
            PolicyAction.VLC if choices[row.pair_id] <= threshold else PolicyAction.DUP_4
            for row in decision.actor_frame.rows
        )


def _settings() -> dict[str, Any]:
    settings: dict[str, Any] = json.loads(DECLARATION.read_text())
    if settings != {
        "schema": "hybrid-rf-vlc-rl.roof-causal-control.v4",
        "profile": "roof-eight-parallel-v3",
        "policy_family": "mlp-predicted-optical-risk-vlc-else-dup4",
        "training_selection_offload_fractions": [0.2, 0.4, 0.6, 0.8],
        "densities": [10, 20, 30], "validation_replicate": 0,
        "window_starts": [0, 4492, 8984], "frames_per_window": 16,
        "policy_seed": 1001, "target_miss_probability": 0.0005,
        "pilot_near_miss_probability": 0.001,
        "frozen_v3_sequential_sha256": "db41a20b1fde49e0f639f0be7a5adf947355938cb2403f669654fedb3d8b6a59",
        "test_split_authorized": False, "ppo_training_authorized": False,
    }:
        raise ValueError("roof causal control declaration changed")
    return settings


def _source_hashes() -> dict[str, str]:
    paths = sorted((ROOT / "src/hybrid_v2x_rl").rglob("*.py"))
    paths.extend((ROOT / "configs/channel/vlc_roof_parallel_v3.yaml", DECLARATION,
                  ROOT / "scripts/fit_roof_causal_predictor_v4.py", Path(__file__).resolve()))
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths}


def _thresholds(predictor: dict[str, Any], fraction: float) -> dict[int, float]:
    rows = [row for row in predictor["risk_rows"]
            if row["predictor"] == "mlp-full-actor"
            and math.isclose(row["training_selection_offload_fraction"], fraction)]
    if len(rows) != 3 or {row["density"] for row in rows} != {10, 20, 30}:
        raise ValueError("frozen training-selection threshold roster changed")
    return {int(row["density"]): float(row["score_threshold"]) for row in rows}


def _aggregate(windows: list[dict[str, Any]], density: int, fraction: float) -> dict[str, Any]:
    selected = [row for row in windows if row["density"] == density
                and math.isclose(row["fraction"], fraction)]
    if len(selected) != 3:
        raise ValueError("causal control validation roster changed")
    packets = sum(row["report"]["transitions"] for row in selected)
    counts = [sum(row["report"]["action_counts"][index] for row in selected)
              for index in range(len(POLICY_ACTION_ORDER))]
    if sum(counts) != packets:
        raise ValueError("causal control action counts do not reconcile")
    rf = sum(row["report"]["reserved_rf_attempts"] for row in selected)
    optical = sum(row["report"]["vlc_activations"] for row in selected)
    return {"density": density, "fraction": fraction, "packets": packets,
            "frames": 48,
            "mean_miss": math.fsum(row["report"]["conditional_risk_sum"]
                                    for row in selected) / packets,
            "sampled_misses": sum(row["report"]["misses"] for row in selected),
            "mean_rf_attempts": rf / packets,
            "mean_cost": (rf + 9 * optical) / packets,
            "action_counts": {name: counts[index]
                              for index, name in enumerate(POLICY_ACTION_ORDER) if counts[index]}}


def run(trace_root: Path, v3_root: Path) -> dict[str, Any]:
    settings = _settings()
    if sha256(v3_root / V3_SEQUENTIAL) != settings["frozen_v3_sequential_sha256"]:
        raise ValueError("frozen v3 primary/roof sequential comparison changed")
    predictor: dict[str, Any] = json.loads(PREDICTOR_RESULT.read_text())
    if (predictor["test_split_opened"] is not False
            or predictor["ppo_training_started"] is not False
            or predictor["model_sha256"] != sha256(PREDICTOR_MODEL)):
        raise ValueError("fitted causal predictor changed")
    model, mean, scale, columns = load_fitted_mlp(PREDICTOR_MODEL)
    config = load_parallel_profile(ROOT)
    if config.vlc.execution_profile != settings["profile"]:
        raise ValueError("causal control optical profile changed")
    catalog = TraceCatalog.from_splits(trace_root, config.environment.splits)
    hashes = _source_hashes()
    provenance = {"schema": settings["schema"], "declaration_sha256": sha256(DECLARATION),
                  "source_hashes": hashes, "predictor_result_sha256": sha256(PREDICTOR_RESULT),
                  "predictor_model_sha256": sha256(PREDICTOR_MODEL),
                  "config_hash": config_hash(config),
                  "mobility_scope_hash": scope_hash(config, "mobility_trace"),
                  "frozen_v3_sequential_sha256": settings["frozen_v3_sequential_sha256"],
                  "trace_root": str(trace_root.resolve()), "v3_root": str(v3_root.resolve())}
    windows: list[dict[str, Any]] = []
    for density in settings["densities"]:
        trace_id = f"synthetic-d{density}-validation-{settings['validation_replicate']:03d}"
        source = catalog.source(trace_id)
        if source.split != "validation":
            raise ValueError("causal control source is not validation")
        for start in settings["window_starts"]:
            reference = json.loads((v3_root / V3_FIXED_WINDOWS
                                    / f"roof-eight-parallel-v3--{trace_id}--{start}.json").read_text())
            for fraction in settings["training_selection_offload_fractions"]:
                policy = FrozenMLPOffload(model, mean, scale, columns,
                                          _thresholds(predictor, fraction), fraction)
                destination = OUTPUT / "windows" / f"q{fraction:.1f}--{trace_id}--{start}.json"
                if destination.exists():
                    cached = json.loads(destination.read_text())
                    if cached["provenance"] != provenance:
                        raise ValueError("causal control cache provenance changed")
                else:
                    normalizer = ObservationNormalizer.from_config(config).freeze()
                    rollout = run_policy_rollout_with_state(
                        config, source, policy=policy, start_frame_index=start,
                        max_frames=settings["frames_per_window"],
                        policy_seed=settings["policy_seed"], normalization_state=normalizer,
                    )
                    cached = {"provenance": provenance, "report": rollout.report.as_dict()}
                    atomic_json(destination, cached)
                report = cached["report"]
                if (report["matched_tape_fingerprint"]
                        != reference["fixed_rollout"]["matched_tape_fingerprint"]
                        or report["transitions"] != reference["fixed_rollout"]["transitions"]
                        or report["split"] != "validation"):
                    raise ValueError("causal control did not match frozen packet tape")
                windows.append({"density": density, "start": start,
                                "fraction": fraction, "report": report})
                print(f"causal control q={fraction:.1f} {trace_id} start={start}", flush=True)
    rows = [_aggregate(windows, density, fraction) for density in settings["densities"]
            for fraction in settings["training_selection_offload_fractions"]]
    verdicts = []
    for fraction in settings["training_selection_offload_fractions"]:
        selected = [row for row in rows if math.isclose(row["fraction"], fraction)]
        worst = max(row["mean_miss"] for row in selected)
        verdicts.append({"fraction": fraction, "worst_density_miss": worst,
                         "all_density_target_met": worst <= settings["target_miss_probability"],
                         "near_pilot_gate_met": worst <= settings["pilot_near_miss_probability"]})
    if _source_hashes() != hashes:
        raise ValueError("causal control source changed during run")
    result = {"schema": settings["schema"], "provenance": provenance,
              "rows": rows, "verdicts": verdicts, "development_only": True,
              "test_split_opened": False, "ppo_training_started": False}
    atomic_json(OUTPUT / "result.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-root", required=True, type=Path)
    parser.add_argument("--v3-root", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.trace_root, args.v3_root)
    print(json.dumps({"rows": result["rows"], "verdicts": result["verdicts"]},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
