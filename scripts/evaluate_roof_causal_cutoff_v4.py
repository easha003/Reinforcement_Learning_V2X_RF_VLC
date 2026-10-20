#!/usr/bin/env python3
"""Sequential development check of the fixed predicted-risk roof rule."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from evaluate_roof_causal_control_v4 import (
    PREDICTOR_MODEL,
    PREDICTOR_RESULT,
    V3_FIXED_WINDOWS,
    V3_SEQUENTIAL,
    FrozenMLPOffload,
)
from fit_roof_causal_predictor_v4 import load_fitted_mlp

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json, sha256
from hybrid_v2x_rl.agents.roof_parallel_v3 import load_parallel_profile
from hybrid_v2x_rl.config.hashing import config_hash, scope_hash
from hybrid_v2x_rl.core.policy_actions import POLICY_ACTION_ORDER
from hybrid_v2x_rl.mean_field.deterministic_rollout import run_policy_rollout_with_state
from hybrid_v2x_rl.mean_field.frames import TraceCatalog
from hybrid_v2x_rl.mean_field.normalization import ObservationNormalizer

ROOT = Path(__file__).resolve().parents[1]
DECLARATION = ROOT / "configs/evaluation/roof_vlc_causal_cutoff_v4.json"
OUTPUT = ROOT / "artifacts/evaluations/roof_causal_cutoff_v4"


class FrozenMLPRiskCutoff(FrozenMLPOffload):
    @property
    def name(self) -> str:
        return "roof-mlp-optical-risk-1e-4-else-dup4"


def _settings() -> dict[str, Any]:
    settings: dict[str, Any] = json.loads(DECLARATION.read_text())
    if settings != {
        "schema": "hybrid-rf-vlc-rl.roof-causal-cutoff.v4",
        "profile": "roof-eight-parallel-v3",
        "policy": "mlp-predicted-optical-risk-at-most-1e-4-else-dup4",
        "predicted_optical_risk_cutoff": 0.0001,
        "densities": [10, 20, 30], "validation_replicate": 0,
        "window_starts": [0, 4492, 8984], "frames_per_window": 16,
        "policy_seed": 1001, "target_miss_probability": 0.0005,
        "pilot_near_miss_probability": 0.001,
        "frozen_v3_sequential_sha256": "db41a20b1fde49e0f639f0be7a5adf947355938cb2403f669654fedb3d8b6a59",
        "test_split_authorized": False, "ppo_training_authorized": False,
    }:
        raise ValueError("roof cutoff declaration changed")
    return settings


def _source_hashes() -> dict[str, str]:
    paths = sorted((ROOT / "src/hybrid_v2x_rl").rglob("*.py"))
    paths.extend((ROOT / "configs/channel/vlc_roof_parallel_v3.yaml", DECLARATION,
                  ROOT / "scripts/fit_roof_causal_predictor_v4.py",
                  ROOT / "scripts/evaluate_roof_causal_control_v4.py",
                  Path(__file__).resolve()))
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths}


def _aggregate(windows: list[dict[str, Any]], density: int) -> dict[str, Any]:
    selected = [item["report"] for item in windows if item["density"] == density]
    if len(selected) != 3:
        raise ValueError("cutoff validation roster changed")
    packets = sum(report["transitions"] for report in selected)
    counts = [sum(report["action_counts"][index] for report in selected)
              for index in range(len(POLICY_ACTION_ORDER))]
    if sum(counts) != packets:
        raise ValueError("cutoff action counts do not reconcile")
    rf = sum(report["reserved_rf_attempts"] for report in selected)
    optical = sum(report["vlc_activations"] for report in selected)
    return {"density": density, "frames": 48, "packets": packets,
            "mean_miss": math.fsum(report["conditional_risk_sum"]
                                   for report in selected) / packets,
            "sampled_misses": sum(report["misses"] for report in selected),
            "mean_rf_attempts": rf / packets,
            "mean_cost": (rf + 9 * optical) / packets,
            "action_counts": {name: counts[index]
                              for index, name in enumerate(POLICY_ACTION_ORDER) if counts[index]}}


def run(trace_root: Path, v3_root: Path) -> dict[str, Any]:
    settings = _settings()
    if sha256(v3_root / V3_SEQUENTIAL) != settings["frozen_v3_sequential_sha256"]:
        raise ValueError("frozen v3 sequential comparison changed")
    predictor: dict[str, Any] = json.loads(PREDICTOR_RESULT.read_text())
    if (predictor["test_split_opened"] is not False
            or predictor["ppo_training_started"] is not False
            or predictor["model_sha256"] != sha256(PREDICTOR_MODEL)):
        raise ValueError("fitted causal predictor changed")
    model, mean, scale, columns = load_fitted_mlp(PREDICTOR_MODEL)
    config = load_parallel_profile(ROOT)
    if config.vlc.execution_profile != settings["profile"]:
        raise ValueError("cutoff optical profile changed")
    catalog = TraceCatalog.from_splits(trace_root, config.environment.splits)
    hashes = _source_hashes()
    provenance = {"schema": settings["schema"],
                  "declaration_sha256": sha256(DECLARATION),
                  "source_hashes": hashes,
                  "predictor_result_sha256": sha256(PREDICTOR_RESULT),
                  "predictor_model_sha256": sha256(PREDICTOR_MODEL),
                  "config_hash": config_hash(config),
                  "mobility_scope_hash": scope_hash(config, "mobility_trace"),
                  "frozen_v3_sequential_sha256": settings["frozen_v3_sequential_sha256"],
                  "trace_root": str(trace_root.resolve()),
                  "v3_root": str(v3_root.resolve())}
    cutoff = settings["predicted_optical_risk_cutoff"]
    policy = FrozenMLPRiskCutoff(model, mean, scale, columns,
                                {density: cutoff for density in settings["densities"]}, 0.0)
    windows: list[dict[str, Any]] = []
    for density in settings["densities"]:
        trace_id = f"synthetic-d{density}-validation-{settings['validation_replicate']:03d}"
        source = catalog.source(trace_id)
        if source.split != "validation":
            raise ValueError("cutoff source is not validation")
        for start in settings["window_starts"]:
            reference = json.loads((v3_root / V3_FIXED_WINDOWS
                                    / f"roof-eight-parallel-v3--{trace_id}--{start}.json").read_text())
            destination = OUTPUT / "windows" / f"{trace_id}--{start}.json"
            if destination.exists():
                cached = json.loads(destination.read_text())
                if cached["provenance"] != provenance:
                    raise ValueError("cutoff cache provenance changed")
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
                raise ValueError("cutoff policy did not match frozen packet tape")
            windows.append({"density": density, "start": start, "report": report})
            print(f"causal cutoff {trace_id} start={start}", flush=True)
    rows = [_aggregate(windows, density) for density in settings["densities"]]
    worst = max(row["mean_miss"] for row in rows)
    if _source_hashes() != hashes:
        raise ValueError("cutoff source changed during run")
    result = {"schema": settings["schema"], "provenance": provenance,
              "rows": rows, "worst_density_miss": worst,
              "all_density_target_met": worst <= settings["target_miss_probability"],
              "near_pilot_gate_met": worst <= settings["pilot_near_miss_probability"],
              "development_only": True, "test_split_opened": False,
              "ppo_training_started": False}
    atomic_json(OUTPUT / "result.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-root", required=True, type=Path)
    parser.add_argument("--v3-root", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.trace_root, args.v3_root)
    print(json.dumps({"rows": result["rows"],
                      "worst_density_miss": result["worst_density_miss"],
                      "near_pilot_gate_met": result["near_pilot_gate_met"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
