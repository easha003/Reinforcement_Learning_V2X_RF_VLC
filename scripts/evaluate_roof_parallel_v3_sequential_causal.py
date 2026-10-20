#!/usr/bin/env python3
"""Policy-owned sequential causal check for primary and parallel roof VLC."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from preflight_roof_capacity_v2 import _archived
from preflight_roof_parallel_v3 import _settings as preflight_settings

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json, sha256
from hybrid_v2x_rl.agents.optimistic_vlc_ppo import CausalOpticalOffload, load_profile
from hybrid_v2x_rl.agents.roof_parallel_v3 import load_parallel_profile
from hybrid_v2x_rl.config.hashing import config_hash, scope_hash
from hybrid_v2x_rl.core.policy_actions import POLICY_ACTION_ORDER
from hybrid_v2x_rl.mean_field.baselines import SupervisedOpticalRiskEstimator
from hybrid_v2x_rl.mean_field.deterministic_rollout import run_policy_rollout_with_state
from hybrid_v2x_rl.mean_field.frames import TraceCatalog
from hybrid_v2x_rl.mean_field.normalization import ObservationNormalizer

ROOT = Path(__file__).resolve().parents[1]
DECLARATION = ROOT / "configs/evaluation/roof_parallel_v3_sequential_causal.json"
PREFLIGHT = ROOT / "artifacts/evaluations/roof_parallel_v3_preflight/result.json"
OUTPUT = ROOT / "artifacts/evaluations/roof_parallel_v3_sequential_causal"
ARCHIVE = Path("artifacts/archive/optimistic-vlc-ppo-roof-seed1001-20261017")
PRIMARY_ESTIMATOR = ARCHIVE / "optimistic_vlc_ppo_evaluations/estimator-primary-serial-v1.json"
PRE_SUMMARY_FIX_SCRIPT_SHA256 = "c82bc281208105c8817e9d7b39c7758a974b6109da22efb1c1f8a245563455af"


def _settings() -> dict[str, Any]:
    settings: dict[str, Any] = json.loads(DECLARATION.read_text())
    if settings != {
        "schema": "hybrid-rf-vlc-rl.roof-parallel-v3-sequential-causal.v1",
        "scope": "development-only policy-owned causal primary versus parallel roof",
        "densities": [10, 20, 30], "validation_replicate": 0,
        "window_starts": [0, 4492, 8984], "frames_per_window": 16,
        "policy_seed": 1001,
        "roof_preflight_sha256": "1a4860af7f89f2dad2906c6604f792cba27a24602d19771314084f757b15f1b7",
        "primary_estimator_sha256": "f848fac4d97b7110f5144727e15cf554b92faf4b83026f6566b5e80f03921f87",
        "test_split_authorized": False, "ppo_training_authorized": False,
    }:
        raise ValueError("sequential causal declaration changed")
    return settings


def _source_hashes() -> dict[str, str]:
    paths = sorted((ROOT / "src/hybrid_v2x_rl").rglob("*.py"))
    paths.extend((ROOT / "configs/channel/vlc_roof_parallel_v3.yaml", DECLARATION,
                  Path(__file__).resolve()))
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths}


def _primary_estimator(reference_root: Path, settings: dict[str, Any]) -> SupervisedOpticalRiskEstimator:
    path = reference_root / PRIMARY_ESTIMATOR
    if sha256(path) != settings["primary_estimator_sha256"]:
        raise ValueError("archived primary training-only estimator changed")
    wrapper = json.loads(path.read_text())
    if wrapper["training_split_only"] is not True or wrapper["profile"] != "primary-serial-v1":
        raise ValueError("primary estimator is not the frozen training-only fit")
    return SupervisedOpticalRiskEstimator.from_dict(wrapper["estimator"])


def _summary(rows: list[dict[str, Any]], density: int, profile: str) -> dict[str, Any]:
    selected = [row for row in rows if row["density"] == density and row["profile"] == profile]
    if len(selected) != 3:
        raise ValueError("sequential causal validation roster changed")
    packets = sum(row["transitions"] for row in selected)
    counts = [sum(row["action_counts"][index] for row in selected)
              for index in range(len(POLICY_ACTION_ORDER))]
    if sum(counts) != packets:
        raise ValueError("sequential action counts do not reconcile with packets")
    actions = {name: counts[index] for index, name in enumerate(POLICY_ACTION_ORDER)
               if counts[index]}
    activation = 1.0 if profile == "primary-serial-v1" else 9.0
    rf_attempts = sum(row["reserved_rf_attempts"] for row in selected)
    vlc_activations = sum(row["vlc_activations"] for row in selected)
    return {
        "profile": profile, "density": density, "frames": 48, "packets": packets,
        "mean_miss": math.fsum(row["conditional_risk_sum"] for row in selected) / packets,
        "sampled_misses": sum(row["misses"] for row in selected),
        "mean_rf_attempts": rf_attempts / packets,
        "mean_cost": (rf_attempts + activation * vlc_activations) / packets,
        "action_counts": actions,
    }


def run(trace_root: Path, reference_root: Path) -> dict[str, Any]:
    settings = _settings()
    if sha256(PREFLIGHT) != settings["roof_preflight_sha256"]:
        raise ValueError("parallel preflight changed before sequential evaluation")
    preflight = json.loads(PREFLIGHT.read_text())
    old_settings = preflight_settings()
    _, roof_estimator = _archived(reference_root, old_settings)
    primary_estimator = _primary_estimator(reference_root, settings)
    configs = {"primary-serial-v1": load_profile(ROOT, profile="primary-serial-v1"),
               "roof-eight-parallel-v3": load_parallel_profile(ROOT)}
    estimators = {"primary-serial-v1": primary_estimator,
                  "roof-eight-parallel-v3": roof_estimator}
    if scope_hash(configs["primary-serial-v1"], "mobility_trace") != scope_hash(
            configs["roof-eight-parallel-v3"], "mobility_trace"):
        raise ValueError("primary and parallel mobility scopes differ")
    catalog = TraceCatalog.from_splits(trace_root, configs["primary-serial-v1"].environment.splits)
    hashes = _source_hashes()
    provenance = {
        "schema": settings["schema"], "declaration_sha256": sha256(DECLARATION),
        "source_hashes": hashes,
        "config_hashes": {name: config_hash(config) for name, config in configs.items()},
        "mobility_scope_hash": scope_hash(configs["primary-serial-v1"], "mobility_trace"),
        "roof_preflight_sha256": settings["roof_preflight_sha256"],
        "primary_estimator_sha256": settings["primary_estimator_sha256"],
        "archived_roof_estimator_sha256": old_settings["archived_roof_estimator_sha256"],
        "trace_root": str(trace_root.resolve()),
        "reference_root": str(reference_root.resolve()),
    }
    windows: list[dict[str, Any]] = []
    for density in settings["densities"]:
        trace_id = f"synthetic-d{density}-validation-{settings['validation_replicate']:03d}"
        source = catalog.source(trace_id)
        if source.split != "validation":
            raise ValueError("sequential causal source is not validation")
        for start in settings["window_starts"]:
            paired = []
            for profile, config in configs.items():
                destination = OUTPUT / "windows" / f"{profile}--{trace_id}--{start}.json"
                if destination.exists():
                    cached = json.loads(destination.read_text())
                    if cached["provenance"] != provenance:
                        legacy = dict(provenance)
                        legacy_hashes = dict(hashes)
                        legacy_hashes["scripts/evaluate_roof_parallel_v3_sequential_causal.py"] = (
                            PRE_SUMMARY_FIX_SCRIPT_SHA256
                        )
                        legacy["source_hashes"] = legacy_hashes
                        if cached["provenance"] != legacy:
                            raise ValueError("sequential causal cache provenance changed")
                else:
                    normalizer = ObservationNormalizer.from_config(config).freeze()
                    rollout = run_policy_rollout_with_state(
                        config, source, policy=CausalOpticalOffload(estimators[profile]),
                        start_frame_index=start,
                        max_frames=settings["frames_per_window"],
                        policy_seed=settings["policy_seed"], normalization_state=normalizer,
                    )
                    cached = {"provenance": provenance, "report": rollout.report.as_dict()}
                    atomic_json(destination, cached)
                report: dict[str, Any] = cached["report"]
                if (report["split"] != "validation" or report["trace_id"] != trace_id
                        or report["first_frame_index"] != start
                        or report["frames"] != settings["frames_per_window"]):
                    raise ValueError("sequential causal report window changed")
                paired.append((profile, report))
                windows.append({"density": density, "start": start, "profile": profile,
                                "transitions": report["transitions"],
                                "conditional_risk_sum": report["conditional_risk_sum"],
                                "misses": report["misses"],
                                "reserved_rf_attempts": report["reserved_rf_attempts"],
                                "vlc_activations": report["vlc_activations"],
                                "action_counts": report["action_counts"]})
            if (paired[0][1]["matched_tape_fingerprint"]
                    != paired[1][1]["matched_tape_fingerprint"]
                    or paired[0][1]["transitions"] != paired[1][1]["transitions"]):
                raise ValueError("sequential primary/parallel packet tape differs")
            print(f"sequential causal primary/roof: {trace_id} start={start}", flush=True)
    rows = [_summary(windows, density, profile) for density in settings["densities"]
            for profile in configs]
    comparisons = []
    for density in settings["densities"]:
        primary = next(row for row in rows if row["density"] == density
                       and row["profile"] == "primary-serial-v1")
        roof = next(row for row in rows if row["density"] == density
                    and row["profile"] == "roof-eight-parallel-v3")
        same_frame_roof = next(row for row in preflight["rows"]
                               if row["density"] == density and row["policy"] == "causal-offload")
        comparisons.append({"density": density,
                            "roof_minus_primary_miss": roof["mean_miss"] - primary["mean_miss"],
                            "roof_minus_same_frame_roof_miss": roof["mean_miss"] - same_frame_roof["mean_miss"],
                            "roof_minus_primary_cost": roof["mean_cost"] - primary["mean_cost"]})
    if _source_hashes() != hashes:
        raise ValueError("source changed during sequential causal evaluation")
    result = {"schema": settings["schema"], "provenance": provenance,
              "rows": rows, "comparisons": comparisons,
              "reused_window_script_sha256": PRE_SUMMARY_FIX_SCRIPT_SHA256,
              "development_only": True, "test_split_opened": False,
              "ppo_training_started": False}
    atomic_json(OUTPUT / "result.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-root", required=True, type=Path)
    parser.add_argument("--reference-root", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.trace_root, args.reference_root)
    print(json.dumps({"rows": result["rows"], "comparisons": result["comparisons"]},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
