#!/usr/bin/env python3
"""Matched validation packet preflight of independently parallel roof VLC."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from preflight_roof_capacity_v2 import _aggregate, _archived

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json, sha256
from hybrid_v2x_rl.agents.optimistic_vlc_ppo import MatchedCheck
from hybrid_v2x_rl.agents.roof_parallel_v3 import load_parallel_profile
from hybrid_v2x_rl.config.hashing import config_hash, scope_hash
from hybrid_v2x_rl.mean_field.deterministic_rollout import run_policy_rollout_with_state
from hybrid_v2x_rl.mean_field.frames import TraceCatalog
from hybrid_v2x_rl.mean_field.normalization import ObservationNormalizer

ROOT = Path(__file__).resolve().parents[1]
DECLARATION = ROOT / "configs/evaluation/roof_parallel_v3_preflight.json"
OUTPUT = ROOT / "artifacts/evaluations/roof_parallel_v3_preflight"
V2_RESULT = Path("artifacts/evaluations/roof_capacity_v2_preflight/result.json")
V2_WINDOWS = Path("artifacts/evaluations/roof_capacity_v2_preflight/windows")


def _settings() -> dict[str, Any]:
    settings: dict[str, Any] = json.loads(DECLARATION.read_text())
    if settings != {
        "schema": "hybrid-rf-vlc-rl.roof-parallel-v3-preflight.v1",
        "scope": "matched development-only v3 versus frozen primary, roof v1 and roof v2",
        "profile": "roof-eight-parallel-v3", "densities": [10, 20, 30],
        "validation_replicate": 0, "window_starts": [0, 4492, 8984],
        "frames_per_window": 16, "policy_seed": 1001,
        "policies": ["fixed-dup4", "causal-offload", "oracle-offload"],
        "archived_preflight_sha256": "533b43ead46fb3be02d55faa72bdf3c99ab4a913c85fa157559309bc2a04621d",
        "archived_roof_estimator_sha256": "ddff83217b543fae7e2e051aa6131c7d222bc8ba7200cd2e196ad290c588968e",
        "roof_v2_result_sha256": "090dc698ca4e94c0a68f3e55843b14761c714c986f11d33c70165a5e4731abb5",
        "test_split_authorized": False, "ppo_training_authorized": False,
    }:
        raise ValueError("roof parallel v3 preflight declaration changed")
    return settings


def _source_hashes() -> dict[str, str]:
    paths = sorted((ROOT / "src/hybrid_v2x_rl").rglob("*.py"))
    paths.extend((ROOT / "configs/channel/vlc_roof_parallel_v3.yaml", DECLARATION,
                  Path(__file__).resolve()))
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths}


def run(trace_root: Path, reference_root: Path, v2_root: Path) -> dict[str, Any]:
    settings = _settings()
    old, estimator = _archived(reference_root, settings)
    v2_path = v2_root / V2_RESULT
    if sha256(v2_path) != settings["roof_v2_result_sha256"]:
        raise ValueError("frozen roof v2 preflight result changed")
    v2: dict[str, Any] = json.loads(v2_path.read_text())
    if (v2["test_split_opened"] is not False or v2["ppo_training_started"] is not False
            or len(v2["rows"]) != 9):
        raise ValueError("roof v2 preflight is no longer development-only")
    config = load_parallel_profile(ROOT)
    catalog = TraceCatalog.from_splits(trace_root, config.environment.splits)
    hashes = _source_hashes()
    provenance = {
        "schema": settings["schema"], "declaration_sha256": sha256(DECLARATION),
        "source_hashes": hashes, "config_hash": config_hash(config),
        "mobility_scope_hash": scope_hash(config, "mobility_trace"),
        "archived_preflight_sha256": settings["archived_preflight_sha256"],
        "archived_roof_estimator_sha256": settings["archived_roof_estimator_sha256"],
        "roof_v2_result_sha256": settings["roof_v2_result_sha256"],
        "trace_root": str(trace_root.resolve()),
        "reference_root": str(reference_root.resolve()), "v2_root": str(v2_root.resolve()),
    }
    frames: list[dict[str, Any]] = []
    for density in settings["densities"]:
        trace_id = f"synthetic-d{density}-validation-{settings['validation_replicate']:03d}"
        source = catalog.source(trace_id)
        if source.split != "validation":
            raise ValueError("parallel preflight source is not validation")
        for start in settings["window_starts"]:
            name = f"{settings['profile']}--{trace_id}--{start}.json"
            destination = OUTPUT / "windows" / name
            v2_window_path = v2_root / V2_WINDOWS / name.replace(
                "roof-eight-parallel-v3", "roof-eight-capacity-v2"
            )
            v2_window = json.loads(v2_window_path.read_text())
            if destination.exists():
                cached = json.loads(destination.read_text())
                if cached["provenance"] != provenance:
                    raise ValueError("parallel cached window provenance changed")
            else:
                probe = MatchedCheck(config, estimator)
                normalizer = ObservationNormalizer.from_config(config).freeze()
                rollout = run_policy_rollout_with_state(
                    config, source, policy=probe, start_frame_index=start,
                    max_frames=settings["frames_per_window"], policy_seed=settings["policy_seed"],
                    normalization_state=normalizer,
                )
                fixed = math.fsum(frame["policies"]["fixed-dup4"]["risk_sum"]
                                  for frame in probe.frames)
                if not math.isclose(fixed, rollout.report.conditional_risk_sum,
                                    rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError("parallel fixed counterfactual disagrees with rollout")
                cached = {"provenance": provenance, "frames": probe.frames,
                          "fixed_rollout": rollout.report.as_dict()}
                atomic_json(destination, cached)
            if (cached["fixed_rollout"]["matched_tape_fingerprint"]
                    != v2_window["fixed_rollout"]["matched_tape_fingerprint"]):
                raise ValueError("parallel and v2 did not share packet tape")
            if len(cached["frames"]) != settings["frames_per_window"]:
                raise ValueError("parallel validation frame count changed")
            for now, before in zip(cached["frames"], v2_window["frames"], strict=True):
                if (now["trace_id"] != before["trace_id"]
                        or now["frame_index"] != before["frame_index"]
                        or now["packets"] != before["packets"]):
                    raise ValueError("parallel and v2 physical frames differ")
                for name in settings["policies"]:
                    if (now["policies"][name]["action_counts"]
                            != before["policies"][name]["action_counts"]
                            or now["policies"][name]["rf_attempts"]
                            != before["policies"][name]["rf_attempts"]):
                        raise ValueError("parallel service unexpectedly changed policy or RF")
            frames.extend(cached["frames"])
            print(f"roof parallel v3 preflight: {trace_id} start={start}", flush=True)
    rows = [row for density in settings["densities"]
            for row in _aggregate(frames, profile=settings["profile"], density=density,
                                  policies=settings["policies"])]
    comparisons = []
    for row in rows:
        prior = next(value for value in v2["rows"]
                     if value["density"] == row["density"] and value["policy"] == row["policy"])
        primary = next(value for value in old["rows"]
                       if value["profile"] == "primary-serial-v1"
                       and value["density"] == row["density"]
                       and value["policy"] == row["policy"])
        if (row["packets"] != prior["packets"]
                or row["action_counts"] != prior["action_counts"]
                or not math.isclose(row["mean_rf_attempts"], prior["mean_rf_attempts"],
                                    rel_tol=1e-12, abs_tol=1e-12)
                or not math.isclose(row["mean_cost"], prior["mean_cost"],
                                    rel_tol=1e-12, abs_tol=1e-12)):
            raise ValueError("parallel comparison no longer isolates optical service")
        comparisons.append({
            "density": row["density"], "policy": row["policy"],
            "v3_minus_v2_miss": row["mean_miss"] - prior["mean_miss"],
            "v3_minus_primary_miss": row["mean_miss"] - primary["mean_miss"],
            "v2_denials": prior["optical_service_denied"],
            "v3_denials": row["optical_service_denied"],
        })
    if _source_hashes() != hashes:
        raise ValueError("parallel source changed during preflight")
    result = {
        "schema": settings["schema"], "provenance": provenance,
        "rows": rows, "comparisons": comparisons,
        "roof_v2_rows": v2["rows"], "archived_reference_rows": old["rows"],
        "development_only": True, "test_split_opened": False,
        "ppo_training_started": False,
        "interpretation": "Matched same-frame counterfactuals isolate the parallel optical-service assumption; they are not closed-loop PPO results.",
    }
    atomic_json(OUTPUT / "result.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-root", required=True, type=Path)
    parser.add_argument("--reference-root", required=True, type=Path)
    parser.add_argument("--v2-root", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.trace_root, args.reference_root, args.v2_root)
    print(json.dumps({"rows": result["rows"], "comparisons": result["comparisons"]},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
