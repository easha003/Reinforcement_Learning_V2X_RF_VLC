#!/usr/bin/env python3
"""Matched packet-outcome preflight of roof capacity v2 against archived v1."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json, sha256
from hybrid_v2x_rl.agents.optimistic_vlc_ppo import MatchedCheck
from hybrid_v2x_rl.agents.roof_capacity_v2 import load_capacity_profile
from hybrid_v2x_rl.config.hashing import config_hash, scope_hash
from hybrid_v2x_rl.mean_field.baselines import SupervisedOpticalRiskEstimator
from hybrid_v2x_rl.mean_field.deterministic_rollout import run_policy_rollout_with_state
from hybrid_v2x_rl.mean_field.frames import TraceCatalog
from hybrid_v2x_rl.mean_field.normalization import ObservationNormalizer

ROOT = Path(__file__).resolve().parents[1]
DECLARATION = ROOT / "configs/evaluation/roof_capacity_v2_preflight.json"
OUTPUT = ROOT / "artifacts/evaluations/roof_capacity_v2_preflight"
ARCHIVE = Path("artifacts/archive/optimistic-vlc-ppo-roof-seed1001-20261017")
ARCHIVED_EVALUATION = ARCHIVE / "optimistic_vlc_ppo_evaluations"


def _settings() -> dict[str, Any]:
    settings: dict[str, Any] = json.loads(DECLARATION.read_text())
    if settings != {
        "schema": "hybrid-rf-vlc-rl.roof-capacity-v2-preflight.v1",
        "scope": "matched development-only v2 versus archived v1 and primary",
        "profile": "roof-eight-capacity-v2", "densities": [10, 20, 30],
        "validation_replicate": 0, "window_starts": [0, 4492, 8984],
        "frames_per_window": 16, "policy_seed": 1001,
        "policies": ["fixed-dup4", "causal-offload", "oracle-offload"],
        "archived_preflight_sha256": "533b43ead46fb3be02d55faa72bdf3c99ab4a913c85fa157559309bc2a04621d",
        "archived_roof_estimator_sha256": "ddff83217b543fae7e2e051aa6131c7d222bc8ba7200cd2e196ad290c588968e",
        "expected_v2_fixed_denials": {"10": 53, "20": 164, "30": 371},
        "test_split_authorized": False, "ppo_training_authorized": False,
    }:
        raise ValueError("roof capacity v2 preflight declaration changed")
    return settings


def _source_hashes() -> dict[str, str]:
    paths = sorted((ROOT / "src/hybrid_v2x_rl").rglob("*.py"))
    paths.extend((ROOT / "configs/channel/vlc_roof_capacity_v2.yaml", DECLARATION,
                  Path(__file__).resolve()))
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths}


def _archived(reference_root: Path, settings: dict[str, Any]) -> tuple[dict[str, Any], SupervisedOpticalRiskEstimator]:
    archive = reference_root / ARCHIVED_EVALUATION
    preflight_path = archive / "preflight.json"
    estimator_path = archive / "estimator-roof-eight-serial-v1.json"
    if (sha256(preflight_path) != settings["archived_preflight_sha256"]
            or sha256(estimator_path) != settings["archived_roof_estimator_sha256"]):
        raise ValueError("archived roof preflight or training-only estimator changed")
    preflight: dict[str, Any] = json.loads(preflight_path.read_text())
    wrapper = json.loads(estimator_path.read_text())
    if (preflight["test_split_opened"] is not False
            or wrapper["training_split_only"] is not True
            or wrapper["profile"] != "roof-eight-serial-v1"):
        raise ValueError("archived reference no longer has the frozen split/profile")
    roster = preflight["provenance"]["validation_windows"]
    expected = [
        {"density_vehicles_per_lane_km": float(density), "frames": 16,
         "split": "validation", "start_frame_index": start,
         "trace_id": f"synthetic-d{density}-validation-000"}
        for density in settings["densities"] for start in settings["window_starts"]
    ]
    if roster != expected:
        raise ValueError("archived validation frame roster changed")
    estimator = SupervisedOpticalRiskEstimator.from_dict(wrapper["estimator"])
    return preflight, estimator


def _aggregate(frames: list[dict[str, Any]], *, profile: str, density: int,
               policies: list[str]) -> list[dict[str, Any]]:
    selected = [frame for frame in frames if frame["density"] == density]
    packets = sum(frame["packets"] for frame in selected)
    if len(selected) != 48 or packets <= 0:
        raise ValueError("v2 density frame or packet roster changed")
    rows = []
    for name in policies:
        metrics = [frame["policies"][name] for frame in selected]
        actions: Counter[str] = Counter()
        for metric in metrics:
            actions.update(metric["action_counts"])
        rows.append({
            "profile": profile, "density": density, "policy": name,
            "packets": packets, "frames": len(selected),
            "mean_miss": math.fsum(metric["risk_sum"] for metric in metrics) / packets,
            "sampled_misses": sum(metric["misses"] for metric in metrics),
            "mean_cost": math.fsum(metric["cost_sum"] for metric in metrics) / packets,
            "mean_rf_attempts": sum(metric["rf_attempts"] for metric in metrics) / packets,
            "optical_bundles": sum(metric["optical_bundles"] for metric in metrics),
            "optical_service_denied": sum(metric["service_denied"] for metric in metrics),
            "action_counts": dict(actions),
        })
    return rows


def run(trace_root: Path, reference_root: Path) -> dict[str, Any]:
    settings = _settings()
    old, estimator = _archived(reference_root, settings)
    config = load_capacity_profile(ROOT)
    catalog = TraceCatalog.from_splits(trace_root, config.environment.splits)
    hashes = _source_hashes()
    provenance = {
        "schema": settings["schema"], "declaration_sha256": sha256(DECLARATION),
        "source_hashes": hashes, "config_hash": config_hash(config),
        "mobility_scope_hash": scope_hash(config, "mobility_trace"),
        "archived_preflight_sha256": settings["archived_preflight_sha256"],
        "archived_roof_estimator_sha256": settings["archived_roof_estimator_sha256"],
        "trace_root": str(trace_root.resolve()), "reference_root": str(reference_root.resolve()),
    }
    frames: list[dict[str, Any]] = []
    for density in settings["densities"]:
        trace_id = f"synthetic-d{density}-validation-{settings['validation_replicate']:03d}"
        source = catalog.source(trace_id)
        if source.split != "validation":
            raise ValueError("preflight source is not validation")
        for start in settings["window_starts"]:
            name = f"{settings['profile']}--{trace_id}--{start}.json"
            destination = OUTPUT / "windows" / name
            old_window_path = (reference_root / ARCHIVED_EVALUATION / "validation"
                               / f"roof-eight-serial-v1--{trace_id}--{start}.json")
            old_window = json.loads(old_window_path.read_text())
            if destination.exists():
                cached = json.loads(destination.read_text())
                if cached["provenance"] != provenance:
                    raise ValueError("v2 cached window provenance changed")
            else:
                probe = MatchedCheck(config, estimator)
                normalizer = ObservationNormalizer.from_config(config).freeze()
                rollout = run_policy_rollout_with_state(
                    config, source, policy=probe, start_frame_index=start,
                    max_frames=settings["frames_per_window"], policy_seed=settings["policy_seed"],
                    normalization_state=normalizer,
                )
                if not math.isclose(
                    math.fsum(frame["policies"]["fixed-dup4"]["risk_sum"]
                              for frame in probe.frames),
                    rollout.report.conditional_risk_sum, rel_tol=1e-12, abs_tol=1e-12,
                ):
                    raise ValueError("v2 fixed counterfactual did not match its rollout")
                cached = {"provenance": provenance, "frames": probe.frames,
                          "fixed_rollout": rollout.report.as_dict()}
                atomic_json(destination, cached)
            if (cached["fixed_rollout"]["matched_tape_fingerprint"]
                    != old_window["fixed_rollout"]["matched_tape_fingerprint"]):
                raise ValueError("v2 and archived v1 did not share the packet tape")
            if len(cached["frames"]) != settings["frames_per_window"]:
                raise ValueError("v2 window frame count changed")
            for now, before in zip(cached["frames"], old_window["frames"], strict=True):
                if (now["trace_id"] != before["trace_id"]
                        or now["frame_index"] != before["frame_index"]
                        or now["packets"] != before["packets"]):
                    raise ValueError("v2 and archived v1 physical frames differ")
                for name in settings["policies"]:
                    if (now["policies"][name]["action_counts"]
                            != before["policies"][name]["action_counts"]
                            or now["policies"][name]["rf_attempts"]
                            != before["policies"][name]["rf_attempts"]):
                        raise ValueError("v2 unexpectedly changed policy actions or RF reservations")
            frames.extend(cached["frames"])
            print(f"roof capacity v2 preflight: {trace_id} start={start}", flush=True)
    rows = [row for density in settings["densities"]
            for row in _aggregate(frames, profile=settings["profile"], density=density,
                                  policies=settings["policies"])]
    old_rows = old["rows"]
    comparisons = []
    for row in rows:
        prior = next(value for value in old_rows
                     if value["profile"] == "roof-eight-serial-v1"
                     and value["density"] == row["density"]
                     and value["policy"] == row["policy"])
        primary = next(value for value in old_rows
                       if value["profile"] == "primary-serial-v1"
                       and value["density"] == row["density"]
                       and value["policy"] == row["policy"])
        if (row["packets"] != prior["packets"]
                or row["action_counts"] != prior["action_counts"]
                or not math.isclose(row["mean_rf_attempts"], prior["mean_rf_attempts"],
                                    rel_tol=1e-12, abs_tol=1e-12)
                or not math.isclose(row["mean_cost"], prior["mean_cost"],
                                    rel_tol=1e-12, abs_tol=1e-12)):
            raise ValueError("v2 action/resource comparison no longer isolates scheduling")
        if (row["policy"] == "fixed-dup4"
                and row["optical_service_denied"]
                != settings["expected_v2_fixed_denials"][str(row["density"])]):
            raise ValueError("v2 fixed service did not attain the capacity audit")
        comparisons.append({
            "density": row["density"], "policy": row["policy"],
            "v2_minus_roof_v1_miss": row["mean_miss"] - prior["mean_miss"],
            "v2_minus_primary_miss": row["mean_miss"] - primary["mean_miss"],
            "roof_v1_denials": prior["optical_service_denied"],
            "v2_denials": row["optical_service_denied"],
        })
    if _source_hashes() != hashes:
        raise ValueError("v2 source changed during matched preflight")
    result = {"schema": settings["schema"], "provenance": provenance,
              "rows": rows, "comparisons": comparisons,
              "archived_reference_rows": old_rows,
              "development_only": True, "test_split_opened": False,
              "ppo_training_started": False,
              "interpretation": "Matched same-frame fixed/causal/oracle counterfactuals isolate the scheduler, not full policy-owned causal feedback or PPO performance."}
    atomic_json(OUTPUT / "result.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-root", required=True, type=Path)
    parser.add_argument("--reference-root", required=True, type=Path)
    args = parser.parse_args()
    report = run(args.trace_root, args.reference_root)
    print(json.dumps({"rows": report["rows"], "comparisons": report["comparisons"]},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
