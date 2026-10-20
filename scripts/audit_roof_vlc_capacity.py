#!/usr/bin/env python3
"""Audit greedy versus exact two-slot roof-VLC endpoint capacity."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json, sha256
from hybrid_v2x_rl.agents.optimistic_vlc_ppo import load_profile
from hybrid_v2x_rl.channels.vlc.model import VLCChannelResult
from hybrid_v2x_rl.config.hashing import config_hash, scope_hash
from hybrid_v2x_rl.core.enums import FailureCause
from hybrid_v2x_rl.core.policy_actions import ActionResourceMap, PolicyAction
from hybrid_v2x_rl.mean_field.action_ledger import FrameActionLedger
from hybrid_v2x_rl.mean_field.frames import PopulationFrameReader, TraceCatalog
from hybrid_v2x_rl.mean_field.optical_capacity import (
    OpticalRequest as PairEdge,
)
from hybrid_v2x_rl.mean_field.optical_capacity import (
    greedy_served,
    maximum_capacity_served,
)
from hybrid_v2x_rl.mean_field.optical_execution import bundle_airtime_s, serve_optical_packets

ROOT = Path(__file__).resolve().parents[1]
DECLARATION = ROOT / "configs/evaluation/roof_vlc_capacity_audit_v1.json"
OUTPUT = ROOT / "artifacts/evaluations/roof_vlc_capacity_audit_v1/result.json"


def _edge_count(edges: list[PairEdge]) -> int:
    tx = Counter(edge.transmitter_id for edge in edges)
    rx = Counter(edge.receiver_id for edge in edges)
    return max((*tx.values(), *rx.values()), default=0)


def audit_frame(edges: list[PairEdge], *, slots: int, frame_index: int) -> dict[str, int]:
    greedy = greedy_served(edges, slots=slots, frame_index=frame_index)
    maximum = maximum_capacity_served(edges, slots=slots) if len(greedy) < len(edges) else greedy
    if len(maximum) < len(greedy):
        raise ValueError("capacity optimum is worse than the frozen greedy rule")
    return {
        "packets": len(edges),
        "max_endpoint_degree": _edge_count(edges),
        "greedy_denials": len(edges) - len(greedy),
        "capacity_unavoidable_denials": len(edges) - len(maximum),
        "greedy_avoidable_denials": len(maximum) - len(greedy),
    }


def declaration() -> dict[str, Any]:
    settings: dict[str, Any] = json.loads(DECLARATION.read_text())
    if settings != {
        "schema": "hybrid-rf-vlc-rl.roof-vlc-capacity-audit.v1",
        "scope": "development-only optical endpoint capacity; no policy training or test use",
        "profile": "roof-eight-serial-v1", "density_values": [10, 20, 30],
        "validation_replicate": 0, "window_starts": [0, 4492, 8984],
        "frames_per_window": 16, "deadline_s": 0.01,
        "bundle_airtime_s": 0.0048, "slots_per_endpoint": 2,
        "old_all_optical_greedy_denials": {"10": 136, "20": 289, "30": 577},
        "test_split_authorized": False, "ppo_training_authorized": False,
    }:
        raise ValueError("roof capacity audit declaration changed")
    if (bundle_airtime_s(settings["profile"]) != settings["bundle_airtime_s"]
            or math.floor(settings["deadline_s"] / settings["bundle_airtime_s"])
            != settings["slots_per_endpoint"]):
        raise ValueError("roof service timing no longer matches the audit declaration")
    return settings


def run(trace_root: Path) -> dict[str, Any]:
    settings = declaration()
    config = load_profile(ROOT, profile=settings["profile"])
    if config.service.deadline_s != settings["deadline_s"]:
        raise ValueError("configured roof deadline changed")
    catalog = TraceCatalog.from_splits(trace_root, config.environment.splits)
    rows: list[dict[str, Any]] = []
    dummy = VLCChannelResult(1.0, 10.0, True, False, 0.0, 0.0, 0.0,
                             True, FailureCause.NONE)
    resources = ActionResourceMap("1.0.0", 1.0, 9.0)
    for density in settings["density_values"]:
        trace_id = f"synthetic-d{density}-validation-{settings['validation_replicate']:03d}"
        source = catalog.source(trace_id)
        reader = PopulationFrameReader(
            source, generation_period_s=config.service.generation_period_s,
            expected_config_hash=config_hash(config),
            expected_config_scope_hashes={"mobility_trace": scope_hash(config, "mobility_trace")},
        )
        for start in settings["window_starts"]:
            for frame in reader.iter_frames(
                start_frame_index=start, max_frames=settings["frames_per_window"]
            ):
                edges = [PairEdge(pair.pair_id, pair.transmitter.vehicle_id,
                                  pair.receiver.vehicle_id) for pair in frame.pairs]
                audit = audit_frame(edges, slots=settings["slots_per_endpoint"],
                                    frame_index=frame.index)
                ledger = FrameActionLedger.from_frame(
                    frame, dict.fromkeys(frame.active_pair_ids, PolicyAction.DUP_4),
                    resource_map=resources,
                )
                service = serve_optical_packets(
                    frame, ledger, dict.fromkeys(frame.active_pair_ids, dummy),
                    profile="roof-eight-capacity-v2", deadline_s=settings["deadline_s"],
                )
                if len(service.denied_pair_ids) != audit["capacity_unavoidable_denials"]:
                    raise ValueError("capacity v2 implementation missed the exact bound")
                rows.append({"trace_id": trace_id, "density": density,
                             "frame_index": frame.index, **audit,
                             "v2_service_denials": len(service.denied_pair_ids)})
    by_density: dict[str, dict[str, int]] = {}
    for density in settings["density_values"]:
        group = [row for row in rows if row["density"] == density]
        if len(group) != len(settings["window_starts"]) * settings["frames_per_window"]:
            raise ValueError("capacity audit frame roster changed")
        totals = {key: sum(row[key] for row in group) for key in (
            "packets", "greedy_denials", "capacity_unavoidable_denials",
            "greedy_avoidable_denials", "v2_service_denials",
        )}
        if totals["greedy_denials"] != settings["old_all_optical_greedy_denials"][str(density)]:
            raise ValueError(
                f"capacity audit did not reproduce frozen roof denials at density {density}: "
                f"got {totals['greedy_denials']}, expected "
                f"{settings['old_all_optical_greedy_denials'][str(density)]}, "
                f"packets {totals['packets']}"
            )
        totals["frames_with_greedy_denial"] = sum(row["greedy_denials"] > 0 for row in group)
        totals["frames_with_unavoidable_denial"] = sum(
            row["capacity_unavoidable_denials"] > 0 for row in group
        )
        totals["maximum_endpoint_degree"] = max(row["max_endpoint_degree"] for row in group)
        by_density[str(density)] = totals
    result = {
        "schema": settings["schema"], "declaration_sha256": sha256(DECLARATION),
        "trace_root": str(trace_root.resolve()), "slots_per_endpoint": settings["slots_per_endpoint"],
        "by_density": by_density, "frames": rows,
        "development_only": True, "test_split_opened": False, "ppo_training_started": False,
        "interpretation": "Capacity-optimal b-matching is an all-optical endpoint-service upper bound; it does not evaluate optical propagation, RF load, packet miss, or a deployable scheduler.",
    }
    atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-root", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.trace_root)
    print(json.dumps({"by_density": result["by_density"], "output": str(OUTPUT)}, indent=2))


if __name__ == "__main__":
    main()
