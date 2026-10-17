"""AV1–AV8 bounded physical-model and resource feasibility study.

All outputs are validation diagnostics. Truth-based optical admission and ideal
central coordination are explicit optimistic assumptions, never PPO features.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import (
    DECLARATION,
    SNAPSHOT_SCHEMA,
    atomic_json,
    load_contract,
    read_json,
    sha256,
)
from hybrid_v2x_rl.channels.rf.model import RFPropagationResult
from hybrid_v2x_rl.channels.vlc.auxiliary import (
    AuxiliaryRay,
    evaluate_ray,
    obstruction,
    sector_mount,
    selection_miss,
)
from hybrid_v2x_rl.channels.vlc.model import VVLCChannel
from hybrid_v2x_rl.config.models import ProjectConfig
from hybrid_v2x_rl.core.enums import RFPropagationState
from hybrid_v2x_rl.core.geometry import OrientedRectangle, Segment, segment_intersects_rectangle
from hybrid_v2x_rl.core.link_endpoints import optical_link_path
from hybrid_v2x_rl.core.policy_actions import ActionResourceMap, PolicyAction
from hybrid_v2x_rl.env.assembly import build_vlc_channel
from hybrid_v2x_rl.geometry.spatial_index import SpatialIndex
from hybrid_v2x_rl.mean_field.action_ledger import FrameActionLedger
from hybrid_v2x_rl.mean_field.auxiliary_schedule import SchedulingFlow, schedule_flows
from hybrid_v2x_rl.mean_field.frames import (
    FrameTraceSource,
    PairLifecycle,
    PopulationFrame,
    PopulationPair,
)
from hybrid_v2x_rl.mean_field.local_rf_pipeline import LocalRFPhysicsModel
from hybrid_v2x_rl.mobility.trace_io import VehicleTraceRecord


def load_snapshots(root: Path, output: Path) -> list[dict[str, Any]]:
    manifest = read_json(output / "snapshot_manifest.json")
    expected = sha256(root / DECLARATION)
    if (manifest["provenance"]["schema"] != SNAPSHOT_SCHEMA
            or manifest["provenance"]["declaration_sha256"] != expected
            or len(manifest["windows"]) != 9):
        raise ValueError("AV snapshot declaration or window count drift")
    capture_digest = manifest["provenance"]["capture_code_sha256"]
    capture_sources = (root / "src/hybrid_v2x_rl/agents/auxiliary_vlc_capture.py",
                       output / "capture_source.py.txt")
    if not any(p.is_file() and sha256(p) == capture_digest for p in capture_sources):
        raise ValueError("snapshot capture implementation is not preserved")
    frames: list[dict[str, Any]] = []
    identities: set[tuple[str, int]] = set()
    for window in manifest["windows"]:
        path = output / window["file"]
        if sha256(path) != window["sha256"]:
            raise ValueError("AV snapshot digest drift")
        payload = read_json(path)
        if payload["provenance"] != manifest["provenance"] or len(payload["frames"]) != 16:
            raise ValueError("AV snapshot provenance or frame count drift")
        for frame in payload["frames"]:
            key = (frame["trace_id"], frame["frame_index"])
            if "-validation-" not in frame["trace_id"] or key in identities:
                raise ValueError("AV frame split or identity drift")
            identities.add(key)
            frames.append(frame)
    if Counter(f["density"] for f in frames) != {10: 48, 20: 48, 30: 48}:
        raise ValueError("AV density counts drift")
    return frames


def restore_frame(raw: dict[str, Any]) -> PopulationFrame:
    vehicles = tuple(VehicleTraceRecord(**row) for row in raw["vehicles"])
    lookup = {v.vehicle_id: v for v in vehicles}
    pairs = tuple(PopulationPair(
        r["pair_id"], r["episode_step"], lookup[r["tx"]], lookup[r["rx"]],
        PairLifecycle(**r["lifecycle"]),
    ) for r in raw["rows"])
    source = FrameTraceSource(Path(raw["trace_id"]), raw["trace_id"], "validation", raw["density"], 0)
    return PopulationFrame(source, raw["frame_index"], raw["time_s"], vehicles, pairs)


def _primary_blocked(pair: PopulationPair, buildings: tuple[OrientedRectangle, ...]) -> bool:
    segment = optical_link_path(pair.transmitter, pair.receiver).segment
    return any(segment_intersects_rectangle(segment, b) for b in buildings)


def optical_rows(
    raw: dict[str, Any], frame: PopulationFrame, *, base: VVLCChannel,
    buildings: tuple[OrientedRectangle, ...], profiles: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    spatial = SpatialIndex.build(frame.vehicles)
    result = []
    for pair, row in zip(frame.pairs, raw["rows"], strict=True):
        primary = row["primary"]["total_failure_probability"]
        primary_building = _primary_blocked(pair, buildings)
        strict_primary = 1.0 if primary_building else primary
        probabilities = {"control": primary, "building-aware-control": strict_primary}
        geometry_pass: dict[str, bool] = {}
        best_rays: dict[str, Any] = {}
        obstruction_cache: dict[tuple[Any, ...], tuple[bool, bool, bool]] = {}
        ray_cache: dict[tuple[str, float, int], AuxiliaryRay] = {}

        def blocked(tx: Any, rx: Any, *,
                    cache: dict[tuple[Any, ...], tuple[bool, bool, bool]] = obstruction_cache,
                    endpoints: tuple[str, str] = pair.endpoint_ids) -> tuple[bool, bool, bool]:
            key = (tx.position, tx.height_m, rx.position, rx.height_m)
            if key not in cache:
                segment = Segment(tx.position, rx.position)
                cache[key] = obstruction(
                    tx, rx, vehicles=spatial.candidates(segment), buildings=buildings,
                    endpoint_ids=endpoints,
                )
            return cache[key]

        for profile in profiles:
            profile_id = profile["id"]
            if profile_id == "control":
                continue
            rays = []
            for yaw in profile["yaw_deg"]:
                tx = sector_mount(pair.transmitter, yaw, profile["placement"])
                for rx_yaw in (0, 90, 180, 270):
                    key = (profile["placement"], yaw, rx_yaw)
                    if key not in ray_cache:
                        rx = sector_mount(pair.receiver, rx_yaw, profile["placement"], receiver=True)
                        ray_cache[key] = evaluate_ray(tx, rx, base=base, blocked=blocked(tx, rx))
                    rays.append(ray_cache[key])
            best = min(rays, key=lambda ray: (ray.miss, -ray.snr))
            probabilities[profile_id] = selection_miss(strict_primary, [r.miss for r in rays])
            geometry_pass[profile_id] = any(not r.occluded and r.in_fov and r.in_beam for r in rays)
            best_rays[profile_id] = asdict(best)
        roof_tx = sector_mount(pair.transmitter, 0, "roof")
        roof_rx = sector_mount(pair.receiver, 180, "roof", receiver=True)
        roof_obstruction = blocked(roof_tx, roof_rx)
        probabilities["clear-roof-ideal-bound"] = strict_primary if any(roof_obstruction) else 0.0
        result.append({
            "pair_id": pair.pair_id, "probabilities": probabilities,
            "primary_building_blocked": primary_building,
            "roof_blockage": {"building": roof_obstruction[0], "other_vehicle": roof_obstruction[1],
                              "endpoint_body": roof_obstruction[2]},
            "geometry_pass": geometry_pass, "best_rays": best_rays,
        })
    return result


def audit_and_propagation(
    frames: list[dict[str, Any]], optical: list[list[dict[str, Any]]], root: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    audit = []
    propagation = []
    names = list(optical[0][0]["probabilities"])
    source = read_json(root / "artifacts/evaluations/vlc_diversity_baseline_audit.json")
    control_cell = next(c for c in source["cells"] if c["action_name"] == "DUP-4")
    for density in (10, 20, 30):
        rows = [(row, o) for frame, os in zip(frames, optical, strict=True)
                if frame["density"] == density for row, o in zip(frame["rows"], os, strict=True)]
        count = len(rows)
        fixed = math.fsum(r["dup4_risk"] for r, _ in rows) / count
        expected = next(r for r in control_cell["densities"]
                        if r["density_vehicles_per_lane_km"] == density)["all_rows_mean_conditional_miss_risk"]
        if not math.isclose(fixed, expected, rel_tol=1e-10, abs_tol=1e-14):
            raise ValueError(f"AV1 baseline failed at d{density}: {fixed} vs {expected}")
        rf_weight = math.fsum(r["rf"]["decoding_failure_probability"]**4 for r, _ in rows)
        partitions: dict[str, list[float]] = defaultdict(list)
        hard_rows = []
        for r, o in rows:
            p4 = r["rf"]["decoding_failure_probability"]**4
            g = r["geometry"]
            signature = "+".join(name for name, present in (
                ("vehicle-occlusion", r["primary"]["occluded"]),
                ("building", o["primary_building_blocked"]),
                ("beam", not r["primary"]["beam_aimed"]),
                ("receiver-fov", not r["primary"]["within_field_of_view"]),
            ) if present) or "clear-decoding"
            partitions[signature].append(p4 * r["primary"]["total_failure_probability"])
            if p4 >= 1e-4:
                hard_rows.append({
                    "pair_id": r["pair_id"], "rf4_risk": p4,
                    "separation_m": g["separation_m"],
                    "bearing_deg": math.degrees(g["relative_bearing_rad"]),
                    "relative_heading_deg": math.degrees(g["relative_heading_rad"]),
                    "incidence_deg": math.degrees(g["incidence_angle_rad"]),
                    "rf_state": r["rf"]["propagation_state"],
                    "signature": signature, "roof_blockage": o["roof_blockage"],
                    "optical": o["probabilities"],
                })
        audit.append({
            "density": density, "rows": count, "baseline_dup4": fixed,
            "baseline_reconciled": True, "hard_rows": hard_rows,
            "primary_building_blocked_rows": sum(o["primary_building_blocked"] for _, o in rows),
            "rf_weighted_failure_groups": [
                {"signature": key, "rows": len(values), "contribution": math.fsum(values) / count}
                for key, values in sorted(partitions.items(), key=lambda kv: -sum(kv[1]))],
        })
        for name in names:
            means = {}
            for n in (1, 2, 3, 4):
                means[f"RF-{n}"] = math.fsum(r["rf"]["decoding_failure_probability"]**n
                                             for r, _ in rows) / count
                means[f"DUP-{n}"] = math.fsum(r["rf"]["decoding_failure_probability"]**n
                                              * o["probabilities"][name] for r, o in rows) / count
            means["VLC"] = math.fsum(o["probabilities"][name] for _, o in rows) / count
            weighted = math.fsum(r["rf"]["decoding_failure_probability"]**4
                                 * o["probabilities"][name] for r, o in rows)
            primary_weight = math.fsum(r["rf"]["decoding_failure_probability"]**4
                                       * r["primary"]["total_failure_probability"] for r, _ in rows)
            propagation.append({
                "profile": name, "density": density, "rows": count,
                "fixed_action_propagation_risks": means,
                "hybrid_lower_bound": means["DUP-4"],
                "passes": means["DUP-4"] <= 1e-4,
                "rf4_weighted_vlc_miss": weighted / rf_weight if rf_weight else None,
                "rf4_weighted_primary_miss_rescue": 1 - weighted / primary_weight if primary_weight else None,
                "vlc_only_eligible_fraction_at_1e4": sum(o["probabilities"][name] <= 1e-4 for _, o in rows) / count,
            })
    return {"densities": audit}, propagation


def _rf_results(raw: dict[str, Any]) -> dict[str, RFPropagationResult]:
    return {r["pair_id"]: RFPropagationResult(
        **{**r["rf"], "propagation_state": RFPropagationState(r["rf"]["propagation_state"]),
           "branch_fading_power_gains": tuple(r["rf"]["branch_fading_power_gains"])},
    ) for r in raw["rows"]}


def resource_frontier(
    frames: list[dict[str, Any]], optical: list[list[dict[str, Any]]], *,
    config: ProjectConfig, declaration: dict[str, Any], selected: str,
) -> list[dict[str, Any]]:
    model = LocalRFPhysicsModel.from_config(config)
    resources = ActionResourceMap.from_config(config.environment, config.cost)
    cases = [(profile, threshold, n) for profile in dict.fromkeys(("control", selected))
             for threshold in (None, *declaration["offload"]["thresholds"])
             for n in declaration["offload"]["rf_attempts"]]
    tallies: dict[tuple[str, float | None, int, int], list[dict[str, Any]]] = defaultdict(list)
    for frame_index, (raw, os) in enumerate(zip(frames, optical, strict=True)):
        frame = restore_frame(raw)
        context = model.context_for(frame)
        propagation = _rf_results(raw)
        indices = {pair_id: i for i, pair_id in enumerate(frame.active_pair_ids)}
        conflicts = tuple(frozenset(indices[k] for k in domain.member_pair_ids
                                    if k != domain.focal_pair_id) for domain in context.topology.domains)
        # Same action assignment has identical RF physics for every optical profile.
        cache: dict[tuple[PolicyAction, ...], Any] = {}
        for profile, threshold, n in cases:
            probs = [o["probabilities"][profile] for o in os]
            actions = tuple(
                PolicyAction.DUP_4 if not row["usable"] else
                PolicyAction.VLC if threshold is not None and p <= threshold else PolicyAction(n + 4)
                for row, p in zip(raw["rows"], probs, strict=True)
            )
            if actions not in cache:
                ledger = FrameActionLedger.from_frame(
                    frame, dict(zip(frame.active_pair_ids, actions, strict=True)), resource_map=resources,
                )
                cache[actions] = model.evaluate(context, ledger, propagation_by_pair=propagation)
            physics = cache[actions]
            risks = []
            flows = []
            collision = []
            half_duplex = []
            rf_only_risks = []
            for row, p, action in zip(raw["rows"], probs, actions, strict=True):
                attempts = 0 if action is PolicyAction.VLC else int(action) - 4
                if attempts:
                    rf = physics.attempt_risks.risk_for(row["pair_id"])
                    risks.append(p * rf.total_failure_probability**attempts)
                    rf_only_risks.append(rf.total_failure_probability**attempts)
                    collision.append(rf.collision_probability)
                    half_duplex.append(rf.half_duplex_probability)
                else:
                    risks.append(p)
                    rf_only_risks.append(1.0)
                flows.append(SchedulingFlow(row["pair_id"], row["tx"], row["rx"], attempts,
                                            row["rf"]["decoding_failure_probability"], p))
            scheduled = schedule_flows(flows, conflicts)
            tally = {
                "rows": len(flows), "risk_sum": math.fsum(risks),
                "rf_only_risk_sum_same_reservations": math.fsum(rf_only_risks),
                "scheduled_risk_sum": math.fsum(scheduled.risks),
                "vlc_only": sum(a is PolicyAction.VLC for a in actions),
                "rf_attempts_requested": sum(f.attempts for f in flows),
                "rf_attempts_served": sum(scheduled.served_attempts),
                "unserved_attempts": scheduled.unserved_attempts,
                "zero_rf_service_for_rf_flow": sum(f.attempts > 0 and m == 0 for f, m in zip(flows, scheduled.served_attempts, strict=True)),
                "endpoint_bound_fail": scheduled.endpoint_demand_exceeds_slots,
                "clique_bound_fail": scheduled.verified_clique_demand_exceeds_capacity,
                "max_endpoint_demand": scheduled.maximum_endpoint_demand,
                "max_clique_demand": scheduled.maximum_verified_clique_demand,
                "mean_local_utilization": physics.mean_local_pool_utilization,
                "max_local_utilization": physics.max_local_pool_utilization,
                "mean_collision": sum(collision) / len(collision) if collision else 0,
                "mean_half_duplex": sum(half_duplex) / len(half_duplex) if half_duplex else 0,
                "action_counts": dict(Counter(a.label for a in actions)),
                "max_optical_packets_per_transmitter": max(Counter(row["tx"] for row in raw["rows"]).values(), default=0),
            }
            tallies[profile, threshold, n, raw["density"]].append(tally)
        if (frame_index + 1) % 16 == 0:
            print(f"AV5–AV8 resource frames {frame_index + 1}/{len(frames)}", flush=True)
    results = []
    emitters = {p["id"]: len(p["yaw_deg"]) for p in declaration["optical"]["profiles"]}
    for (profile, threshold, n, density), records in tallies.items():
        total = sum(r["rows"] for r in records)
        actions_count: Counter[str] = Counter()
        for r in records:
            actions_count.update(r["action_counts"])
        results.append({
            "profile": profile, "offload_threshold": threshold, "rf_attempts": n,
            "density": density, "rows": total, "frames": len(records),
            "unscheduled_mean_miss": sum(r["risk_sum"] for r in records) / total,
            "rf_only_mean_same_reservations": sum(r["rf_only_risk_sum_same_reservations"] for r in records) / total,
            "scheduled_mean_miss": sum(r["scheduled_risk_sum"] for r in records) / total,
            "vlc_only_fraction": sum(r["vlc_only"] for r in records) / total,
            "mean_requested_rf_attempts": sum(r["rf_attempts_requested"] for r in records) / total,
            "mean_served_rf_attempts": sum(r["rf_attempts_served"] for r in records) / total,
            "unserved_attempts": sum(r["unserved_attempts"] for r in records),
            "zero_rf_service_for_rf_flow": sum(r["zero_rf_service_for_rf_flow"] for r in records),
            "endpoint_bound_failed_frames": sum(r["endpoint_bound_fail"] for r in records),
            "clique_bound_failed_frames": sum(r["clique_bound_fail"] for r in records),
            "max_endpoint_attempt_demand": max(r["max_endpoint_demand"] for r in records),
            "max_verified_clique_attempt_demand": max(r["max_clique_demand"] for r in records),
            "mean_local_utilization_100ms": sum(r["mean_local_utilization"] for r in records) / len(records),
            "max_local_utilization_100ms": max(r["max_local_utilization"] for r in records),
            "mean_collision": sum(r["mean_collision"] for r in records) / len(records),
            "mean_half_duplex": sum(r["mean_half_duplex"] for r in records) / len(records),
            "action_counts": dict(actions_count),
            "extra_optical_emitter_blocks_per_packet": emitters[profile],
            "extra_normalized_activation_cost_per_packet": emitters[profile] * declaration["optical"]["auxiliary_activation_cost_units"],
            "optical_phase_completion_s": 0.0024 if profile == "control" else 0.0048,
            "max_optical_packets_per_transmitter": max(r["max_optical_packets_per_transmitter"] for r in records),
        })
    return results


def evaluate_study(root: Path) -> Path:
    declaration, config = load_contract(root)
    output = root / str(declaration["execution"]["output_directory"])
    frames = load_snapshots(root, output)
    model = LocalRFPhysicsModel.from_config(config)
    base = build_vlc_channel(config)
    derived = output / "optical_rows.json.gz"
    code_hashes = {p: sha256(root / p) for p in (
        "src/hybrid_v2x_rl/agents/auxiliary_vlc_study.py",
        "src/hybrid_v2x_rl/channels/vlc/auxiliary.py",
        "src/hybrid_v2x_rl/mean_field/auxiliary_schedule.py",
    )}
    provenance = {"declaration_sha256": sha256(root / DECLARATION),
                  "snapshot_manifest_sha256": sha256(output / "snapshot_manifest.json"),
                  "code_hashes": code_hashes}
    if derived.is_file():
        cached = read_json(derived)
        if cached["provenance"] != provenance:
            raise ValueError("derived optical rows drift; use a new output before re-evaluation")
        optical = cached["frames"]
    else:
        optical = []
        for index, frame in enumerate(frames):
            optical.append(optical_rows(frame, restore_frame(frame), base=base,
                                        buildings=model.buildings, profiles=declaration["optical"]["profiles"]))
            if (index + 1) % 16 == 0:
                print(f"AV2–AV4 optical frames {index + 1}/{len(frames)}", flush=True)
        atomic_json(derived, {"provenance": provenance, "frames": optical})
    audit, propagation = audit_and_propagation(frames, optical, root)
    atomic_json(output / "hard_states.json", audit)
    atomic_json(output / "propagation.json", {"provenance": provenance, "rows": propagation})
    candidates = declaration["optical"]["profiles"][1:]
    worst = {p["id"]: max(r["hybrid_lower_bound"] for r in propagation if r["profile"] == p["id"])
             for p in candidates}
    standalone_worst = {
        p["id"]: max(r["fixed_action_propagation_risks"]["VLC"] for r in propagation
                     if r["profile"] == p["id"]) for p in candidates
    }
    survivors = [p for p in candidates if worst[p["id"]] <= 1e-4]
    selected = min(survivors, key=lambda p: (len(p["yaw_deg"]), worst[p["id"]])) if survivors else min(candidates, key=lambda p: (worst[p["id"]], standalone_worst[p["id"]], len(p["yaw_deg"])))
    print(f"AV4 selected {selected['id']}; propagation survivors {[p['id'] for p in survivors]}", flush=True)
    resource_rows = resource_frontier(frames, optical, config=config, declaration=declaration,
                                      selected=selected["id"])
    atomic_json(output / "resources.json", {"provenance": provenance, "rows": resource_rows})
    best = {}
    for profile in ("control", selected["id"]):
        for mechanism in ("unscheduled", "scheduled"):
            options = []
            for threshold in (None, *declaration["offload"]["thresholds"]):
                for n in declaration["offload"]["rf_attempts"]:
                    rows = [r for r in resource_rows if r["profile"] == profile
                            and r["offload_threshold"] == threshold and r["rf_attempts"] == n]
                    worst_risk = max(r[f"{mechanism}_mean_miss"] for r in rows)
                    options.append({"offload_threshold": threshold, "rf_attempts": n,
                                    "worst_density_mean": worst_risk,
                                    "densities": {str(r["density"]): r[f"{mechanism}_mean_miss"] for r in rows}})
            best[f"{profile}/{mechanism}"] = min(options, key=lambda c: c["worst_density_mean"])
    model_pass = any(v["worst_density_mean"] <= 1e-4 for v in best.values())
    result = {
        "schema": "hybrid-rf-vlc-rl.auxiliary-vlc-study.v1", "provenance": provenance,
        "selected_model_profile": selected, "propagation_survivors": [p["id"] for p in survivors],
        "selection_rule": "smallest propagation survivor; if none, lowest worst hybrid risk, then lowest worst standalone VLC miss, then emitter count",
        "best_common_profiles": best,
        "all_density_mean_target_met_in_evaluated_model": model_pass,
        "calibrated_hardware_feasibility_demonstrated": False,
        "deployable_policy_feasibility_demonstrated": False,
        "training_authorized": False, "test_split_opened": False,
        "stage_status": {"AV0": "complete", "AV1": "complete-reconciled",
                         "AV2": "complete", "AV3": "model-complete-calibration-unavailable",
                         "AV4": "model-pass" if survivors else "fail",
                         "AV5": "complete-oracle-selective-offload",
                         "AV6": "complete-explicit-demand-bounds",
                         "AV7": "complete-centralized-scheduling-bound",
                         "AV8": "model-pass" if model_pass else "no-all-density-survivor"},
        "claim_limits": [
            "Existing non-Lambertian regulatory envelope reused; auxiliary hardware unmeasured.",
            "Four-carrier, independent-ideal two-antenna RF remains an inherited sensitivity.",
            "Selection uses minimum branch miss without independent decoding gain.",
            "Auxiliary rays include buildings and same-scene vehicle/self blockage.",
            "Optical cross-user interference and switching overhead are not modeled.",
            "Admission uses channel truth; no causal policy or learning claim.",
            "Scheduling is centralized with zero control overhead and the declared 200 m graph.",
            "Failed greedy schedules do not prove optimal scheduling impossible.",
            "No measured rare-event or held-out reliability certification.",
        ],
    }
    final = output / "study.json"
    atomic_json(final, result)
    print(f"AV8 complete: model target met={model_pass}; report={final}", flush=True)
    return final
