#!/usr/bin/env python3
"""Step 1: original-VLC admission diagnosis; no fitting, tuning, or PPO.

Kept outside src deliberately: the paused PPO hashes every package source file.
Truth is used only for diagnostic labels and counterfactuals, never admission.
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from dataclasses import dataclass, field
from itertools import permutations
from pathlib import Path
from typing import Any

import numpy as np

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json, read_json, sha256
from hybrid_v2x_rl.agents.optimistic_vlc_ppo import (
    OUTPUT,
    THRESHOLD,
    CausalOpticalOffload,
    load_profile,
    validated_preflight,
)
from hybrid_v2x_rl.config import config_hash
from hybrid_v2x_rl.config.models import ProjectConfig
from hybrid_v2x_rl.core.policy_actions import PolicyAction
from hybrid_v2x_rl.mean_field.action_ledger import FrameActionLedger
from hybrid_v2x_rl.mean_field.baselines import (
    OPTICAL_ESTIMATOR_FEATURES,
    SupervisedOpticalRiskEstimator,
)
from hybrid_v2x_rl.mean_field.deterministic_rollout import run_policy_rollout_with_state
from hybrid_v2x_rl.mean_field.frames import TraceCatalog
from hybrid_v2x_rl.mean_field.normalization import ObservationNormalizer
from hybrid_v2x_rl.mean_field.optical_execution import serve_optical_packets
from hybrid_v2x_rl.mean_field.packet_outcomes import assemble_frame_outcomes
from hybrid_v2x_rl.mean_field.policy_interface import (
    OracleChannelTruth,
    PolicyProposal,
    PopulationPolicyFrame,
)
from hybrid_v2x_rl.mean_field.seeding import EnvironmentSeedState
from hybrid_v2x_rl.observation.builder import LINK_FEATURES

DESTINATION = Path("artifacts/evaluations/causal_admission_audit")
POLICIES = ("causal", "repair_unsafe", "repair_missed", "oracle")
GROUPS = ("safe_admission", "unsafe_admission", "missed_offload", "needed_backup", "missing_observation")
MECHANISMS = ("collision", "half_duplex", "decoding")
BENCHMARK = 5e-4


def close(actual: float, expected: float, label: str) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-11):
        raise ValueError(f"{label}: {actual} != {expected}")


def classify(usable: bool, action: PolicyAction, optical_risk: float) -> str:
    if not usable:
        if action != PolicyAction.DUP_4:
            raise ValueError("missing observations must use DUP-4 fallback")
        return "missing_observation"
    if action == PolicyAction.VLC:
        return "safe_admission" if optical_risk <= THRESHOLD else "unsafe_admission"
    if action != PolicyAction.DUP_4:
        raise ValueError("this audit is limited to the frozen VLC/DUP-4 baseline")
    return "missed_offload" if optical_risk <= THRESHOLD else "needed_backup"


def repaired_actions(actions: tuple[PolicyAction, ...], groups: tuple[str, ...]) -> dict[str, tuple[PolicyAction, ...]]:
    def repair(unsafe: bool, missed: bool) -> tuple[PolicyAction, ...]:
        return tuple(PolicyAction.DUP_4 if unsafe and g == "unsafe_admission"
                     else PolicyAction.VLC if missed and g == "missed_offload" else a
                     for a, g in zip(actions, groups, strict=True))
    return {"causal": actions, "repair_unsafe": repair(True, False),
            "repair_missed": repair(False, True), "oracle": repair(True, True)}


def mechanism_shares(probabilities: tuple[float, float, float], attempts: int, optical_risk: float) -> dict[str, float]:
    """Shapley decomposition of p_optical * (1-product(1-p_i))**attempts.

    Average over all six cause orderings; additive accounting of the frozen
    model, not identification of a unique real-world cause or removal of load.
    """
    if attempts < 1 or any(not math.isfinite(p) or not 0 <= p <= 1
                           for p in (*probabilities, optical_risk)):
        raise ValueError("invalid risk decomposition input")
    shares = [0.0, 0.0, 0.0]
    for order in permutations(range(3)):
        survival, previous = 1.0, 0.0
        for i in order:
            survival *= 1 - probabilities[i]
            current = optical_risk * (1 - survival) ** attempts
            shares[i] += (current - previous) / 6
            previous = current
    return dict(zip(MECHANISMS, shares, strict=True))


def gap_shares(risks: dict[str, float]) -> dict[str, float]:
    """Two-factor Shapley attribution of causal minus oracle risk; signed."""
    c, u, m, o = (risks[k] for k in POLICIES)
    return {"unsafe_admission": ((c - u) + (m - o)) / 2,
            "missed_offload": ((c - m) + (u - o)) / 2}


def optical_cause(result: Any) -> str:
    if result.occluded:
        return "occlusion"
    if not result.within_field_of_view:
        return "outside_fov"
    if not result.beam_aimed:
        return "beam_miss"
    return "decoding"


@dataclass
class AdmissionAudit:
    config: ProjectConfig
    estimator: SupervisedOpticalRiskEstimator
    frames: list[dict[str, Any]] = field(default_factory=list)
    name: str = "original-vlc-causal-admission-error-audit"
    requires_oracle_truth: bool = True

    def select_actions(self, decision: PopulationPolicyFrame, *, channel_truth: OracleChannelTruth | None) -> tuple[PolicyProposal, ...]:
        if decision.frame.split != "validation" or channel_truth is None:
            raise ValueError("audit requires validation-only diagnostics")
        forbidden = LINK_FEATURES | {"rf_channel_busy_ratio", "delayed_mean_rf_attempt_fraction", "mean_field_valid"}
        if set(OPTICAL_ESTIMATOR_FEATURES) & forbidden:
            raise ValueError("frozen comparator no longer has policy-independent features")
        # Important boundary: make the deployable decision before reading truth.
        proposals = CausalOpticalOffload(self.estimator).select_actions(decision, channel_truth=None)
        actions = tuple(PolicyAction.DUP_4 if a is None else a for a in proposals)
        valid = [r for r in decision.actor_frame.rows if r.usable]
        estimates = self.estimator.predict(np.asarray([r.values for r in valid]), columns=decision.columns) if valid else np.asarray([], dtype=float)
        beliefs = dict(zip((r.pair_id for r in valid), estimates, strict=True))
        for row, action in zip(decision.actor_frame.rows, actions, strict=True):
            if row.usable and (action == PolicyAction.VLC) != (beliefs[row.pair_id] <= THRESHOLD):
                raise ValueError("reported estimate differs from causal policy decision")
        groups = tuple(classify(r.usable, a, channel_truth[r.pair_id].vlc_result.total_failure_probability)
                       for r, a in zip(decision.actor_frame.rows, actions, strict=True))
        choices = repaired_actions(actions, groups)
        frame = decision.frame
        tapes = EnvironmentSeedState.from_config(self.config).for_trace(frame.trace_id).packet_tapes(frame)
        profile = self.config.vlc.execution_profile
        assert profile == "primary-serial-v1"
        values: dict[str, Any] = {"trace_id": frame.trace_id, "frame_index": frame.index,
                                  "density": frame.density, "packets": len(frame.pairs), "policies": {}}
        causal_outcomes = None
        denied: set[str] = set()
        for name, selected in choices.items():
            ledger = FrameActionLedger.from_frame(frame, dict(zip(frame.active_pair_ids, selected, strict=True)), resource_map=decision.resource_map)
            # Recompute population load and endpoint exposure for EVERY repair.
            physics = decision.local_rf_model.evaluate(decision.local_rf_context, ledger,
                propagation_by_pair={k: v.rf_propagation for k, v in channel_truth.items()})
            optical_results = {r.pair_id: channel_truth[r.pair_id].vlc_result for r in ledger.pair_accounting if r.uses_vlc}
            service = serve_optical_packets(frame, ledger, optical_results, profile=profile, deadline_s=self.config.service.deadline_s)
            outcomes = assemble_frame_outcomes(ledger, physics, tapes_by_pair=tapes, vlc_results_by_pair=service.results)
            values["policies"][name] = {
                "risk_sum": math.fsum(o.conditional_miss_probability for o in outcomes.pair_outcomes),
                "misses": sum(o.sampled_miss_cost for o in outcomes.pair_outcomes),
                "rf_attempts": ledger.total_reserved_rf_attempts, "cost_sum": ledger.total_activation_cost,
                "service_denied": len(service.denied_pair_ids), "action_counts": dict(Counter(a.label for a in selected)),
            }
            if name == "causal":
                causal_outcomes = outcomes.pair_outcomes
                denied = set(service.denied_pair_ids)
        assert causal_outcomes is not None
        values["rows"] = []
        indices = {name: decision.columns.index(name) for name in OPTICAL_ESTIMATOR_FEATURES}
        for actor, group, outcome in zip(decision.actor_frame.rows, groups, causal_outcomes, strict=True):
            optical = channel_truth[actor.pair_id].vlc_result
            rf = outcome.rf_attempt_risk
            assert outcome.vlc_miss_probability is not None
            shares = mechanism_shares((rf.collision_probability, rf.half_duplex_probability, rf.decoding_failure_probability),
                                     rf.reserved_rf_attempts, outcome.vlc_miss_probability) if rf else {}
            if rf:
                close(math.fsum(shares.values()), outcome.conditional_miss_probability, "RF mechanism partition")
            values["rows"].append({
                "pair_id": actor.pair_id, "group": group, "usable": actor.usable,
                "action": outcome.action.label, "estimated_optical_risk": float(beliefs[actor.pair_id]) if actor.usable else None,
                "features": {k: actor.values[i] for k, i in indices.items()} if actor.values is not None else None,
                "true_optical_risk": optical.total_failure_probability, "optical_cause": optical_cause(optical),
                "optical_service_denied": actor.pair_id in denied,
                "risk": outcome.conditional_miss_probability, "sampled_miss": outcome.sampled_miss_cost,
                "rf": rf.as_dict() if rf else None, "rf_utilization": rf.local_response.pool_utilization if rf else None,
                "rf_risk_shares": shares,
            })
        self.frames.append(values)
        # Unlike the older matched probe, advance actual CAUSAL feedback history.
        return proposals


def reconcile(frames: list[dict[str, Any]], reference: dict[str, Any]) -> None:
    if len(frames) != len(reference["frames"]):
        raise ValueError("reference frame count mismatch")
    for frame, old in zip(frames, reference["frames"], strict=True):
        for key in ("trace_id", "frame_index", "density", "packets"):
            if frame[key] != old[key]:
                raise ValueError(f"reference frame identity mismatch: {key}")
        for name, previous in (("causal", "causal-offload"), ("oracle", "oracle-offload")):
            new, expected = frame["policies"][name], old["policies"][previous]
            for key in ("risk_sum", "cost_sum"):
                close(new[key], expected[key], f"matched {name} {key}")
            for key in ("misses", "rf_attempts", "service_denied", "action_counts"):
                if new[key] != expected[key]:
                    raise ValueError(f"matched {name} {key} mismatch")


def summarize(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary = []
    for density in (10, 20, 30):
        selected = [f for f in frames if f["density"] == density]
        if not selected:
            continue
        rows = [r for f in selected for r in f["rows"]]
        n = len(rows)
        if n != sum(f["packets"] for f in selected):
            raise ValueError("pair-row count mismatch")
        policies = {k: {"mean_miss": math.fsum(f["policies"][k]["risk_sum"] for f in selected) / n,
                        "sampled_misses": sum(f["policies"][k]["misses"] for f in selected),
                        "mean_rf_attempts": sum(f["policies"][k]["rf_attempts"] for f in selected) / n,
                        "service_denied": sum(f["policies"][k]["service_denied"] for f in selected)} for k in POLICIES}
        partitions = {}
        for group in GROUPS:
            subset = [r for r in rows if r["group"] == group]
            partitions[group] = {"packets": len(subset), "risk_contribution": math.fsum(r["risk"] for r in subset) / n,
                                 "sampled_misses": sum(r["sampled_miss"] for r in subset)}
        close(math.fsum(g["risk_contribution"] for g in partitions.values()), policies["causal"]["mean_miss"], "decision partition")
        mechanism = {k: math.fsum(r["rf_risk_shares"].get(k, 0) for r in rows) / n for k in MECHANISMS}
        vlc_risk = math.fsum(r["risk"] for r in rows if r["action"] == "VLC") / n
        close(math.fsum(mechanism.values()) + vlc_risk, policies["causal"]["mean_miss"], "medium partition")
        attribution = gap_shares({k: p["mean_miss"] for k, p in policies.items()})
        close(math.fsum(attribution.values()), policies["causal"]["mean_miss"] - policies["oracle"]["mean_miss"], "repair gap partition")
        bins = []
        lower = -1.0
        for upper in (1e-6, 1e-5, 1e-4, 5e-4, 1e-3, 1e-2, 0.1, 1.0):
            subset = [r for r in rows if r["usable"] and lower < r["estimated_optical_risk"] <= upper]
            bins.append({"lower_exclusive": lower, "upper_inclusive": upper, "packets": len(subset),
                         "mean_prediction": math.fsum(r["estimated_optical_risk"] for r in subset) / len(subset) if subset else None,
                         "mean_truth": math.fsum(r["true_optical_risk"] for r in subset) / len(subset) if subset else None})
            lower = upper
        optical = {cause: {"packets": sum(r["group"] == "unsafe_admission" and r["optical_cause"] == cause for r in rows),
                           "risk_contribution": math.fsum(r["risk"] for r in rows if r["group"] == "unsafe_admission" and r["optical_cause"] == cause) / n}
                   for cause in ("occlusion", "outside_fov", "beam_miss", "decoding")}
        top = sorted((dict(r, trace_id=f["trace_id"], frame_index=f["frame_index"]) for f in selected for r in f["rows"]),
                     key=lambda r: r["risk"], reverse=True)[:20]
        summary.append({"density": density, "packets": n, "frames": len(selected), "policies": policies,
                        "decision_partitions": partitions, "vlc_only_risk_contribution": vlc_risk,
                        "rf_backup_mechanism_shares": mechanism, "gap_shares": attribution,
                        "unsafe_optical_causes": optical, "calibration_bins": bins, "highest_risk_rows": top})
    return summary


def write_report(path: Path, result: dict[str, Any]) -> None:
    lines = ["# Step 1 — causal VLC admission error audit", "",
        "Original VLC, 300 B / 10 ms; the unchanged scientific target and optical admission threshold are `1e-4`. "
        "The comparison benchmark is `5e-4` mean end-to-end deadline miss. No model was fitted, no threshold was tuned, "
        "and no PPO was started or resumed. The paused PPO source/configuration manifest was verified unchanged.", "",
        "These are the same nine validation windows (16 frames each) as the earlier preflight, not fresh test evidence "
        "or a rare-event reliability certificate. Temporal and spatial dependence are retained. Conditional probabilities "
        "are simulator risk estimates; sampled miss counts are a separate statistic.", "",
        "The baseline runs its own causal trajectory. Its context-only predictions receive no channel truth. Both baseline "
        "and oracle aggregate risks, sampled outcomes and action counts reproduce the earlier matched comparison. "
        "Truth-assisted repairs below are diagnostics, not deployable policies or a globally optimal oracle.", "",
        "## Matched repairs (RF population load recomputed)", "",
        "`Unsafe only` replaces falsely admitted VLC with DUP-4. `Missed only` releases safe but rejected optical packets "
        "to VLC. `Both` is the original threshold oracle, including the same missing-observation fallback. "
        "Every case retains optical service, RF contention, half-duplex and propagation.", "",
        "| Density | Packets | Causal | Unsafe only | Missed only | Both / oracle | Causal sampled misses |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for d in result["densities"]:
        p = d["policies"]
        lines.append(f"| {d['density']:g} | {d['packets']} | " + " | ".join(f"{p[k]['mean_miss']:.6e}" for k in POLICIES) + f" | {p['causal']['sampled_misses']} |")
    lines += ["", "## Additive causal risk budget", "",
        "Contributions divide risk sums by ALL packets at that density, not by subgroup size. Groups are disjoint; "
        "they sum to the causal mean. An unsafe admission exceeds the optical threshold, not necessarily a sampled failure.", "",
        "| Density | Decision group | Packets | Contribution to mean miss | Sampled misses |", "|---:|---|---:|---:|---:|"]
    for d in result["densities"]:
        for name, g in d["decision_partitions"].items():
            lines.append(f"| {d['density']:g} | {name} | {g['packets']} | {g['risk_contribution']:.6e} | {g['sampled_misses']} |")
    lines += ["", "## How much of the causal–oracle gap belongs to each error?", "",
        "Average the two possible repair orders (two-factor Shapley allocation). Signed contributions sum exactly "
        "to causal minus oracle mean miss; interactions through RF load are shared equally. Negative values are allowed, "
        "not clipped. This is diagnostic accounting, not a guaranteed gain from a realizable classifier.", "",
        "| Density | Unsafe-admission gap share | Missed-offload gap share | Causal RF attempts/packet | Oracle RF attempts/packet |", "|---:|---:|---:|---:|---:|"]
    for d in result["densities"]:
        lines.append(f"| {d['density']:g} | {d['gap_shares']['unsafe_admission']:.6e} | {d['gap_shares']['missed_offload']:.6e} | {d['policies']['causal']['mean_rf_attempts']:.4f} | {d['policies']['oracle']['mean_rf_attempts']:.4f} |")
    lines += ["", "## RF-backup mechanisms", "",
        "Within the causal ledger, Shapley-average all six orderings of collision, half-duplex and decoding in "
        "`p_optical × [1 − (1−c)(1−h)(1−d)]^4`. These three shares sum to DUP-4 risk, including missing-observation "
        "fallback. This does NOT rerun a world without these mechanisms and does not justify removing them.", "",
        "| Density | VLC-only contribution | RF collision share | RF half-duplex share | RF decoding share | Optical service denials |", "|---:|---:|---:|---:|---:|---:|"]
    for d in result["densities"]:
        lines.append(f"| {d['density']:g} | {d['vlc_only_risk_contribution']:.6e} | " + " | ".join(f"{d['rf_backup_mechanism_shares'][k]:.6e}" for k in MECHANISMS) + f" | {d['policies']['causal']['service_denied']} |")
    lines += ["", "## Optical causes among unsafe VLC-only admissions", "",
        "Labels follow the channel's geometry-first order: occlusion, FOV, beam, decoding. They do not establish "
        "which additional observation will predict the error. Building and vehicle occlusion are not separated here.", "",
        "| Density | Cause | Unsafe admissions | Contribution to mean miss |", "|---:|---|---:|---:|"]
    for d in result["densities"]:
        for name, item in d["unsafe_optical_causes"].items():
            lines.append(f"| {d['density']:g} | {name} | {item['packets']} | {item['risk_contribution']:.6e} |")
    lines += ["", "## Prediction calibration diagnostic", "",
        "Bins compare the frozen estimator's prediction with conditional optical truth for usable observations. "
        "No fitting or bin-driven threshold selection was performed. These are not independent empirical calibration guarantees.", "",
        "| Density | Predicted-risk upper bound | Packets | Mean prediction | Mean optical truth |", "|---:|---:|---:|---:|---:|"]
    for d in result["densities"]:
        for b in d["calibration_bins"]:
            if b["packets"]:
                lines.append(f"| {d['density']:g} | {b['upper_inclusive']:.0e} | {b['packets']} | {b['mean_prediction']:.6e} | {b['mean_truth']:.6e} |")
    lines += ["", "## Scope and next gate", "",
        "This audit diagnoses the frozen context-only comparator, not the paused PPO policy and not an irreducible causal "
        "information floor. It does not test RF-1/2/3 or DUP-1/2/3: RF-4 is already present as the backup leg of DUP-4. "
        "No hardware, deadline, retransmission or road-model change was made.", "",
        "The next authorized phase would fit/calibrate candidate causal estimators using training traces, then evaluate "
        "their own sequential decisions and population load on grouped validation data. Success must be demonstrated, "
        "not inferred from the oracle repairs. Full PPO remains paused.", "",
        f"Machine-readable results: `{DESTINATION}/summary.json`; compressed pair-level windows are alongside it.",
        f"Preflight SHA-256: `{result['provenance']['preflight_sha256']}`.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run(root: Path) -> Path:
    preflight, _ = validated_preflight(root)
    pause = read_json(root / "artifacts/logs/optimistic-vlc-job/state.json")
    if pause.get("paused") is not True or pause.get("running") is not False:
        raise ValueError("audit expects PPO to remain explicitly paused")
    config = load_profile(root, profile="primary-serial-v1")
    estimator_path = root / OUTPUT / "estimator-primary-serial-v1.json"
    payload = read_json(estimator_path)
    if payload["provenance"] != preflight["provenance"] or payload["training_split_only"] is not True:
        raise ValueError("estimator provenance mismatch")
    estimator = SupervisedOpticalRiskEstimator.from_dict(payload["estimator"])
    windows = preflight["provenance"]["validation_windows"]
    if len(windows) != 9 or any(w["split"] != "validation" or w["frames"] != 16 for w in windows):
        raise ValueError("audit requires the nine frozen validation windows")
    references = [root / OUTPUT / "validation" / f"primary-serial-v1--{w['trace_id']}--{w['start_frame_index']}.json" for w in windows]
    provenance = {"schema": "hybrid-rf-vlc-rl.causal-admission-audit.v1", "preflight_sha256": sha256(root / OUTPUT / "preflight.json"),
                  "script_sha256": sha256(Path(__file__)), "estimator_sha256": sha256(estimator_path),
                  "reference_sha256": {str(p.relative_to(root)): sha256(p) for p in references},
                  "config_hash": config_hash(config), "windows": windows, "threshold": THRESHOLD,
                  "benchmark": BENCHMARK, "test_split_opened": False, "training_performed": False}
    catalog = TraceCatalog.from_splits(Path(preflight["provenance"]["trace_root"]), config.environment.splits)
    sources = {s.trace_id: s for s in catalog.for_split("validation")}
    all_frames = []
    output = root / DESTINATION
    for index, (window, reference_path) in enumerate(zip(windows, references, strict=True)):
        path = output / f"window-{index:02d}.json.gz"
        if path.exists():
            data = read_json(path)
            if data["provenance"] != provenance or data["window"] != window:
                raise ValueError(f"audit provenance drift at {path}; preserve existing evidence")
        else:
            probe = AdmissionAudit(config, estimator)
            normalizer = ObservationNormalizer.from_config(config)
            rollout = run_policy_rollout_with_state(config, sources[window["trace_id"]], policy=probe,
                start_frame_index=window["start_frame_index"], max_frames=window["frames"],
                normalization_state=normalizer.freeze(), policy_seed=1001)
            close(math.fsum(f["policies"]["causal"]["risk_sum"] for f in probe.frames),
                  rollout.report.conditional_risk_sum, "authoritative causal rollout")
            data = {"provenance": provenance, "window": window, "frames": probe.frames, "causal_rollout": rollout.report.as_dict()}
            reconcile(data["frames"], read_json(reference_path))
            atomic_json(path, data)
        reconcile(data["frames"], read_json(reference_path))
        all_frames.extend(data["frames"])
        atomic_json(output / "progress.json", {"completed_windows": index + 1, "total_windows": len(windows),
                    "complete": False, "latest_window": window, "ppo_resumed": False})
        print(f"audit window {index + 1}/{len(windows)} reconciled: {window['trace_id']} start={window['start_frame_index']}", flush=True)
    validated_preflight(root)
    if read_json(root / "artifacts/logs/optimistic-vlc-job/state.json") != pause:
        raise ValueError("PPO pause state changed during audit")
    if sha256(Path(__file__)) != provenance["script_sha256"] or sha256(estimator_path) != provenance["estimator_sha256"]:
        raise ValueError("audit source changed during execution")
    result = {"provenance": provenance, "densities": summarize(all_frames), "frozen_ppo_manifest_verified": True,
              "ppo_pause_record_unchanged": True, "matched_preflight_reconciled": True}
    atomic_json(output / "summary.json", result)
    write_report(root / "docs/CAUSAL_ADMISSION_ERROR_AUDIT.md", result)
    atomic_json(output / "progress.json", {"completed_windows": len(windows), "total_windows": len(windows),
                "complete": True, "ppo_resumed": False})
    print(f"audit complete: {output / 'summary.json'}", flush=True)
    return output / "summary.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    run(args.project_root.expanduser().resolve())


if __name__ == "__main__":
    main()
