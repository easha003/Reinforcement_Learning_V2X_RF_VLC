#!/usr/bin/env python3
"""Run the bounded causal-controller campaign through a PASS/HOLD gate; never PPO."""

from __future__ import annotations

import argparse
import fcntl
import math
import shutil
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from causal_risk_models import MODELS, RiskModel, calibrate, fit_model, prediction_metrics

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json, read_json, sha256
from hybrid_v2x_rl.agents.optimistic_vlc_ppo import (
    OUTPUT,
    CausalOpticalOffload,
    TrainingCollector,
    load_profile,
    validated_preflight,
)
from hybrid_v2x_rl.artifacts.store import verify_artifact
from hybrid_v2x_rl.config import config_hash
from hybrid_v2x_rl.config.models import ProjectConfig
from hybrid_v2x_rl.core.enums import FailureCause
from hybrid_v2x_rl.core.policy_actions import PolicyAction, action_resources
from hybrid_v2x_rl.mean_field.action_ledger import FrameActionLedger
from hybrid_v2x_rl.mean_field.baselines import SupervisedOpticalRiskEstimator
from hybrid_v2x_rl.mean_field.deterministic_rollout import run_policy_rollout_with_state
from hybrid_v2x_rl.mean_field.frames import FrameTraceSource, TraceCatalog
from hybrid_v2x_rl.mean_field.normalization import ObservationNormalizer
from hybrid_v2x_rl.mean_field.optical_execution import serve_optical_packets
from hybrid_v2x_rl.mean_field.packet_outcomes import assemble_frame_outcomes
from hybrid_v2x_rl.mean_field.policy_interface import (
    OracleChannelTruth,
    PolicyProposal,
    PopulationPolicyFrame,
)
from hybrid_v2x_rl.mean_field.seeding import EnvironmentSeedState
from hybrid_v2x_rl.mobility.pipeline import GridTracePipeline, TraceCampaignPlan

DECLARATION = Path("configs/evaluation/causal_reliability_gate.json")
DESTINATION = Path("artifacts/evaluations/causal_reliability_gate")
SOURCES = (DECLARATION, Path("scripts/causal_risk_models.py"), Path("scripts/run_causal_reliability_gate.py"), Path("scripts/causal_reliability_job.py"))


def action_named(label: str) -> PolicyAction:
    return next(a for a in PolicyAction if a.label == label)


def trace_role(source: FrameTraceSource, settings: dict[str, Any]) -> str:
    if source.split != "train":
        raise ValueError("only training traces may enter estimator datasets")
    return str(next(role for role, replica in settings["roles"].items() if source.replicate == replica))


def validate_contract(settings: dict[str, Any]) -> None:
    if (settings["schema"] != "hybrid-rf-vlc-rl.causal-reliability-gate.v1"
            or settings["profile"] != "primary-serial-v1" or settings["benchmark"] != 5e-4
            or settings["scientific_target"] != 1e-4 or settings["densities"] != [10, 20, 30]
            or settings["roles"] != {"fit": 0, "calibration": 1, "selection": 2}
            or settings["fresh_replicates"] != [101, 102, 103]
            or settings["automatic_ppo_authorized"] or settings["test_split_authorized"]
            or settings["monitor_interval_s"] != 3600):
        raise ValueError("invalid frozen causal gate declaration")


@dataclass
class CausalController:
    model: RiskModel
    calibrated: bool
    threshold: float
    backup: PolicyAction
    history_max_age_s: float
    name: str = "causal-risk-controller"
    requires_oracle_truth: bool = False
    last_history_fallbacks: int = 0

    def __post_init__(self) -> None:
        if not math.isfinite(self.threshold) or not 0 < self.threshold < 1:
            raise ValueError("invalid optical admission threshold")
        if type(self.backup) is not PolicyAction or self.backup == PolicyAction.VLC:
            raise ValueError("backup must reserve RF")
        if not math.isfinite(self.history_max_age_s) or self.history_max_age_s <= 0:
            raise ValueError("invalid history age limit")

    def select_actions(self, decision: PopulationPolicyFrame, *, channel_truth: OracleChannelTruth | None) -> tuple[PolicyProposal, ...]:
        if channel_truth is not None:
            raise ValueError("causal controller must not receive truth")
        valid = [r for r in decision.actor_frame.rows if r.usable]
        estimates = self.model.predict(np.asarray([r.values for r in valid]), columns=decision.columns,
                                       calibrated=self.calibrated) if valid else np.asarray([])
        beliefs = dict(zip((r.pair_id for r in valid), estimates, strict=True))
        result: list[PolicyProposal] = []
        self.last_history_fallbacks = 0
        age_index = decision.columns.index("vlc_quality_age")
        for row in decision.actor_frame.rows:
            if row.values is None:
                result.append(None)
            elif self.model.kind == MODELS[2] and not 0 <= row.values[age_index] <= self.history_max_age_s:
                # RF-only actions can stop optical feedback. Probe with real DUP-4;
                # never fill missing/stale history with another policy's outcomes.
                result.append(PolicyAction.DUP_4)
                self.last_history_fallbacks += 1
            else:
                result.append(PolicyAction.VLC if beliefs[row.pair_id] <= self.threshold else self.backup)
        return tuple(result)


@dataclass
class GateObserver:
    controller: CausalController
    frames: list[dict[str, Any]] = field(default_factory=list)

    def observe_frame(self, *, decision: Any, actions: Any, outcomes: Any, boundary: Any, final_observation: Any) -> None:
        packets = outcomes.pair_outcomes
        risks = [o.conditional_miss_probability for o in packets]
        self.frames.append({"trace_id": decision.frame.trace_id, "density": decision.frame.density,
            "frame_index": decision.frame.index, "packets": len(packets), "risk_sum": math.fsum(risks),
            "misses": sum(o.sampled_miss_cost for o in packets), "cost_sum": -math.fsum(o.reward for o in packets),
            "rf_attempts": sum(action_resources(a).reserved_rf_attempts for a in actions),
            "action_counts": dict(Counter(a.label for a in actions)),
            "unusable_observations": sum(not r.usable for r in decision.actor_frame.rows),
            "history_probe_fallbacks": self.controller.last_history_fallbacks,
            "unsafe_vlc_only": sum(o.action == PolicyAction.VLC and o.vlc_miss_probability is not None and o.vlc_miss_probability > 1e-4 for o in packets),
            "optical_service_denied": sum(o.vlc_result is not None and o.vlc_result.failure_cause == FailureCause.DECODING_LATE for o in packets),
            "action_risk_sum": {a.label: math.fsum(o.conditional_miss_probability for o in packets if o.action == a) for a in PolicyAction}})


@dataclass
class MatchedBaselines:
    """Diagnostic wrapper; chosen policy is called with truth=None first."""
    controller: CausalController
    config: ProjectConfig
    original: SupervisedOpticalRiskEstimator
    frames: list[dict[str, Any]] = field(default_factory=list)
    name: str = "causal-gate-with-isolated-matched-comparators"
    requires_oracle_truth: bool = True

    def select_actions(self, decision: PopulationPolicyFrame, *, channel_truth: OracleChannelTruth | None) -> tuple[PolicyProposal, ...]:
        chosen = self.controller.select_actions(decision, channel_truth=None)
        if channel_truth is None or decision.frame.split != "validation":
            raise ValueError("matched baselines require validation diagnostics")
        old = CausalOpticalOffload(self.original).select_actions(decision, channel_truth=None)
        fixed = tuple(PolicyAction.DUP_4 for _ in old)
        tapes = EnvironmentSeedState.from_config(self.config).for_trace(decision.frame.trace_id).packet_tapes(decision.frame)
        values: dict[str, Any] = {}
        for name, selected in (("fixed_dup4", fixed), ("original_causal", old)):
            ledger = FrameActionLedger.from_frame(decision.frame,
                dict(zip(decision.frame.active_pair_ids, (PolicyAction.DUP_4 if a is None else a for a in selected), strict=True)),
                resource_map=decision.resource_map)
            physics = decision.local_rf_model.evaluate(decision.local_rf_context, ledger,
                propagation_by_pair={k: v.rf_propagation for k, v in channel_truth.items()})
            service = serve_optical_packets(decision.frame, ledger, {k: v.vlc_result for k, v in channel_truth.items()},
                profile="primary-serial-v1", deadline_s=self.config.service.deadline_s)
            outcome = assemble_frame_outcomes(ledger, physics, tapes_by_pair=tapes, vlc_results_by_pair=service.results)
            values[name] = {"risk_sum": math.fsum(p.conditional_miss_probability for p in outcome.pair_outcomes),
                            "misses": sum(p.sampled_miss_cost for p in outcome.pair_outcomes)}
        self.frames.append(values)
        return chosen


def aggregate(windows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for density in (10, 20, 30):
        frames = [f for window in windows for f in window["frames"] if f["density"] == density]
        if not frames:
            continue
        n = sum(f["packets"] for f in frames)
        if n == 0:
            raise ValueError("empty density evaluation")
        counts: Counter[str] = Counter()
        for frame in frames:
            counts.update(frame["action_counts"])
        result.append({"density": density, "packets": n, "frames": len(frames),
            "mean_miss": math.fsum(f["risk_sum"] for f in frames) / n,
            "sampled_miss": sum(f["misses"] for f in frames) / n,
            "sampled_misses": sum(f["misses"] for f in frames),
            "mean_cost": math.fsum(f["cost_sum"] for f in frames) / n,
            "mean_rf_attempts": sum(f["rf_attempts"] for f in frames) / n,
            "offload_fraction": counts["VLC"] / n, "action_counts": dict(counts),
            "unsafe_vlc_only": sum(f["unsafe_vlc_only"] for f in frames),
            "optical_service_denied": sum(f["optical_service_denied"] for f in frames),
            "history_probe_fallbacks": sum(f["history_probe_fallbacks"] for f in frames),
            "unusable_observations": sum(f["unusable_observations"] for f in frames)})
    return result


def controller_rank(densities: list[dict[str, Any]], benchmark: float) -> tuple[float, float, float]:
    if {d["density"] for d in densities} != {10, 20, 30}:
        raise ValueError("candidate selection requires all three densities")
    worst = max(d["mean_miss"] for d in densities)
    cost = float(np.mean([d["mean_cost"] for d in densities]))
    return (0, cost, worst) if worst <= benchmark else (1, worst, cost)


def gate_statistics(windows: list[dict[str, Any]], settings: dict[str, Any]) -> dict[str, Any]:
    """Engineering gate with whole-trace bootstrap; not rare-event certification."""
    by_density = aggregate(windows)
    if {d["density"] for d in by_density} != {10, 20, 30}:
        raise ValueError("gate needs all densities")
    rng = np.random.default_rng(settings["seed"])
    for item in by_density:
        density = item["density"]
        frames = [f for w in windows for f in w["frames"] if f["density"] == density]
        trace_ids = sorted({f["trace_id"] for f in frames})
        expected = {f"synthetic-d{density}-validation-{r:03d}" for r in settings["fresh_replicates"]}
        if set(trace_ids) != expected:
            raise ValueError("fresh validation identities incomplete or reused")
        for trace in trace_ids:
            actual = sorted(f["frame_index"] for f in frames if f["trace_id"] == trace)
            wanted = sorted(i for start in settings["starts"] for i in range(start, start + settings["fresh_frames"]))
            if actual != wanted:
                raise ValueError("fresh validation frame coverage incomplete or duplicated")
        totals = np.asarray([[math.fsum(f["risk_sum"] for f in frames if f["trace_id"] == t),
                              sum(f["packets"] for f in frames if f["trace_id"] == t)] for t in trace_ids])
        ids = rng.integers(0, len(trace_ids), size=(settings["bootstrap_replicates"], len(trace_ids)))
        draws = totals[ids].sum(axis=1)
        item["trace_bootstrap_upper95"] = float(np.quantile(draws[:, 0]/draws[:, 1], settings["confidence"]))
        item["worst_trace_mean"] = float((totals[:, 0]/totals[:, 1]).max())
        item["trace_means"] = dict(zip(trace_ids, (totals[:, 0]/totals[:, 1]).tolist(), strict=True))
        for comparator in ("fixed_dup4", "original_causal"):
            item[comparator + "_mean"] = math.fsum(f["comparators"][comparator]["risk_sum"] for f in frames)/item["packets"]
        item["checks"] = {
            "conditional_mean": item["mean_miss"] <= settings["benchmark"],
            "conditional_bootstrap_upper": item["trace_bootstrap_upper95"] <= settings["benchmark"],
            "worst_trace_mean": item["worst_trace_mean"] <= settings["benchmark"],
            "sampled_mean": item["sampled_miss"] <= settings["benchmark"],
            "meaningful_optical_offload": item["offload_fraction"] >= settings["minimum_offload_fraction"],
            "no_regression_vs_original_causal": item["mean_miss"] <= item["original_causal_mean"],
            "rf_reservations_reduced": item["mean_rf_attempts"] < 4,
        }
    passed = all(all(d["checks"].values()) for d in by_density)
    return {"verdict": "PASS" if passed else "HOLD", "pilot_evidence_gate_passed": passed,
            "automatic_ppo_authorized": False, "real_world_or_rare_event_certification": False,
            "densities": by_density, "benchmark": settings["benchmark"],
            "uncertainty_limit": "Only three independent traces per density; bootstrap is exploratory, not a distribution-free rare-event bound."}


class Campaign:
    def __init__(self, root: Path):
        self.root = root
        self.output = root / DESTINATION
        self.settings = read_json(root / DECLARATION)
        validate_contract(self.settings)
        preflight, _ = validated_preflight(root)
        self.preflight = preflight
        self.config = load_profile(root, profile="primary-serial-v1")
        self.catalog = TraceCatalog.from_splits(Path(preflight["provenance"]["trace_root"]), self.config.environment.splits)
        audit = read_json(root / "artifacts/evaluations/causal_admission_audit/summary.json")
        if not all(audit[k] for k in ("matched_preflight_reconciled", "frozen_ppo_manifest_verified", "ppo_pause_record_unchanged")):
            raise ValueError("Step 1 audit not closed")
        if sum(d["frames"] for d in audit["densities"]) != 144:
            raise ValueError("incomplete Step 1")
        self.pause = read_json(root / "artifacts/logs/optimistic-vlc-job/state.json")
        if not self.pause["paused"] or self.pause["running"]:
            raise ValueError("PPO must remain paused")
        self.provenance = {"source": {str(p): sha256(root / p) for p in SOURCES},
            "preflight_sha256": sha256(root / OUTPUT / "preflight.json"),
            "audit_sha256": sha256(root / "artifacts/evaluations/causal_admission_audit/summary.json"),
            "config_hash": config_hash(self.config), "settings": self.settings}
        manifest = self.output / "declaration.json"
        if manifest.exists() and read_json(manifest) != self.provenance:
            raise ValueError("campaign provenance drift; preserve results and use a new version")
        atomic_json(manifest, self.provenance)
        old = read_json(root / OUTPUT / "estimator-primary-serial-v1.json")
        if old["provenance"] != preflight["provenance"]:
            raise ValueError("original baseline provenance drift")
        self.original = SupervisedOpticalRiskEstimator.from_dict(old["estimator"])

    def progress(self, stage: str, **details: Any) -> None:
        record = {"stage": stage, "updated_unix": time.time(), "ppo_resumed": False, **details}
        atomic_json(self.output / "progress.json", record)
        print(record, flush=True)

    def cached(self, path: Path, key: dict[str, Any]) -> dict[str, Any] | None:
        if not path.exists():
            return None
        data: dict[str, Any] = read_json(path)
        if data["provenance"] != self.provenance or data["inputs"] != key:
            raise ValueError(f"cached result provenance drift: {path}")
        return data

    def save(self, path: Path, key: dict[str, Any], **payload: Any) -> dict[str, Any]:
        data = {"provenance": self.provenance, "inputs": key, **payload}
        atomic_json(path, data)
        return data

    def verify_frozen(self) -> None:
        validated_preflight(self.root)
        if self.pause != read_json(self.root / "artifacts/logs/optimistic-vlc-job/state.json"):
            raise ValueError("PPO pause record changed")
        if self.provenance["source"] != {str(p): sha256(self.root / p) for p in SOURCES}:
            raise ValueError("campaign code changed during execution")

    def collect(self) -> list[Path]:
        inventory: list[Path] = []
        for source in sorted(self.catalog.for_split("train"), key=lambda s: s.trace_id):
            role = trace_role(source, self.settings)
            for start in self.settings["starts"]:
                key = {"trace_id": source.trace_id, "start": start, "frames": self.settings["collection_frames"], "role": role}
                path = self.output / "datasets" / f"{source.trace_id}--{start}.json.gz"
                self.progress("step2-collect", completed=len(inventory), total=27, window=key)
                if self.cached(path, key) is None:
                    legacy = self.root / OUTPUT / "train" / f"primary-serial-v1--{source.trace_id}--{start}.json"
                    if legacy.exists():
                        old = read_json(legacy)
                        if old["provenance"] != self.preflight["provenance"] or old["split"] != "train" or self.settings["collection_frames"] != 8:
                            raise ValueError("legacy training cache mismatch")
                        data = {k: old[k] for k in ("observations", "targets", "columns")}
                        data["reused_sha256"] = sha256(legacy)
                    else:
                        collector = TrainingCollector()
                        run_policy_rollout_with_state(self.config, source, policy=collector,
                            start_frame_index=start, max_frames=self.settings["collection_frames"], policy_seed=1001)
                        data = {"observations": collector.observations, "targets": collector.targets, "columns": collector.columns,
                                "reused_sha256": None}
                    self.save(path, key, **data)
                inventory.append(path)
        self.verify_frozen()
        return inventory

    def fit(self, inventory: list[Path]) -> list[dict[str, Any]]:
        key = {"datasets": {p.name: sha256(p) for p in inventory}}
        destination = self.output / "estimators.json"
        cached = self.cached(destination, key)
        if cached is not None:
            return list(cached["shortlist"])
        data: dict[str, dict[str, Any]] = {role: {"x": [], "y": [], "groups": []} for role in self.settings["roles"]}
        columns: tuple[str, ...] = ()
        for path in inventory:
            item = read_json(path)
            names = tuple(item["columns"])
            if columns and columns != names:
                raise ValueError("training column drift")
            columns = names
            target = data[item["inputs"]["role"]]
            target["x"].extend(item["observations"])
            target["y"].extend(item["targets"])
            target["groups"].extend([item["inputs"]["trace_id"]] * len(item["targets"]))
        for values in data.values():
            values["x"] = np.asarray(values["x"], dtype=np.float64)
            values["y"] = np.asarray(values["y"], dtype=np.float64)
        groups = [set(d["groups"]) for d in data.values()]
        if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
            raise ValueError("fit/calibration/selection trajectory leakage")
        fitting, calibration, selection = (data[k] for k in ("fit", "calibration", "selection"))
        candidates = []
        for kind in self.settings["models"]:
            self.progress("step2-fit", model=kind)
            model = fit_model(kind, fitting["x"], fitting["y"], columns, fitting["groups"], self.settings)
            calibrate(model, calibration["x"], calibration["y"], columns, calibration["groups"])
            for calibrated in (False, True):
                name = kind + ("-calibrated" if calibrated else "-raw")
                estimates = model.predict(selection["x"], columns=columns, calibrated=calibrated)
                metrics = prediction_metrics(estimates, selection["y"], selection["groups"], self.settings["thresholds"])
                candidates.append({"name": name, "model": model.as_dict(), "calibrated": calibrated, "screen_metrics": metrics})
        shortlist = [min([c for c in candidates if (c["model"]["kind"] == MODELS[2]) == history],
                         key=lambda c: (c["screen_metrics"]["macro_trace_log_loss"], c["name"])) for history in (False, True)]
        self.save(destination, key, candidates=candidates, shortlist=shortlist,
                  datasets={role: {"rows": len(d["y"]), "trace_ids": sorted(set(d["groups"]))} for role, d in data.items()},
                  screen_is_fixed_dup4_history_not_policy_performance=True)
        return shortlist

    def evaluate(self, spec: dict[str, Any], source: FrameTraceSource, start: int, frames: int,
                 stage: str, config: ProjectConfig | None = None, comparators: bool = False) -> dict[str, Any]:
        config = self.config if config is None else config
        key = {"policy": spec, "trace_id": source.trace_id, "start": start, "frames": frames,
               "config_hash": config_hash(config), "comparators": comparators,
               "trace_manifest_sha256": sha256(source.path / "manifest.json")}
        path = self.output / stage / spec["name"] / f"{source.trace_id}--{start}.json.gz"
        cached = self.cached(path, key)
        if cached is not None:
            return cached
        controller = CausalController(RiskModel.from_dict(spec["model"]), spec["calibrated"], spec["threshold"],
            action_named(spec["backup"]), self.settings["history_max_age_s"], name=spec["name"])
        observer = GateObserver(controller)
        wrapper = MatchedBaselines(controller, config, self.original) if comparators else None
        self.progress(stage, policy=spec["name"], trace=source.trace_id, start=start)
        result = run_policy_rollout_with_state(config, source, policy=wrapper if wrapper is not None else controller,
            start_frame_index=start, max_frames=frames, policy_seed=1001, frame_observer=observer,
            normalization_state=ObservationNormalizer.from_config(config).freeze())
        if not math.isclose(math.fsum(f["risk_sum"] for f in observer.frames), result.report.conditional_risk_sum, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("observer does not reconcile with authoritative rollout")
        if len(observer.frames) != frames:
            raise ValueError("incomplete sequential window")
        if wrapper is not None:
            for frame, baseline in zip(observer.frames, wrapper.frames, strict=True):
                frame["comparators"] = baseline
        return self.save(path, key, frames=observer.frames, report=result.report.as_dict(), own_sequential_history=True)

    def select(self, shortlist: list[dict[str, Any]]) -> dict[str, Any]:
        key = {"estimators_sha256": sha256(self.output / "estimators.json")}
        path = self.output / "selected-controller.json"
        cached = self.cached(path, key)
        if cached is not None:
            return dict(cached["selected"])
        sources = sorted((s for s in self.catalog.for_split("train") if trace_role(s, self.settings) == "selection"), key=lambda s: s.trace_id)

        def trial(spec: dict[str, Any], stage: str) -> dict[str, Any]:
            windows = [self.evaluate(spec, src, start, self.settings["selection_frames"], stage)
                       for src in sources for start in self.settings["starts"]]
            return {"spec": spec, "densities": aggregate(windows)}

        trials = []
        for candidate in shortlist:
            for index, threshold in enumerate(self.settings["thresholds"]):
                spec = {k: candidate[k] for k in ("name", "model", "calibrated")}
                spec.update(name=candidate["name"] + f"-t{index}-DUP-4", threshold=threshold, backup="DUP-4")
                trials.append(trial(spec, "step3-4-sequential-selection"))
        chosen = min(trials, key=lambda t: (*controller_rank(t["densities"], self.settings["benchmark"]), t["spec"]["name"]))
        backup_trials = [chosen]
        for backup in self.settings["backup_actions"]:
            if backup != "DUP-4":
                spec = {**chosen["spec"], "backup": backup, "name": chosen["spec"]["name"].removesuffix("DUP-4") + backup}
                backup_trials.append(trial(spec, "step3-4-backup-ablation"))
        final = min(backup_trials, key=lambda t: (*controller_rank(t["densities"], self.settings["benchmark"]), t["spec"]["name"]))
        self.save(path, key, selected=final["spec"], selected_densities=final["densities"],
                  threshold_trials=trials, backup_trials=backup_trials, frozen_before_fresh_validation=True,
                  scope="VLC admission plus one fixed backup action per controller; not a learned nine-way action selector")
        self.verify_frozen()
        return dict(final["spec"])

    def validate(self, selected: dict[str, Any]) -> list[dict[str, Any]]:
        # Expanded locations on the old validation traces; never retune from these.
        for src in self.catalog.for_split("validation"):
            for start in self.settings["expanded_validation_starts"]:
                self.evaluate(selected, src, start, self.settings["expanded_validation_frames"],
                              "step5-expanded-validation", comparators=True)
        fresh_ids = tuple(f"synthetic-d{density}-validation-{replicate:03d}"
                          for density in self.settings["densities"] for replicate in self.settings["fresh_replicates"])
        splits = self.config.environment.splits.model_copy(update={"validation": fresh_ids})
        fresh_config = self.config.model_copy(update={"environment": self.config.environment.model_copy(update={"splits": splits})})
        plan = TraceCampaignPlan(self.output / "fresh", code_version="causal-gate-v1", validation_sample_period_s=1.0)
        generator = GridTracePipeline(fresh_config, plan)
        windows = []
        selected_hash = sha256(self.output / "selected-controller.json")
        for density in self.settings["densities"]:
            for replicate in self.settings["fresh_replicates"]:
                trace_id = f"synthetic-d{density}-validation-{replicate:03d}"
                trace_path = plan.output_root / "traces" / trace_id
                record_path = self.output / "fresh" / f"{trace_id}-generation.json"
                inputs = {"selected_sha256": selected_hash, "config_hash": config_hash(fresh_config), "trace_id": trace_id}
                record = self.cached(record_path, inputs)
                if record is None:
                    if trace_path.exists():
                        raise ValueError(f"unrecorded fresh trace exists; preserve and inspect: {trace_path}")
                    if shutil.disk_usage(self.output).free < 8 * 1024**3:
                        raise ValueError("fewer than 8 GiB free; fresh trace generation stopped safely")
                    self.progress("step5-fresh-mobility", trace_id=trace_id, warmup_s=fresh_config.mobility.warmup_s,
                                  duration_s=fresh_config.mobility.trace_duration_s)
                    generated = generator.run_density(density, split="validation", replicate=replicate)
                    record = self.save(record_path, inputs, generation=generated.to_record(),
                                       manifest_sha256=sha256(trace_path / "manifest.json"))
                if not record["generation"]["passed"]:
                    raise ValueError("fresh mobility trace failed its physical validation gate")
                artifact = verify_artifact(trace_path, expected_artifact_type="mobility_trace", expected_artifact_id=trace_id)
                if artifact.manifest_sha256 != record["manifest_sha256"]:
                    raise ValueError("fresh trace manifest drift")
                source = FrameTraceSource.discover(trace_path, expected_split="validation")
                for start in self.settings["starts"]:
                    windows.append(self.evaluate(selected, source, start, self.settings["fresh_frames"],
                                   "step5-fresh-validation", config=fresh_config, comparators=True))
        if selected_hash != sha256(self.output / "selected-controller.json"):
            raise ValueError("controller changed after validation began")
        return windows

    def run(self) -> Path:
        self.progress("starting", automatic_ppo_authorized=False)
        datasets = self.collect()
        shortlist = self.fit(datasets)
        selected = self.select(shortlist)
        windows = self.validate(selected)
        self.verify_frozen()
        result = gate_statistics(windows, self.settings)
        result.update(provenance=self.provenance, selected_controller=selected["name"],
            selected_sha256=sha256(self.output / "selected-controller.json"),
            test_split_opened=False, paused_ppo_preserved=True,
            expanded_validation=aggregate([read_json(p) for p in sorted((self.output / "step5-expanded-validation").rglob("*.json.gz"))]))
        path = self.output / "reliability-gate.json"
        atomic_json(path, result)
        write_report(self.root, result, read_json(self.output / "selected-controller.json"))
        self.progress("complete", verdict=result["verdict"], gate_file=str(path), automatic_ppo_authorized=False)
        return path


def write_report(root: Path, result: dict[str, Any], selection: dict[str, Any]) -> None:
    lines = ["# Causal-controller reliability gate", "", f"Verdict: **{result['verdict']}**. PPO was not resumed or launched.", "",
        "This is an engineering gate for considering a separate bounded PPO pilot, not certification of real-world "
        "or rare-event reliability. Original VLC, 300 B / 10 ms, contention, half-duplex, four RF attempts and finite "
        "optical service are retained. The scientific reference remains 1e-4; the gate benchmark is 5e-4.", "",
        f"Frozen selected controller: `{result['selected_controller']}`.", "",
        "Fit, calibration and controller selection used disjoint entire training trajectories (replicas 000, 001, 002). "
        "Each role covers early/middle/late windows. Models optimize unweighted-by-class probability cross-entropy, "
        "with equal total weight per training trace. Raw and monotone-calibrated versions were screened on selection "
        "training traces; finalists and all backup variants were evaluated with their own sequential feedback. "
        "The selected controller was frozen before expanded and fresh validation. No test traces were opened.", "",
        "## Fresh validation (three independent mobility realizations per density)", "",
        "| Density | Packets | Conditional mean | Trace-bootstrap upper 95% | Worst trace mean | Sampled miss rate | Original causal mean | VLC-only fraction | Gate |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for d in result["densities"]:
        lines.append(f"| {d['density']} | {d['packets']} | {d['mean_miss']:.6e} | {d['trace_bootstrap_upper95']:.6e} | "
                     f"{d['worst_trace_mean']:.6e} | {d['sampled_miss']:.6e} | {d['original_causal_mean']:.6e} | "
                     f"{d['offload_fraction']:.3%} | {'PASS' if all(d['checks'].values()) else 'HOLD'} |")
    lines += ["", "Whole traces are resampled together, preserving dependence within each trace. With only three trace "
              "replicates per density, this bootstrap is exploratory and cannot establish a distribution-free 5e-4 bound. "
              "Zero observed misses are not proof of zero risk. These are bounded 16-frame windows, not full-trajectory certification.", "",
              "## Per-density failed checks", ""]
    for d in result["densities"]:
        failed = [name for name, passed in d["checks"].items() if not passed]
        lines.append(f"- Density {d['density']}: {', '.join(failed) if failed else 'none'}.")
    lines += ["", "## Sequential RF-backup comparison on selection training traces", "",
              "These are selection diagnostics, not independent validation. Every controller can choose VLC or its "
              "listed backup; this compares all nine canonical actions across the policy family, not a learned dynamic nine-way selector. "
              "History-aware policies request DUP-4 when optical feedback is missing or older than 250 ms.", "",
              "| Backup | d10 miss | d20 miss | d30 miss | Mean cost (equal density weight) |", "|---|---:|---:|---:|---:|"]
    for trial in selection["backup_trials"]:
        ds = sorted(trial["densities"], key=lambda d: d["density"])
        lines.append(f"| {trial['spec']['backup']} | " + " | ".join(f"{d['mean_miss']:.6e}" for d in ds) + f" | {np.mean([d['mean_cost'] for d in ds]):.4f} |")
    lines += ["", "## Interpretation and next authority", "",
        "PASS means every density met the predeclared conditional mean, bootstrap, worst-trace and sampled-mean checks, "
        "with at least 10% optical-only offload, no regression against the original causal comparator and reduced RF reservations. "
        "HOLD means at least one check failed: do not restart PPO on the assumption that the reliability problem is solved. "
        "No threshold or model is retuned from these fresh results. A later campaign must preserve these results and "
        "declare new evaluation data. Even PASS does not authorize resuming the paused roof-profile full run.", "",
        f"Machine-readable decision and action counts: `{DESTINATION}/reliability-gate.json`.", ""]
    (root / "docs/CAUSAL_RELIABILITY_GATE_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.project_root.expanduser().resolve()
    output = root / DESTINATION
    output.mkdir(parents=True, exist_ok=True)
    with (output / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(1)
        campaign = Campaign(root)
        try:
            campaign.run()
        except Exception as error:
            campaign.progress("failed", error_type=type(error).__name__, error=str(error), automatic_ppo_authorized=False)
            raise


if __name__ == "__main__":
    main()
