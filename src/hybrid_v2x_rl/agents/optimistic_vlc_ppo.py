"""Gated preparation of an optimistic, causal optical-offload PPO campaign.

No evaluation result is a hardware claim. The held-out test split is never
evaluated. Causal baseline features are policy-independent tracking/context;
their per-frame comparisons can share channel draws without borrowing another
policy's feedback history. PPO itself always uses complete causal rollouts.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json, read_json, sha256
from hybrid_v2x_rl.agents.checkpointing import restore_training_checkpoint
from hybrid_v2x_rl.agents.multi_training import run_joint_density_training
from hybrid_v2x_rl.agents.vlc_diversity_baseline_audit import _validation_windows
from hybrid_v2x_rl.agents.vlc_diversity_frontier import load_vlc_diversity_frontier_declaration
from hybrid_v2x_rl.config import config_hash
from hybrid_v2x_rl.config.loader import exploratory_ppo_config_layers, load_config
from hybrid_v2x_rl.config.models import CurriculumStageConfig, ProjectConfig
from hybrid_v2x_rl.config.validation import validate_project_config
from hybrid_v2x_rl.core.policy_actions import PolicyAction
from hybrid_v2x_rl.mean_field.action_ledger import FrameActionLedger
from hybrid_v2x_rl.mean_field.baselines import (
    OPTICAL_ESTIMATOR_FEATURES,
    SupervisedOpticalRiskEstimator,
)
from hybrid_v2x_rl.mean_field.deterministic_rollout import run_policy_rollout_with_state
from hybrid_v2x_rl.mean_field.frames import FrameTraceSource, TraceCatalog
from hybrid_v2x_rl.mean_field.normalization import ObservationNormalizer
from hybrid_v2x_rl.mean_field.optical_execution import (
    serve_optical_packets,
    validate_optical_execution,
)
from hybrid_v2x_rl.mean_field.packet_outcomes import assemble_frame_outcomes
from hybrid_v2x_rl.mean_field.policy_interface import (
    OracleChannelTruth,
    PolicyProposal,
    PopulationPolicyFrame,
)
from hybrid_v2x_rl.mean_field.seeding import EnvironmentSeedState
from hybrid_v2x_rl.observation.builder import LINK_FEATURES

SCHEMA = "hybrid-rf-vlc-rl.optimistic-vlc-ppo.v1"
PROFILES = ("primary-serial-v1", "roof-eight-serial-v1")
OUTPUT = Path("artifacts/evaluations/optimistic_vlc_ppo")
THRESHOLD = 1e-4
BUDGETS = (0.001, 0.003, 0.01, 0.03, 0.05, 0.1, 0.2, 0.5)


def load_profile(root: Path, *, profile: str = PROFILES[1],
                 final_budget: float | None = None) -> ProjectConfig:
    if profile not in PROFILES:
        raise ValueError("unknown optimistic optical profile")
    config = load_config((*exploratory_ppo_config_layers(root),
                          root / "configs/channel/vlc_roof_eight_serial.yaml"), project_root=root)
    config = config.model_copy(update={
        "vlc": config.vlc.model_copy(update={"execution_profile": profile}),
        "cost": config.cost.model_copy(update={"vlc_activation": 1.0 if profile == PROFILES[0] else 9.0}),
    })
    if final_budget is not None:
        if final_budget not in BUDGETS:
            raise ValueError("training budget not in predeclared exploratory grid")
        budgets = (max(0.05, min(0.9, 2 * final_budget)),
                   max(0.03, min(0.9, 1.5 * final_budget)), final_budget)
        curriculum = tuple(CurriculumStageConfig(fraction=f, miss_budget=b)
                           for f, b in zip((0.1, 0.2, 0.7), budgets, strict=True))
        config = config.model_copy(update={"training": config.training.model_copy(
            update={"curriculum": curriculum})})
    validate_project_config(config)
    validate_optical_execution(config)
    return config


def source_manifest(root: Path) -> dict[str, str]:
    files = sorted((root / "src/hybrid_v2x_rl").rglob("*.py"))
    files.extend(exploratory_ppo_config_layers(root))
    files.extend((root / "configs/channel/vlc_roof_eight_serial.yaml",
                  root / "scripts/run_optimistic_vlc_ppo.py"))
    return {str(path.relative_to(root)): sha256(path) for path in files}


def choose_budget(worst_causal_miss: float) -> float:
    if not math.isfinite(worst_causal_miss) or not 0 <= worst_causal_miss <= 1:
        raise ValueError("invalid causal comparison result")
    selected = next((b for b in BUDGETS if b >= 1.25 * worst_causal_miss), None)
    if selected is None:
        raise ValueError("causal baseline exceeds the predeclared exploratory budget grid")
    return selected


def training_windows(catalog: TraceCatalog) -> tuple[tuple[FrameTraceSource, int], ...]:
    """Cover early/middle/late at each density, independent of catalog ordering."""
    sources = catalog.for_split("train")
    expected = {(density, replicate) for density in (10, 20, 30) for replicate in range(3)}
    if len(sources) != len(expected) or {(s.density, s.replicate) for s in sources} != expected:
        raise ValueError("preparation requires three independent training traces per density")
    return tuple((source, (0, 4492, 8984)[source.replicate]) for source in sources)


@dataclass(frozen=True)
class CausalOpticalOffload:
    estimator: SupervisedOpticalRiskEstimator
    threshold: float = THRESHOLD
    name: str = "causal-optical-offload-dup4"
    requires_oracle_truth: bool = False

    def select_actions(self, decision: PopulationPolicyFrame, *,
                       channel_truth: OracleChannelTruth | None) -> tuple[PolicyProposal, ...]:
        if channel_truth is not None:
            raise ValueError("causal optical admission must not receive channel truth")
        valid = [row for row in decision.actor_frame.rows if row.usable]
        estimates = self.estimator.predict(np.asarray([row.values for row in valid]),
                                           columns=decision.columns) if valid else np.asarray([])
        beliefs = dict(zip((row.pair_id for row in valid), estimates, strict=True))
        return tuple(None if not row.usable else PolicyAction.VLC
                     if beliefs[row.pair_id] <= self.threshold else PolicyAction.DUP_4
                     for row in decision.actor_frame.rows)


@dataclass
class TrainingCollector:
    observations: list[tuple[float, ...]] = field(default_factory=list)
    targets: list[float] = field(default_factory=list)
    columns: tuple[str, ...] = ()
    name: str = "train-only-optical-estimator-label-collector"
    requires_oracle_truth: bool = True

    def select_actions(self, decision: PopulationPolicyFrame, *,
                       channel_truth: OracleChannelTruth | None) -> tuple[PolicyProposal, ...]:
        if decision.frame.split != "train" or channel_truth is None:
            raise ValueError("estimator fitting requires training-only labeled data")
        self.columns = decision.columns
        for row in decision.actor_frame.rows:
            if row.values is not None:
                self.observations.append(row.values)
                self.targets.append(channel_truth[row.pair_id].vlc_result.total_failure_probability)
        return tuple(PolicyAction.DUP_4 if row.usable else None for row in decision.actor_frame.rows)


@dataclass
class MatchedCheck:
    config: ProjectConfig
    estimator: SupervisedOpticalRiskEstimator
    frames: list[dict[str, Any]] = field(default_factory=list)
    name: str = "matched-optical-fixed-causal-oracle-diagnostic"
    requires_oracle_truth: bool = True

    def select_actions(self, decision: PopulationPolicyFrame, *,
                       channel_truth: OracleChannelTruth | None) -> tuple[PolicyProposal, ...]:
        if decision.frame.split != "validation" or channel_truth is None:
            raise ValueError("matched comparison requires validation truth isolated from causal policy")
        # These features are independent of selected links and their feedback.
        forbidden = LINK_FEATURES | {"rf_channel_busy_ratio", "delayed_mean_rf_attempt_fraction", "mean_field_valid"}
        if set(OPTICAL_ESTIMATOR_FEATURES) & forbidden:
            raise ValueError("counterfactual baseline now depends on another policy's history")
        causal = CausalOpticalOffload(self.estimator).select_actions(decision, channel_truth=None)
        fixed = tuple(PolicyAction.DUP_4 for _ in decision.actor_frame.rows)
        oracle = tuple(PolicyAction.VLC if row.usable
                       and channel_truth[row.pair_id].vlc_result.total_failure_probability <= THRESHOLD
                       else PolicyAction.DUP_4 for row in decision.actor_frame.rows)
        choices = {"fixed-dup4": fixed, "causal-offload": tuple(
            PolicyAction.DUP_4 if a is None else a for a in causal), "oracle-offload": oracle}
        frame = decision.frame
        tapes = EnvironmentSeedState.from_config(self.config).for_trace(frame.trace_id).packet_tapes(frame)
        profile = self.config.vlc.execution_profile
        assert profile is not None
        values: dict[str, Any] = {"frame_index": frame.index, "trace_id": frame.trace_id,
                                  "density": frame.density, "packets": len(frame.pairs), "policies": {}}
        for name, actions in choices.items():
            ledger = FrameActionLedger.from_frame(
                frame, dict(zip(frame.active_pair_ids, actions, strict=True)), resource_map=decision.resource_map)
            physics = decision.local_rf_model.evaluate(decision.local_rf_context, ledger,
                propagation_by_pair={key: value.rf_propagation for key, value in channel_truth.items()})
            optical = {r.pair_id: channel_truth[r.pair_id].vlc_result
                       for r in ledger.pair_accounting if r.uses_vlc}
            service = serve_optical_packets(frame, ledger, optical, profile=profile,
                                             deadline_s=self.config.service.deadline_s)
            outcomes = assemble_frame_outcomes(ledger, physics, tapes_by_pair=tapes,
                                               vlc_results_by_pair=service.results)
            risks = [o.conditional_miss_probability for o in outcomes.pair_outcomes]
            values["policies"][name] = {
                "risk_sum": math.fsum(risks), "misses": sum(o.sampled_miss_cost for o in outcomes.pair_outcomes),
                "cost_sum": ledger.total_activation_cost,
                "rf_attempts": ledger.total_reserved_rf_attempts,
                "optical_bundles": ledger.total_vlc_activations,
                "service_denied": len(service.denied_pair_ids),
                "action_counts": dict(Counter(a.label for a in actions)),
            }
        self.frames.append(values)
        return tuple(PolicyAction.DUP_4 if row.usable else None for row in decision.actor_frame.rows)


def _cached(path: Path, provenance: Mapping[str, Any]) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data: dict[str, Any] = read_json(path)
    if data["provenance"] != dict(provenance):
        raise ValueError(f"preparation source/provenance drift at {path}; preserve it and use a fresh output")
    return data


def prepare(root: Path, trace_root: Path) -> Path:
    output = root / OUTPUT
    source = source_manifest(root)
    declaration = load_vlc_diversity_frontier_declaration(
        "configs/evaluation/vlc_diversity_frontier.yaml", project_root=root, verify_evidence=True)
    windows = _validation_windows(declaration)
    provenance = {"schema": SCHEMA, "source": source, "trace_root": str(trace_root.resolve()),
                  "validation_windows": [w.as_dict() for w in windows],
                  "train_frames_per_window": 8, "threshold": THRESHOLD}
    base = load_profile(root)
    catalog = TraceCatalog.from_splits(trace_root, base.environment.splits)
    source_by_id = {s.trace_id: s for s in (*catalog.for_split("train"), *catalog.for_split("validation"))}
    profiles = []
    for profile in PROFILES:
        config = load_profile(root, profile=profile)
        train_rows: list[tuple[float, ...]] = []
        targets: list[float] = []
        columns: tuple[str, ...] = ()
        # Three independently seeded training traces per density; fixed early,
        # middle, late windows. No fit on validation/test, no labels in actor input.
        for src, start in training_windows(catalog):
            path = output / "train" / f"{profile}--{src.trace_id}--{start}.json"
            cached = _cached(path, provenance)
            if cached is None:
                collector = TrainingCollector()
                run_policy_rollout_with_state(config, src, policy=collector, start_frame_index=start,
                                              max_frames=8, policy_seed=1001)
                cached = {"provenance": provenance, "trace_id": src.trace_id, "split": src.split,
                          "columns": collector.columns, "observations": collector.observations,
                          "targets": collector.targets}
                atomic_json(path, cached)
                print(f"train labels {profile} {src.trace_id} start={start} rows={len(collector.targets)}", flush=True)
            train_rows.extend(tuple(row) for row in cached["observations"])
            targets.extend(cached["targets"])
            columns = tuple(cached["columns"])
        estimator = SupervisedOpticalRiskEstimator.fit(np.asarray(train_rows), np.asarray(targets), columns=columns)
        atomic_json(output / f"estimator-{profile}.json", {"provenance": provenance,
            "profile": profile, "training_split_only": True, "estimator": estimator.as_dict()})
        frame_rows = []
        for window in windows:
            path = output / "validation" / f"{profile}--{window.trace_id}--{window.start_frame_index}.json"
            cached = _cached(path, provenance)
            if cached is None:
                probe = MatchedCheck(config, estimator)
                normalizer = ObservationNormalizer.from_config(config)
                rollout = run_policy_rollout_with_state(
                    config, source_by_id[window.trace_id], policy=probe,
                    start_frame_index=window.start_frame_index, max_frames=window.frames,
                    normalization_state=normalizer.freeze(), policy_seed=1001)
                cached = {"provenance": provenance, "frames": probe.frames,
                          "fixed_rollout": rollout.report.as_dict()}
                fixed_risk = math.fsum(f["policies"]["fixed-dup4"]["risk_sum"] for f in probe.frames)
                if not math.isclose(fixed_risk, rollout.report.conditional_risk_sum, rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError("counterfactual and authoritative optical service disagree")
                atomic_json(path, cached)
                print(f"validation {profile} {window.trace_id} start={window.start_frame_index}", flush=True)
            frame_rows.extend(cached["frames"])
        for density in (10, 20, 30):
            selected = [f for f in frame_rows if f["density"] == density]
            packets = sum(f["packets"] for f in selected)
            for name in ("fixed-dup4", "causal-offload", "oracle-offload"):
                metrics = [f["policies"][name] for f in selected]
                actions: Counter[str] = Counter()
                for m in metrics:
                    actions.update(m["action_counts"])
                profiles.append({"profile": profile, "density": density, "policy": name,
                    "packets": packets, "frames": len(selected),
                    "mean_miss": math.fsum(m["risk_sum"] for m in metrics) / packets,
                    "sampled_misses": sum(m["misses"] for m in metrics),
                    "mean_cost": math.fsum(m["cost_sum"] for m in metrics) / packets,
                    "mean_rf_attempts": sum(m["rf_attempts"] for m in metrics) / packets,
                    "optical_bundles": sum(m["optical_bundles"] for m in metrics),
                    "optical_service_denied": sum(m["service_denied"] for m in metrics),
                    "action_counts": dict(actions)})
    causal_worst = max(r["mean_miss"] for r in profiles
                       if r["profile"] == PROFILES[1] and r["policy"] == "causal-offload")
    budget = choose_budget(causal_worst)
    frozen = load_profile(root, final_budget=budget)
    result = {"provenance": provenance, "rows": profiles, "final_exploratory_budget": budget,
              "budget_rule": "smallest predeclared value >= 1.25 * worst roof causal-baseline mean",
              "scientific_target": 1e-4, "training_config_hash": config_hash(frozen),
              "curriculum": [s.model_dump() for s in frozen.training.curriculum],
              "smoke_authorized": True, "full_training_authorized": False,
              "test_split_opened": False,
              "claim": "optimistic model, causal policy preparation, no real-world or exact-target claim"}
    if source_manifest(root) != source:
        raise ValueError("source changed during preflight")
    destination = output / "preflight.json"
    atomic_json(destination, result)
    atomic_json(output / "resolved-training-config.json", frozen.model_dump(mode="json"))
    _write_report(root, result)
    print(f"preflight complete: exploratory budget={budget}; {destination}", flush=True)
    return destination


def validated_preflight(root: Path) -> tuple[dict[str, Any], ProjectConfig]:
    result: dict[str, Any] = read_json(root / OUTPUT / "preflight.json")
    if result["provenance"]["source"] != source_manifest(root):
        raise ValueError("code/configuration drift since preflight")
    config = load_profile(root, final_budget=result["final_exploratory_budget"])
    if config_hash(config) != result["training_config_hash"] or result["test_split_opened"]:
        raise ValueError("invalid preflight configuration or split")
    return result, config


def run_smoke(root: Path) -> Path:
    preflight, config = validated_preflight(root)
    catalog = TraceCatalog.from_splits(Path(preflight["provenance"]["trace_root"]), config.environment.splits)
    output = root / "artifacts/logs/optimistic-vlc-ppo-smoke-seed1001"
    result = run_joint_density_training(config, catalog.for_split("train"), output_root=output,
        policy_seed=1001, max_iterations=1, rollout_packets=4096, max_frames_per_trace=3)
    checkpoint = result.latest_checkpoint
    restored = restore_training_checkpoint(checkpoint.path, config=config,
                                           expected_sha256=checkpoint.sha256, restore_global_rng=False)
    metrics = read_json(result.iteration_report_paths[-1])
    if (restored.policy_seed != 1001 or restored.counters.completed_iterations != 1
            or metrics["learning_rows"] <= 0
            or set(metrics["density_rollout_transitions"]) != {"10", "20", "30"}
            or any(n <= 0 for n in metrics["density_rollout_transitions"].values())
            or set(metrics["action_counts"]) != {action.label for action in PolicyAction}
            or any(n <= 0 for n in metrics["action_counts"].values())
            or metrics["training_iteration"]["ppo"]["minibatch_updates"] <= 0):
        raise ValueError("smoke failed seed, learning, density, action or optimizer gate")
    record = {"schema": SCHEMA, "preflight_sha256": sha256(root / OUTPUT / "preflight.json"),
              "config_hash": config_hash(config), "source": source_manifest(root),
              "restored_counters": restored.counters.as_dict(),
              "checkpoint": {"path": str(checkpoint.path), "sha256": checkpoint.sha256},
              "iteration_report": metrics, "full_training_authorized": True,
              "test_split_opened": False}
    destination = root / OUTPUT / "smoke.json"
    atomic_json(destination, record)
    print(f"smoke and checkpoint restoration complete: {destination}", flush=True)
    return destination


def run_full(root: Path) -> None:
    preflight, config = validated_preflight(root)
    smoke = read_json(root / OUTPUT / "smoke.json")
    if (smoke["preflight_sha256"] != sha256(root / OUTPUT / "preflight.json")
            or smoke["config_hash"] != config_hash(config)
            or smoke["source"] != source_manifest(root)
            or smoke["full_training_authorized"] is not True or smoke["test_split_opened"]):
        raise ValueError("full training smoke gate is invalid")
    catalog = TraceCatalog.from_splits(Path(preflight["provenance"]["trace_root"]), config.environment.splits)
    destination = root / "artifacts/logs/optimistic-vlc-ppo-full-seed1001"
    print(f"full seed 1001 start: config={config_hash(config)} output={destination}", flush=True)
    result = run_joint_density_training(config, catalog.for_split("train"), output_root=destination,
                                       policy_seed=1001)
    print(f"full training finished: {result.session_report_path}", flush=True)


def _write_report(root: Path, result: Mapping[str, Any]) -> None:
    lines = ["# Optimistic causal VLC PPO preparation", "",
             "Matched conditional-risk diagnostics, not held-out or hardware certification. "
             "The causal estimator was fitted only on training traces. Its selected features "
             "are policy-independent, allowing matched per-frame counterfactual comparisons; "
             "this does not substitute for sequential PPO validation.", "",
             "Both architectures use finite TX/RX packet service. The roof model costs nine "
             "normalized activation units per requested bundle, versus one for the primary. "
             "All missing optical service counts as failure; RF copies remain available.", "",
             "| Profile | Policy | Density | Mean miss | Cost/packet | RF attempts/packet | Optical service denied / requested |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for row in result["rows"]:
        lines.append(f"| {row['profile']} | {row['policy']} | {row['density']} | {row['mean_miss']:.6e} | "
                     f"{row['mean_cost']:.4f} | {row['mean_rf_attempts']:.4f} | "
                     f"{row['optical_service_denied']} / {row['optical_bundles']} |")
    lines.extend(["", f"Final exploratory training budget: `{result['final_exploratory_budget']}`. "
                  "Selected by the predeclared 25% margin rule, not an exact-reliability claim.",
                  "", f"Training configuration SHA-256: `{result['training_config_hash']}`.",
                  "", "The scientific evaluation target remains `1e-4`. The building-blocked "
                  "density-20 propagation floor is not removed by this implementation. "
                  "A complete preflight authorizes only the smoke run; full training requires "
                  "a successful smoke and verified checkpoint restore.", ""])
    (root / "docs/OPTIMISTIC_VLC_PPO_PREFLIGHT.md").write_text("\n".join(lines), encoding="utf-8")
