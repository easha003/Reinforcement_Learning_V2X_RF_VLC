"""RR3 pair-local optical-by-RF-coordination feasibility frontier."""

from __future__ import annotations

import json
import os
import random
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal, cast

import numpy as np
import torch

from hybrid_v2x_rl.agents.regime_evaluation import EvaluationWindow
from hybrid_v2x_rl.agents.reliability_recovery_frontier import (
    OpticalAuxiliaryLevel,
    ReliabilityRecoveryDeclaration,
    RFCoordinationRegime,
)
from hybrid_v2x_rl.agents.reliability_recovery_propagation import (
    RELIABILITY_RECOVERY_PROPAGATION_SCHEMA,
)
from hybrid_v2x_rl.agents.vlc_diversity_baseline_audit import (
    _config,
    _validation_windows,
)
from hybrid_v2x_rl.agents.vlc_diversity_frontier import (
    VlcDiversityFrontierDeclaration,
    load_vlc_diversity_frontier_declaration,
)
from hybrid_v2x_rl.config.hashing import config_hash, scope_hash
from hybrid_v2x_rl.config.models import ProjectConfig
from hybrid_v2x_rl.core.errors import HybridV2XError
from hybrid_v2x_rl.core.policy_actions import (
    POLICY_ACTION_ORDER,
    PolicyAction,
    action_resources,
)
from hybrid_v2x_rl.mean_field.action_ledger import FrameActionLedger
from hybrid_v2x_rl.mean_field.deterministic_rollout import (
    run_policy_rollout_with_state,
)
from hybrid_v2x_rl.mean_field.environment_api import FrameObservation
from hybrid_v2x_rl.mean_field.frames import TraceCatalog
from hybrid_v2x_rl.mean_field.joint_risk_oracle import (
    JOINT_RISK_ORACLE_METHOD,
    JointRiskOracleProblem,
    JointRiskOracleSolution,
    solve_pair_local_joint_risk,
)
from hybrid_v2x_rl.mean_field.normalization import ObservationNormalizer
from hybrid_v2x_rl.mean_field.packet_outcomes import FramePacketOutcomes
from hybrid_v2x_rl.mean_field.policy_interface import (
    OracleChannelTruth,
    PolicyProposal,
    PopulationPolicyFrame,
)
from hybrid_v2x_rl.mean_field.return_boundaries import FrameReturnBoundary

RELIABILITY_RECOVERY_JOINT_SCHEMA: Final = (
    "hybrid-rf-vlc-rl.reliability-recovery-joint-frontier.v1"
)
RELIABILITY_RECOVERY_JOINT_PROGRESS_SCHEMA: Final = (
    "hybrid-rf-vlc-rl.reliability-recovery-joint-progress.v1"
)

CellVerdict = Literal["feasible", "infeasible", "inconclusive"]
CellProgress = Callable[[int, int, str], None]
WindowProgress = Callable[[int, int, str], None]
Checkpoint = Callable[[tuple[dict[str, object], ...]], None]


class ReliabilityRecoveryJointError(HybridV2XError):
    """The RR3 execution, progress, or source evidence is inconsistent."""


@dataclass(frozen=True, slots=True)
class _FrameMechanisms:
    rf_using_pairs: int
    current_collision_sum: float
    residual_collision_sum: float
    current_half_duplex_sum: float
    residual_half_duplex_sum: float
    mean_local_pool_utilization: float
    max_local_pool_utilization: float


@dataclass(slots=True)
class _RecoveryTally:
    frames: int = 0
    transitions: int = 0
    usable_transitions: int = 0
    forced_fallback_transitions: int = 0
    conditional_risk_sum: float = 0.0
    usable_risk_sum: float = 0.0
    forced_risk_sum: float = 0.0
    activation_cost_sum: float = 0.0
    rf_attempts: int = 0
    lower_bound_sum: float = 0.0
    exact_frames: int = 0
    assignment_space_size: int = 0
    assignments_evaluated: int = 0
    search_starts: int = 0
    search_iterations: int = 0
    minimum_selected_load: int | None = None
    maximum_selected_load: int | None = None
    maximum_population: int = 0
    rf_using_pairs: int = 0
    current_collision_sum: float = 0.0
    residual_collision_sum: float = 0.0
    current_half_duplex_sum: float = 0.0
    residual_half_duplex_sum: float = 0.0
    frame_mean_local_utilization_sum: float = 0.0
    maximum_local_utilization: float = 0.0
    action_counts: list[int] = field(default_factory=lambda: [0] * len(PolicyAction))

    def observe(
        self,
        solution: JointRiskOracleSolution,
        mechanisms: _FrameMechanisms,
    ) -> None:
        self.frames += 1
        self.transitions += len(solution.pair_ids)
        self.usable_transitions += solution.usable_pairs
        self.forced_fallback_transitions += solution.forced_fallback_pairs
        self.conditional_risk_sum += solution.total_conditional_miss_risk
        self.usable_risk_sum += solution.usable_conditional_miss_risk
        self.forced_risk_sum += solution.forced_fallback_conditional_miss_risk
        self.activation_cost_sum += solution.total_activation_cost
        self.rf_attempts += solution.total_rf_attempts
        self.lower_bound_sum += solution.certified_lower_bound
        self.exact_frames += int(solution.optimality_proven)
        self.assignment_space_size += solution.assignment_space_size
        self.assignments_evaluated += solution.assignments_evaluated
        self.search_starts += solution.search_starts
        self.search_iterations += solution.search_iterations
        self.minimum_selected_load = (
            solution.total_rf_attempts
            if self.minimum_selected_load is None
            else min(self.minimum_selected_load, solution.total_rf_attempts)
        )
        self.maximum_selected_load = (
            solution.total_rf_attempts
            if self.maximum_selected_load is None
            else max(self.maximum_selected_load, solution.total_rf_attempts)
        )
        self.maximum_population = max(self.maximum_population, len(solution.pair_ids))
        self.rf_using_pairs += mechanisms.rf_using_pairs
        self.current_collision_sum += mechanisms.current_collision_sum
        self.residual_collision_sum += mechanisms.residual_collision_sum
        self.current_half_duplex_sum += mechanisms.current_half_duplex_sum
        self.residual_half_duplex_sum += mechanisms.residual_half_duplex_sum
        self.frame_mean_local_utilization_sum += mechanisms.mean_local_pool_utilization
        self.maximum_local_utilization = max(
            self.maximum_local_utilization,
            mechanisms.max_local_pool_utilization,
        )
        for index, count in enumerate(solution.action_counts):
            self.action_counts[index] += count

    def as_dict(self, *, density: float, miss_budget: float) -> dict[str, object]:
        if self.frames < 1 or self.transitions < 1:
            raise ReliabilityRecoveryJointError("RR3 density tally is empty")
        if self.usable_transitions + self.forced_fallback_transitions != self.transitions:
            raise ReliabilityRecoveryJointError("RR3 usability counts do not reconcile")
        mean = self.conditional_risk_sum / self.transitions
        lower = self.lower_bound_sum / self.transitions
        candidate_passes = mean <= miss_budget
        lower_fails = lower > miss_budget
        all_exact = self.exact_frames == self.frames
        verdict: CellVerdict
        if candidate_passes:
            verdict = "feasible"
        elif lower_fails or all_exact:
            verdict = "infeasible"
        else:
            verdict = "inconclusive"
        action_counts: dict[str, int] = {
            name: self.action_counts[index]
            for index, name in enumerate(POLICY_ACTION_ORDER)
        }
        vlc_only = action_counts["VLC"]
        rf_only = sum(action_counts[f"RF-{attempts}"] for attempts in range(1, 5))
        duplicate = sum(action_counts[f"DUP-{attempts}"] for attempts in range(1, 5))
        return {
            "density_vehicles_per_lane_km": density,
            "frames": self.frames,
            "transitions": self.transitions,
            "usable_transitions": self.usable_transitions,
            "forced_fallback_transitions": self.forced_fallback_transitions,
            "mean_pair_local_candidate_conditional_miss_risk": mean,
            "pair_local_candidate_risk_budget_multiple": mean / miss_budget,
            "pair_local_candidate_mean_meets_budget": candidate_passes,
            "mean_certified_conditional_miss_lower_bound": lower,
            "certified_lower_bound_budget_multiple": lower / miss_budget,
            "certified_lower_bound_exceeds_budget": lower_fails,
            "all_frames_optimality_proven": all_exact,
            "exact_frames": self.exact_frames,
            "mean_usable_conditional_miss_risk": (
                self.usable_risk_sum / self.usable_transitions
                if self.usable_transitions
                else None
            ),
            "mean_forced_fallback_conditional_miss_risk": (
                self.forced_risk_sum / self.forced_fallback_transitions
                if self.forced_fallback_transitions
                else None
            ),
            "forced_fallback_risk_fraction": (
                self.forced_risk_sum / self.conditional_risk_sum
                if self.conditional_risk_sum > 0.0
                else 0.0
            ),
            "mean_activation_cost": self.activation_cost_sum / self.transitions,
            "mean_rf_attempts_per_pair": self.rf_attempts / self.transitions,
            "selected_frame_load": {
                "mean": self.rf_attempts / self.frames,
                "minimum": self.minimum_selected_load,
                "maximum": self.maximum_selected_load,
            },
            "maximum_population": self.maximum_population,
            "joint_search": {
                "assignment_space_size_sum": self.assignment_space_size,
                "assignments_evaluated": self.assignments_evaluated,
                "search_starts": self.search_starts,
                "search_iterations": self.search_iterations,
            },
            "action_counts": action_counts,
            "action_fractions": {
                name: count / self.transitions for name, count in action_counts.items()
            },
            "offload_and_duplication": {
                "vlc_only_fraction": vlc_only / self.transitions,
                "rf_only_fraction": rf_only / self.transitions,
                "duplicate_fraction": duplicate / self.transitions,
                "zero_rf_attempt_fraction": vlc_only / self.transitions,
            },
            "selected_rf_mechanisms": {
                "rf_using_pairs": self.rf_using_pairs,
                "mean_current_collision_probability": (
                    self.current_collision_sum / self.rf_using_pairs
                    if self.rf_using_pairs
                    else 0.0
                ),
                "mean_residual_collision_probability": (
                    self.residual_collision_sum / self.rf_using_pairs
                    if self.rf_using_pairs
                    else 0.0
                ),
                "mean_current_half_duplex_probability": (
                    self.current_half_duplex_sum / self.rf_using_pairs
                    if self.rf_using_pairs
                    else 0.0
                ),
                "mean_residual_half_duplex_probability": (
                    self.residual_half_duplex_sum / self.rf_using_pairs
                    if self.rf_using_pairs
                    else 0.0
                ),
                "mean_local_pool_utilization": (
                    self.frame_mean_local_utilization_sum / self.frames
                ),
                "maximum_local_pool_utilization": self.maximum_local_utilization,
            },
            "verdict": verdict,
        }


@dataclass(slots=True)
class _RecoveryPolicy:
    optical_level: OpticalAuxiliaryLevel
    rf_regime: RFCoordinationRegime
    exact_assignment_cap: int
    max_search_iterations: int
    tallies: dict[float, _RecoveryTally] = field(default_factory=dict)
    name: str = "diagnostic-reliability-recovery-joint-oracle"
    requires_oracle_truth: bool = True
    _pending: dict[int, tuple[JointRiskOracleSolution, _FrameMechanisms]] = field(
        default_factory=dict,
        init=False,
    )
    _empty_pending: set[int] = field(default_factory=set, init=False)

    def select_actions(
        self,
        decision: PopulationPolicyFrame,
        *,
        channel_truth: OracleChannelTruth | None,
    ) -> tuple[PolicyProposal, ...]:
        if channel_truth is None:
            raise ReliabilityRecoveryJointError("RR3 requires isolated channel truth")
        if decision.frame.source.split != "validation":
            raise ReliabilityRecoveryJointError("RR3 accepts validation windows only")
        if decision.frame.index in self._pending or decision.frame.index in self._empty_pending:
            raise ReliabilityRecoveryJointError("RR3 frame is already pending")
        if decision.population_size == 0:
            self._empty_pending.add(decision.frame.index)
            return ()
        problem = JointRiskOracleProblem.from_decision(
            decision,
            channel_truth,
            exact_assignment_cap=self.exact_assignment_cap,
            max_search_iterations=self.max_search_iterations,
            optical_residual_factor=self.optical_level.residual_miss_factor,
            collision_residual_factor=self.rf_regime.collision_residual_factor,
            half_duplex_residual_factor=self.rf_regime.half_duplex_residual_factor,
        )
        solution = solve_pair_local_joint_risk(problem)
        ledger = FrameActionLedger.from_frame(
            decision.frame,
            dict(zip(problem.pair_ids, solution.actions, strict=True)),
            resource_map=problem.resource_map,
        )
        physics = problem.local_rf_model.evaluate(
            problem.context,
            ledger,
            propagation_by_pair=problem.rf_propagation_by_pair,
        )
        current_collision = 0.0
        current_half_duplex = 0.0
        for pair_id, action in zip(problem.pair_ids, solution.actions, strict=True):
            if not action_resources(action).uses_rf:
                continue
            risk = physics.attempt_risks.risk_for(pair_id)
            current_collision += risk.collision_probability
            current_half_duplex += risk.half_duplex_probability
        mechanisms = _FrameMechanisms(
            rf_using_pairs=len(physics.attempt_risks.rf_pair_ids),
            current_collision_sum=current_collision,
            residual_collision_sum=(
                current_collision * self.rf_regime.collision_residual_factor
            ),
            current_half_duplex_sum=current_half_duplex,
            residual_half_duplex_sum=(
                current_half_duplex * self.rf_regime.half_duplex_residual_factor
            ),
            mean_local_pool_utilization=physics.mean_local_pool_utilization,
            max_local_pool_utilization=physics.max_local_pool_utilization,
        )
        self._pending[decision.frame.index] = (solution, mechanisms)
        return tuple(
            action if actor_row.usable else None
            for action, actor_row in zip(
                solution.actions,
                decision.actor_frame.rows,
                strict=True,
            )
        )

    def observe_frame(
        self,
        *,
        decision: PopulationPolicyFrame,
        actions: tuple[PolicyAction, ...],
        outcomes: FramePacketOutcomes,
        boundary: FrameReturnBoundary,
        final_observation: Mapping[str, FrameObservation],
    ) -> None:
        del boundary, final_observation
        if decision.frame.index in self._empty_pending:
            self._empty_pending.remove(decision.frame.index)
            if actions or outcomes.pair_ids:
                raise ReliabilityRecoveryJointError("empty RR3 frame produced outcomes")
            return
        try:
            solution, mechanisms = self._pending.pop(decision.frame.index)
        except KeyError as error:
            raise ReliabilityRecoveryJointError("RR3 frame has no pending solution") from error
        if actions != solution.actions or outcomes.pair_ids != solution.pair_ids:
            raise ReliabilityRecoveryJointError("RR3 rollout and solution are misaligned")
        self.tallies.setdefault(
            decision.frame.source.density,
            _RecoveryTally(),
        ).observe(solution, mechanisms)

    def assert_complete(self) -> None:
        if self._pending or self._empty_pending:
            raise ReliabilityRecoveryJointError("RR3 ended with pending frames")


def _numpy_state_equal(left: object, right: object) -> bool:
    return bool(
        isinstance(left, tuple)
        and isinstance(right, tuple)
        and len(left) == len(right) == 5
        and left[0] == right[0]
        and isinstance(left[1], np.ndarray)
        and isinstance(right[1], np.ndarray)
        and np.array_equal(left[1], right[1])
        and left[2:] == right[2:]
    )


def _source_vlc_declaration(
    declaration: ReliabilityRecoveryDeclaration,
    *,
    project_root: Path,
) -> VlcDiversityFrontierDeclaration:
    matches = tuple(
        evidence
        for evidence in declaration.evidence
        if evidence.evidence_id == "vlc-diversity-frontier-declaration"
    )
    if len(matches) != 1:
        raise ReliabilityRecoveryJointError("RR3 VLC declaration source is ambiguous")
    loaded = load_vlc_diversity_frontier_declaration(
        matches[0].path,
        project_root=project_root,
        verify_evidence=True,
    )
    if loaded.sha256 != matches[0].sha256:
        raise ReliabilityRecoveryJointError("RR3 VLC declaration source has drifted")
    return loaded


def _load_rr2(
    declaration: ReliabilityRecoveryDeclaration,
) -> Mapping[str, object]:
    try:
        payload = json.loads(
            declaration.propagation_output_path.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as error:
        raise ReliabilityRecoveryJointError(
            "RR2 result is absent or unreadable",
            artifact_path=declaration.propagation_output_path,
        ) from error
    if (
        not isinstance(payload, Mapping)
        or payload.get("schema") != RELIABILITY_RECOVERY_PROPAGATION_SCHEMA
        or not isinstance(payload.get("declaration"), Mapping)
        or cast(Mapping[str, object], payload["declaration"]).get("sha256")
        != declaration.sha256
        or payload.get("training_authorized") is not False
        or payload.get("test_split_opened") is not False
    ):
        raise ReliabilityRecoveryJointError("RR2 result provenance has drifted")
    return cast(Mapping[str, object], payload)


def _survivor_levels(
    declaration: ReliabilityRecoveryDeclaration,
    rr2: Mapping[str, object],
) -> tuple[OpticalAuxiliaryLevel, ...]:
    selection = rr2.get("selection")
    if not isinstance(selection, Mapping):
        raise ReliabilityRecoveryJointError("RR2 selection is absent")
    raw = selection.get("propagation_survivor_level_ids")
    if not isinstance(raw, list) or not all(isinstance(value, str) for value in raw):
        raise ReliabilityRecoveryJointError("RR2 survivor list is malformed")
    by_id = {level.level_id: level for level in declaration.optical_levels}
    try:
        levels = tuple(by_id[value] for value in raw)
    except KeyError as error:
        raise ReliabilityRecoveryJointError("RR2 selected an undeclared level") from error
    expected = tuple(level for level in declaration.optical_levels if level.residual_miss_factor < 1.0)
    if levels != expected:
        raise ReliabilityRecoveryJointError("RR2 survivors differ from the frozen scan")
    return levels


def structural_reliability_recovery_joint(
    declaration: ReliabilityRecoveryDeclaration,
    *,
    project_root: str | Path,
    trace_root: str | Path | None = None,
) -> dict[str, object]:
    """Validate RR3 wiring while evaluating zero channel frames."""

    root = Path(project_root).expanduser().resolve(strict=False)
    rr2 = _load_rr2(declaration)
    levels = _survivor_levels(declaration, rr2)
    source = _source_vlc_declaration(declaration, project_root=root)
    config = _config(source, project_root=root)
    windows = _validation_windows(source)
    resolved_trace_root = (
        config.paths.trace_root
        if trace_root is None
        else Path(trace_root).expanduser().resolve(strict=False)
    )
    required = tuple(dict.fromkeys(window.trace_id for window in windows))
    return {
        "schema": RELIABILITY_RECOVERY_JOINT_SCHEMA,
        "declaration_sha256": declaration.sha256,
        "config_hash": config_hash(config),
        "policy_environment_scope_hash": scope_hash(config, "policy_environment"),
        "propagation_survivor_levels": [level.level_id for level in levels],
        "rf_coordination_regimes": [
            regime.regime_id for regime in declaration.coordination_regimes
        ],
        "maximum_cells_before_stop_rules": len(levels)
        * len(declaration.coordination_regimes),
        "validation_windows": len(windows),
        "trace_root": str(resolved_trace_root),
        "required_traces_available": all(
            (resolved_trace_root / trace_id).is_dir() for trace_id in required
        ),
        "channel_frames_evaluated": 0,
        "training_performed": False,
        "test_split_opened": False,
    }


def _cell_id(regime: RFCoordinationRegime, level: OpticalAuxiliaryLevel) -> str:
    return f"{regime.regime_id}__{level.level_id}"


def _cell_passes(cell: Mapping[str, object]) -> bool:
    return cell.get("verdict") == "feasible"


def _validate_completed(
    declaration: ReliabilityRecoveryDeclaration,
    levels: tuple[OpticalAuxiliaryLevel, ...],
    cells: tuple[dict[str, object], ...],
) -> None:
    cursor = 0
    for regime in declaration.coordination_regimes:
        observed: list[Mapping[str, object]] = []
        while cursor < len(cells) and cells[cursor].get("rf_coordination_id") == regime.regime_id:
            observed.append(cells[cursor])
            cursor += 1
        expected_ids = tuple(_cell_id(regime, level) for level in levels[: len(observed)])
        actual_ids = tuple(str(cell.get("cell_id")) for cell in observed)
        if actual_ids != expected_ids:
            raise ReliabilityRecoveryJointError("RR3 progress is not a declared scan prefix")
        passing = [index for index, cell in enumerate(observed) if _cell_passes(cell)]
        if passing and (passing != [len(observed) - 1] or len(observed) < 1):
            raise ReliabilityRecoveryJointError("RR3 evaluated beyond a passing stop point")
        if cursor < len(cells) and (not observed or not _cell_passes(observed[-1])):
            raise ReliabilityRecoveryJointError("RR3 advanced before closing a regime")
    if cursor != len(cells):
        raise ReliabilityRecoveryJointError("RR3 progress contains an undeclared regime")


def _frame_mechanism_placeholder() -> dict[str, object]:
    return {
        "rf_using_pairs": None,
        "mean_current_collision_probability": None,
        "mean_residual_collision_probability": 0.0,
        "mean_current_half_duplex_probability": None,
        "mean_residual_half_duplex_probability": 0.0,
        "mean_local_pool_utilization": None,
        "maximum_local_pool_utilization": None,
    }


def _analytical_cell(
    declaration: ReliabilityRecoveryDeclaration,
    rr2: Mapping[str, object],
    *,
    regime: RFCoordinationRegime,
    level: OpticalAuxiliaryLevel,
    reason: str,
) -> dict[str, object]:
    raw_cells = rr2.get("cells")
    if not isinstance(raw_cells, list):
        raise ReliabilityRecoveryJointError("RR2 cells are absent")
    matches = tuple(
        cast(Mapping[str, object], cell)
        for cell in raw_cells
        if isinstance(cell, Mapping) and cell.get("optical_level_id") == level.level_id
    )
    if len(matches) != 1:
        raise ReliabilityRecoveryJointError("RR2 analytical cell is not unique")
    raw_rows = matches[0].get("densities")
    if not isinstance(raw_rows, list):
        raise ReliabilityRecoveryJointError("RR2 analytical density rows are absent")
    densities: list[dict[str, object]] = []
    for raw in raw_rows:
        if not isinstance(raw, Mapping):
            raise ReliabilityRecoveryJointError("RR2 analytical row is malformed")
        rows = int(cast(int, raw["rows"]))
        action_counts = cast(Mapping[str, int], raw["oracle_action_counts"])
        rf_attempts = sum(
            action_resources(name).reserved_rf_attempts * int(count)
            for name, count in action_counts.items()
        )
        risk = float(cast(float, raw["mean_hybrid_propagation_only_lower_bound"]))
        usable = int(cast(int, raw["usable_rows"]))
        fallback = int(cast(int, raw["fallback_rows"]))
        vlc_only = int(action_counts.get("VLC", 0))
        rf_only = sum(int(action_counts.get(f"RF-{n}", 0)) for n in range(1, 5))
        duplicate = sum(int(action_counts.get(f"DUP-{n}", 0)) for n in range(1, 5))
        densities.append(
            {
                "density_vehicles_per_lane_km": float(
                    cast(float, raw["density_vehicles_per_lane_km"])
                ),
                "frames": int(cast(int, raw["frames"])),
                "transitions": rows,
                "usable_transitions": usable,
                "forced_fallback_transitions": fallback,
                "mean_pair_local_candidate_conditional_miss_risk": risk,
                "pair_local_candidate_risk_budget_multiple": risk
                / declaration.miss_budget,
                "pair_local_candidate_mean_meets_budget": risk
                <= declaration.miss_budget,
                "mean_certified_conditional_miss_lower_bound": risk,
                "certified_lower_bound_budget_multiple": risk
                / declaration.miss_budget,
                "certified_lower_bound_exceeds_budget": risk
                > declaration.miss_budget,
                "all_frames_optimality_proven": True,
                "exact_frames": int(cast(int, raw["frames"])),
                "mean_usable_conditional_miss_risk": None,
                "mean_forced_fallback_conditional_miss_risk": None,
                "forced_fallback_risk_fraction": None,
                "mean_activation_cost": float(
                    cast(float, raw["mean_selected_normalized_activation_cost"])
                ),
                "mean_rf_attempts_per_pair": rf_attempts / rows,
                "selected_frame_load": None,
                "maximum_population": None,
                "joint_search": {
                    "method": "exact propagation reuse after access mechanisms vanish",
                    "assignments_evaluated": None,
                },
                "action_counts": {
                    name: int(action_counts.get(name, 0)) for name in POLICY_ACTION_ORDER
                },
                "action_fractions": {
                    name: int(action_counts.get(name, 0)) / rows
                    for name in POLICY_ACTION_ORDER
                },
                "offload_and_duplication": {
                    "vlc_only_fraction": vlc_only / rows,
                    "rf_only_fraction": rf_only / rows,
                    "duplicate_fraction": duplicate / rows,
                    "zero_rf_attempt_fraction": vlc_only / rows,
                },
                "selected_rf_mechanisms": _frame_mechanism_placeholder(),
                "verdict": "feasible" if risk <= declaration.miss_budget else "infeasible",
            }
        )
    verdict: CellVerdict = (
        "feasible"
        if all(row["verdict"] == "feasible" for row in densities)
        else "infeasible"
    )
    return {
        "cell_id": _cell_id(regime, level),
        "rf_coordination_id": regime.regime_id,
        "optical_level_id": level.level_id,
        "auxiliary_residual_miss_factor": level.residual_miss_factor,
        "optical_rescue_probability": level.rescue_probability,
        "collision_residual_factor": regime.collision_residual_factor,
        "half_duplex_residual_factor": regime.half_duplex_residual_factor,
        "evaluation_method": "analytical-exact-reuse",
        "analytical_reason": reason,
        "densities": densities,
        "verdict": verdict,
    }


def _execute_simulated_cell(
    declaration: ReliabilityRecoveryDeclaration,
    *,
    config: ProjectConfig,
    catalog: TraceCatalog,
    windows: tuple[EvaluationWindow, ...],
    regime: RFCoordinationRegime,
    level: OpticalAuxiliaryLevel,
    window_progress: WindowProgress | None,
) -> dict[str, object]:
    normalization = ObservationNormalizer.from_config(config).freeze()
    policy = _RecoveryPolicy(
        optical_level=level,
        rf_regime=regime,
        exact_assignment_cap=100000,
        max_search_iterations=16,
    )
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    torch_rng = torch.random.get_rng_state().clone()
    validation_sources = {
        source.trace_id: source for source in catalog.for_split("validation")
    }
    for index, window in enumerate(windows, start=1):
        if window_progress is not None:
            window_progress(index, len(windows), _cell_id(regime, level))
        source = validation_sources.get(window.trace_id)
        if source is None or source.density != window.density:
            raise ReliabilityRecoveryJointError("RR3 validation window is unavailable")
        result = run_policy_rollout_with_state(
            config,
            source,
            policy=policy,
            environment_seed=declaration.environment_seed,
            policy_seed=0,
            start_frame_index=window.start_frame_index,
            max_frames=window.frames,
            normalization_state=normalization,
            frame_observer=policy,
            oracle_controls_unusable_rows=False,
        )
        if result.normalization_state != normalization:
            raise ReliabilityRecoveryJointError("RR3 frozen normalization changed")
    policy.assert_complete()
    if (
        random.getstate() != python_rng
        or not _numpy_state_equal(np.random.get_state(), numpy_rng)
        or not torch.equal(torch.random.get_rng_state(), torch_rng)
    ):
        raise ReliabilityRecoveryJointError("RR3 mutated global RNG state")
    if set(policy.tallies) != set(declaration.densities):
        raise ReliabilityRecoveryJointError("RR3 density coverage is incomplete")
    densities = [
        policy.tallies[density].as_dict(
            density=density,
            miss_budget=declaration.miss_budget,
        )
        for density in declaration.densities
    ]
    density_verdicts = tuple(cast(CellVerdict, row["verdict"]) for row in densities)
    verdict: CellVerdict
    if all(value == "feasible" for value in density_verdicts):
        verdict = "feasible"
    elif any(value == "infeasible" for value in density_verdicts):
        verdict = "infeasible"
    else:
        verdict = "inconclusive"
    return {
        "cell_id": _cell_id(regime, level),
        "rf_coordination_id": regime.regime_id,
        "optical_level_id": level.level_id,
        "auxiliary_residual_miss_factor": level.residual_miss_factor,
        "optical_rescue_probability": level.rescue_probability,
        "collision_residual_factor": regime.collision_residual_factor,
        "half_duplex_residual_factor": regime.half_duplex_residual_factor,
        "evaluation_method": "pair-local-certificate-aware-joint-search",
        "densities": densities,
        "verdict": verdict,
    }


def execute_reliability_recovery_joint(
    declaration: ReliabilityRecoveryDeclaration,
    *,
    project_root: str | Path,
    trace_root: str | Path | None = None,
    completed_cells: tuple[dict[str, object], ...] = (),
    progress: CellProgress | None = None,
    window_progress: WindowProgress | None = None,
    checkpoint: Checkpoint | None = None,
) -> dict[str, object]:
    """Execute or resume the deterministic per-regime RR3 scan."""

    root = Path(project_root).expanduser().resolve(strict=False)
    rr2 = _load_rr2(declaration)
    levels = _survivor_levels(declaration, rr2)
    _validate_completed(declaration, levels, completed_cells)
    source_declaration = _source_vlc_declaration(declaration, project_root=root)
    config = _config(source_declaration, project_root=root)
    windows = _validation_windows(source_declaration)
    resolved_trace_root = (
        config.paths.trace_root
        if trace_root is None
        else Path(trace_root).expanduser().resolve(strict=False)
    )
    catalog = TraceCatalog.from_splits(resolved_trace_root, config.environment.splits)
    cells = list(completed_cells)
    total_max = len(levels) * len(declaration.coordination_regimes)
    for regime in declaration.coordination_regimes:
        observed = [cell for cell in cells if cell["rf_coordination_id"] == regime.regime_id]
        if observed and _cell_passes(observed[-1]):
            continue
        for level in levels[len(observed) :]:
            identifier = _cell_id(regime, level)
            if progress is not None:
                progress(len(cells) + 1, total_max, identifier)
            if level.residual_miss_factor == 0.0:
                cell = _analytical_cell(
                    declaration,
                    rr2,
                    regime=regime,
                    level=level,
                    reason="perfect auxiliary path makes every VLC-containing action zero risk",
                )
            elif (
                regime.collision_residual_factor == 0.0
                and regime.half_duplex_residual_factor == 0.0
            ):
                cell = _analytical_cell(
                    declaration,
                    rr2,
                    regime=regime,
                    level=level,
                    reason="with both RF access losses removed, RR2 is the exact separable joint optimum",
                )
            else:
                cell = _execute_simulated_cell(
                    declaration,
                    config=config,
                    catalog=catalog,
                    windows=windows,
                    regime=regime,
                    level=level,
                    window_progress=window_progress,
                )
            cells.append(cell)
            _validate_completed(declaration, levels, tuple(cells))
            if checkpoint is not None:
                checkpoint(tuple(cells))
            if _cell_passes(cell):
                break
    _validate_completed(declaration, levels, tuple(cells))
    thresholds: list[dict[str, object]] = []
    for regime in declaration.coordination_regimes:
        regime_cells = [
            cell for cell in cells if cell["rf_coordination_id"] == regime.regime_id
        ]
        passing = next((cell for cell in regime_cells if _cell_passes(cell)), None)
        if passing is None:
            raise ReliabilityRecoveryJointError("RR3 regime has no passing endpoint")
        thresholds.append(
            {
                "rf_coordination_id": regime.regime_id,
                "weakest_passing_optical_level_id": passing["optical_level_id"],
                "required_optical_rescue_probability": passing[
                    "optical_rescue_probability"
                ],
                "auxiliary_residual_miss_factor": passing[
                    "auxiliary_residual_miss_factor"
                ],
                "evaluated_cells": len(regime_cells),
            }
        )
    return {
        "schema": RELIABILITY_RECOVERY_JOINT_SCHEMA,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "declaration": {"path": str(declaration.path), "sha256": declaration.sha256},
        "sources": {
            "rr2_path": str(declaration.propagation_output_path),
            "vlc_frontier_declaration_sha256": source_declaration.sha256,
        },
        "effective_config": {
            "config_hash": config_hash(config),
            "policy_environment_scope_hash": scope_hash(config, "policy_environment"),
            "environment_seed": declaration.environment_seed,
        },
        "objective": {
            "payload_bytes": declaration.payload_bytes,
            "deadline_s": declaration.deadline_s,
            "miss_budget": declaration.miss_budget,
            "densities_vehicles_per_lane_km": list(declaration.densities),
        },
        "optimization_method": JOINT_RISK_ORACLE_METHOD,
        "scan_rule": "per RF regime, weakest-to-strongest optical intervention; stop at first all-density feasible candidate",
        "cells": cells,
        "thresholds": thresholds,
        "frontier_complete": True,
        "actor_used": False,
        "checkpoint_used": False,
        "training_performed": False,
        "test_split_opened": False,
        "counterfactual_only": True,
        "physical_candidate_selected": False,
        "scheduler_candidate_selected": False,
        "training_authorized": False,
    }


def _atomic_json(path: Path, payload: Mapping[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return path


def write_reliability_recovery_joint(
    path: str | Path,
    result: Mapping[str, object],
) -> Path:
    if result.get("schema") != RELIABILITY_RECOVERY_JOINT_SCHEMA:
        raise ReliabilityRecoveryJointError("RR3 result schema is invalid")
    return _atomic_json(Path(path).expanduser().resolve(strict=False), result)


def write_reliability_recovery_joint_progress(
    path: str | Path,
    *,
    declaration: ReliabilityRecoveryDeclaration,
    cells: tuple[dict[str, object], ...],
) -> Path:
    rr2 = _load_rr2(declaration)
    levels = _survivor_levels(declaration, rr2)
    _validate_completed(declaration, levels, cells)
    return _atomic_json(
        Path(path).expanduser().resolve(strict=False),
        {
            "schema": RELIABILITY_RECOVERY_JOINT_PROGRESS_SCHEMA,
            "declaration_sha256": declaration.sha256,
            "training_performed": False,
            "test_split_opened": False,
            "completed_cells": list(cells),
        },
    )


def load_reliability_recovery_joint_progress(
    path: str | Path,
    *,
    declaration: ReliabilityRecoveryDeclaration,
) -> tuple[dict[str, object], ...]:
    source = Path(path).expanduser().resolve(strict=False)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ReliabilityRecoveryJointError("RR3 progress is unreadable") from error
    if (
        not isinstance(payload, Mapping)
        or payload.get("schema") != RELIABILITY_RECOVERY_JOINT_PROGRESS_SCHEMA
        or payload.get("declaration_sha256") != declaration.sha256
        or payload.get("training_performed") is not False
        or payload.get("test_split_opened") is not False
    ):
        raise ReliabilityRecoveryJointError("RR3 progress provenance has drifted")
    raw = payload.get("completed_cells")
    if not isinstance(raw, list) or not all(isinstance(cell, dict) for cell in raw):
        raise ReliabilityRecoveryJointError("RR3 progress cells are malformed")
    cells = tuple(cast(dict[str, object], cell) for cell in raw)
    levels = _survivor_levels(declaration, _load_rr2(declaration))
    _validate_completed(declaration, levels, cells)
    return cells


__all__ = [
    "RELIABILITY_RECOVERY_JOINT_PROGRESS_SCHEMA",
    "RELIABILITY_RECOVERY_JOINT_SCHEMA",
    "ReliabilityRecoveryJointError",
    "execute_reliability_recovery_joint",
    "load_reliability_recovery_joint_progress",
    "structural_reliability_recovery_joint",
    "write_reliability_recovery_joint",
    "write_reliability_recovery_joint_progress",
]
