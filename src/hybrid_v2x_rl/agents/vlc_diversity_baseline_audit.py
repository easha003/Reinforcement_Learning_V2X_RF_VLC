"""VD1 fixed-action VLC failure and RF-complementarity audit.

The audit replays the nine canonical actions on the validation windows frozen
by VD0.  Oracle channel truth is exposed only to the diagnostic observer; it
never changes a selected action.  This lets the audit attach physical VLC and
RF labels to the exact pair-local packet risks without creating a policy or a
training path that can see current channel truth.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, cast

from hybrid_v2x_rl.agents.regime_evaluation import EvaluationWindow
from hybrid_v2x_rl.agents.vlc_diversity_frontier import (
    VlcDiversityFrontierDeclaration,
    load_vlc_diversity_frontier_declaration,
    structural_vlc_diversity_dry_run,
)
from hybrid_v2x_rl.channels.vlc.model import VLCChannelResult
from hybrid_v2x_rl.config.hashing import config_hash, scope_hash
from hybrid_v2x_rl.config.loader import load_config
from hybrid_v2x_rl.config.models import ProjectConfig
from hybrid_v2x_rl.core.errors import HybridV2XError
from hybrid_v2x_rl.core.policy_actions import (
    POLICY_ACTION_ORDER,
    PolicyAction,
    action_resources,
)
from hybrid_v2x_rl.mean_field.action_masks import MaskedActionSpace
from hybrid_v2x_rl.mean_field.deterministic_rollout import (
    run_policy_rollout_with_state,
)
from hybrid_v2x_rl.mean_field.environment_api import FrameObservation
from hybrid_v2x_rl.mean_field.frames import TraceCatalog
from hybrid_v2x_rl.mean_field.normalization import ObservationNormalizer
from hybrid_v2x_rl.mean_field.packet_outcomes import FramePacketOutcomes
from hybrid_v2x_rl.mean_field.policy_interface import (
    OracleChannelTruth,
    PolicyProposal,
    PopulationPolicyFrame,
)
from hybrid_v2x_rl.mean_field.return_boundaries import FrameReturnBoundary

VLC_DIVERSITY_BASELINE_AUDIT_SCHEMA: Final = "hybrid-rf-vlc-rl.vlc-diversity-baseline-audit.v1"
VLC_DIVERSITY_BASELINE_AUDIT_PROGRESS_SCHEMA: Final = (
    "hybrid-rf-vlc-rl.vlc-diversity-baseline-audit-progress.v1"
)

VLC_PARTITION_ORDER: Final = (
    "complete-occlusion",
    "receiver-fov-exclusion",
    "transmitter-beam-coverage",
    "clear-path-decoding",
)
LOCAL_LOAD_REGIMES: Final = (
    "idle",
    "low-at-most-0p5",
    "high-at-most-1p0",
    "oversubscribed",
)

ProgressCallback = Callable[[int, int, str], None]
CheckpointCallback = Callable[[tuple[dict[str, object], ...]], None]


class VlcDiversityBaselineAuditError(HybridV2XError):
    """The VD1 replay, partition, or frozen-source reconciliation failed."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def vlc_failure_partition(result: VLCChannelResult) -> str:
    """Return one exhaustive physical partition using a frozen precedence.

    Complete blockage is first because the configured blockage model removes
    the direct path irrespective of the receiver or beam angles.  Receiver FOV
    is next, followed by transmitter coverage.  The final partition contains
    geometrically available rows whose remaining probability is decoding loss.
    The separate geometry signature retains every co-occurring blocker.
    """

    if not isinstance(result, VLCChannelResult):
        raise VlcDiversityBaselineAuditError("VLC truth is malformed")
    if result.occluded:
        return VLC_PARTITION_ORDER[0]
    if not result.within_field_of_view:
        return VLC_PARTITION_ORDER[1]
    if not result.beam_aimed:
        return VLC_PARTITION_ORDER[2]
    return VLC_PARTITION_ORDER[3]


def vlc_geometry_signature(result: VLCChannelResult) -> str:
    """Match the existing propagation-tail artifact's geometry labels."""

    if not isinstance(result, VLCChannelResult):
        raise VlcDiversityBaselineAuditError("VLC truth is malformed")
    causes: list[str] = []
    if result.occluded:
        causes.append("occluded")
    if not result.within_field_of_view:
        causes.append("outside-fov")
    if not result.beam_aimed:
        causes.append("beam-not-aimed")
    return "available" if not causes else "unavailable:" + "+".join(causes)


def local_load_regime(utilization: float) -> str:
    """Bin pair-local offered load by exact capacity-relevant thresholds."""

    if not math.isfinite(utilization) or utilization < 0.0:
        raise VlcDiversityBaselineAuditError(
            "local RF-pool utilization must be finite and non-negative"
        )
    if math.isclose(utilization, 0.0, rel_tol=0.0, abs_tol=1e-15):
        return LOCAL_LOAD_REGIMES[0]
    if utilization <= 0.5:
        return LOCAL_LOAD_REGIMES[1]
    if utilization <= 1.0:
        return LOCAL_LOAD_REGIMES[2]
    return LOCAL_LOAD_REGIMES[3]


def complementarity_gain(*, rf_risk: float, duplicate_risk: float) -> float:
    """Return ``1 - risk(DUP-n) / risk(RF-n)`` with fail-closed inputs."""

    if (
        not math.isfinite(rf_risk)
        or not math.isfinite(duplicate_risk)
        or not 0.0 < rf_risk <= 1.0
        or not 0.0 <= duplicate_risk <= 1.0
    ):
        raise VlcDiversityBaselineAuditError("complementarity risks are invalid")
    return 1.0 - duplicate_risk / rf_risk


def minimum_perfect_rescues(
    risks: Sequence[float],
    *,
    required_reduction: float,
) -> int | None:
    """Minimum highest-risk rows whose perfect repair supplies a reduction.

    ``None`` means even perfect repair of every eligible row is insufficient.
    This is an optimistic accounting bound, not a claim that a candidate can
    actually remove the complete conditional risk of an eligible row.
    """

    if not math.isfinite(required_reduction) or required_reduction < 0.0:
        raise VlcDiversityBaselineAuditError("required risk reduction is invalid")
    checked: list[float] = []
    for value in risks:
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise VlcDiversityBaselineAuditError("rescue-row risk is invalid")
        checked.append(value)
    if required_reduction <= 1e-15:
        return 0
    cumulative = 0.0
    for index, value in enumerate(sorted(checked, reverse=True), start=1):
        cumulative += value
        if cumulative + 1e-15 >= required_reduction:
            return index
    return None


@dataclass(frozen=True, slots=True, order=True)
class AuditGroupKey:
    actor_control_status: str
    rf_propagation_state: str
    local_load_regime: str
    vlc_failure_partition: str
    vlc_geometric_availability: str

    def as_dict(self) -> dict[str, object]:
        return {
            "actor_control_status": self.actor_control_status,
            "rf_propagation_state": self.rf_propagation_state,
            "local_load_regime": self.local_load_regime,
            "vlc_failure_partition": self.vlc_failure_partition,
            "vlc_geometric_availability": self.vlc_geometric_availability,
        }


@dataclass(slots=True)
class _GroupTally:
    transitions: int = 0
    selected_risk_sum: float = 0.0
    vlc_miss_sum: float = 0.0
    rf_packet_miss_sum: float = 0.0
    rf_weighted_vlc_miss_sum: float = 0.0
    local_utilization_sum: float = 0.0
    max_local_utilization: float = 0.0

    def observe(
        self,
        *,
        selected_risk: float,
        vlc_miss: float,
        rf_packet_miss: float | None,
        local_utilization: float,
    ) -> None:
        self.transitions += 1
        self.selected_risk_sum += selected_risk
        self.vlc_miss_sum += vlc_miss
        if rf_packet_miss is not None:
            self.rf_packet_miss_sum += rf_packet_miss
            self.rf_weighted_vlc_miss_sum += rf_packet_miss * vlc_miss
        self.local_utilization_sum += local_utilization
        self.max_local_utilization = max(self.max_local_utilization, local_utilization)


@dataclass(frozen=True, slots=True)
class _RescueRow:
    risk: float
    occluded: bool
    outside_fov: bool
    beam_not_aimed: bool


@dataclass(slots=True)
class _DensityTally:
    rows: int = 0
    usable_rows: int = 0
    fallback_rows: int = 0
    frames: int = 0
    risk_sum: float = 0.0
    usable_risk_sum: float = 0.0
    usable_vlc_miss_sum: float = 0.0
    usable_rf_packet_miss_sum: float = 0.0
    usable_rf_weighted_vlc_miss_sum: float = 0.0
    action_counts: Counter[str] = field(default_factory=Counter)
    groups: dict[AuditGroupKey, _GroupTally] = field(default_factory=dict)
    rescue_rows: list[_RescueRow] = field(default_factory=list)

    def begin_frame(self) -> None:
        self.frames += 1

    def observe(
        self,
        *,
        usable: bool,
        observed_action: PolicyAction,
        selected_risk: float,
        vlc_result: VLCChannelResult,
        rf_packet_miss: float | None,
        rf_propagation_state: str,
        local_utilization: float,
    ) -> None:
        for name, value in (
            ("selected risk", selected_risk),
            ("VLC miss", vlc_result.total_failure_probability),
            ("local utilization", local_utilization),
        ):
            if (
                not math.isfinite(value)
                or value < 0.0
                or (name != "local utilization" and value > 1.0)
            ):
                raise VlcDiversityBaselineAuditError(f"{name} is invalid")
        if rf_packet_miss is not None and (
            not math.isfinite(rf_packet_miss) or not 0.0 <= rf_packet_miss <= 1.0
        ):
            raise VlcDiversityBaselineAuditError("RF packet miss is invalid")

        self.rows += 1
        self.usable_rows += int(usable)
        self.fallback_rows += int(not usable)
        self.risk_sum += selected_risk
        self.action_counts[observed_action.label] += 1
        if usable:
            self.usable_risk_sum += selected_risk
            self.usable_vlc_miss_sum += vlc_result.total_failure_probability
            if rf_packet_miss is not None:
                self.usable_rf_packet_miss_sum += rf_packet_miss
                self.usable_rf_weighted_vlc_miss_sum += (
                    rf_packet_miss * vlc_result.total_failure_probability
                )
            self.rescue_rows.append(
                _RescueRow(
                    risk=selected_risk,
                    occluded=vlc_result.occluded,
                    outside_fov=not vlc_result.within_field_of_view,
                    beam_not_aimed=not vlc_result.beam_aimed,
                )
            )
        key = AuditGroupKey(
            actor_control_status=("actor-usable" if usable else "contract-fallback"),
            rf_propagation_state=rf_propagation_state,
            local_load_regime=local_load_regime(local_utilization),
            vlc_failure_partition=vlc_failure_partition(vlc_result),
            vlc_geometric_availability=vlc_geometry_signature(vlc_result),
        )
        self.groups.setdefault(key, _GroupTally()).observe(
            selected_risk=selected_risk,
            vlc_miss=vlc_result.total_failure_probability,
            rf_packet_miss=rf_packet_miss,
            local_utilization=local_utilization,
        )

    def as_dict(self, *, density: float) -> dict[str, object]:
        if self.rows <= 0 or self.usable_rows <= 0:
            raise VlcDiversityBaselineAuditError("VD1 density tally is empty")
        if sum(group.transitions for group in self.groups.values()) != self.rows:
            raise VlcDiversityBaselineAuditError("VD1 partition counts do not close")
        group_risk = math.fsum(group.selected_risk_sum for group in self.groups.values())
        if not math.isclose(group_risk, self.risk_sum, rel_tol=1e-12, abs_tol=1e-15):
            raise VlcDiversityBaselineAuditError("VD1 partition risk does not close")

        partition_rows: list[dict[str, object]] = []
        for key, group in sorted(self.groups.items()):
            row = key.as_dict()
            row.update(
                {
                    "transitions": group.transitions,
                    "transition_fraction": group.transitions / self.rows,
                    "selected_risk_sum": group.selected_risk_sum,
                    "mean_selected_risk": (group.selected_risk_sum / group.transitions),
                    "contribution_to_all_row_mean": (group.selected_risk_sum / self.rows),
                    "mean_vlc_miss_probability": (group.vlc_miss_sum / group.transitions),
                    "mean_rf_packet_miss_probability": (
                        group.rf_packet_miss_sum / group.transitions
                        if group.rf_packet_miss_sum
                        else None
                    ),
                    "rf_risk_weighted_vlc_miss_probability": (
                        group.rf_weighted_vlc_miss_sum / group.rf_packet_miss_sum
                        if group.rf_packet_miss_sum
                        else None
                    ),
                    "mean_local_pool_utilization": (
                        group.local_utilization_sum / group.transitions
                    ),
                    "max_local_pool_utilization": group.max_local_utilization,
                }
            )
            partition_rows.append(row)
        partition_rows.sort(
            key=lambda row: (
                -cast(float, row["contribution_to_all_row_mean"]),
                cast(str, row["actor_control_status"]),
                cast(str, row["rf_propagation_state"]),
                cast(str, row["local_load_regime"]),
                cast(str, row["vlc_failure_partition"]),
                cast(str, row["vlc_geometric_availability"]),
            )
        )
        return {
            "density_vehicles_per_lane_km": density,
            "frames": self.frames,
            "rows": self.rows,
            "usable_rows": self.usable_rows,
            "fallback_rows": self.fallback_rows,
            "action_counts": dict(sorted(self.action_counts.items())),
            "all_rows_mean_conditional_miss_risk": self.risk_sum / self.rows,
            "usable_rows_mean_conditional_miss_risk": (self.usable_risk_sum / self.usable_rows),
            "usable_rows_mean_vlc_miss_probability": (self.usable_vlc_miss_sum / self.usable_rows),
            "usable_rows_mean_rf_packet_miss_probability": (
                self.usable_rf_packet_miss_sum / self.usable_rows
                if self.usable_rf_packet_miss_sum
                else None
            ),
            "usable_rows_rf_risk_weighted_vlc_miss_probability": (
                self.usable_rf_weighted_vlc_miss_sum / self.usable_rf_packet_miss_sum
                if self.usable_rf_packet_miss_sum
                else None
            ),
            "partitions": partition_rows,
        }


@dataclass(slots=True)
class _DiagnosticFixedPolicy:
    action: PolicyAction
    _truth: OracleChannelTruth | None = None
    _frame_identity: tuple[str, int] | None = None

    @property
    def name(self) -> str:
        return f"vd1-diagnostic-fixed-{self.action.label}"

    @property
    def requires_oracle_truth(self) -> bool:
        return True

    def select_actions(
        self,
        decision: PopulationPolicyFrame,
        *,
        channel_truth: OracleChannelTruth | None,
    ) -> tuple[PolicyProposal, ...]:
        if channel_truth is None or set(channel_truth) != set(decision.frame.active_pair_ids):
            raise VlcDiversityBaselineAuditError(
                "VD1 diagnostic truth is absent or not pair aligned"
            )
        self._truth = channel_truth
        self._frame_identity = (decision.frame.trace_id, decision.frame.index)
        return tuple(self.action if row.usable else None for row in decision.actor_frame.rows)

    def consume_truth(self, decision: PopulationPolicyFrame) -> OracleChannelTruth:
        expected = (decision.frame.trace_id, decision.frame.index)
        if self._truth is None or self._frame_identity != expected:
            raise VlcDiversityBaselineAuditError(
                "VD1 observer did not receive truth from the same frame"
            )
        truth = self._truth
        self._truth = None
        self._frame_identity = None
        return truth


@dataclass(slots=True)
class _AuditObserver:
    policy: _DiagnosticFixedPolicy
    tallies: dict[float, _DensityTally]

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
        truth = self.policy.consume_truth(decision)
        density = float(decision.frame.source.density)
        try:
            tally = self.tallies[density]
        except KeyError as error:
            raise VlcDiversityBaselineAuditError("VD1 observed an undeclared density") from error
        tally.begin_frame()
        if outcomes.pair_ids != decision.frame.active_pair_ids or len(actions) != len(
            outcomes.pair_outcomes
        ):
            raise VlcDiversityBaselineAuditError("VD1 completed rows are not aligned")

        for actor_row, action, outcome in zip(
            decision.actor_frame.rows,
            actions,
            outcomes.pair_outcomes,
            strict=True,
        ):
            if actor_row.usable and action is not self.policy.action:
                raise VlcDiversityBaselineAuditError("VD1 usable row differs from its fixed action")
            if not actor_row.usable and action is not PolicyAction.DUP_4:
                raise VlcDiversityBaselineAuditError(
                    "VD1 unusable row differs from contract fallback"
                )
            pair_truth = truth[actor_row.pair_id]
            response = outcomes.local_rf_physics.responses.response_for(actor_row.pair_id)
            tally.observe(
                usable=actor_row.usable,
                observed_action=action,
                selected_risk=outcome.conditional_miss_probability,
                vlc_result=pair_truth.vlc_result,
                rf_packet_miss=outcome.rf_packet_miss_probability,
                rf_propagation_state=(pair_truth.rf_propagation.propagation_state.value),
                local_utilization=response.pool_utilization,
            )


def _artifact_payload(
    declaration: VlcDiversityFrontierDeclaration,
    reference_id: str,
) -> Mapping[str, object]:
    matches = tuple(
        reference for reference in declaration.artifacts if reference.reference_id == reference_id
    )
    if len(matches) != 1:
        raise VlcDiversityBaselineAuditError(f"VD1 source artifact {reference_id!r} is not unique")
    try:
        value = json.loads(matches[0].path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise VlcDiversityBaselineAuditError(
            "VD1 source artifact cannot be loaded", artifact_path=matches[0].path
        ) from error
    if not isinstance(value, Mapping):
        raise VlcDiversityBaselineAuditError("VD1 source artifact is not an object")
    return cast(Mapping[str, object], value)


def _validation_windows(
    declaration: VlcDiversityFrontierDeclaration,
) -> tuple[EvaluationWindow, ...]:
    payload = _artifact_payload(declaration, "state-regime-validation-windows")
    raw = payload.get("sampled_windows")
    if not isinstance(raw, list):
        raise VlcDiversityBaselineAuditError("VD1 validation windows are absent")
    windows: list[EvaluationWindow] = []
    for row in raw:
        if not isinstance(row, Mapping) or row.get("split") != "validation":
            continue
        windows.append(
            EvaluationWindow(
                trace_id=cast(str, row["trace_id"]),
                density=float(cast(float, row["density_vehicles_per_lane_km"])),
                start_frame_index=int(cast(int, row["start_frame_index"])),
                frames=int(cast(int, row["frames"])),
            )
        )
    result = tuple(windows)
    if (
        len(result) != declaration.validation_windows.expected_windows
        or any(
            window.frames != declaration.validation_windows.frames_per_window for window in result
        )
        or Counter(window.density for window in result)
        != Counter(
            {
                density: declaration.validation_windows.windows_per_density
                for density in declaration.densities
            }
        )
    ):
        raise VlcDiversityBaselineAuditError("VD1 validation-window contract has drifted")
    return result


def _config(
    declaration: VlcDiversityFrontierDeclaration,
    *,
    project_root: Path,
) -> ProjectConfig:
    config = load_config(
        tuple(reference.path for reference in declaration.config_layers),
        project_root=project_root,
    )
    action_space = MaskedActionSpace.from_config(config.environment, config.rf, config.vlc)
    if (
        config_hash(config) != declaration.baseline_config_hash
        or action_space.mask.allowed_names != POLICY_ACTION_ORDER
        or action_space.fallback_action is not PolicyAction.DUP_4
        or config.rf.full_carrier_resources != 4
    ):
        raise VlcDiversityBaselineAuditError("VD1 effective baseline configuration has drifted")
    return config


def structural_vlc_diversity_baseline_audit(
    declaration: VlcDiversityFrontierDeclaration,
    *,
    project_root: str | Path,
    trace_root: str | Path | None = None,
) -> dict[str, object]:
    """Validate VD1 wiring while evaluating zero channel frames."""

    root = Path(project_root).expanduser().resolve(strict=False)
    structural_vlc_diversity_dry_run(declaration, project_root=root)
    config = _config(declaration, project_root=root)
    windows = _validation_windows(declaration)
    resolved_trace_root = (
        config.paths.trace_root
        if trace_root is None
        else Path(trace_root).expanduser().resolve(strict=False)
    )
    trace_ids = tuple(dict.fromkeys(window.trace_id for window in windows))
    traces_available = all((resolved_trace_root / trace_id).is_dir() for trace_id in trace_ids)
    return {
        "declaration_sha256": declaration.sha256,
        "config_hash": config_hash(config),
        "policy_environment_scope_hash": scope_hash(config, "policy_environment"),
        "validation_windows": len(windows),
        "validation_frames_per_action": sum(window.frames for window in windows),
        "canonical_actions": list(POLICY_ACTION_ORDER),
        "expected_action_cells": len(POLICY_ACTION_ORDER),
        "trace_root": str(resolved_trace_root),
        "required_trace_ids": list(trace_ids),
        "required_traces_available": traces_available,
        "channel_frames_evaluated": 0,
        "actor_used": False,
        "training_performed": False,
        "test_split_opened": False,
    }


def _source_ab_rows(
    declaration: VlcDiversityFrontierDeclaration,
) -> dict[tuple[str, float], Mapping[str, object]]:
    payload = _artifact_payload(declaration, "global-local-accounting-ab")
    raw_cells = payload.get("cells")
    if not isinstance(raw_cells, list):
        raise VlcDiversityBaselineAuditError("A/B source cells are absent")
    selected: dict[tuple[str, float], Mapping[str, object]] = {}
    for raw_cell in raw_cells:
        if not isinstance(raw_cell, Mapping) or raw_cell.get("profile_id") != (
            "10ms-qpsk2ms-4x-wide-rx2mrc-nominal"
        ):
            continue
        action = cast(str, raw_cell.get("action_name"))
        densities = raw_cell.get("densities")
        if not isinstance(densities, list):
            raise VlcDiversityBaselineAuditError("A/B density rows are absent")
        for row in densities:
            if not isinstance(row, Mapping):
                raise VlcDiversityBaselineAuditError("A/B density row is malformed")
            density = float(cast(float, row["density_vehicles_per_lane_km"]))
            selected[(action, density)] = cast(Mapping[str, object], row)
    expected = {
        (action, density) for action in POLICY_ACTION_ORDER for density in declaration.densities
    }
    if set(selected) != expected:
        raise VlcDiversityBaselineAuditError("10-ms A/B source grid is incomplete")
    return selected


def _reconcile_ab_density(
    row: dict[str, object],
    source: Mapping[str, object],
) -> None:
    all_rows = source.get("all_rows")
    usable = source.get("usable_rows_only")
    if not isinstance(all_rows, Mapping) or not isinstance(usable, Mapping):
        raise VlcDiversityBaselineAuditError("A/B source risk rows are malformed")
    comparisons = (
        (
            "all_rows_mean_conditional_miss_risk",
            all_rows.get("pair_local_mean_conditional_miss_risk"),
        ),
        (
            "usable_rows_mean_conditional_miss_risk",
            usable.get("pair_local_mean_conditional_miss_risk"),
        ),
    )
    differences: dict[str, float] = {}
    for key, source_value in comparisons:
        measured = float(cast(float, row[key]))
        expected = float(cast(float, source_value))
        difference = measured - expected
        if not math.isclose(measured, expected, rel_tol=1e-12, abs_tol=1e-15):
            raise VlcDiversityBaselineAuditError(
                "VD1 does not reproduce the frozen 10-ms A/B source",
                context={"metric": key, "measured": measured, "source": expected},
            )
        differences[key] = difference
    for key in ("rows", "usable_rows", "fallback_rows"):
        if int(cast(int, row[key])) != int(cast(int, source[key])):
            raise VlcDiversityBaselineAuditError(
                "VD1 row count does not reproduce the frozen 10-ms A/B source"
            )
    if row["action_counts"] != source.get("action_counts"):
        raise VlcDiversityBaselineAuditError(
            "VD1 action counts do not reproduce the frozen 10-ms A/B source"
        )
    row["source_ab_reconciliation"] = {
        "passed": True,
        "risk_differences": differences,
    }


def _mechanism_predicates() -> tuple[tuple[str, str, Callable[[_RescueRow], bool]], ...]:
    return (
        (
            "A-optical-coding-duration",
            "clear geometry; only decoding loss is assigned to Stage A",
            lambda row: not row.occluded and not row.outside_fov and not row.beam_not_aimed,
        ),
        (
            "B-angular-receiver-diversity-isolated",
            "outside FOV with no simultaneous occlusion or beam-coverage failure",
            lambda row: not row.occluded and row.outside_fov and not row.beam_not_aimed,
        ),
        (
            "C-spatial-receiver-diversity-isolated",
            "occlusion with no simultaneous FOV or beam-coverage failure",
            lambda row: row.occluded and not row.outside_fov and not row.beam_not_aimed,
        ),
        (
            "D-transmitter-coverage-isolated",
            "beam not aimed with no simultaneous occlusion or FOV failure",
            lambda row: not row.occluded and not row.outside_fov and row.beam_not_aimed,
        ),
        (
            "E-perfect-combined-row-rescue-bound",
            "optimistic bound allowing every row to be repaired perfectly",
            lambda row: True,
        ),
    )


def _rescue_bounds(
    tally: _DensityTally,
    *,
    density: float,
    action: PolicyAction,
    miss_budget: float,
) -> list[dict[str, object]]:
    target_sum = miss_budget * tally.usable_rows
    required = max(0.0, tally.usable_risk_sum - target_sum)
    rows: list[dict[str, object]] = []
    for mechanism, rule, predicate in _mechanism_predicates():
        eligible = [row.risk for row in tally.rescue_rows if predicate(row)]
        removable = math.fsum(eligible)
        minimum = minimum_perfect_rescues(eligible, required_reduction=required)
        best_residual = max(0.0, tally.usable_risk_sum - removable)
        rows.append(
            {
                "fixed_action": action.label,
                "density_vehicles_per_lane_km": density,
                "candidate_mechanism": mechanism,
                "eligibility_rule": rule,
                "usable_rows": tally.usable_rows,
                "current_risk_sum": tally.usable_risk_sum,
                "target_risk_sum": target_sum,
                "required_risk_reduction": required,
                "eligible_rows": len(eligible),
                "eligible_risk_sum": removable,
                "minimum_perfectly_rescued_rows": minimum,
                "minimum_fraction_of_eligible_rows": (
                    minimum / len(eligible)
                    if minimum is not None and eligible
                    else (0.0 if minimum == 0 else None)
                ),
                "best_case_residual_mean_if_every_eligible_row_is_perfectly_repaired": (
                    best_residual / tally.usable_rows
                ),
                "target_attainable_under_perfect_rescue_bound": minimum is not None,
            }
        )
    return rows


def _execute_cell(
    declaration: VlcDiversityFrontierDeclaration,
    *,
    config: ProjectConfig,
    catalog: TraceCatalog,
    windows: tuple[EvaluationWindow, ...],
    action: PolicyAction,
    source_ab: dict[tuple[str, float], Mapping[str, object]],
) -> dict[str, object]:
    tallies = {density: _DensityTally() for density in declaration.densities}
    for window in windows:
        policy = _DiagnosticFixedPolicy(action)
        observer = _AuditObserver(policy=policy, tallies=tallies)
        normalization = ObservationNormalizer.from_config(config).freeze()
        result = run_policy_rollout_with_state(
            config,
            catalog.source(window.trace_id),
            policy=policy,
            environment_seed=declaration.environment_seed,
            policy_seed=0,
            start_frame_index=window.start_frame_index,
            max_frames=window.frames,
            normalization_state=normalization,
            frame_observer=observer,
            oracle_controls_unusable_rows=False,
        )
        if result.normalization_state != normalization:
            raise VlcDiversityBaselineAuditError("VD1 frozen normalization changed during replay")

    density_rows: list[dict[str, object]] = []
    rescue_rows: list[dict[str, object]] = []
    for density in declaration.densities:
        tally = tallies[density]
        row = tally.as_dict(density=density)
        _reconcile_ab_density(row, source_ab[(action.label, density)])
        density_rows.append(row)
        if action_resources(action).duplicates:
            rescue_rows.extend(
                _rescue_bounds(
                    tally,
                    density=density,
                    action=action,
                    miss_budget=declaration.miss_budget,
                )
            )
    return {
        "cell_id": f"10ms-vd1__{action.label}",
        "action_index": int(action),
        "action_name": action.label,
        "resource_spec": action_resources(action).as_dict(),
        "densities": density_rows,
        "perfect_rescue_bounds": rescue_rows,
    }


def _density_row(cell: Mapping[str, object], density: float) -> Mapping[str, object]:
    rows = cell.get("densities")
    if not isinstance(rows, list):
        raise VlcDiversityBaselineAuditError("VD1 cell density rows are absent")
    matches = tuple(
        cast(Mapping[str, object], row)
        for row in rows
        if isinstance(row, Mapping)
        and float(cast(float, row.get("density_vehicles_per_lane_km"))) == density
    )
    if len(matches) != 1:
        raise VlcDiversityBaselineAuditError("VD1 density row is not unique")
    return matches[0]


def _complementarity_rows(
    declaration: VlcDiversityFrontierDeclaration,
    cells: tuple[dict[str, object], ...],
) -> list[dict[str, object]]:
    by_action = {cast(str, cell["action_name"]): cell for cell in cells}
    rows: list[dict[str, object]] = []
    for attempts in range(1, 5):
        rf_action = f"RF-{attempts}"
        duplicate_action = f"DUP-{attempts}"
        for density in declaration.densities:
            rf = _density_row(by_action[rf_action], density)
            duplicate = _density_row(by_action[duplicate_action], density)
            rf_risk = float(cast(float, rf["usable_rows_mean_conditional_miss_risk"]))
            duplicate_risk = float(cast(float, duplicate["usable_rows_mean_conditional_miss_risk"]))
            paired_rf = float(cast(float, duplicate["usable_rows_mean_rf_packet_miss_probability"]))
            weighted_vlc = float(
                cast(
                    float,
                    duplicate["usable_rows_rf_risk_weighted_vlc_miss_probability"],
                )
            )
            if not math.isclose(rf_risk, paired_rf, rel_tol=1e-12, abs_tol=1e-15):
                raise VlcDiversityBaselineAuditError(
                    "RF-n and DUP-n do not preserve matched RF packet risk"
                )
            gain = complementarity_gain(rf_risk=rf_risk, duplicate_risk=duplicate_risk)
            if not math.isclose(gain, 1.0 - weighted_vlc, rel_tol=1e-12, abs_tol=1e-15):
                raise VlcDiversityBaselineAuditError(
                    "VD1 complementarity does not equal the RF-risk-weighted VLC rescue"
                )
            rows.append(
                {
                    "reserved_rf_attempts": attempts,
                    "density_vehicles_per_lane_km": density,
                    "rf_action": rf_action,
                    "duplicate_action": duplicate_action,
                    "rf_mean_conditional_miss_risk": rf_risk,
                    "duplicate_mean_conditional_miss_risk": duplicate_risk,
                    "rf_risk_weighted_vlc_miss_probability": weighted_vlc,
                    "complementarity_gain": gain,
                    "identity_check_gain_equals_one_minus_weighted_vlc_miss": True,
                }
            )
    return rows


def _tail_source_counts(
    declaration: VlcDiversityFrontierDeclaration,
) -> dict[tuple[float, str, str, str], int]:
    payload = _artifact_payload(declaration, "propagation-tail-decomposition")
    raw_rows = payload.get("rows")
    if not isinstance(raw_rows, list):
        raise VlcDiversityBaselineAuditError("propagation-tail rows are absent")
    counts: Counter[tuple[float, str, str, str]] = Counter()
    selected_densities = set(declaration.densities) & {20.0, 30.0}
    for raw in raw_rows:
        if (
            not isinstance(raw, Mapping)
            or raw.get("optical_configuration_name") != "wide-60deg"
            or float(cast(float, raw.get("density_vehicles_per_lane_km", -1.0)))
            not in selected_densities
        ):
            continue
        density = float(cast(float, raw["density_vehicles_per_lane_km"]))
        groups = raw.get("groups_by_risk_contribution")
        if not isinstance(groups, list):
            raise VlcDiversityBaselineAuditError("propagation-tail groups are absent")
        for group in groups:
            if not isinstance(group, Mapping):
                raise VlcDiversityBaselineAuditError("propagation-tail group is malformed")
            counts[
                (
                    density,
                    cast(str, group["actor_control_status"]),
                    cast(str, group["rf_propagation_state"]),
                    cast(str, group["vlc_geometric_availability"]),
                )
            ] += int(cast(int, group["transitions"]))
    if not counts:
        raise VlcDiversityBaselineAuditError("propagation-tail source slice is empty")
    return dict(counts)


def _tail_reconciliation(
    declaration: VlcDiversityFrontierDeclaration,
    cells: tuple[dict[str, object], ...],
) -> dict[str, object]:
    duplicate_four = next(cell for cell in cells if cell["action_name"] == PolicyAction.DUP_4.label)
    observed: Counter[tuple[float, str, str, str]] = Counter()
    for density in (20.0, 30.0):
        row = _density_row(duplicate_four, density)
        partitions = row.get("partitions")
        if not isinstance(partitions, list):
            raise VlcDiversityBaselineAuditError("VD1 partition rows are absent")
        for group in partitions:
            if not isinstance(group, Mapping):
                raise VlcDiversityBaselineAuditError("VD1 partition row is malformed")
            observed[
                (
                    density,
                    cast(str, group["actor_control_status"]),
                    cast(str, group["rf_propagation_state"]),
                    cast(str, group["vlc_geometric_availability"]),
                )
            ] += int(cast(int, group["transitions"]))
    source = _tail_source_counts(declaration)
    if dict(observed) != source:
        missing = sorted(set(source.items()) - set(observed.items()))
        unexpected = sorted(set(observed.items()) - set(source.items()))
        raise VlcDiversityBaselineAuditError(
            "VD1 channel strata do not reproduce the propagation-tail source",
            context={"missing": missing[:10], "unexpected": unexpected[:10]},
        )
    return {
        "passed": True,
        "comparison": (
            "DUP-4 channel-stratum transition counts, aggregated over the source "
            "tail oracle's lower-bound action and VD1 local-load partitions"
        ),
        "dimensions": [
            "density_vehicles_per_lane_km",
            "actor_control_status",
            "rf_propagation_state",
            "vlc_geometric_availability",
        ],
        "densities_vehicles_per_lane_km": [20.0, 30.0],
        "matched_strata": len(source),
        "matched_transitions": sum(source.values()),
        "risk_totals_not_compared_reason": (
            "the frozen tail source uses the hardware-primary RF receiver while "
            "VD1 uses the frozen independent-ideal receiver; channel-stratum "
            "counts are receiver-invariant but RF risk magnitudes are not"
        ),
    }


def _joint_baseline_deficits(
    declaration: VlcDiversityFrontierDeclaration,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for density, risk in zip(declaration.densities, declaration.baseline_joint_risks, strict=True):
        rows.append(
            {
                "density_vehicles_per_lane_km": density,
                "source_mean_conditional_miss_risk": risk,
                "miss_budget": declaration.miss_budget,
                "budget_multiple": risk / declaration.miss_budget,
                "mean_risk_reduction_required": max(0.0, risk - declaration.miss_budget),
                "meets_budget": risk <= declaration.miss_budget,
                "row_level_rescue_count_available": False,
                "reason": (
                    "the frozen exploratory joint artifact persists aggregate "
                    "risk, not the per-row joint assignment"
                ),
            }
        )
    return rows


def _validate_completed_cells(
    cells: tuple[dict[str, object], ...],
    *,
    require_complete: bool,
) -> None:
    expected = tuple(f"10ms-vd1__{action}" for action in POLICY_ACTION_ORDER)
    actual = tuple(cell.get("cell_id") for cell in cells)
    if actual != expected[: len(actual)] or len(actual) > len(expected):
        raise VlcDiversityBaselineAuditError(
            "VD1 completed cells are not an ordered canonical prefix"
        )
    if require_complete and len(actual) != len(expected):
        raise VlcDiversityBaselineAuditError("VD1 execution is incomplete")


def execute_vlc_diversity_baseline_audit(
    declaration: VlcDiversityFrontierDeclaration,
    *,
    project_root: str | Path,
    trace_root: str | Path | None = None,
    completed_cells: tuple[dict[str, object], ...] = (),
    progress: ProgressCallback | None = None,
    checkpoint: CheckpointCallback | None = None,
) -> dict[str, object]:
    """Execute or resume the nine-cell VD1 validation replay."""

    _validate_completed_cells(completed_cells, require_complete=False)
    root = Path(project_root).expanduser().resolve(strict=False)
    structural_vlc_diversity_dry_run(declaration, project_root=root)
    config = _config(declaration, project_root=root)
    windows = _validation_windows(declaration)
    resolved_trace_root = (
        config.paths.trace_root
        if trace_root is None
        else Path(trace_root).expanduser().resolve(strict=False)
    )
    catalog = TraceCatalog.from_splits(resolved_trace_root, config.environment.splits)
    validation_ids = {source.trace_id for source in catalog.for_split("validation")}
    missing = tuple(window.trace_id for window in windows if window.trace_id not in validation_ids)
    if missing:
        raise VlcDiversityBaselineAuditError(
            "VD1 validation trace is absent", context={"trace_ids": missing}
        )
    source_ab = _source_ab_rows(declaration)
    cells = list(completed_cells)
    for index, action in enumerate(tuple(PolicyAction)[len(cells) :], start=len(cells) + 1):
        if progress is not None:
            progress(index, len(PolicyAction), action.label)
        cells.append(
            _execute_cell(
                declaration,
                config=config,
                catalog=catalog,
                windows=windows,
                action=action,
                source_ab=source_ab,
            )
        )
        if checkpoint is not None:
            checkpoint(tuple(cells))
    completed = tuple(cells)
    _validate_completed_cells(completed, require_complete=True)
    complementarity = _complementarity_rows(declaration, completed)
    return {
        "schema": VLC_DIVERSITY_BASELINE_AUDIT_SCHEMA,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "declaration": {
            "path": str(declaration.path.relative_to(root)),
            "sha256": declaration.sha256,
        },
        "objective": {
            "payload_bytes": declaration.payload_bytes,
            "deadline_s": declaration.deadline_s,
            "miss_budget": declaration.miss_budget,
            "reliability_definition": (
                "mean conditional end-to-end packet deadline-miss probability"
            ),
        },
        "effective_baseline": {
            "config_hash": config_hash(config),
            "policy_environment_scope_hash": scope_hash(config, "policy_environment"),
            "environment_seed": declaration.environment_seed,
            "contention_model": "pair-local-200m",
            "half_duplex_model": "endpoint-specific",
            "fallback_action": PolicyAction.DUP_4.label,
            "local_load_regimes": {
                "idle": "utilization = 0",
                "low-at-most-0p5": "0 < utilization <= 0.5",
                "high-at-most-1p0": "0.5 < utilization <= 1.0",
                "oversubscribed": "utilization > 1.0",
            },
            "vlc_partition_precedence": list(VLC_PARTITION_ORDER),
        },
        "matched_controls": {
            "validation_windows": [window.as_dict() for window in windows],
            "trace_artifact_ids": sorted({window.trace_id for window in windows}),
            "fixed_action_selection_uses_channel_truth": False,
            "oracle_channel_truth_used_for_diagnostic_labels_only": True,
        },
        "actor_used": False,
        "checkpoint_used": False,
        "training_run_performed": False,
        "test_split_opened": False,
        "cells": list(completed),
        "complementarity_by_retry_and_density": complementarity,
        "source_reconciliation": {
            "global_local_ab_all_27_density_action_rows_passed": True,
            "propagation_tail": _tail_reconciliation(declaration, completed),
        },
        "source_nominal_joint_baseline": {
            "interpretation": (
                "aggregate source comparison only; fixed-action perfect-rescue "
                "bounds must not be relabeled as joint-oracle row counts"
            ),
            "densities": _joint_baseline_deficits(declaration),
        },
        "decision": {
            "vd1_reconciliation_gate_passed": True,
            "new_physical_candidate_evaluated": False,
            "physical_candidate_execution_authorized": False,
            "training_authorized": False,
            "next_task": "VD2 VLC diversity contract",
            "claim_boundary": (
                "validation-only conditional synthetic diagnosis; perfect-rescue "
                "counts are optimistic accounting bounds, not physical feasibility"
            ),
        },
    }


def _atomic_json_write(path: Path, payload: Mapping[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return path


def write_vlc_diversity_baseline_audit(
    path: str | Path,
    payload: Mapping[str, object],
) -> Path:
    if payload.get("schema") != VLC_DIVERSITY_BASELINE_AUDIT_SCHEMA:
        raise VlcDiversityBaselineAuditError("VD1 result schema is invalid")
    return _atomic_json_write(Path(path), payload)


def write_vlc_diversity_baseline_audit_progress(
    path: str | Path,
    *,
    declaration: VlcDiversityFrontierDeclaration,
    cells: tuple[dict[str, object], ...],
) -> Path:
    _validate_completed_cells(cells, require_complete=False)
    return _atomic_json_write(
        Path(path),
        {
            "schema": VLC_DIVERSITY_BASELINE_AUDIT_PROGRESS_SCHEMA,
            "declaration_sha256": declaration.sha256,
            "training_run_performed": False,
            "test_split_opened": False,
            "completed_cells": list(cells),
        },
    )


def load_vlc_diversity_baseline_audit_progress(
    path: str | Path,
    *,
    declaration: VlcDiversityFrontierDeclaration,
) -> tuple[dict[str, object], ...]:
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise VlcDiversityBaselineAuditError(
            "VD1 progress cannot be loaded", artifact_path=source
        ) from error
    if (
        not isinstance(payload, Mapping)
        or payload.get("schema") != VLC_DIVERSITY_BASELINE_AUDIT_PROGRESS_SCHEMA
        or payload.get("declaration_sha256") != declaration.sha256
        or payload.get("training_run_performed") is not False
        or payload.get("test_split_opened") is not False
        or not isinstance(payload.get("completed_cells"), list)
    ):
        raise VlcDiversityBaselineAuditError("VD1 progress metadata is invalid")
    cells = tuple(
        cast(dict[str, object], cell)
        for cell in cast(list[object], payload["completed_cells"])
        if isinstance(cell, dict)
    )
    if len(cells) != len(cast(list[object], payload["completed_cells"])):
        raise VlcDiversityBaselineAuditError("VD1 progress cells are malformed")
    _validate_completed_cells(cells, require_complete=False)
    return cells


def load_default_vlc_diversity_declaration(
    *, project_root: str | Path
) -> VlcDiversityFrontierDeclaration:
    """Small convenience entry point for the VD1 command."""

    return load_vlc_diversity_frontier_declaration(
        "configs/evaluation/vlc_diversity_frontier.yaml",
        project_root=project_root,
        verify_evidence=True,
    )


__all__ = [
    "LOCAL_LOAD_REGIMES",
    "VLC_DIVERSITY_BASELINE_AUDIT_PROGRESS_SCHEMA",
    "VLC_DIVERSITY_BASELINE_AUDIT_SCHEMA",
    "VLC_PARTITION_ORDER",
    "VlcDiversityBaselineAuditError",
    "complementarity_gain",
    "execute_vlc_diversity_baseline_audit",
    "load_default_vlc_diversity_declaration",
    "load_vlc_diversity_baseline_audit_progress",
    "local_load_regime",
    "minimum_perfect_rescues",
    "structural_vlc_diversity_baseline_audit",
    "vlc_failure_partition",
    "vlc_geometry_signature",
    "write_vlc_diversity_baseline_audit",
    "write_vlc_diversity_baseline_audit_progress",
]
