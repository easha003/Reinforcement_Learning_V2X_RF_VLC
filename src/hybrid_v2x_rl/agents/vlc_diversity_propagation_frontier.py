"""VD4 staged propagation/availability screen for VLC diversity.

Seven unique physical cells are replayed in the frozen order.  Control aliases
do not rerun frames, the independent profile is derived only as a labeled
non-realizable marginal bound, and D1 remains blocked.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, cast

from hybrid_v2x_rl.agents.receive_diversity_execution import (
    propagation_only_action_risk,
)
from hybrid_v2x_rl.agents.regime_evaluation import EvaluationWindow
from hybrid_v2x_rl.agents.vlc_diversity_baseline_audit import (
    _config,
    _validation_windows,
)
from hybrid_v2x_rl.agents.vlc_diversity_contract import (
    VlcDiversityPhysicalContract,
)
from hybrid_v2x_rl.agents.vlc_diversity_frontier import (
    VlcDiversityFrontierDeclaration,
)
from hybrid_v2x_rl.config.hashing import config_hash, scope_hash
from hybrid_v2x_rl.config.models import ProjectConfig
from hybrid_v2x_rl.core.errors import HybridV2XError
from hybrid_v2x_rl.core.policy_actions import PolicyAction, action_resources
from hybrid_v2x_rl.mean_field.deterministic_rollout import (
    run_policy_rollout_with_state,
)
from hybrid_v2x_rl.mean_field.frames import TraceCatalog
from hybrid_v2x_rl.mean_field.normalization import ObservationNormalizer
from hybrid_v2x_rl.mean_field.policy_interface import (
    OracleChannelTruth,
    PolicyProposal,
    PopulationPolicyFrame,
)

VLC_DIVERSITY_PROPAGATION_FRONTIER_SCHEMA: Final = (
    "hybrid-rf-vlc-rl.vlc-diversity-propagation-frontier.v1"
)
VLC_DIVERSITY_PROPAGATION_PROGRESS_SCHEMA: Final = (
    "hybrid-rf-vlc-rl.vlc-diversity-propagation-progress.v1"
)

_PHYSICAL_CELLS: Final = (
    ("A0-direct-2p4ms-control", "B0-single-wide-60deg-control"),
    ("A1-direct-4p8ms-coded", "B0-single-wide-60deg-control"),
    ("A2-direct-7p2ms-coded", "B0-single-wide-60deg-control"),
    ("A3-direct-9p6ms-coded", "B0-single-wide-60deg-control"),
    ("A0-direct-2p4ms-control", "B1-predeclared-narrow-FOV-receiver-bank"),
    ("A0-direct-2p4ms-control", "C1-two-placement-shared-blockage"),
    (
        "A0-direct-2p4ms-control",
        "C2-two-placement-partially-correlated-blockage",
    ),
)

ProgressCallback = Callable[[int, int, str], None]
CheckpointCallback = Callable[[tuple[dict[str, object], ...]], None]


class VlcDiversityPropagationError(HybridV2XError):
    """The VD4 screen or its frozen inputs are inconsistent."""


def _cell_id(timing_profile_id: str, receiver_profile_id: str) -> str:
    return f"{timing_profile_id}__{receiver_profile_id}"


def _physical_cell_ids() -> tuple[str, ...]:
    return tuple(_cell_id(*row) for row in _PHYSICAL_CELLS)


@dataclass(slots=True)
class _DensityTally:
    frames: int = 0
    rows: int = 0
    usable_rows: int = 0
    fallback_rows: int = 0
    vlc_risk_sum: float = 0.0
    geometric_outages: int = 0
    clear_rows: int = 0
    clear_risk_sum: float = 0.0
    beam_failure_rows: int = 0
    fov_failure_rows: int = 0
    occlusion_rows: int = 0
    oracle_risk_sum: float = 0.0
    oracle_cost_sum: float = 0.0
    rf4_risk_sum: float = 0.0
    rf4_weighted_vlc_sum: float = 0.0
    oracle_actions: Counter[str] = field(default_factory=Counter)
    fixed_action_risk_sums: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    branch_rows: Counter[str] = field(default_factory=Counter)
    branch_occluded: Counter[str] = field(default_factory=Counter)
    branch_unblocked_risk_sums: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    branch_unblocked_rows: Counter[str] = field(default_factory=Counter)
    independent_rows: list[tuple[bool, str, float]] = field(default_factory=list)

    def begin_frame(self) -> None:
        self.frames += 1

    def as_dict(self, *, density: float, miss_budget: float) -> dict[str, object]:
        if self.rows <= 0 or self.usable_rows + self.fallback_rows != self.rows:
            raise VlcDiversityPropagationError("VD4 density tally is empty or inconsistent")
        branch_rows: list[dict[str, object]] = []
        for branch_id in sorted(self.branch_rows):
            count = self.branch_rows[branch_id]
            unblocked = self.branch_unblocked_rows[branch_id]
            branch_rows.append(
                {
                    "branch_id": branch_id,
                    "rows": count,
                    "occluded_rows": self.branch_occluded[branch_id],
                    "occlusion_fraction": self.branch_occluded[branch_id] / count,
                    "unblocked_rows": unblocked,
                    "mean_unblocked_conditional_miss_probability": (
                        self.branch_unblocked_risk_sums[branch_id] / unblocked
                        if unblocked
                        else None
                    ),
                }
            )
        mean = self.oracle_risk_sum / self.rows
        return {
            "density_vehicles_per_lane_km": density,
            "frames": self.frames,
            "rows": self.rows,
            "usable_rows": self.usable_rows,
            "fallback_rows": self.fallback_rows,
            "mean_standalone_vlc_conditional_miss_probability": (self.vlc_risk_sum / self.rows),
            "vlc_geometric_outage_fraction": self.geometric_outages / self.rows,
            "vlc_clear_geometry_rows": self.clear_rows,
            "mean_clear_geometry_vlc_miss_probability": (
                self.clear_risk_sum / self.clear_rows if self.clear_rows else None
            ),
            "aggregate_failure_category_counts": {
                "complete_occlusion": self.occlusion_rows,
                "receiver_fov": self.fov_failure_rows,
                "transmitter_beam": self.beam_failure_rows,
                "clear_geometry": self.clear_rows,
            },
            "rf4_risk_weighted_vlc_miss_probability": (
                self.rf4_weighted_vlc_sum / self.rf4_risk_sum if self.rf4_risk_sum else None
            ),
            "mean_hybrid_propagation_only_lower_bound": mean,
            "miss_budget": miss_budget,
            "budget_multiple": mean / miss_budget,
            "propagation_gate_passed": mean <= miss_budget,
            "mean_selected_normalized_activation_cost": self.oracle_cost_sum / self.rows,
            "oracle_action_counts": dict(sorted(self.oracle_actions.items())),
            "fixed_action_mean_propagation_risk": {
                action.label: self.fixed_action_risk_sums[action.label] / self.rows
                for action in PolicyAction
            },
            "receiver_branches": branch_rows,
        }


@dataclass(slots=True)
class _ScreenPolicy:
    densities: tuple[float, ...]
    tallies: dict[float, _DensityTally]
    collect_independent_bound_inputs: bool = False
    name: str = "vd4-propagation-lower-bound-oracle"
    requires_oracle_truth: bool = True

    def select_actions(
        self,
        decision: PopulationPolicyFrame,
        *,
        channel_truth: OracleChannelTruth | None,
    ) -> tuple[PolicyProposal, ...]:
        if channel_truth is None or set(channel_truth) != set(decision.frame.active_pair_ids):
            raise VlcDiversityPropagationError("VD4 truth is absent or not pair aligned")
        density = float(decision.frame.source.density)
        if density not in self.densities:
            raise VlcDiversityPropagationError("VD4 observed an undeclared density")
        tally = self.tallies[density]
        tally.begin_frame()
        selected: list[PolicyProposal] = []
        for actor_row in decision.actor_frame.rows:
            truth = channel_truth[actor_row.pair_id]
            diversity = truth.vlc_diversity_result
            if diversity is None:
                raise VlcDiversityPropagationError("VD4 branch truth is absent")
            rf_risk = truth.rf_propagation.decoding_failure_probability
            vlc_risk = truth.vlc_result.total_failure_probability
            choices = (
                decision.action_space.mask.allowed_actions
                if actor_row.usable
                else (decision.action_space.fallback_action,)
            )

            def rank(
                action: PolicyAction,
                *,
                pair_rf_risk: float = rf_risk,
                pair_vlc_risk: float = vlc_risk,
            ) -> tuple[float, float, int, int]:
                return (
                    propagation_only_action_risk(
                        action,
                        rf_decoding_failure_probability=pair_rf_risk,
                        vlc_failure_probability=pair_vlc_risk,
                    ),
                    decision.resource_map.activation_cost(action),
                    action_resources(action).reserved_rf_attempts,
                    int(action),
                )

            action = min(choices, key=rank)
            tally.rows += 1
            tally.usable_rows += int(actor_row.usable)
            tally.fallback_rows += int(not actor_row.usable)
            tally.vlc_risk_sum += vlc_risk
            tally.oracle_risk_sum += rank(action)[0]
            tally.oracle_cost_sum += decision.resource_map.activation_cost(action)
            tally.oracle_actions[action.label] += 1
            rf4 = rf_risk**4
            tally.rf4_risk_sum += rf4
            tally.rf4_weighted_vlc_sum += rf4 * vlc_risk
            for fixed in PolicyAction:
                tally.fixed_action_risk_sums[fixed.label] += propagation_only_action_risk(
                    fixed,
                    rf_decoding_failure_probability=rf_risk,
                    vlc_failure_probability=vlc_risk,
                )
            aggregate = truth.vlc_result
            if aggregate.is_geometric_failure:
                tally.geometric_outages += 1
                if aggregate.occluded:
                    tally.occlusion_rows += 1
                elif not aggregate.within_field_of_view:
                    tally.fov_failure_rows += 1
                else:
                    tally.beam_failure_rows += 1
            else:
                tally.clear_rows += 1
                tally.clear_risk_sum += vlc_risk
            for branch in diversity.branch_results:
                branch_id = branch.branch.branch_id
                tally.branch_rows[branch_id] += 1
                tally.branch_occluded[branch_id] += int(branch.occluded)
                if not branch.occluded:
                    tally.branch_unblocked_rows[branch_id] += 1
                    tally.branch_unblocked_risk_sums[branch_id] += (
                        branch.result.total_failure_probability
                    )
            if self.collect_independent_bound_inputs:
                tally.independent_rows.append(
                    (
                        actor_row.usable,
                        truth.rf_propagation.propagation_state.value,
                        rf_risk,
                    )
                )
            selected.append(action if actor_row.usable else None)
        return tuple(selected)


def structural_vlc_diversity_propagation_frontier(
    declaration: VlcDiversityFrontierDeclaration,
    contract: VlcDiversityPhysicalContract,
    *,
    project_root: str | Path,
    trace_root: str | Path | None = None,
) -> dict[str, object]:
    """Validate VD4 inputs while evaluating zero channel frames."""

    root = Path(project_root).expanduser().resolve(strict=False)
    config = _config(declaration, project_root=root)
    windows = _validation_windows(declaration)
    resolved_trace_root = (
        config.paths.trace_root
        if trace_root is None
        else Path(trace_root).expanduser().resolve(strict=False)
    )
    required_ids = tuple(dict.fromkeys(window.trace_id for window in windows))
    return {
        "frontier_declaration_sha256": declaration.sha256,
        "physical_contract_sha256": contract.sha256,
        "config_hash": config_hash(config),
        "validation_windows": len(windows),
        "frames_per_physical_cell": sum(window.frames for window in windows),
        "unique_physical_cells": len(_PHYSICAL_CELLS),
        "required_traces_available": all(
            (resolved_trace_root / trace_id).is_dir() for trace_id in required_ids
        ),
        "trace_root": str(resolved_trace_root),
        "channel_frames_evaluated": 0,
        "training_performed": False,
        "test_split_opened": False,
    }


def _execute_cell(
    declaration: VlcDiversityFrontierDeclaration,
    contract: VlcDiversityPhysicalContract,
    *,
    config: ProjectConfig,
    catalog: TraceCatalog,
    windows: Sequence[EvaluationWindow],
    timing_profile_id: str,
    receiver_profile_id: str,
) -> dict[str, object]:
    tallies = {density: _DensityTally() for density in declaration.densities}
    for window in windows:
        policy = _ScreenPolicy(
            declaration.densities,
            tallies,
            collect_independent_bound_inputs=(
                receiver_profile_id == "C2-two-placement-partially-correlated-blockage"
            ),
        )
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
            oracle_controls_unusable_rows=False,
            vlc_diversity_contract=contract,
            vlc_diversity_profile_id=receiver_profile_id,
            vlc_diversity_timing_profile_id=timing_profile_id,
        )
        if result.normalization_state != normalization:
            raise VlcDiversityPropagationError("VD4 frozen normalization changed")
    return {
        "cell_id": _cell_id(timing_profile_id, receiver_profile_id),
        "timing_profile_id": timing_profile_id,
        "receiver_profile_id": receiver_profile_id,
        "realizability": "physical-synthetic-sensitivity",
        "densities": [
            tallies[density].as_dict(
                density=density,
                miss_budget=declaration.miss_budget,
            )
            for density in declaration.densities
        ],
        "_independent_bound_inputs": (
            {
                str(int(density)): _independent_inputs(tallies[density])
                for density in declaration.densities
            }
            if receiver_profile_id == "C2-two-placement-partially-correlated-blockage"
            else {}
        ),
    }


def _independent_inputs(tally: _DensityTally) -> dict[str, object]:
    return {
        "rows": [list(row) for row in tally.independent_rows],
        "branch_rows": dict(tally.branch_rows),
        "branch_occluded": dict(tally.branch_occluded),
        "branch_unblocked_rows": dict(tally.branch_unblocked_rows),
        "branch_unblocked_risk_sums": dict(tally.branch_unblocked_risk_sums),
    }


def _independent_density_bound(
    inputs: Mapping[str, object],
    *,
    density: float,
    miss_budget: float,
) -> dict[str, object]:
    branch_rows = cast(Mapping[str, int], inputs["branch_rows"])
    blocked = cast(Mapping[str, int], inputs["branch_occluded"])
    unblocked_rows = cast(Mapping[str, int], inputs["branch_unblocked_rows"])
    unblocked_sums = cast(Mapping[str, float], inputs["branch_unblocked_risk_sums"])
    branch_ids = ("rx-rear-wide", "rx-upper-rear-wide")
    effective: list[float] = []
    details: list[dict[str, object]] = []
    for branch_id in branch_ids:
        total = int(branch_rows[branch_id])
        clear = int(unblocked_rows[branch_id])
        p_block = int(blocked[branch_id]) / total
        clear_risk = float(unblocked_sums[branch_id]) / clear if clear else 1.0
        risk = p_block + (1.0 - p_block) * clear_risk
        effective.append(risk)
        details.append(
            {
                "branch_id": branch_id,
                "marginal_blockage_probability": p_block,
                "mean_unblocked_miss_probability": clear_risk,
                "effective_marginal_branch_miss_probability": risk,
            }
        )
    vlc_risk = math.prod(effective)
    rows = cast(Sequence[Sequence[object]], inputs["rows"])
    risk_sum = 0.0
    actions: Counter[str] = Counter()
    for usable_raw, _state, rf_raw in rows:
        usable = bool(usable_raw)
        rf_risk = float(cast(float, rf_raw))
        choices = tuple(PolicyAction) if usable else (PolicyAction.DUP_4,)
        action = min(
            choices,
            key=lambda item: (
                propagation_only_action_risk(
                    item,
                    rf_decoding_failure_probability=rf_risk,
                    vlc_failure_probability=vlc_risk,
                ),
                action_resources(item).vlc_activations
                + action_resources(item).reserved_rf_attempts,
                int(item),
            ),
        )
        risk_sum += propagation_only_action_risk(
            action,
            rf_decoding_failure_probability=rf_risk,
            vlc_failure_probability=vlc_risk,
        )
        actions[action.label] += 1
    mean = risk_sum / len(rows)
    return {
        "density_vehicles_per_lane_km": density,
        "rows": len(rows),
        "mean_standalone_vlc_conditional_miss_probability": vlc_risk,
        "mean_hybrid_propagation_only_lower_bound": mean,
        "budget_multiple": mean / miss_budget,
        "propagation_gate_passed": mean <= miss_budget,
        "oracle_action_counts": dict(sorted(actions.items())),
        "branch_marginal_model": details,
    }


def _public_cell(cell: Mapping[str, object]) -> dict[str, object]:
    return {key: value for key, value in cell.items() if not key.startswith("_")}


def _derived_candidates(
    physical_cells: Sequence[Mapping[str, object]],
    *,
    declaration: VlcDiversityFrontierDeclaration,
) -> list[dict[str, object]]:
    by_id = {cast(str, cell["cell_id"]): cell for cell in physical_cells}
    control = by_id[_cell_id(*_PHYSICAL_CELLS[0])]
    c2 = by_id[_cell_id(*_PHYSICAL_CELLS[-1])]
    aliases: list[dict[str, object]] = []
    for profile_id, stage in (
        ("B0-single-wide-60deg-control", "B"),
        ("C0-single-rear-placement-control", "C"),
        ("D0-single-headlamp-control", "D"),
    ):
        aliases.append(
            {
                "cell_id": f"alias__{profile_id}",
                "stage": stage,
                "profile_id": profile_id,
                "source_cell_id": control["cell_id"],
                "realizability": "physical-control-alias-no-rerun",
                "densities": control["densities"],
            }
        )
    raw_inputs = cast(Mapping[str, Mapping[str, object]], c2["_independent_bound_inputs"])
    aliases.append(
        {
            "cell_id": "bound__C3-two-placement-independent-blockage-optimistic-bound",
            "stage": "C",
            "profile_id": "C3-two-placement-independent-blockage-optimistic-bound",
            "source_cell_id": c2["cell_id"],
            "realizability": "analysis-only-nonrealizable-marginal-bound",
            "method": (
                "multiply marginal branch blockage-plus-unblocked-miss probabilities; "
                "do not sample or pass to joint feasibility/PPO"
            ),
            "densities": [
                _independent_density_bound(
                    raw_inputs[str(int(density))],
                    density=density,
                    miss_budget=declaration.miss_budget,
                )
                for density in declaration.densities
            ],
        }
    )
    aliases.append(
        {
            "cell_id": "blocked__D1-declared-auxiliary-transmitter-pattern",
            "stage": "D",
            "profile_id": "D1-declared-auxiliary-transmitter-pattern",
            "realizability": "blocked-not-evaluated",
            "reason": "no calibrated auxiliary pattern or versioned activation cost",
            "densities": [],
        }
    )
    return aliases


def _selection(
    candidates: Sequence[Mapping[str, object]],
    *,
    densities: tuple[float, ...],
) -> dict[str, object]:
    survivors: list[str] = []
    for cell in candidates:
        if cell.get("realizability") not in {
            "physical-synthetic-sensitivity",
            "physical-control-alias-no-rerun",
        }:
            continue
        rows = cell.get("densities")
        if not isinstance(rows, list) or len(rows) != len(densities):
            continue
        if all(
            isinstance(row, Mapping) and row.get("propagation_gate_passed") is True for row in rows
        ):
            survivors.append(cast(str, cell["cell_id"]))
    return {
        "realizable_propagation_gate_survivors": survivors,
        "selected_minimal_candidate": survivors[0] if survivors else None,
        "stage_e_executed": bool(survivors),
        "stop_rule_triggered": not survivors,
        "stop_rule": (
            None
            if survivors
            else "no frozen realizable candidate passes the per-density propagation gate"
        ),
    }


def _validate_completed(cells: Sequence[Mapping[str, object]]) -> None:
    actual = tuple(cell.get("cell_id") for cell in cells)
    expected = _physical_cell_ids()
    if actual != expected[: len(actual)] or len(actual) > len(expected):
        raise VlcDiversityPropagationError("VD4 progress is not an ordered cell prefix")


def execute_vlc_diversity_propagation_frontier(
    declaration: VlcDiversityFrontierDeclaration,
    contract: VlcDiversityPhysicalContract,
    *,
    project_root: str | Path,
    trace_root: str | Path | None = None,
    completed_cells: tuple[dict[str, object], ...] = (),
    progress: ProgressCallback | None = None,
    checkpoint: CheckpointCallback | None = None,
) -> dict[str, object]:
    """Execute or resume the seven-cell VD4 physical replay."""

    _validate_completed(completed_cells)
    root = Path(project_root).expanduser().resolve(strict=False)
    config = _config(declaration, project_root=root)
    windows = _validation_windows(declaration)
    resolved_trace_root = (
        config.paths.trace_root
        if trace_root is None
        else Path(trace_root).expanduser().resolve(strict=False)
    )
    catalog = TraceCatalog.from_splits(resolved_trace_root, config.environment.splits)
    cells = list(completed_cells)
    for index, (timing_id, receiver_id) in enumerate(
        _PHYSICAL_CELLS[len(cells) :], start=len(cells) + 1
    ):
        identifier = _cell_id(timing_id, receiver_id)
        if progress is not None:
            progress(index, len(_PHYSICAL_CELLS), identifier)
        cells.append(
            _execute_cell(
                declaration,
                contract,
                config=config,
                catalog=catalog,
                windows=windows,
                timing_profile_id=timing_id,
                receiver_profile_id=receiver_id,
            )
        )
        if checkpoint is not None:
            checkpoint(tuple(cells))
    _validate_completed(cells)
    if len(cells) != len(_PHYSICAL_CELLS):
        raise VlcDiversityPropagationError("VD4 execution is incomplete")
    physical = [_public_cell(cell) for cell in cells]
    derived = _derived_candidates(cells, declaration=declaration)
    all_candidates = [*physical, *derived]
    return {
        "schema": VLC_DIVERSITY_PROPAGATION_FRONTIER_SCHEMA,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "frontier_declaration": {
            "path": str(declaration.path.relative_to(root)),
            "sha256": declaration.sha256,
        },
        "physical_contract": {
            "path": str(contract.path.relative_to(root)),
            "sha256": contract.sha256,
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
        "validation_windows": [window.as_dict() for window in windows],
        "physical_cells": physical,
        "derived_controls_and_bounds": derived,
        "selection": _selection(all_candidates, densities=declaration.densities),
        "actor_used": False,
        "checkpoint_used": False,
        "training_run_performed": False,
        "test_split_opened": False,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Mapping[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return path


def write_vlc_diversity_propagation_frontier(
    path: str | Path, result: Mapping[str, object]
) -> Path:
    if result.get("schema") != VLC_DIVERSITY_PROPAGATION_FRONTIER_SCHEMA:
        raise VlcDiversityPropagationError("VD4 result schema is invalid")
    return _atomic_json(Path(path).expanduser().resolve(strict=False), result)


def write_vlc_diversity_propagation_progress(
    path: str | Path,
    *,
    declaration: VlcDiversityFrontierDeclaration,
    contract: VlcDiversityPhysicalContract,
    cells: tuple[dict[str, object], ...],
) -> Path:
    _validate_completed(cells)
    return _atomic_json(
        Path(path).expanduser().resolve(strict=False),
        {
            "schema": VLC_DIVERSITY_PROPAGATION_PROGRESS_SCHEMA,
            "frontier_declaration_sha256": declaration.sha256,
            "physical_contract_sha256": contract.sha256,
            "completed_cells": list(cells),
        },
    )


def load_vlc_diversity_propagation_progress(
    path: str | Path,
    *,
    declaration: VlcDiversityFrontierDeclaration,
    contract: VlcDiversityPhysicalContract,
) -> tuple[dict[str, object], ...]:
    source = Path(path).expanduser().resolve(strict=False)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise VlcDiversityPropagationError("VD4 progress is unreadable") from error
    if not isinstance(payload, Mapping) or payload.get("schema") != (
        VLC_DIVERSITY_PROPAGATION_PROGRESS_SCHEMA
    ):
        raise VlcDiversityPropagationError("VD4 progress schema is invalid")
    if (
        payload.get("frontier_declaration_sha256") != declaration.sha256
        or payload.get("physical_contract_sha256") != contract.sha256
    ):
        raise VlcDiversityPropagationError("VD4 progress belongs to different inputs")
    raw = payload.get("completed_cells")
    if not isinstance(raw, list) or not all(isinstance(row, dict) for row in raw):
        raise VlcDiversityPropagationError("VD4 progress cells are malformed")
    cells = tuple(cast(dict[str, object], row) for row in raw)
    _validate_completed(cells)
    return cells


__all__ = [
    "VLC_DIVERSITY_PROPAGATION_FRONTIER_SCHEMA",
    "VLC_DIVERSITY_PROPAGATION_PROGRESS_SCHEMA",
    "VlcDiversityPropagationError",
    "execute_vlc_diversity_propagation_frontier",
    "load_vlc_diversity_propagation_progress",
    "structural_vlc_diversity_propagation_frontier",
    "write_vlc_diversity_propagation_frontier",
    "write_vlc_diversity_propagation_progress",
]
