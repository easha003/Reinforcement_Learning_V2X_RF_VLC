"""RR4 translation of the completed recovery frontier into requirements."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, cast

from hybrid_v2x_rl.agents.reliability_recovery_frontier import (
    ReliabilityRecoveryDeclaration,
)
from hybrid_v2x_rl.agents.reliability_recovery_joint import (
    RELIABILITY_RECOVERY_JOINT_SCHEMA,
)
from hybrid_v2x_rl.agents.reliability_recovery_propagation import (
    RELIABILITY_RECOVERY_PROPAGATION_SCHEMA,
)
from hybrid_v2x_rl.core.errors import HybridV2XError

RELIABILITY_RECOVERY_ASSESSMENT_SCHEMA: Final = (
    "hybrid-rf-vlc-rl.reliability-recovery-final-assessment.v1"
)


class ReliabilityRecoveryAssessmentError(HybridV2XError):
    """The completed frontier cannot support a final assessment."""


def _json(path: Path, *, schema: str) -> Mapping[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ReliabilityRecoveryAssessmentError(
            "assessment source is absent or unreadable", artifact_path=path
        ) from error
    if not isinstance(payload, Mapping) or payload.get("schema") != schema:
        raise ReliabilityRecoveryAssessmentError(
            "assessment source schema has drifted", artifact_path=path
        )
    return cast(Mapping[str, object], payload)


def _cells(payload: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    raw = payload.get("cells")
    if not isinstance(raw, list) or not all(isinstance(cell, Mapping) for cell in raw):
        raise ReliabilityRecoveryAssessmentError("assessment cells are malformed")
    return tuple(cast(Mapping[str, object], cell) for cell in raw)


def _cell(
    payload: Mapping[str, object],
    *,
    cell_id: str,
) -> Mapping[str, object]:
    matches = tuple(cell for cell in _cells(payload) if cell.get("cell_id") == cell_id)
    if len(matches) != 1:
        raise ReliabilityRecoveryAssessmentError(
            f"assessment cell {cell_id} is absent or ambiguous"
        )
    return matches[0]


def _density_rows(cell: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    raw = cell.get("densities")
    if not isinstance(raw, list) or not raw or not all(
        isinstance(row, Mapping) for row in raw
    ):
        raise ReliabilityRecoveryAssessmentError("assessment density rows are malformed")
    return tuple(cast(Mapping[str, object], row) for row in raw)


def _number(row: Mapping[str, object], key: str) -> float:
    value = row.get(key)
    if (
        not isinstance(value, int | float)
        or isinstance(value, bool)
        or not math.isfinite(float(value))
    ):
        raise ReliabilityRecoveryAssessmentError(f"assessment {key} is invalid")
    return float(value)


def _fixed_assignment_requirement(
    cell: Mapping[str, object],
    *,
    miss_budget: float,
) -> dict[str, object]:
    q = _number(cell, "auxiliary_residual_miss_factor")
    if not 0.0 < q <= 1.0:
        raise ReliabilityRecoveryAssessmentError(
            "fixed-assignment translation requires a positive residual factor"
        )
    density_rows: list[dict[str, object]] = []
    q_limits: list[float] = []
    for row in _density_rows(cell):
        risk = _number(row, "mean_pair_local_candidate_conditional_miss_risk")
        normalized = risk / q
        q_limit = min(1.0, miss_budget / normalized) if normalized > 0.0 else 1.0
        q_limits.append(q_limit)
        density_rows.append(
            {
                "density_vehicles_per_lane_km": _number(
                    row, "density_vehicles_per_lane_km"
                ),
                "evaluated_risk": risk,
                "risk_per_unit_optical_residual_under_fixed_assignment": normalized,
                "maximum_sufficient_auxiliary_residual_factor": q_limit,
                "minimum_sufficient_optical_rescue_probability": 1.0 - q_limit,
            }
        )
        actions = row.get("action_fractions")
        if not isinstance(actions, Mapping):
            raise ReliabilityRecoveryAssessmentError("assessment actions are absent")
        duplicate_fraction = math.fsum(
            float(cast(float, actions.get(f"DUP-{attempts}", 0.0)))
            for attempts in range(1, 5)
        )
        if not math.isclose(duplicate_fraction, 1.0, abs_tol=1e-12):
            raise ReliabilityRecoveryAssessmentError(
                "fixed-assignment translation requires the observed all-duplicate assignment"
            )
    q_limit = min(q_limits)
    return {
        "source_cell_id": cell["cell_id"],
        "interpretation": (
            "sufficient interpolation for the observed all-duplicate assignment; "
            "not a newly evaluated frontier cell or a necessity proof"
        ),
        "maximum_sufficient_auxiliary_residual_factor": q_limit,
        "minimum_sufficient_optical_rescue_probability": 1.0 - q_limit,
        "limiting_density_vehicles_per_lane_km": density_rows[
            q_limits.index(q_limit)
        ]["density_vehicles_per_lane_km"],
        "densities": density_rows,
    }


def _vlc_only_requirement(
    rr2: Mapping[str, object],
    *,
    miss_budget: float,
) -> dict[str, object]:
    control = _cell(rr2, cell_id="propagation__aux-none")
    rows: list[dict[str, object]] = []
    q_limits: list[float] = []
    for row in _density_rows(control):
        primary = _number(row, "primary_vlc_mean_conditional_miss_probability")
        q_limit = min(1.0, miss_budget / primary) if primary > 0.0 else 1.0
        q_limits.append(q_limit)
        rows.append(
            {
                "density_vehicles_per_lane_km": _number(
                    row, "density_vehicles_per_lane_km"
                ),
                "primary_vlc_mean_conditional_miss_probability": primary,
                "maximum_sufficient_auxiliary_residual_factor": q_limit,
                "minimum_sufficient_optical_rescue_probability": 1.0 - q_limit,
            }
        )
    q_limit = min(q_limits)
    return {
        "action": "VLC-only",
        "interpretation": (
            "mean-risk fixed-action offload threshold on frozen validation rows; "
            "not a real hardware or rare-event certification claim"
        ),
        "maximum_sufficient_auxiliary_residual_factor": q_limit,
        "minimum_sufficient_optical_rescue_probability": 1.0 - q_limit,
        "limiting_density_vehicles_per_lane_km": rows[q_limits.index(q_limit)][
            "density_vehicles_per_lane_km"
        ],
        "densities": rows,
    }


def _utilization_warning(cell: Mapping[str, object]) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    overloaded: list[float] = []
    for row in _density_rows(cell):
        density = _number(row, "density_vehicles_per_lane_km")
        mechanisms = row.get("selected_rf_mechanisms")
        if not isinstance(mechanisms, Mapping):
            raise ReliabilityRecoveryAssessmentError("RF mechanism summary is absent")
        mean = _number(mechanisms, "mean_local_pool_utilization")
        maximum = _number(mechanisms, "maximum_local_pool_utilization")
        if mean > 1.0 or maximum > 1.0:
            overloaded.append(density)
        rows.append(
            {
                "density_vehicles_per_lane_km": density,
                "mean_local_pool_utilization": mean,
                "maximum_local_pool_utilization": maximum,
                "overloaded": mean > 1.0 or maximum > 1.0,
            }
        )
    return {
        "source_cell_id": cell["cell_id"],
        "overloaded_densities": overloaded,
        "densities": rows,
        "interpretation": (
            "zero collision is not schedulable in the unchanged pool wherever "
            "selected offered utilization exceeds one; additional offload, capacity, "
            "or timing changes are required"
        ),
    }


def build_reliability_recovery_assessment(
    declaration: ReliabilityRecoveryDeclaration,
) -> dict[str, object]:
    """Validate RR2/RR3 and produce the final counterfactual requirement record."""

    rr2 = _json(
        declaration.propagation_output_path,
        schema=RELIABILITY_RECOVERY_PROPAGATION_SCHEMA,
    )
    rr3 = _json(
        declaration.joint_output_path,
        schema=RELIABILITY_RECOVERY_JOINT_SCHEMA,
    )
    for payload, name in ((rr2, "RR2"), (rr3, "RR3")):
        source = payload.get("declaration")
        if (
            not isinstance(source, Mapping)
            or source.get("sha256") != declaration.sha256
            or payload.get("training_authorized") is not False
            or payload.get("test_split_opened") is not False
        ):
            raise ReliabilityRecoveryAssessmentError(
                f"{name} provenance or safety boundary has drifted"
            )
    if rr3.get("frontier_complete") is not True:
        raise ReliabilityRecoveryAssessmentError("RR3 frontier is incomplete")
    thresholds = rr3.get("thresholds")
    if not isinstance(thresholds, list) or len(thresholds) != 4:
        raise ReliabilityRecoveryAssessmentError("RR3 thresholds are incomplete")

    current = _cell(rr3, cell_id="current-access__aux-rescue-90pct")
    collision_removed = _cell(
        rr3, cell_id="collision-removed-bound__aux-rescue-90pct"
    )
    half_duplex_removed = _cell(
        rr3, cell_id="half-duplex-removed-bound__aux-rescue-90pct"
    )
    both_removed = _cell(
        rr3,
        cell_id=(
            "collision-and-half-duplex-removed-bound__aux-rescue-90pct"
        ),
    )
    sufficient = {
        "current_access_hybrid_duplication": _fixed_assignment_requirement(
            current, miss_budget=declaration.miss_budget
        ),
        "collision_removed_hybrid_duplication": _fixed_assignment_requirement(
            collision_removed, miss_budget=declaration.miss_budget
        ),
        "half_duplex_removed_hybrid_duplication": _fixed_assignment_requirement(
            half_duplex_removed, miss_budget=declaration.miss_budget
        ),
        "both_removed_hybrid_duplication": _fixed_assignment_requirement(
            both_removed, miss_budget=declaration.miss_budget
        ),
        "vlc_only_true_offload": _vlc_only_requirement(
            rr2, miss_budget=declaration.miss_budget
        ),
    }
    passing_cells = tuple(cell for cell in _cells(rr3) if cell.get("verdict") == "feasible")
    if not passing_cells:
        raise ReliabilityRecoveryAssessmentError(
            "RR3 contains no counterfactual feasible candidate"
        )
    passing_vlc_only_fraction = max(
        _number(cast(Mapping[str, object], row["offload_and_duplication"]), "vlc_only_fraction")
        for cell in passing_cells
        for row in _density_rows(cell)
    )
    return {
        "schema": RELIABILITY_RECOVERY_ASSESSMENT_SCHEMA,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "declaration": {"path": str(declaration.path), "sha256": declaration.sha256},
        "sources": {
            "rr2_path": str(declaration.propagation_output_path),
            "rr3_path": str(declaration.joint_output_path),
        },
        "objective": {
            "payload_bytes": declaration.payload_bytes,
            "deadline_s": declaration.deadline_s,
            "miss_budget": declaration.miss_budget,
            "densities_vehicles_per_lane_km": list(declaration.densities),
        },
        "grid_thresholds": thresholds,
        "derived_sufficient_requirements": sufficient,
        "collision_removed_pool_warning": _utilization_warning(collision_removed),
        "policy_structure": {
            "maximum_vlc_only_fraction_among_passing_grid_cells": (
                passing_vlc_only_fraction
            ),
            "passing_grid_cells_are_true_rf_offload": passing_vlc_only_fraction > 0.0,
            "interpretation": (
                "the reliability-only oracle reaches the target through DUP-3/DUP-4, "
                "not VLC-only offload; a cost/load objective is required to study "
                "resource-efficient complementarity"
            ),
        },
        "decision": {
            "counterfactual_feasibility_demonstrated": True,
            "current_physical_system_feasibility_demonstrated": False,
            "realizable_scheduler_feasibility_demonstrated": False,
            "ppo_can_now_claim_exact_target": False,
            "recommended_path": (
                "specify and calibrate a genuinely decorrelated auxiliary optical path; "
                "screen it on RF-hard rows; then, if scheduling is retained, combine "
                "optical offload with explicit conflict-aware capacity and half-duplex timing"
            ),
        },
        "training_performed": False,
        "test_split_opened": False,
        "training_authorized": False,
    }


def write_reliability_recovery_assessment(
    path: str | Path,
    assessment: Mapping[str, object],
) -> Path:
    if assessment.get("schema") != RELIABILITY_RECOVERY_ASSESSMENT_SCHEMA:
        raise ReliabilityRecoveryAssessmentError("assessment schema is invalid")
    destination = Path(path).expanduser().resolve(strict=False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(assessment, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return destination


__all__ = [
    "RELIABILITY_RECOVERY_ASSESSMENT_SCHEMA",
    "ReliabilityRecoveryAssessmentError",
    "build_reliability_recovery_assessment",
    "write_reliability_recovery_assessment",
]
