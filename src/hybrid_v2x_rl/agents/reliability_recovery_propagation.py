"""RR2 optical-rescue propagation envelope derived from frozen VD4 evidence."""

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
    OpticalAuxiliaryLevel,
    ReliabilityRecoveryDeclaration,
)
from hybrid_v2x_rl.core.errors import HybridV2XError
from hybrid_v2x_rl.core.policy_actions import POLICY_ACTION_ORDER, action_resources

RELIABILITY_RECOVERY_PROPAGATION_SCHEMA: Final = (
    "hybrid-rf-vlc-rl.reliability-recovery-propagation-frontier.v1"
)
_CONTROL_CELL_ID: Final = (
    "A0-direct-2p4ms-control__B0-single-wide-60deg-control"
)


class ReliabilityRecoveryPropagationError(HybridV2XError):
    """The RR2 derivation or its frozen source is inconsistent."""


def _source_artifact(declaration: ReliabilityRecoveryDeclaration) -> Path:
    matches = tuple(
        evidence.path
        for evidence in declaration.evidence
        if evidence.evidence_id == "vlc-diversity-propagation-frontier"
    )
    if len(matches) != 1:
        raise ReliabilityRecoveryPropagationError(
            "RR2 source artifact is absent or ambiguous"
        )
    return matches[0]


def _source_rows(
    declaration: ReliabilityRecoveryDeclaration,
) -> tuple[Mapping[str, object], ...]:
    source = _source_artifact(declaration)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ReliabilityRecoveryPropagationError(
            "RR2 source artifact is unreadable", artifact_path=source
        ) from error
    if not isinstance(payload, Mapping):
        raise ReliabilityRecoveryPropagationError("RR2 source must be an object")
    cells = payload.get("physical_cells")
    if not isinstance(cells, list):
        raise ReliabilityRecoveryPropagationError("RR2 source physical cells are absent")
    matches = tuple(
        cast(Mapping[str, object], cell)
        for cell in cells
        if isinstance(cell, Mapping) and cell.get("cell_id") == _CONTROL_CELL_ID
    )
    if len(matches) != 1:
        raise ReliabilityRecoveryPropagationError("RR2 control cell is not unique")
    rows = matches[0].get("densities")
    if not isinstance(rows, list) or not all(isinstance(row, Mapping) for row in rows):
        raise ReliabilityRecoveryPropagationError("RR2 control density rows are absent")
    result = tuple(cast(Mapping[str, object], row) for row in rows)
    densities = tuple(float(cast(float, row.get("density_vehicles_per_lane_km"))) for row in result)
    if densities != declaration.densities:
        raise ReliabilityRecoveryPropagationError("RR2 source densities have drifted")
    return result


def _float(row: Mapping[str, object], key: str) -> float:
    value = row.get(key)
    if (
        not isinstance(value, int | float)
        or isinstance(value, bool)
        or not math.isfinite(float(value))
    ):
        raise ReliabilityRecoveryPropagationError(f"RR2 source {key} is invalid")
    return float(value)


def _integer(row: Mapping[str, object], key: str) -> int:
    value = row.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ReliabilityRecoveryPropagationError(f"RR2 source {key} is invalid")
    return value


def _derive_density(
    source: Mapping[str, object],
    *,
    level: OpticalAuxiliaryLevel,
    miss_budget: float,
) -> dict[str, object]:
    """Derive one exact linear optical-residual propagation row."""

    fixed_raw = source.get("fixed_action_mean_propagation_risk")
    action_counts_raw = source.get("oracle_action_counts")
    if not isinstance(fixed_raw, Mapping) or set(fixed_raw) != set(POLICY_ACTION_ORDER):
        raise ReliabilityRecoveryPropagationError("RR2 fixed-action source is malformed")
    if not isinstance(action_counts_raw, Mapping):
        raise ReliabilityRecoveryPropagationError("RR2 oracle counts are malformed")
    fixed = {name: _float(fixed_raw, name) for name in POLICY_ACTION_ORDER}
    baseline = _float(source, "mean_hybrid_propagation_only_lower_bound")
    if not math.isclose(baseline, fixed["DUP-4"], rel_tol=1e-12, abs_tol=1e-15):
        raise ReliabilityRecoveryPropagationError(
            "RR2 source lower bound does not equal its DUP-4 row"
        )
    rows = _integer(source, "rows")
    usable = _integer(source, "usable_rows")
    fallback = _integer(source, "fallback_rows")
    if rows <= 0 or usable + fallback != rows:
        raise ReliabilityRecoveryPropagationError("RR2 row partition is inconsistent")
    q = level.residual_miss_factor
    derived_fixed = {
        name: value * q if action_resources(name).uses_vlc else value
        for name, value in fixed.items()
    }
    mean = baseline * q
    if q == 1.0:
        selected_counts = {
            str(name): int(cast(int, count))
            for name, count in action_counts_raw.items()
        }
        selected_cost = _float(source, "mean_selected_normalized_activation_cost")
    elif q == 0.0:
        selected_counts = {"DUP-4": fallback, "VLC": usable}
        selected_cost = (5.0 * fallback + usable) / rows
    else:
        selected_counts = {"DUP-4": rows}
        selected_cost = 5.0
    return {
        "density_vehicles_per_lane_km": _float(
            source, "density_vehicles_per_lane_km"
        ),
        "frames": _integer(source, "frames"),
        "rows": rows,
        "usable_rows": usable,
        "fallback_rows": fallback,
        "primary_vlc_mean_conditional_miss_probability": _float(
            source, "mean_standalone_vlc_conditional_miss_probability"
        ),
        "combined_vlc_mean_conditional_miss_probability": (
            _float(source, "mean_standalone_vlc_conditional_miss_probability") * q
        ),
        "primary_rf4_risk_weighted_vlc_miss_probability": _float(
            source, "rf4_risk_weighted_vlc_miss_probability"
        ),
        "combined_rf4_risk_weighted_vlc_miss_probability": (
            _float(source, "rf4_risk_weighted_vlc_miss_probability") * q
        ),
        "mean_hybrid_propagation_only_lower_bound": mean,
        "miss_budget": miss_budget,
        "budget_multiple": mean / miss_budget,
        "propagation_gate_passed": mean <= miss_budget,
        "fixed_action_mean_propagation_risk": derived_fixed,
        "oracle_action_counts": dict(sorted(selected_counts.items())),
        "mean_selected_normalized_activation_cost": selected_cost,
    }


def execute_reliability_recovery_propagation(
    declaration: ReliabilityRecoveryDeclaration,
) -> dict[str, object]:
    """Derive all six RR2 cells without reopening the validation traces."""

    if not isinstance(declaration, ReliabilityRecoveryDeclaration):
        raise ReliabilityRecoveryPropagationError(
            "RR2 requires a validated recovery declaration"
        )
    source_rows = _source_rows(declaration)
    cells: list[dict[str, object]] = []
    survivors: list[str] = []
    for level in declaration.optical_levels:
        densities = [
            _derive_density(row, level=level, miss_budget=declaration.miss_budget)
            for row in source_rows
        ]
        passes = all(cast(bool, row["propagation_gate_passed"]) for row in densities)
        if passes:
            survivors.append(level.level_id)
        cells.append(
            {
                "cell_id": f"propagation__{level.level_id}",
                "optical_level_id": level.level_id,
                "auxiliary_residual_miss_factor": level.residual_miss_factor,
                "optical_rescue_probability": level.rescue_probability,
                "realizability": "analysis-only-independent-auxiliary-path-bound",
                "densities": densities,
                "all_density_propagation_gate_passed": passes,
            }
        )
    return {
        "schema": RELIABILITY_RECOVERY_PROPAGATION_SCHEMA,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "declaration": {
            "path": str(declaration.path),
            "sha256": declaration.sha256,
        },
        "source": {
            "path": str(_source_artifact(declaration)),
            "control_cell_id": _CONTROL_CELL_ID,
            "derivation": (
                "exact conditional-risk scaling of the frozen control: VLC and DUP "
                "risks multiply by q; RF-only risks are unchanged; no channel frame "
                "is reopened"
            ),
        },
        "objective": {
            "payload_bytes": declaration.payload_bytes,
            "deadline_s": declaration.deadline_s,
            "miss_budget": declaration.miss_budget,
            "densities_vehicles_per_lane_km": list(declaration.densities),
        },
        "cells": cells,
        "selection": {
            "propagation_survivor_level_ids": survivors,
            "weakest_survivor_level_id": survivors[0] if survivors else None,
            "perfect_auxiliary_bound_failed": not survivors,
            "joint_frontier_authorized_for_survivors": bool(survivors),
        },
        "channel_frames_evaluated": 0,
        "source_validation_frames_reused": declaration.declared_validation_frames,
        "actor_used": False,
        "checkpoint_used": False,
        "training_performed": False,
        "test_split_opened": False,
        "physical_candidate_selected": False,
        "training_authorized": False,
    }


def write_reliability_recovery_propagation(
    path: str | Path,
    result: Mapping[str, object],
) -> Path:
    """Atomically write one complete RR2 result."""

    if result.get("schema") != RELIABILITY_RECOVERY_PROPAGATION_SCHEMA:
        raise ReliabilityRecoveryPropagationError("RR2 result schema is invalid")
    destination = Path(path).expanduser().resolve(strict=False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return destination


__all__ = [
    "RELIABILITY_RECOVERY_PROPAGATION_SCHEMA",
    "ReliabilityRecoveryPropagationError",
    "execute_reliability_recovery_propagation",
    "write_reliability_recovery_propagation",
]
