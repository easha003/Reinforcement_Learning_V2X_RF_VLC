"""RR3 structural, analytical, and progress-contract tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from hybrid_v2x_rl.agents.reliability_recovery_frontier import (
    load_reliability_recovery_declaration,
)
from hybrid_v2x_rl.agents.reliability_recovery_joint import (
    ReliabilityRecoveryJointError,
    _analytical_cell,
    _load_rr2,
    _survivor_levels,
    _validate_completed,
    load_reliability_recovery_joint_progress,
    structural_reliability_recovery_joint,
    write_reliability_recovery_joint_progress,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _declaration():  # type: ignore[no-untyped-def]
    return load_reliability_recovery_declaration(
        "configs/evaluation/reliability_recovery_frontier.yaml",
        project_root=PROJECT_ROOT,
        verify_evidence=True,
    )


def _fake_cell(regime_id: str, level_id: str, verdict: str) -> dict[str, object]:
    return {
        "cell_id": f"{regime_id}__{level_id}",
        "rf_coordination_id": regime_id,
        "optical_level_id": level_id,
        "verdict": verdict,
    }


def test_structural_dry_run_opens_no_frames_or_training() -> None:
    report = structural_reliability_recovery_joint(
        _declaration(),
        project_root=PROJECT_ROOT,
    )
    assert report["propagation_survivor_levels"] == [
        "aux-rescue-90pct",
        "aux-rescue-99pct",
        "aux-rescue-99p9pct",
        "aux-rescue-99p99pct",
        "aux-perfect-bound",
    ]
    assert report["rf_coordination_regimes"] == [
        "current-access",
        "collision-removed-bound",
        "half-duplex-removed-bound",
        "collision-and-half-duplex-removed-bound",
    ]
    assert report["maximum_cells_before_stop_rules"] == 20
    assert report["channel_frames_evaluated"] == 0
    assert report["training_performed"] is False
    assert report["test_split_opened"] is False


def test_both_access_mechanisms_removed_reuses_exact_rr2_result() -> None:
    declaration = _declaration()
    rr2 = _load_rr2(declaration)
    levels = _survivor_levels(declaration, rr2)
    regime = declaration.coordination_regimes[-1]
    cell = _analytical_cell(
        declaration,
        rr2,
        regime=regime,
        level=levels[0],
        reason="test",
    )
    rows = cell["densities"]
    assert isinstance(rows, list)
    d20 = rows[1]
    assert isinstance(d20, dict)
    assert d20["mean_pair_local_candidate_conditional_miss_risk"] == pytest.approx(
        0.000011829192262710531
    )
    assert d20["mean_certified_conditional_miss_lower_bound"] == pytest.approx(
        d20["mean_pair_local_candidate_conditional_miss_risk"]
    )
    assert d20["all_frames_optimality_proven"] is True
    assert cell["verdict"] == "feasible"


def test_perfect_auxiliary_endpoint_is_exact_for_every_access_regime() -> None:
    declaration = _declaration()
    rr2 = _load_rr2(declaration)
    level = _survivor_levels(declaration, rr2)[-1]
    for regime in declaration.coordination_regimes:
        cell = _analytical_cell(
            declaration,
            rr2,
            regime=regime,
            level=level,
            reason="test",
        )
        assert cell["verdict"] == "feasible"
        rows = cell["densities"]
        assert isinstance(rows, list)
        assert all(
            isinstance(row, dict)
            and row["mean_pair_local_candidate_conditional_miss_risk"] == 0.0
            for row in rows
        )


def test_scan_progress_stops_at_first_passing_level() -> None:
    declaration = _declaration()
    levels = _survivor_levels(declaration, _load_rr2(declaration))
    current = declaration.coordination_regimes[0].regime_id
    collision = declaration.coordination_regimes[1].regime_id
    valid = (
        _fake_cell(current, levels[0].level_id, "inconclusive"),
        _fake_cell(current, levels[1].level_id, "feasible"),
        _fake_cell(collision, levels[0].level_id, "feasible"),
    )
    _validate_completed(declaration, levels, valid)

    invalid = (
        _fake_cell(current, levels[0].level_id, "feasible"),
        _fake_cell(current, levels[1].level_id, "feasible"),
    )
    with pytest.raises(ReliabilityRecoveryJointError, match="beyond a passing"):
        _validate_completed(declaration, levels, invalid)


def test_progress_round_trip_preserves_declared_scan_prefix(tmp_path: Path) -> None:
    declaration = _declaration()
    levels = _survivor_levels(declaration, _load_rr2(declaration))
    regime = declaration.coordination_regimes[0].regime_id
    cells = (_fake_cell(regime, levels[0].level_id, "inconclusive"),)
    path = write_reliability_recovery_joint_progress(
        tmp_path / "rr3.progress.json",
        declaration=declaration,
        cells=cells,
    )
    assert load_reliability_recovery_joint_progress(
        path,
        declaration=declaration,
    ) == cells
