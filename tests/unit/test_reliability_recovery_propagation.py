"""RR2 analytical propagation-screen tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hybrid_v2x_rl.agents.reliability_recovery_frontier import (
    OpticalAuxiliaryLevel,
    load_reliability_recovery_declaration,
)
from hybrid_v2x_rl.agents.reliability_recovery_propagation import (
    RELIABILITY_RECOVERY_PROPAGATION_SCHEMA,
    _derive_density,
    execute_reliability_recovery_propagation,
    write_reliability_recovery_propagation,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _declaration():  # type: ignore[no-untyped-def]
    return load_reliability_recovery_declaration(
        "configs/evaluation/reliability_recovery_frontier.yaml",
        project_root=PROJECT_ROOT,
        verify_evidence=True,
    )


def _source_row() -> dict[str, object]:
    fixed = {
        "VLC": 0.4,
        "RF-1": 0.2,
        "RF-2": 0.04,
        "RF-3": 0.008,
        "RF-4": 0.0016,
        "DUP-1": 0.08,
        "DUP-2": 0.016,
        "DUP-3": 0.0032,
        "DUP-4": 0.00064,
    }
    return {
        "density_vehicles_per_lane_km": 10.0,
        "frames": 1,
        "rows": 10,
        "usable_rows": 8,
        "fallback_rows": 2,
        "mean_standalone_vlc_conditional_miss_probability": 0.4,
        "rf4_risk_weighted_vlc_miss_probability": 0.4,
        "mean_hybrid_propagation_only_lower_bound": 0.00064,
        "fixed_action_mean_propagation_risk": fixed,
        "oracle_action_counts": {"DUP-4": 8, "RF-4": 2},
        "mean_selected_normalized_activation_cost": 4.8,
    }


def test_residual_factor_scales_only_vlc_using_actions() -> None:
    row = _derive_density(
        _source_row(),
        level=OpticalAuxiliaryLevel("aux-90", 0.1, 0.9),
        miss_budget=1e-4,
    )
    fixed = row["fixed_action_mean_propagation_risk"]
    assert isinstance(fixed, dict)
    assert fixed["RF-4"] == pytest.approx(0.0016)
    assert fixed["VLC"] == pytest.approx(0.04)
    assert fixed["DUP-4"] == pytest.approx(0.000064)
    assert row["mean_hybrid_propagation_only_lower_bound"] == pytest.approx(0.000064)
    assert row["propagation_gate_passed"] is True
    assert row["oracle_action_counts"] == {"DUP-4": 10}


def test_perfect_bound_uses_vlc_for_usable_rows_and_fallback_for_others() -> None:
    row = _derive_density(
        _source_row(),
        level=OpticalAuxiliaryLevel("perfect", 0.0, 1.0),
        miss_budget=1e-4,
    )
    assert row["mean_hybrid_propagation_only_lower_bound"] == 0.0
    assert row["oracle_action_counts"] == {"DUP-4": 2, "VLC": 8}
    assert row["mean_selected_normalized_activation_cost"] == pytest.approx(1.8)


def test_actual_rr2_reconciles_control_and_selects_weakest_survivor() -> None:
    result = execute_reliability_recovery_propagation(_declaration())
    assert result["schema"] == RELIABILITY_RECOVERY_PROPAGATION_SCHEMA
    cells = result["cells"]
    assert isinstance(cells, list)
    assert len(cells) == 6
    control = cells[0]
    assert isinstance(control, dict)
    density_rows = control["densities"]
    assert isinstance(density_rows, list)
    d20 = density_rows[1]
    assert isinstance(d20, dict)
    assert d20["mean_hybrid_propagation_only_lower_bound"] == pytest.approx(
        0.0001182919226271053
    )
    selection = result["selection"]
    assert isinstance(selection, dict)
    assert selection["weakest_survivor_level_id"] == "aux-rescue-90pct"
    assert selection["joint_frontier_authorized_for_survivors"] is True
    assert result["channel_frames_evaluated"] == 0
    assert result["training_authorized"] is False


def test_result_writer_is_atomic_and_schema_guarded(tmp_path: Path) -> None:
    result = execute_reliability_recovery_propagation(_declaration())
    path = write_reliability_recovery_propagation(tmp_path / "rr2.json", result)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema"] == RELIABILITY_RECOVERY_PROPAGATION_SCHEMA
