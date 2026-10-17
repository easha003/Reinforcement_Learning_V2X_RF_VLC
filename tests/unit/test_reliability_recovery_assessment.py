"""RR4 final-assessment tests against completed RR2/RR3 evidence."""

from __future__ import annotations

from pathlib import Path

import pytest

from hybrid_v2x_rl.agents.reliability_recovery_assessment import (
    RELIABILITY_RECOVERY_ASSESSMENT_SCHEMA,
    build_reliability_recovery_assessment,
)
from hybrid_v2x_rl.agents.reliability_recovery_frontier import (
    load_reliability_recovery_declaration,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _assessment() -> dict[str, object]:
    declaration = load_reliability_recovery_declaration(
        "configs/evaluation/reliability_recovery_frontier.yaml",
        project_root=PROJECT_ROOT,
        verify_evidence=True,
    )
    return build_reliability_recovery_assessment(declaration)


def test_final_decision_separates_counterfactual_from_realizable_feasibility() -> None:
    result = _assessment()
    assert result["schema"] == RELIABILITY_RECOVERY_ASSESSMENT_SCHEMA
    decision = result["decision"]
    assert isinstance(decision, dict)
    assert decision["counterfactual_feasibility_demonstrated"] is True
    assert decision["current_physical_system_feasibility_demonstrated"] is False
    assert decision["realizable_scheduler_feasibility_demonstrated"] is False
    assert decision["ppo_can_now_claim_exact_target"] is False
    assert result["training_authorized"] is False
    assert result["test_split_opened"] is False


def test_derived_sufficient_thresholds_match_completed_frontier() -> None:
    result = _assessment()
    requirements = result["derived_sufficient_requirements"]
    assert isinstance(requirements, dict)

    expected = {
        "current_access_hybrid_duplication": 0.007673579657916391,
        "collision_removed_hybrid_duplication": 0.6566506332713811,
        "half_duplex_removed_hybrid_duplication": 0.010203347122800641,
        "both_removed_hybrid_duplication": 0.8453662581445446,
        "vlc_only_true_offload": 0.0001907862236438364,
    }
    for name, q_limit in expected.items():
        row = requirements[name]
        assert isinstance(row, dict)
        assert row["maximum_sufficient_auxiliary_residual_factor"] == pytest.approx(
            q_limit
        )
        assert row["minimum_sufficient_optical_rescue_probability"] == pytest.approx(
            1.0 - q_limit
        )


def test_passing_grid_uses_duplication_not_true_vlc_offload() -> None:
    result = _assessment()
    structure = result["policy_structure"]
    assert isinstance(structure, dict)
    assert structure["maximum_vlc_only_fraction_among_passing_grid_cells"] == 0.0
    assert structure["passing_grid_cells_are_true_rf_offload"] is False


def test_collision_removed_bound_flags_unchanged_pool_overload() -> None:
    result = _assessment()
    warning = result["collision_removed_pool_warning"]
    assert isinstance(warning, dict)
    assert warning["overloaded_densities"] == [10.0, 20.0, 30.0]
    rows = warning["densities"]
    assert isinstance(rows, list)
    assert rows[1]["mean_local_pool_utilization"] == pytest.approx(1.867209617289875)
    assert rows[2]["mean_local_pool_utilization"] == pytest.approx(2.9847174610623597)
