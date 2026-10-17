"""Invariant tests for the RR1 diagnostic-only risk kernel."""

from __future__ import annotations

from pathlib import Path

import pytest

from hybrid_v2x_rl.agents.reliability_recovery_risk import (
    RecoveryIntervention,
    ReliabilityRecoveryRiskError,
    counterfactual_action_risk,
    counterfactual_mechanism_risks,
    rank_counterfactual_actions,
)
from hybrid_v2x_rl.core.policy_actions import (
    ACTION_CONTRACT_VERSION,
    ActionResourceMap,
    PolicyAction,
)

RESOURCE_MAP = ActionResourceMap(
    contract_version=ACTION_CONTRACT_VERSION,
    rf_activation_cost=1.0,
    vlc_activation_cost=1.0,
)
CURRENT = RecoveryIntervention(
    optical_level_id="aux-none",
    rf_coordination_id="current-access",
    auxiliary_residual_miss_factor=1.0,
    collision_residual_factor=1.0,
    half_duplex_residual_factor=1.0,
)


def _risk(action: PolicyAction, intervention: RecoveryIntervention) -> float:
    return counterfactual_action_risk(
        action,
        decoding_failure_probability=0.2,
        collision_failure_probability=0.1,
        half_duplex_failure_probability=0.25,
        primary_vlc_failure_probability=0.4,
        intervention=intervention,
    ).conditional_miss_probability


def test_identity_cell_reproduces_current_probability_composition() -> None:
    mechanisms = counterfactual_mechanism_risks(
        decoding_failure_probability=0.2,
        collision_failure_probability=0.1,
        half_duplex_failure_probability=0.25,
        primary_vlc_failure_probability=0.4,
        intervention=CURRENT,
    )

    expected_rf = 1.0 - (1.0 - 0.1) * (1.0 - 0.25) * (1.0 - 0.2)
    assert mechanisms.rf_attempt_failure_probability == pytest.approx(expected_rf)
    assert mechanisms.combined_vlc_failure_probability == pytest.approx(0.4)
    assert _risk(PolicyAction.DUP_4, CURRENT) == pytest.approx(
        expected_rf**4 * 0.4
    )


def test_perfect_access_removal_leaves_only_decoding_failure() -> None:
    perfect_access = RecoveryIntervention(
        optical_level_id="aux-none",
        rf_coordination_id="collision-and-half-duplex-removed-bound",
        auxiliary_residual_miss_factor=1.0,
        collision_residual_factor=0.0,
        half_duplex_residual_factor=0.0,
    )

    mechanisms = counterfactual_mechanism_risks(
        decoding_failure_probability=0.2,
        collision_failure_probability=0.9,
        half_duplex_failure_probability=0.8,
        primary_vlc_failure_probability=0.4,
        intervention=perfect_access,
    )
    assert mechanisms.collision_failure_probability == 0.0
    assert mechanisms.half_duplex_failure_probability == 0.0
    assert mechanisms.rf_attempt_failure_probability == pytest.approx(0.2)


def test_perfect_auxiliary_bound_leaves_zero_vlc_and_dup_risk() -> None:
    perfect_auxiliary = RecoveryIntervention(
        optical_level_id="aux-perfect-bound",
        rf_coordination_id="current-access",
        auxiliary_residual_miss_factor=0.0,
        collision_residual_factor=1.0,
        half_duplex_residual_factor=1.0,
    )

    assert _risk(PolicyAction.VLC, perfect_auxiliary) == 0.0
    assert _risk(PolicyAction.DUP_1, perfect_auxiliary) == 0.0
    assert _risk(PolicyAction.DUP_4, perfect_auxiliary) == 0.0
    assert _risk(PolicyAction.RF_4, perfect_auxiliary) > 0.0


def test_more_rescue_or_coordination_cannot_increase_action_risk() -> None:
    interventions = (
        CURRENT,
        RecoveryIntervention("aux-90", "current", 0.1, 1.0, 1.0),
        RecoveryIntervention("aux-90", "collision-removed", 0.1, 0.0, 1.0),
        RecoveryIntervention("aux-90", "both-removed", 0.1, 0.0, 0.0),
    )

    for action in (PolicyAction.RF_4, PolicyAction.VLC, PolicyAction.DUP_4):
        risks = [_risk(action, intervention) for intervention in interventions]
        assert risks == sorted(risks, reverse=True)


def test_rf_retry_and_duplication_exponents_are_unchanged() -> None:
    rf1 = _risk(PolicyAction.RF_1, CURRENT)
    vlc = _risk(PolicyAction.VLC, CURRENT)

    assert _risk(PolicyAction.RF_2, CURRENT) == pytest.approx(rf1**2)
    assert _risk(PolicyAction.RF_3, CURRENT) == pytest.approx(rf1**3)
    assert _risk(PolicyAction.RF_4, CURRENT) == pytest.approx(rf1**4)
    assert _risk(PolicyAction.DUP_3, CURRENT) == pytest.approx(rf1**3 * vlc)
    assert _risk(PolicyAction.DUP_4, CURRENT) == pytest.approx(rf1**4 * vlc)


def test_action_ranking_uses_risk_then_existing_resource_cost() -> None:
    ranked = rank_counterfactual_actions(
        tuple(PolicyAction),
        resource_map=RESOURCE_MAP,
        decoding_failure_probability=0.2,
        collision_failure_probability=0.1,
        half_duplex_failure_probability=0.25,
        primary_vlc_failure_probability=0.4,
        intervention=CURRENT,
    )
    perfect_auxiliary = RecoveryIntervention(
        "aux-perfect", "current", 0.0, 1.0, 1.0
    )
    perfect_ranked = rank_counterfactual_actions(
        tuple(PolicyAction),
        resource_map=RESOURCE_MAP,
        decoding_failure_probability=0.2,
        collision_failure_probability=0.1,
        half_duplex_failure_probability=0.25,
        primary_vlc_failure_probability=0.4,
        intervention=perfect_auxiliary,
    )

    assert ranked[0].action is PolicyAction.DUP_4
    assert perfect_ranked[0].action is PolicyAction.VLC


def test_kernel_is_explicitly_diagnostic_and_cannot_authorize_training() -> None:
    assert CURRENT.diagnostic_only is True
    assert CURRENT.training_authorized is False


def test_production_rollout_and_training_modules_do_not_import_kernel() -> None:
    root = Path(__file__).resolve().parents[2] / "src" / "hybrid_v2x_rl"
    production_paths = tuple((root / "env").rglob("*.py")) + (
        root / "agents" / "ppo.py",
        root / "agents" / "joint_training.py",
        root / "agents" / "trace_training.py",
        root / "agents" / "multi_training.py",
    )

    for path in production_paths:
        assert "reliability_recovery_risk" not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), True])
def test_invalid_residual_factors_fail_closed(value: object) -> None:
    with pytest.raises(ReliabilityRecoveryRiskError, match="must be a probability"):
        RecoveryIntervention(
            "aux",
            "rf",
            value,  # type: ignore[arg-type]
            1.0,
            1.0,
        )
