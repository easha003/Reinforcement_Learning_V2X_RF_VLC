"""Diagnostic-only risk kernel for the reliability-recovery frontier.

This module transforms already-defined conditional mechanism probabilities.
It does not alter channel propagation, population load, actions, observations,
or sampled outcomes.  No production rollout or training module imports it.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from hybrid_v2x_rl.core.errors import HybridV2XError
from hybrid_v2x_rl.core.policy_actions import (
    ActionResourceMap,
    PolicyAction,
    action_resources,
)


class ReliabilityRecoveryRiskError(HybridV2XError):
    """A counterfactual factor or input probability is invalid."""


def _probability(value: object, *, name: str) -> float:
    if (
        not isinstance(value, int | float)
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ReliabilityRecoveryRiskError(f"{name} must be a probability")
    return float(value)


@dataclass(frozen=True, slots=True)
class RecoveryIntervention:
    """One frozen optical-by-RF-access counterfactual cell."""

    optical_level_id: str
    rf_coordination_id: str
    auxiliary_residual_miss_factor: float
    collision_residual_factor: float
    half_duplex_residual_factor: float

    def __post_init__(self) -> None:
        if not self.optical_level_id or not self.rf_coordination_id:
            raise ReliabilityRecoveryRiskError(
                "counterfactual cell identities must be nonempty"
            )
        for name, value in (
            ("auxiliary residual miss factor", self.auxiliary_residual_miss_factor),
            ("collision residual factor", self.collision_residual_factor),
            ("half-duplex residual factor", self.half_duplex_residual_factor),
        ):
            _probability(value, name=name)

    @property
    def diagnostic_only(self) -> bool:
        return True

    @property
    def training_authorized(self) -> bool:
        return False


@dataclass(frozen=True, slots=True)
class CounterfactualMechanismRisks:
    """Mechanism-separated probabilities after one intervention."""

    collision_failure_probability: float
    half_duplex_failure_probability: float
    decoding_failure_probability: float
    rf_attempt_failure_probability: float
    primary_vlc_failure_probability: float
    combined_vlc_failure_probability: float

    def __post_init__(self) -> None:
        for name, value in (
            ("collision failure", self.collision_failure_probability),
            ("half-duplex failure", self.half_duplex_failure_probability),
            ("decoding failure", self.decoding_failure_probability),
            ("RF attempt failure", self.rf_attempt_failure_probability),
            ("primary VLC failure", self.primary_vlc_failure_probability),
            ("combined VLC failure", self.combined_vlc_failure_probability),
        ):
            _probability(value, name=name)


@dataclass(frozen=True, slots=True)
class CounterfactualActionRisk:
    """Conditional miss risk for one unchanged nine-action contract entry."""

    action: PolicyAction
    conditional_miss_probability: float
    mechanism_risks: CounterfactualMechanismRisks

    def __post_init__(self) -> None:
        if type(self.action) is not PolicyAction:
            raise ReliabilityRecoveryRiskError("action must be a PolicyAction")
        _probability(
            self.conditional_miss_probability,
            name="action conditional miss",
        )


def counterfactual_mechanism_risks(
    *,
    decoding_failure_probability: float,
    collision_failure_probability: float,
    half_duplex_failure_probability: float,
    primary_vlc_failure_probability: float,
    intervention: RecoveryIntervention,
) -> CounterfactualMechanismRisks:
    """Apply declared residual factors and compose one RF-attempt risk."""

    if not isinstance(intervention, RecoveryIntervention):
        raise ReliabilityRecoveryRiskError(
            "risk composition requires a RecoveryIntervention"
        )
    decoding = _probability(
        decoding_failure_probability, name="decoding failure"
    )
    collision = _probability(
        collision_failure_probability, name="collision failure"
    ) * intervention.collision_residual_factor
    half_duplex = _probability(
        half_duplex_failure_probability, name="half-duplex failure"
    ) * intervention.half_duplex_residual_factor
    primary_vlc = _probability(
        primary_vlc_failure_probability, name="primary VLC failure"
    )
    combined_vlc = primary_vlc * intervention.auxiliary_residual_miss_factor
    rf_attempt = 1.0 - (1.0 - collision) * (1.0 - half_duplex) * (
        1.0 - decoding
    )
    return CounterfactualMechanismRisks(
        collision_failure_probability=collision,
        half_duplex_failure_probability=half_duplex,
        decoding_failure_probability=decoding,
        rf_attempt_failure_probability=rf_attempt,
        primary_vlc_failure_probability=primary_vlc,
        combined_vlc_failure_probability=combined_vlc,
    )


def counterfactual_action_risk(
    action: PolicyAction,
    *,
    decoding_failure_probability: float,
    collision_failure_probability: float,
    half_duplex_failure_probability: float,
    primary_vlc_failure_probability: float,
    intervention: RecoveryIntervention,
) -> CounterfactualActionRisk:
    """Compose the declared action without changing its resource meaning."""

    if type(action) is not PolicyAction:
        raise ReliabilityRecoveryRiskError("action must be a PolicyAction")
    mechanisms = counterfactual_mechanism_risks(
        decoding_failure_probability=decoding_failure_probability,
        collision_failure_probability=collision_failure_probability,
        half_duplex_failure_probability=half_duplex_failure_probability,
        primary_vlc_failure_probability=primary_vlc_failure_probability,
        intervention=intervention,
    )
    resources = action_resources(action)
    risk = 1.0
    if resources.uses_rf:
        risk *= (
            mechanisms.rf_attempt_failure_probability
            ** resources.reserved_rf_attempts
        )
    if resources.uses_vlc:
        risk *= mechanisms.combined_vlc_failure_probability
    return CounterfactualActionRisk(
        action=action,
        conditional_miss_probability=float(min(1.0, max(0.0, risk))),
        mechanism_risks=mechanisms,
    )


def rank_counterfactual_actions(
    actions: Iterable[PolicyAction],
    *,
    resource_map: ActionResourceMap,
    decoding_failure_probability: float,
    collision_failure_probability: float,
    half_duplex_failure_probability: float,
    primary_vlc_failure_probability: float,
    intervention: RecoveryIntervention,
) -> tuple[CounterfactualActionRisk, ...]:
    """Rank allowed actions by risk, activation cost, RF use, and index."""

    if not isinstance(resource_map, ActionResourceMap):
        raise ReliabilityRecoveryRiskError("ranking requires an ActionResourceMap")
    supplied = tuple(actions)
    if not supplied or any(type(action) is not PolicyAction for action in supplied):
        raise ReliabilityRecoveryRiskError(
            "ranking requires one or more PolicyAction values"
        )
    if len(set(supplied)) != len(supplied):
        raise ReliabilityRecoveryRiskError("ranking actions must be unique")
    rows = tuple(
        counterfactual_action_risk(
            action,
            decoding_failure_probability=decoding_failure_probability,
            collision_failure_probability=collision_failure_probability,
            half_duplex_failure_probability=half_duplex_failure_probability,
            primary_vlc_failure_probability=primary_vlc_failure_probability,
            intervention=intervention,
        )
        for action in supplied
    )
    return tuple(
        sorted(
            rows,
            key=lambda row: (
                row.conditional_miss_probability,
                resource_map.activation_cost(row.action),
                action_resources(row.action).reserved_rf_attempts,
                int(row.action),
            ),
        )
    )


__all__ = [
    "CounterfactualActionRisk",
    "CounterfactualMechanismRisks",
    "RecoveryIntervention",
    "ReliabilityRecoveryRiskError",
    "counterfactual_action_risk",
    "counterfactual_mechanism_risks",
    "rank_counterfactual_actions",
]
