"""Frozen, label-free geometry heuristic for the paper comparison."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hybrid_v2x_rl.core.policy_actions import PolicyAction
from hybrid_v2x_rl.mean_field.policy_interface import (
    OracleChannelTruth,
    PolicyProposal,
    PopulationPolicyFrame,
)

DECLARATION = Path("configs/evaluation/paper_geometry_heuristic_v1.json")
NAME = "geometry-vlc-rf2"


def load_declaration(root: Path) -> dict[str, Any]:
    settings: dict[str, Any] = json.loads((root / DECLARATION).read_text(encoding="utf-8"))
    if (
        settings["schema"] != "hybrid-rf-vlc-rl.paper-geometry-heuristic.v1"
        or settings["policy_name"] != NAME
        or settings["profile"] != "primary-serial-v1"
        or settings["reach_m"] != 9.5
        or settings["minimum_fov_margin_rad"] != 0.9
        or settings["reject_junction_spanning_path"] is not True
        or settings["fallback_action"] != "RF-2"
        or settings["uses_oracle_truth"] is not False
        or settings["uses_fitted_risk_model"] is not False
    ):
        raise ValueError("paper geometry heuristic declaration changed")
    return settings


@dataclass(frozen=True, slots=True)
class GeometryRF2Heuristic:
    """Offload only short, aligned, non-junction paths; otherwise use RF-2."""

    reach_m: float = 9.5
    minimum_fov_margin_rad: float = 0.9
    name: str = NAME
    requires_oracle_truth: bool = False

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.reach_m)
            or self.reach_m <= 0
            or not math.isfinite(self.minimum_fov_margin_rad)
        ):
            raise ValueError("invalid geometry heuristic thresholds")

    def select_actions(
        self,
        decision: PopulationPolicyFrame,
        *,
        channel_truth: OracleChannelTruth | None,
    ) -> tuple[PolicyProposal, ...]:
        if channel_truth is not None:
            raise ValueError("geometry heuristic must not receive oracle truth")
        for action in (PolicyAction.VLC, PolicyAction.RF_2):
            decision.action_space.mask.require_allowed(action)
        columns = {
            name: decision.columns.index(name)
            for name in ("pair_distance", "optical_fov_margin", "path_spans_junction")
        }
        proposals: list[PolicyProposal] = []
        for row in decision.actor_frame.rows:
            values = row.values
            if values is None:
                proposals.append(None)
            elif (
                values[columns["pair_distance"]] < self.reach_m
                and values[columns["optical_fov_margin"]] > self.minimum_fov_margin_rad
                and values[columns["path_spans_junction"]] < 0.5
            ):
                proposals.append(PolicyAction.VLC)
            else:
                proposals.append(PolicyAction.RF_2)
        return tuple(proposals)


def policy_from_declaration(root: Path) -> GeometryRF2Heuristic:
    settings = load_declaration(root)
    return GeometryRF2Heuristic(
        reach_m=settings["reach_m"],
        minimum_fov_margin_rad=settings["minimum_fov_margin_rad"],
    )
