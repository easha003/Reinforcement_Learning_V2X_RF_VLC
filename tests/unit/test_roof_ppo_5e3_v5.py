"""Small prospective checks for the roof PPO 5e-3 pilot decision."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from evaluate_roof_ppo_5e3_v5 import _aggregate, pilot_gate  # noqa: E402
from run_roof_ppo_5e3_v5 import pilot_config, settings  # noqa: E402


def test_pilot_config_keeps_roof_physics_and_uses_5e3_target() -> None:
    config = pilot_config()
    assert config.vlc.execution_profile == "roof-eight-parallel-v3"
    assert config.service.payload_bytes == 300
    assert config.service.deadline_s == 0.01
    assert config.service.miss_budget == 0.005
    assert config.training.total_transitions_per_seed == 300000
    assert [stage.miss_budget for stage in config.training.curriculum] == [0.02, 0.01, 0.005]


def test_gate_requires_all_density_reliability_and_resource_saving() -> None:
    declared = settings()
    baseline = [{"density": d, "mean_miss": 0.003,
                 "mean_rf_attempts": rf, "mean_cost": 9 + rf}
                for d, rf in ((10, 3.0), (20, 2.0), (30, 1.0))]
    winning = [{"density": d, "mean_miss": 0.004,
                "mean_rf_attempts": rf * 0.9, "mean_cost": 9 + rf * 0.9}
               for d, rf in ((10, 3.0), (20, 2.0), (30, 1.0))]
    failing = [dict(row) for row in winning]
    failing[1]["mean_miss"] = 0.00501
    verdict = pilot_gate({"ppo-001": winning, "ppo-002": failing}, baseline, declared)
    assert verdict["verdict"] == "PILOT_SCREEN_PASS"
    assert verdict["selected_checkpoint"] == "ppo-001"
    assert verdict["checks_by_checkpoint"]["ppo-002"]["checks"][
        "all_density_miss_within_limit"] is False


def test_aggregate_counts_all_nine_actions_and_cost() -> None:
    report = {"transitions": 10, "action_counts": [5, 0, 0, 0, 0, 0, 0, 0, 5],
              "reserved_rf_attempts": 20, "vlc_activations": 10,
              "conditional_risk_sum": 0.01, "misses": 0}
    row = _aggregate([{"density": 20, "report": report} for _ in range(3)], 20)
    assert row["packets"] == 30
    assert row["mean_miss"] == pytest.approx(0.001)
    assert row["mean_rf_attempts"] == pytest.approx(2.0)
    assert row["mean_cost"] == pytest.approx(11.0)
    assert row["action_counts"] == {"VLC": 15, "DUP-4": 15}
