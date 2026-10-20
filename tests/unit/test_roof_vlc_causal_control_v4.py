"""Accounting and frozen-threshold checks for roof causal control."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from evaluate_roof_causal_control_v4 import _aggregate, _thresholds  # noqa: E402
from evaluate_roof_causal_cutoff_v4 import _aggregate as cutoff_aggregate  # noqa: E402


def test_training_selection_thresholds_require_all_densities() -> None:
    predictor = {"risk_rows": [
        {"predictor": "mlp-full-actor", "density": density,
         "training_selection_offload_fraction": 0.4,
         "score_threshold": density / 1000}
        for density in (10, 20, 30)
    ]}
    assert _thresholds(predictor, 0.4) == {10: 0.01, 20: 0.02, 30: 0.03}
    with pytest.raises(ValueError):
        _thresholds({"risk_rows": predictor["risk_rows"][:2]}, 0.4)


def test_sequential_aggregates_reconcile_packet_and_resource_counts() -> None:
    report = {"transitions": 10, "action_counts": [5, 0, 0, 0, 0, 0, 0, 0, 5],
              "reserved_rf_attempts": 20, "vlc_activations": 10,
              "conditional_risk_sum": 0.01, "misses": 0}
    control = _aggregate([{"density": 20, "fraction": 0.4, "report": report}
                          for _ in range(3)], 20, 0.4)
    cutoff = cutoff_aggregate([{"density": 20, "report": report}
                               for _ in range(3)], 20)
    for row in (control, cutoff):
        assert row["packets"] == 30
        assert row["mean_miss"] == pytest.approx(0.001)
        assert row["mean_rf_attempts"] == pytest.approx(2.0)
        assert row["mean_cost"] == pytest.approx(11.0)
        assert row["action_counts"] == {"VLC": 15, "DUP-4": 15}
