"""Small deterministic checks for the causal optical-admission audit."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from fit_roof_causal_predictor_v4 import _quantile_threshold, _risk_rows  # noqa: E402


def test_quantile_threshold_uses_training_scores_only() -> None:
    selection = np.asarray([0.01, 0.02, 0.03, 0.04])
    assert _quantile_threshold(selection, 0.5) == pytest.approx(0.03)
    with pytest.raises(ValueError):
        _quantile_threshold(selection, 0.0)


def test_optical_risk_contribution_is_per_all_packets() -> None:
    settings = {"offload_fractions": [0.5], "optical_risk_cutoff": 1e-4}
    select_scores = np.tile(np.asarray([0.01, 0.02, 0.03, 0.04]), 3)
    select_densities = np.repeat(np.asarray([10, 20, 30]), 4)
    validation_scores = select_scores.copy()
    validation_y = np.tile(np.asarray([1e-6, 0.2, 0.7, 0.8]), 3)
    rows = _risk_rows("test", settings, select_scores, select_densities,
                      validation_scores, validation_y, select_densities,
                      {10: 5, 20: 5, 30: 5})
    assert len(rows) == 3
    assert all(row["validation_admitted"] == 3 for row in rows)
    assert all(row["admitted_risk_above_1e_4"] == 2 for row in rows)
    assert all(row["optical_miss_contribution"] == pytest.approx(0.900001 / 5)
               for row in rows)
    assert all(row["oracle_same_count_optical_contribution"] == pytest.approx(0.900001 / 5)
               for row in rows)
