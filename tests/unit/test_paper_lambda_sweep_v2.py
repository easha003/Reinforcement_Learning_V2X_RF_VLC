from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from run_paper_lambda_sweep_v2 import RUNS, _point, run_config  # noqa: E402
from run_paper_three_arm_training import campaign_config  # noqa: E402

from hybrid_v2x_rl.config import config_hash  # noqa: E402


@pytest.mark.parametrize("run", sorted(RUNS))
def test_only_lambda_budget_and_labels_change(run: str) -> None:
    penalty, seed, transitions = RUNS[run]
    base = campaign_config(ROOT, arm="unguided", seed=seed)
    swept = run_config(ROOT, run)
    for multiplier in swept.training.density_multipliers:
        assert multiplier.initial_value == multiplier.maximum == float(penalty)
        assert multiplier.learning_rate == 1e-12
    assert swept.training.total_transitions_per_seed == transitions
    restored = swept.training.model_copy(update={
        "density_multipliers": base.training.density_multipliers,
        "total_transitions_per_seed": base.training.total_transitions_per_seed,
    })
    assert restored == base.training
    assert swept.model_copy(update={"training": base.training, "project": base.project}) == base
    assert config_hash(swept) != config_hash(base)


def test_run_configs_are_distinct() -> None:
    assert len({config_hash(run_config(ROOT, run)) for run in RUNS}) == len(RUNS)


def test_point_is_packet_weighted_and_seed_averaged() -> None:
    a = {"t1": {"risk": 1.0, "packets": 10.0, "rf": 20.0},
         "t2": {"risk": 3.0, "packets": 30.0, "rf": 30.0}}
    b = {"t1": {"risk": 0.0, "packets": 10.0, "rf": 10.0},
         "t2": {"risk": 0.0, "packets": 30.0, "rf": 30.0}}
    point = _point([a, b], {10: ["t1", "t2"]})
    assert point[10][0] == pytest.approx((4.0 / 40.0 + 0.0) / 2)
    assert point[10][1] == pytest.approx((50.0 / 40.0 + 40.0 / 40.0) / 2)
    resampled = _point([a], {10: ["t1", "t1"]})
    assert resampled[10] == pytest.approx((0.1, 2.0))
