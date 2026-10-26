from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from run_paper_lambda_sweep import LAMBDAS, sweep_config  # noqa: E402
from run_paper_three_arm_training import campaign_config  # noqa: E402

from hybrid_v2x_rl.agents.dual_ascent import projected_dual_ascent  # noqa: E402
from hybrid_v2x_rl.config import config_hash  # noqa: E402


@pytest.mark.parametrize("penalty", LAMBDAS)
def test_only_multipliers_and_labels_change(penalty: int) -> None:
    base = campaign_config(ROOT, arm="unguided", seed=1101)
    swept = sweep_config(ROOT, penalty)
    for multiplier in swept.training.density_multipliers:
        assert multiplier.initial_value == multiplier.maximum == float(penalty)
        assert multiplier.learning_rate == 1e-12
    restored = swept.training.model_copy(
        update={"density_multipliers": base.training.density_multipliers}
    )
    assert restored == base.training
    assert swept.model_copy(update={
        "training": base.training, "project": base.project,
    }) == base
    assert config_hash(swept) != config_hash(base)


@pytest.mark.parametrize("estimate", [0.0, 0.005, 0.009, 1.0])
def test_pinned_lambda_does_not_move(estimate: float) -> None:
    for penalty in LAMBDAS:
        updated = projected_dual_ascent(
            current=float(penalty), learning_rate=1e-12, estimated_cost=estimate,
            miss_budget=0.005, maximum=float(penalty),
        )
        assert updated == pytest.approx(float(penalty), rel=1e-12)


def test_undeclared_lambda_rejected() -> None:
    with pytest.raises(ValueError):
        sweep_config(ROOT, 10)
