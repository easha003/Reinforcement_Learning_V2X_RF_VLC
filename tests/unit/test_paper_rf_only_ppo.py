"""Guards for the RF-only PPO retraining campaign."""

from pathlib import Path

import pytest
from paper_rf_only_ppo_job import LANES
from run_paper_rf_only_ppo import (
    LAMBDAS,
    RUNS,
    SEEDS,
    VLC_PRICE,
    priced_costs,
    run_config,
)
from run_paper_three_arm_training import campaign_config

from hybrid_v2x_rl.agents.optimistic_vlc_ppo import load_profile
from hybrid_v2x_rl.mean_field.optical_execution import (
    RF_ONLY_VLC_ACTIVATION_PRICE,
    declared_vlc_activation_prices,
    validate_optical_execution,
)

ROOT = Path(__file__).resolve().parents[2]


def test_declared_runs_cover_three_lambdas_and_five_seeds() -> None:
    assert LAMBDAS == (10, 30, 100)
    assert SEEDS == (1101, 1102, 1103, 1104, 1105)
    assert sorted(RUNS) == sorted(f"lambda{p}-seed{s}" for p in LAMBDAS for s in SEEDS)
    assert VLC_PRICE == RF_ONLY_VLC_ACTIVATION_PRICE == 0.01


def test_lanes_deal_every_run_exactly_once() -> None:
    runs = [run for lane in LANES.values() for run in lane]
    assert sorted(runs) == sorted(RUNS)
    assert sorted(len(lane) for lane in LANES.values()) == [7, 8]
    for lane in LANES.values():
        assert {RUNS[run][0] for run in lane[:3]} == set(LAMBDAS)


def test_run_config_changes_only_price_multipliers_and_label() -> None:
    config = run_config(ROOT, "lambda100-seed1102")
    base = campaign_config(ROOT, arm="unguided", seed=1102)
    assert config.cost.vlc_activation == 0.01
    assert config.cost.rf_activation == base.cost.rf_activation == 1.0
    for multiplier in config.training.density_multipliers:
        assert multiplier.initial_value == multiplier.maximum == 100.0
        assert multiplier.learning_rate == 1e-12
    assert config.project.experiment == "paper-rf-only-ppo-v1-lambda100-seed1102"
    for section in ("service", "vlc", "rf", "environment", "observation"):
        assert getattr(config, section) == getattr(base, section)
    unchanged = base.training.model_copy(
        update={"density_multipliers": config.training.density_multipliers}
    )
    assert config.training == unchanged
    with pytest.raises(ValueError):
        run_config(ROOT, "lambda300-seed1101")


def test_optical_contract_admits_only_declared_prices() -> None:
    primary = load_profile(ROOT, profile="primary-serial-v1")
    roof = load_profile(ROOT)
    assert declared_vlc_activation_prices("primary-serial-v1") == (1.0, 0.01)
    for price in (1.0, 0.01):
        validate_optical_execution(
            primary.model_copy(update={"cost": primary.cost.model_copy(
                update={"vlc_activation": price})})
        )
    for config, price in ((primary, 0.5), (primary, 9.0), (roof, 0.01)):
        with pytest.raises(ValueError):
            validate_optical_execution(
                config.model_copy(update={"cost": config.cost.model_copy(
                    update={"vlc_activation": price})})
            )


def test_priced_costs_count_vlc_and_duplication_as_optical_use() -> None:
    def row(rf: float, counts: dict[str, int]) -> dict[str, object]:
        return {"packets": sum(counts.values()), "rf_reservations": rf, "action_counts": counts}

    result = {
        10: row(1.5, {"VLC": 2, "RF-2": 1, "DUP-2": 1}),
        20: row(1.0, {"VLC": 1, "RF-1": 1}),
        30: row(0.5, {"DUP-1": 1, "VLC": 1}),
    }
    priced = priced_costs(result)
    assert priced["per_density"]["10"]["vlc_uses"] == 0.75
    assert priced["per_density"]["20"]["cost_at_1"] == 1.5
    assert priced["per_density"]["30"]["cost_at_0.5"] == 1.0
    assert priced["equal_density"]["cost_at_0"] == pytest.approx(1.0)
    assert priced["equal_density"]["cost_at_1"] == pytest.approx((2.25 + 1.5 + 1.5) / 3)
