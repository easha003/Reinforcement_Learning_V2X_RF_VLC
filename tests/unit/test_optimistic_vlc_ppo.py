"""Preflight configuration, budget and actor-information guards."""

from pathlib import Path

import pytest

from hybrid_v2x_rl.agents.optimistic_vlc_ppo import (
    CausalOpticalOffload,
    choose_budget,
    load_profile,
    training_windows,
)
from hybrid_v2x_rl.config import config_hash
from hybrid_v2x_rl.mean_field.frames import TraceCatalog


def test_budget_rule_is_explicit_and_fails_closed() -> None:
    assert choose_budget(0.00023) == 0.001
    assert choose_budget(0.008) == 0.01
    assert choose_budget(0.009) == 0.03
    for invalid in (float("nan"), -0.1, 0.9):
        with pytest.raises(ValueError):
            choose_budget(invalid)


def test_training_profiles_are_distinct_and_keep_scientific_target() -> None:
    root = Path(__file__).resolve().parents[2]
    roof = load_profile(root, final_budget=0.01)
    primary = load_profile(root, profile="primary-serial-v1", final_budget=0.01)
    assert config_hash(roof) != config_hash(primary)
    assert roof.cost.vlc_activation == 9
    assert primary.cost.vlc_activation == 1
    assert roof.service.miss_budget == primary.service.miss_budget == 1e-4
    assert roof.training.curriculum[-1].miss_budget == 0.01
    assert roof.training.total_transitions_per_seed == 10_000_000
    with pytest.raises(ValueError):
        load_profile(root, final_budget=0.0001)


def test_causal_policy_rejects_privileged_mapping_before_any_estimator_access() -> None:
    policy = CausalOpticalOffload(estimator=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must not receive channel truth"):
        policy.select_actions(None, channel_truth={})  # type: ignore[arg-type]


def test_training_windows_cover_each_density_independent_of_catalog_order() -> None:
    root = Path(__file__).resolve().parents[2]
    config = load_profile(root)
    catalog = TraceCatalog.from_splits(Path("unused-trace-root"), config.environment.splits)
    selected = training_windows(catalog)
    reversed_selection = training_windows(TraceCatalog(tuple(reversed(catalog.sources))))
    assert {s.trace_id: start for s, start in selected} == {
        s.trace_id: start for s, start in reversed_selection
    }
    for density in (10, 20, 30):
        assert sorted(start for s, start in selected if s.density == density) == [0, 4492, 8984]
    with pytest.raises(ValueError, match="three independent"):
        training_windows(TraceCatalog(catalog.sources[1:]))
