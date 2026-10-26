"""T3 comparison and uncertainty rules are frozen before validation is opened."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location(
    "run_causal_teacher_t3", ROOT / "scripts/run_causal_teacher_t3.py"
)
assert SPEC is not None and SPEC.loader is not None
t3 = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = t3
SPEC.loader.exec_module(t3)


def _densities(miss: float, rf: float = 2.0, cost: float = 3.0):
    return {density: {"conditional_miss": miss, "rf_reservations": rf, "mean_cost": cost}
            for density in (10, 20, 30)}


def _results():
    values = {f"guided-{i:03d}": _densities(0.0095) for i in range(1, 10)}
    values.update({f"unguided-{i:03d}": _densities(0.0090) for i in range(1, 10)})
    values["guided-005"] = _densities(0.0080)
    values["unguided-004"] = _densities(0.0085)
    values["causal"] = _densities(0.0100)
    values["imitation"] = _densities(0.0092)
    values["fixed-dup4"] = _densities(0.0110)
    return values


def test_t3_declaration_does_not_open_fresh_confirmation_or_test():
    declaration = t3.settings(ROOT)
    assert declaration["development_replicates"] == [0, 101, 102, 103]
    assert declaration["frames_per_window"] == 8
    assert not declaration["test_split_authorized"]
    assert not declaration["fresh_confirmation_authorized"]
    assert not declaration["automatic_full_training_authorized"]


def test_frozen_ppo_requires_its_declared_evaluation_split_without_truth():
    def decision(split: str) -> SimpleNamespace:
        return SimpleNamespace(
            frame=SimpleNamespace(split=split),
            actor_frame=SimpleNamespace(rows=()),
            population_size=0,
        )

    development = t3.FrozenPPOPolicy(None, "development")
    independent = t3.FrozenPPOPolicy(None, "independent", allowed_split="test")
    assert development.select_actions(decision("validation"), channel_truth=None) == ()
    assert independent.select_actions(decision("test"), channel_truth=None) == ()
    with pytest.raises(ValueError, match="causal validation decisions only"):
        development.select_actions(decision("test"), channel_truth=None)
    with pytest.raises(ValueError, match="causal test decisions only"):
        independent.select_actions(decision("validation"), channel_truth=None)
    with pytest.raises(ValueError, match="causal test decisions only"):
        independent.select_actions(decision("train"), channel_truth=None)
    with pytest.raises(ValueError, match="causal test decisions only"):
        independent.select_actions(decision("test"), channel_truth={})
    with pytest.raises(ValueError, match="only validation or test"):
        t3.FrozenPPOPolicy(None, "training", allowed_split="train")


def test_screen_uses_strongest_unguided_and_all_resource_guards():
    values = _results()
    result = t3.screen(values, t3.settings(ROOT))
    assert result["verdict"] == "PROCEED_TO_T4"
    assert result["selected_guided_checkpoint"] == "guided-005"
    assert result["strongest_unguided_checkpoint"] == "unguided-004"
    values["guided-005"] = _densities(0.0080, rf=2.11)
    result = t3.screen(values, t3.settings(ROOT))
    assert result["verdict"] == "STOP_AFTER_T3"
    assert not result["checks_by_guided_checkpoint"]["guided-005"]["rf_reservations_within_5pct"]
    assert not result["fresh_confirmation_authorized"]


def test_screen_rejects_one_density_regression_even_if_mean_improves():
    values = _results()
    values["guided-005"] = _densities(0.0080)
    values["guided-005"][30]["conditional_miss"] = 0.0111
    result = t3.screen(values, t3.settings(ROOT))
    assert result["verdict"] == "STOP_AFTER_T3"
    assert not result["checks_by_guided_checkpoint"]["guided-005"]["no_density_regression_over_10pct"]


def test_paired_bootstrap_requires_identical_trace_packet_populations():
    def windows(delta: float):
        return [{"frames": [{"trace_id": f"synthetic-d{d}-validation-{r:03d}",
                              "density": d, "packets": 100, "risk_sum": 1.0 + delta}]}
                for d in (10, 20, 30) for r in (0, 101, 102, 103)]
    paired = t3.paired_trace_bootstrap(windows(-0.1), windows(0.0), replicates=100, seed=7)
    assert all(row["point_difference"] == pytest.approx(-0.001) for row in paired.values())
    broken = windows(0.0)
    broken[0]["frames"][0]["packets"] = 99
    with pytest.raises(ValueError, match="paired T3 traces"):
        t3.paired_trace_bootstrap(windows(-0.1), broken, replicates=100, seed=7)
