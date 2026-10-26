"""Guards for the final fresh-trace comparison (no test trace is read)."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from prepare_paper_final_test_traces import REPLICATES as GENERATED_REPLICATES
from prepare_paper_final_test_traces import trace_ids as generated_ids
from run_paper_final_test import (
    FAMILIES,
    PRIMARY_RULE,
    RULES,
    OracleOpticalAdmission,
    _interval,
    _point,
    resolve_family,
    trace_ids,
)

from hybrid_v2x_rl.core.policy_actions import PolicyAction

ROOT = Path(__file__).resolve().parents[2]


def test_fresh_traces_are_new_and_shared_by_generator_and_evaluator() -> None:
    assert len(trace_ids()) == 36
    assert sorted(trace_ids()) == sorted(generated_ids())
    assert min(GENERATED_REPLICATES) > 11


def test_roster_order_and_reference_families() -> None:
    assert FAMILIES[0] == "rules" and FAMILIES[-1] == "rf"
    assert PRIMARY_RULE in RULES
    assert [e["name"] for e in resolve_family(ROOT, "fixed")] == [
        "fixed-VLC", "fixed-RF-1", "fixed-RF-2", "fixed-RF-3", "fixed-RF-4",
        "fixed-DUP-1", "fixed-DUP-2", "fixed-DUP-3", "fixed-DUP-4",
    ]
    assert [e["threshold"] for e in resolve_family(ROOT, "oracle")] == [0.01, 0.001]
    assert resolve_family(ROOT, "uncalibrated")[0]["backup"] == "DUP-2"


def test_oracle_admits_vlc_only_below_true_optical_risk() -> None:
    pairs = [SimpleNamespace(pair_id=name) for name in ("a", "b", "c")]
    truth = {
        "a": SimpleNamespace(vlc_result=SimpleNamespace(total_failure_probability=0.0)),
        "b": SimpleNamespace(vlc_result=SimpleNamespace(total_failure_probability=0.01)),
        "c": SimpleNamespace(vlc_result=SimpleNamespace(total_failure_probability=0.02)),
    }
    oracle = OracleOpticalAdmission(0.01, PolicyAction.DUP_2, "oracle")
    decision = SimpleNamespace(frame=SimpleNamespace(pairs=pairs))
    assert oracle.select_actions(decision, channel_truth=truth) == (
        PolicyAction.VLC, PolicyAction.VLC, PolicyAction.DUP_2,
    )
    with pytest.raises(ValueError):
        oracle.select_actions(decision, channel_truth=None)


def test_point_averages_seeds_after_pooling_packets_per_seed() -> None:
    first = {"t1": {"risk": 1.0, "packets": 100, "rf": 100}, "t2": {"risk": 0.0, "packets": 300,
                                                                    "rf": 0}}
    second = {"t1": {"risk": 0.0, "packets": 100, "rf": 200}, "t2": {"risk": 2.0, "packets": 100,
                                                                     "rf": 0}}
    miss, rf = _point([first, second], ["t1", "t2"])
    assert miss == pytest.approx((1 / 400 + 2 / 200) / 2)
    assert rf == pytest.approx((100 / 400 + 200 / 200) / 2)
    assert _interval(list(range(1000))) == [25, 974]
