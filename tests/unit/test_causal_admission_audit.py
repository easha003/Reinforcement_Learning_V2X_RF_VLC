"""Standalone diagnostic guards; frozen PPO package sources stay untouched."""

from __future__ import annotations

import importlib.util
import math
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hybrid_v2x_rl.core.policy_actions import PolicyAction

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("causal_admission_audit", ROOT / "scripts/run_causal_admission_audit.py")
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = audit
SPEC.loader.exec_module(audit)


@pytest.mark.parametrize("usable,action,risk,expected", [
    (True, PolicyAction.VLC, 1e-4, "safe_admission"),
    (True, PolicyAction.VLC, 1.01e-4, "unsafe_admission"),
    (True, PolicyAction.DUP_4, 1e-4, "missed_offload"),
    (True, PolicyAction.DUP_4, 1, "needed_backup"),
    (False, PolicyAction.DUP_4, 0, "missing_observation"),
    (False, PolicyAction.DUP_4, 1, "missing_observation"),
])
def test_decision_categories(usable, action, risk, expected):
    assert audit.classify(usable, action, risk) == expected


def test_missing_observation_cannot_be_repaired_using_truth():
    with pytest.raises(ValueError, match="fallback"):
        audit.classify(False, PolicyAction.VLC, 0)
    with pytest.raises(ValueError, match="limited"):
        audit.classify(True, PolicyAction.RF_4, 0)
    actions = (PolicyAction.VLC, PolicyAction.DUP_4, PolicyAction.DUP_4)
    groups = ("unsafe_admission", "missed_offload", "missing_observation")
    cases = audit.repaired_actions(actions, groups)
    assert cases["causal"] == actions
    assert cases["repair_unsafe"] == (PolicyAction.DUP_4,) * 3
    assert cases["repair_missed"] == (PolicyAction.VLC, PolicyAction.VLC, PolicyAction.DUP_4)
    assert cases["oracle"] == (PolicyAction.DUP_4, PolicyAction.VLC, PolicyAction.DUP_4)


@pytest.mark.parametrize("probabilities", [(0, 0, 0), (1, 1, 1), (.2, .3, .4), (1e-8, .9, .001)])
@pytest.mark.parametrize("attempts", [1, 4])
@pytest.mark.parametrize("optical", [0, .01, 1])
def test_rf_shares_are_nonnegative_and_additive(probabilities, attempts, optical):
    shares = audit.mechanism_shares(probabilities, attempts, optical)
    assert min(shares.values()) >= 0
    assert sum(shares.values()) == pytest.approx(optical * (1 - math.prod(1 - p for p in probabilities)) ** attempts, abs=1e-15)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_pure_mechanism_and_symmetry(index):
    probabilities = tuple(.2 if i == index else 0 for i in range(3))
    shares = audit.mechanism_shares(probabilities, 4, .5)
    assert shares[audit.MECHANISMS[index]] == pytest.approx(.5 * .2**4)
    assert all(value == 0 for name, value in shares.items() if name != audit.MECHANISMS[index])
    symmetric = list(audit.mechanism_shares((.2, .2, .2), 4, .5).values())
    assert symmetric == pytest.approx([symmetric[0]] * 3, abs=1e-15)


def test_gap_shares_keep_signed_population_interactions():
    risks = dict(zip(audit.POLICIES, [.01, .02, .001, .002], strict=True))
    shares = audit.gap_shares(risks)
    assert shares["unsafe_admission"] < 0  # More RF load can outweigh a local repair.
    assert sum(shares.values()) == pytest.approx(.008)


def test_audit_rejects_training_and_missing_truth_before_policy_access():
    probe = audit.AdmissionAudit(None, None)
    for split, truth in (("train", {}), ("test", {}), ("validation", None)):
        with pytest.raises(ValueError, match="validation-only"):
            probe.select_actions(SimpleNamespace(frame=SimpleNamespace(split=split)), channel_truth=truth)


def test_causal_policy_is_called_without_truth_before_diagnostic_access(monkeypatch):
    class SentinelError(Exception):
        pass

    calls = []

    def select(self, decision, *, channel_truth):
        calls.append(channel_truth)
        raise SentinelError

    monkeypatch.setattr(audit.CausalOpticalOffload, "select_actions", select)
    probe = audit.AdmissionAudit(None, None)
    with pytest.raises(SentinelError):
        probe.select_actions(SimpleNamespace(frame=SimpleNamespace(split="validation")), channel_truth={})
    assert calls == [None]


def make_frame(n, risk, index):
    rows = [{"pair_id": f"p{i}", "group": "safe_admission", "usable": True, "action": "VLC",
             "risk": risk, "sampled_miss": 0, "estimated_optical_risk": risk,
             "true_optical_risk": risk, "rf_risk_shares": {}, "optical_cause": "decoding"} for i in range(n)]
    metrics = {"risk_sum": n * risk, "cost_sum": n, "misses": 0, "rf_attempts": 0,
               "service_denied": 0, "action_counts": {"VLC": n}}
    return {"trace_id": "fixture", "frame_index": index, "density": 10, "packets": n,
            "rows": rows, "policies": {k: metrics.copy() for k in audit.POLICIES}}


def test_summary_uses_packet_weighting_and_empty_groups():
    frames = [make_frame(1, 0, 0), make_frame(3, 1e-4, 1)]
    data = audit.summarize(frames)[0]
    assert data["policies"]["causal"]["mean_miss"] == pytest.approx(7.5e-5)
    assert data["decision_partitions"]["missing_observation"]["packets"] == 0
    assert sum(b["packets"] for b in data["calibration_bins"]) == 4
    assert data["rf_backup_mechanism_shares"] == dict.fromkeys(audit.MECHANISMS, 0)
    bad = deepcopy(frames)
    bad[0]["packets"] = 3
    with pytest.raises(ValueError, match="count"):
        audit.summarize(bad)


@pytest.mark.parametrize("key", ["risk_sum", "misses", "rf_attempts", "service_denied", "action_counts"])
def test_preflight_reconciliation_fails_closed(key):
    f = make_frame(1, 1e-5, 0)
    previous = deepcopy(f)
    previous["policies"] = {"causal-offload": deepcopy(f["policies"]["causal"]),
                            "oracle-offload": deepcopy(f["policies"]["oracle"])}
    reference = {"frames": [previous]}
    audit.reconcile([f], reference)
    previous["policies"]["causal-offload"][key] = {"DUP-4": 1} if key == "action_counts" else 123
    with pytest.raises(ValueError, match="matched"):
        audit.reconcile([f], reference)


def test_report_keeps_diagnostic_limitations(tmp_path):
    result = {"densities": audit.summarize([make_frame(2, 1e-5, 0)]), "provenance": {"preflight_sha256": "test"}}
    path = tmp_path / "report.md"
    audit.write_report(path, result)
    report = path.read_text()
    assert "not deployable policies" in report
    assert "not an irreducible causal" in report
    assert "Full PPO remains paused" in report


def test_frozen_logit_regression_is_not_mean_risk_calibration():
    """Document the current limitation with a tiny artificial example, not a fit to traces."""
    features = np.zeros((40, len(audit.OPTICAL_ESTIMATOR_FEATURES)))
    risks = np.asarray([0.] * 36 + [1.] * 4)
    estimator = audit.SupervisedOpticalRiskEstimator.fit(features, risks, columns=audit.OPTICAL_ESTIMATOR_FEATURES)
    predicted = estimator.predict(features[:1], columns=audit.OPTICAL_ESTIMATOR_FEATURES)[0]
    assert risks.mean() == pytest.approx(.1)
    assert predicted == pytest.approx(1.5848693418704077e-5)
    assert predicted < audit.THRESHOLD < risks.mean()
