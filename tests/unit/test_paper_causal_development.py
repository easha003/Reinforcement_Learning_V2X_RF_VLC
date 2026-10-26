"""P1 closure and P2 comparison preserve the frozen development boundary."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_paper_causal_development import paired_bootstrap  # noqa: E402
from audit_paper_causal_frontier import audit  # noqa: E402
from run_paper_causal_development import _summary, preflight  # noqa: E402


def test_p1_audit_reproduces_completed_selection():
    report = audit(ROOT)
    assert report["policies_verified"] == 49
    assert report["windows_verified"] == 441
    assert report["matched_tapes_verified"] == 9
    assert len(report["development_finalists"]) == 5
    assert report["budget_summary"]["0.005"]["representative"] == "causal-t4-DUP-2"
    assert not report["test_split_opened"]


def test_p2_preflight_reuses_only_frozen_development_data():
    checked = preflight(ROOT)
    assert len(checked["sources"]) == 12
    assert len(checked["tapes"]) == 36
    assert len(checked["specs"]) == 5
    assert len(checked["t3_report"]["results"]) == 21
    assert all(source.split == "validation" for source in checked["sources"])
    assert checked["manifest"]["test_split_opened"] is False
    assert checked["manifest"]["ppo_training_started"] is False


def test_budget_summary_requires_all_densities_and_reports_matched_risk_saving():
    def cells(misses: tuple[float, float, float], rf: float):
        return {
            str(density): {"conditional_miss": miss, "rf_reservations": rf, "mean_cost": rf + 1}
            for density, miss in zip((10, 20, 30), misses, strict=True)
        }

    result = _summary({
        "causal-t4-DUP-2": cells((0.004, 0.004, 0.004), 2),
        "unguided-001": cells((0.004, 0.0051, 0.004), 1),
        "unguided-002": cells((0.004, 0.004, 0.004), 1.5),
        "guided-001": cells((0.003, 0.003, 0.003), 1.2),
    }, [0.005])
    row = result["budgets"]["0.005"]
    assert row["lowest_rf_feasible"]["unguided_ppo"] == "unguided-002"
    assert row["lowest_rf_feasible"]["guided_ppo_descriptive"] == "guided-001"
    assert row["unguided_rf_saving_fraction_vs_causal"] == 0.25


def test_paired_bootstrap_resamples_traces_and_preserves_signs():
    def windows(risk: float, rf: int):
        return [
            {"frames": [{
                "density": density,
                "trace_id": f"synthetic-d{density}-validation-{replicate:03d}",
                "risk_sum": risk,
                "rf_reservations": rf,
                "packets": 100,
            }]}
            for density in (10, 20, 30)
            for replicate in (0, 101, 102, 103)
        ]

    intervals = paired_bootstrap(windows(0.4, 100), windows(0.2, 200))
    for row in intervals.values():
        assert abs(row["ppo_minus_causal_conditional_miss"]["point"] - 0.002) < 1e-12
        assert abs(row["causal_minus_ppo_rf_reservations"]["point"] - 1) < 1e-12
        assert row["paired_traces"] == 4
