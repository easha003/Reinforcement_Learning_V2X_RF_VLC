"""A label-free heuristic may read geometry, never test truth or fitted risk."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from analyze_paper_geometry_development import analyze, paired_intervals
from paper_geometry_heuristic import GeometryRF2Heuristic, policy_from_declaration
from run_paper_geometry_development import _check_window

from hybrid_v2x_rl.core.policy_actions import PolicyAction
from hybrid_v2x_rl.mean_field.frames import FrameTraceSource

ROOT = Path(__file__).resolve().parents[2]


def _decision(rows: list[tuple[float, float, float] | None]) -> SimpleNamespace:
    allowed: list[PolicyAction] = []
    mask = SimpleNamespace(require_allowed=allowed.append)
    return SimpleNamespace(
        columns=("pair_distance", "optical_fov_margin", "path_spans_junction"),
        action_space=SimpleNamespace(mask=mask),
        actor_frame=SimpleNamespace(
            rows=tuple(SimpleNamespace(values=row) for row in rows)
        ),
        allowed_checked=allowed,
    )


def test_paper_rule_uses_only_short_aligned_nonjunction_geometry() -> None:
    policy = policy_from_declaration(ROOT)
    decision = _decision(
        [
            (9.49, 0.91, 0.0),
            (9.5, 0.91, 0.0),
            (9.49, 0.9, 0.0),
            (9.49, 0.91, 1.0),
            None,
        ]
    )
    assert policy.select_actions(decision, channel_truth=None) == (
        PolicyAction.VLC,
        PolicyAction.RF_2,
        PolicyAction.RF_2,
        PolicyAction.RF_2,
        None,
    )
    assert decision.allowed_checked == [PolicyAction.VLC, PolicyAction.RF_2]
    assert not policy.requires_oracle_truth


def test_paper_rule_rejects_oracle_truth_and_invalid_thresholds() -> None:
    policy = GeometryRF2Heuristic()
    with pytest.raises(ValueError, match="must not receive oracle truth"):
        policy.select_actions(_decision([]), channel_truth={})
    with pytest.raises(ValueError, match="invalid geometry"):
        GeometryRF2Heuristic(reach_m=0)


def test_geometry_analysis_refuses_incomplete_result(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="incomplete"):
        analyze(tmp_path)


def test_window_validator_allows_only_the_common_no_observation_fallback(tmp_path: Path) -> None:
    source = FrameTraceSource.discover(
        tmp_path / "synthetic-d10-validation-000", expected_split="validation"
    )
    window = {
        "manifest_sha256": "a" * 64,
        "policy": "geometry-vlc-rf2",
        "trace_id": source.trace_id,
        "start": 0,
        "own_sequential_feedback": True,
        "matched_tape_fingerprint": "tape",
        "frames": [{
            "trace_id": source.trace_id,
            "density": 10,
            "frame_index": 0,
            "packets": 1,
            "action_counts": {"DUP-4": 1},
        }],
    }
    _check_window(
        window, digest="a" * 64, source=source, start=0, frame_count=1,
        reference_tape="tape",
    )
    window["frames"][0]["action_counts"] = {"RF-3": 1}
    with pytest.raises(ValueError, match="identity/coverage/tape"):
        _check_window(
            window, digest="a" * 64, source=source, start=0, frame_count=1,
            reference_tape="tape",
        )


def test_development_uncertainty_pairs_whole_traces() -> None:
    names = [
        "geometry-vlc-rf2",
        "causal-t4-DUP-2",
        *(f"guided-s{seed}-i010" for seed in range(1101, 1106)),
        *(f"unguided-s{seed}-i010" for seed in range(1101, 1106)),
    ]
    totals = {}
    for name in names:
        rf = 1.0 if name == "geometry-vlc-rf2" else 0.8
        risk = 0.4 if name == "geometry-vlc-rf2" else 0.3
        totals[name] = {
            density: {
                f"synthetic-d{density}-validation-{replicate:03d}": {
                    "risk": risk,
                    "rf": rf,
                    "packets": 100.0,
                }
                for replicate in range(4)
            }
            for density in (10, 20, 30)
        }
    report = paired_intervals(totals, replicates=100, seed=1)
    assert report["equal_density_rf_saving"]["guided"]["point"] == pytest.approx(0.002)
    assert report["equal_density_rf_saving"]["guided"]["lower95"] == pytest.approx(0.002)
    assert report["by_density"]["20"]["causal"]["mean_miss"] == pytest.approx(0.003)
