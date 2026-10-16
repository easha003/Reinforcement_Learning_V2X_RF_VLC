"""Pure accounting and structural checks for the VD1 baseline audit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hybrid_v2x_rl.agents.vlc_diversity_baseline_audit import (
    VLC_DIVERSITY_BASELINE_AUDIT_PROGRESS_SCHEMA,
    VLC_DIVERSITY_BASELINE_AUDIT_SCHEMA,
    VlcDiversityBaselineAuditError,
    complementarity_gain,
    load_vlc_diversity_baseline_audit_progress,
    local_load_regime,
    minimum_perfect_rescues,
    structural_vlc_diversity_baseline_audit,
    write_vlc_diversity_baseline_audit_progress,
)
from hybrid_v2x_rl.agents.vlc_diversity_frontier import (
    VlcDiversityFrontierDeclaration,
    load_vlc_diversity_frontier_declaration,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DECLARATION = Path("configs/evaluation/vlc_diversity_frontier.yaml")


def _declaration() -> VlcDiversityFrontierDeclaration:
    return load_vlc_diversity_frontier_declaration(
        DECLARATION,
        project_root=PROJECT_ROOT,
        verify_evidence=True,
    )


def test_result_schema_is_versioned() -> None:
    assert VLC_DIVERSITY_BASELINE_AUDIT_SCHEMA.endswith(".v1")
    assert VLC_DIVERSITY_BASELINE_AUDIT_PROGRESS_SCHEMA.endswith(".v1")


@pytest.mark.parametrize(
    ("utilization", "expected"),
    (
        (0.0, "idle"),
        (0.25, "low-at-most-0p5"),
        (0.5, "low-at-most-0p5"),
        (0.75, "high-at-most-1p0"),
        (1.0, "high-at-most-1p0"),
        (1.01, "oversubscribed"),
    ),
)
def test_local_load_regimes_have_frozen_capacity_boundaries(
    utilization: float,
    expected: str,
) -> None:
    assert local_load_regime(utilization) == expected


def test_complementarity_is_one_minus_duplicate_over_rf() -> None:
    gain = complementarity_gain(rf_risk=0.04, duplicate_risk=0.01)
    assert gain == pytest.approx(0.75)


def test_minimum_perfect_rescues_uses_highest_risk_rows() -> None:
    assert minimum_perfect_rescues((0.1, 0.4, 0.2), required_reduction=0.55) == 2
    assert minimum_perfect_rescues((0.1, 0.2), required_reduction=0.31) is None
    assert minimum_perfect_rescues((0.1,), required_reduction=0.0) == 0


def test_minimum_perfect_rescues_rejects_invalid_probability() -> None:
    with pytest.raises(VlcDiversityBaselineAuditError, match="risk is invalid"):
        minimum_perfect_rescues((1.1,), required_reduction=0.1)


def test_structural_audit_opens_no_channel_frames() -> None:
    report = structural_vlc_diversity_baseline_audit(
        _declaration(),
        project_root=PROJECT_ROOT,
    )

    assert report["validation_windows"] == 9
    assert report["validation_frames_per_action"] == 144
    assert report["expected_action_cells"] == 9
    assert report["channel_frames_evaluated"] == 0
    assert report["actor_used"] is False
    assert report["training_performed"] is False
    assert report["test_split_opened"] is False


def test_progress_round_trips_an_ordered_action_prefix(tmp_path: Path) -> None:
    declaration = _declaration()
    cells = (
        {"cell_id": "10ms-vd1__VLC", "value": 1},
        {"cell_id": "10ms-vd1__RF-1", "value": 2},
    )
    path = write_vlc_diversity_baseline_audit_progress(
        tmp_path / "vd1.progress.json",
        declaration=declaration,
        cells=cells,
    )

    assert load_vlc_diversity_baseline_audit_progress(path, declaration=declaration) == cells
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["completed_cells"][0]["cell_id"] = "10ms-vd1__RF-1"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(VlcDiversityBaselineAuditError, match="ordered canonical"):
        load_vlc_diversity_baseline_audit_progress(path, declaration=declaration)
