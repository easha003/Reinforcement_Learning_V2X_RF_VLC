"""Frozen development checkpoint selection respects the 5e-3 budget."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "run_paper_three_arm_development", ROOT / "scripts/run_paper_three_arm_development.py"
)
assert SPEC is not None and SPEC.loader is not None
paper = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = paper
SPEC.loader.exec_module(paper)


def rows(misses: tuple[float, float, float], rf: float) -> dict[int, dict[str, float]]:
    return {
        density: {"conditional_miss": miss, "rf_reservations": rf}
        for density, miss in zip((10, 20, 30), misses, strict=True)
    }


def test_checkpoint_provenance_uses_zero_based_report_iteration(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint-iteration-000001.pt"
    checkpoint.write_bytes(b"paper checkpoint")
    report = {
        "iteration": 0,
        "checkpoint": {"path": str(checkpoint), "sha256": paper.sha256(checkpoint)},
    }
    paper.verify_checkpoint_provenance(report, checkpoint, ordinal=1)

    report["iteration"] = 1
    with pytest.raises(ValueError, match="paper checkpoint provenance mismatch"):
        paper.verify_checkpoint_provenance(report, checkpoint, ordinal=1)


def test_lowest_rf_is_selected_only_among_all_density_feasible_checkpoints() -> None:
    result = paper.select_checkpoint({
        "guided-s1101-i001": rows((0.003, 0.003, 0.003), 1.1),
        "guided-s1101-i002": rows((0.004, 0.004, 0.004), 0.8),
        "guided-s1101-i003": rows((0.004, 0.0051, 0.004), 0.5),
    })
    assert result["selected"] == "guided-s1101-i002"
    assert result["feasible_at_5e3"] is True
    assert result["feasible_checkpoint_count"] == 2


def test_minimum_worst_excess_is_selected_and_still_reported_infeasible() -> None:
    result = paper.select_checkpoint({
        "unguided-s1101-i001": rows((0.003, 0.0052, 0.003), 1.0),
        "unguided-s1101-i002": rows((0.003, 0.0054, 0.003), 0.5),
    })
    assert result["selected"] == "unguided-s1101-i001"
    assert result["feasible_at_5e3"] is False
    assert result["feasible_checkpoint_count"] == 0
    assert result["maximum_relative_excess"] > 0
