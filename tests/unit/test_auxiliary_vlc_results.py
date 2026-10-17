"""Regress the completed AV evidence when optional local artifacts are present.

These tests check accounting and scientific claims, not independent statistical
validation. The ordinary physics/scheduling tests need no campaign artifacts.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import read_json, sha256

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "artifacts/evaluations/auxiliary_vlc"


@pytest.fixture(scope="module")
def evidence() -> dict[str, Any]:
    if not (OUTPUT / "study.json").is_file():
        pytest.skip("optional completed AV validation artifacts are not installed")
    return {name: read_json(OUTPUT / f"{name}.json")
            for name in ("study", "resources", "propagation", "hard_states", "snapshot_manifest")}


def test_av_artifact_provenance_matches_evaluated_source(evidence: dict[str, Any]) -> None:
    provenance = evidence["study"]["provenance"]
    assert provenance == evidence["resources"]["provenance"]
    assert provenance == evidence["propagation"]["provenance"]
    assert provenance["snapshot_manifest_sha256"] == sha256(OUTPUT / "snapshot_manifest.json")
    assert provenance["declaration_sha256"] == sha256(
        ROOT / "configs/evaluation/auxiliary_vlc_offload.yaml"
    )
    for relative, digest in provenance["code_hashes"].items():
        assert sha256(ROOT / relative) == digest
    capture_digest = evidence["snapshot_manifest"]["provenance"]["capture_code_sha256"]
    capture_sources = (ROOT / "src/hybrid_v2x_rl/agents/auxiliary_vlc_capture.py",
                       OUTPUT / "capture_source.py.txt")
    assert any(path.is_file() and sha256(path) == capture_digest for path in capture_sources)


def test_av_grid_and_reservation_accounting(evidence: dict[str, Any]) -> None:
    rows = evidence["resources"]["rows"]
    assert Counter(row["density"] for row in rows) == {10: 32, 20: 32, 30: 32}
    assert len({(r["profile"], r["offload_threshold"], r["rf_attempts"], r["density"])
                for r in rows}) == len(rows)
    for row in rows:
        assert row["frames"] == 48
        assert sum(row["action_counts"].values()) == row["rows"]
        requested = sum(int(action.split("-")[1]) * count
                        for action, count in row["action_counts"].items() if action != "VLC")
        assert row["mean_requested_rf_attempts"] * row["rows"] == pytest.approx(requested)
        served = row["mean_served_rf_attempts"] * row["rows"]
        assert served == pytest.approx(requested - row["unserved_attempts"])
        assert 0 <= served <= requested
        assert row["vlc_only_fraction"] == pytest.approx(
            row["action_counts"].get("VLC", 0) / row["rows"]
        )
        lower = next(p["hybrid_lower_bound"] for p in evidence["propagation"]["rows"]
                     if p["profile"] == row["profile"] and p["density"] == row["density"])
        for mechanism in ("unscheduled", "scheduled"):
            risk = row[f"{mechanism}_mean_miss"]
            assert math.isfinite(risk) and 0 <= risk <= 1
            assert risk >= lower - 1e-15


def test_av_control_reconciles_and_offload_gain_precedes_auxiliary_hardware(
    evidence: dict[str, Any],
) -> None:
    for audit in evidence["hard_states"]["densities"]:
        def risk(threshold: float | None, *, density: float = audit["density"]) -> float:
            return float(next(r["unscheduled_mean_miss"] for r in evidence["resources"]["rows"]
                              if r["density"] == density and r["profile"] == "control"
                              and r["rf_attempts"] == 4 and r["offload_threshold"] == threshold))

        assert audit["baseline_reconciled"]
        assert risk(None) == pytest.approx(audit["baseline_dup4"], rel=1e-10, abs=1e-14)
        assert risk(1e-4) < risk(None)


def test_av_density20_obstruction_and_stage_verdicts(evidence: dict[str, Any]) -> None:
    audit = next(a for a in evidence["hard_states"]["densities"] if a["density"] == 20)
    hard = audit["hard_rows"]
    assert len(hard) == 3
    assert len({r["pair_id"] for r in hard}) == 1
    assert all(r["roof_blockage"]["building"] for r in hard)
    assert all(all(p == 1 for p in row["optical"].values()) for row in hard)
    contribution = math.fsum(r["rf4_risk"] for r in hard) / audit["rows"]
    assert contribution > 1e-4
    for row in evidence["propagation"]["rows"]:
        if row["density"] == 20:
            assert row["hybrid_lower_bound"] >= contribution - 1e-15
            assert not row["passes"]
    study = evidence["study"]
    assert not study["propagation_survivors"]
    assert not study["all_density_mean_target_met_in_evaluated_model"]
    assert not study["calibrated_hardware_feasibility_demonstrated"]
    assert not study["deployable_policy_feasibility_demonstrated"]
    assert not study["training_authorized"]
    assert not study["test_split_opened"]


def test_av_reported_best_is_best_in_declared_grid(evidence: dict[str, Any]) -> None:
    for name, best in evidence["study"]["best_common_profiles"].items():
        profile, mechanism = name.split("/")
        rows = [r for r in evidence["resources"]["rows"] if r["profile"] == profile]
        choices = {(r["offload_threshold"], r["rf_attempts"]) for r in rows}
        worst_per_choice = {
            choice: max(r[f"{mechanism}_mean_miss"] for r in rows
                        if (r["offload_threshold"], r["rf_attempts"]) == choice)
            for choice in choices
        }
        assert best["worst_density_mean"] == min(worst_per_choice.values())
        assert worst_per_choice[best["offload_threshold"], best["rf_attempts"]] == best[
            "worst_density_mean"
        ]
        matched = [r for r in rows if r["offload_threshold"] == best["offload_threshold"]
                   and r["rf_attempts"] == best["rf_attempts"]]
        assert best["densities"] == {
            str(float(r["density"])): r[f"{mechanism}_mean_miss"] for r in matched
        }
