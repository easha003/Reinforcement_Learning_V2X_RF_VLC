"""RR0 declaration and zero-frame dry-run tests."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from hybrid_v2x_rl.agents.reliability_recovery_frontier import (
    RELIABILITY_RECOVERY_DECLARATION_SCHEMA,
    ReliabilityRecoveryFrontierError,
    load_reliability_recovery_declaration,
    structural_reliability_recovery_dry_run,
)
from hybrid_v2x_rl.config.loader import load_yaml_file

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DECLARATION_PATH = Path(
    "configs/evaluation/reliability_recovery_frontier.yaml"
)


def _declaration():  # type: ignore[no-untyped-def]
    return load_reliability_recovery_declaration(
        DECLARATION_PATH,
        project_root=PROJECT_ROOT,
        verify_evidence=False,
    )


def _payload() -> dict[str, object]:
    loaded = load_yaml_file(PROJECT_ROOT / DECLARATION_PATH)
    assert isinstance(loaded, dict)
    return deepcopy(loaded)


def _write(tmp_path: Path, payload: dict[str, object]) -> Path:
    path = tmp_path / "reliability-recovery.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_declaration_freezes_objective_axes_and_monitor_interval() -> None:
    declaration = _declaration()

    assert declaration.payload_bytes == 300
    assert declaration.deadline_s == pytest.approx(0.010)
    assert declaration.miss_budget == pytest.approx(1e-4)
    assert declaration.densities == (10.0, 20.0, 30.0)
    assert declaration.stage_ids == ("RR0", "RR1", "RR2", "RR3", "RR4")
    assert [level.residual_miss_factor for level in declaration.optical_levels] == [
        1.0,
        0.1,
        0.01,
        0.001,
        0.0001,
        0.0,
    ]
    assert [
        (regime.collision_residual_factor, regime.half_duplex_residual_factor)
        for regime in declaration.coordination_regimes
    ] == [(1.0, 1.0), (0.0, 1.0), (1.0, 0.0), (0.0, 0.0)]
    assert declaration.heavy_run_monitor_interval_minutes == 60


def test_structural_dry_run_verifies_evidence_and_evaluates_zero_frames() -> None:
    declaration = load_reliability_recovery_declaration(
        DECLARATION_PATH,
        project_root=PROJECT_ROOT,
        verify_evidence=True,
    )
    report = structural_reliability_recovery_dry_run(declaration)

    assert report["schema"] == RELIABILITY_RECOVERY_DECLARATION_SCHEMA
    assert report["evidence_artifacts_verified"] == 5
    assert report["optical_levels_frozen"] == 6
    assert report["rf_coordination_regimes_frozen"] == 4
    assert report["maximum_declared_joint_cells_before_stop_rules"] == 24
    assert report["validation_frames_declared"] == 144
    assert report["channel_frames_evaluated"] == 0
    assert report["training_performed"] is False
    assert report["test_split_opened"] is False
    assert report["training_authorized"] is False


def test_optical_axis_cannot_be_adapted_after_freeze(tmp_path: Path) -> None:
    payload = _payload()
    axes = payload["counterfactual_axes"]
    assert isinstance(axes, dict)
    optical = axes["optical_auxiliary"]
    assert isinstance(optical, dict)
    levels = optical["evaluation_order"]
    assert isinstance(levels, list)
    levels[1], levels[2] = levels[2], levels[1]

    with pytest.raises(ReliabilityRecoveryFrontierError, match="optical axis order"):
        load_reliability_recovery_declaration(
            _write(tmp_path, payload),
            project_root=PROJECT_ROOT,
            verify_evidence=False,
        )


def test_auxiliary_rescue_and_residual_must_reconcile(tmp_path: Path) -> None:
    payload = _payload()
    axes = payload["counterfactual_axes"]
    assert isinstance(axes, dict)
    optical = axes["optical_auxiliary"]
    assert isinstance(optical, dict)
    levels = optical["evaluation_order"]
    assert isinstance(levels, list)
    row = levels[1]
    assert isinstance(row, dict)
    row["optical_rescue_probability"] = 0.8

    with pytest.raises(ReliabilityRecoveryFrontierError, match="do not reconcile"):
        load_reliability_recovery_declaration(
            _write(tmp_path, payload),
            project_root=PROJECT_ROOT,
            verify_evidence=False,
        )


def test_target_cannot_be_relaxed_in_place(tmp_path: Path) -> None:
    payload = _payload()
    objective = payload["objective"]
    assert isinstance(objective, dict)
    objective["miss_budget"] = 0.02

    with pytest.raises(ReliabilityRecoveryFrontierError, match="objective has drifted"):
        load_reliability_recovery_declaration(
            _write(tmp_path, payload),
            project_root=PROJECT_ROOT,
            verify_evidence=False,
        )


def test_counterfactual_cannot_authorize_training_or_claims(tmp_path: Path) -> None:
    payload = _payload()
    boundary = payload["claim_boundary"]
    assert isinstance(boundary, dict)
    boundary["counterfactual_cannot_authorize_training"] = False

    with pytest.raises(ReliabilityRecoveryFrontierError, match="cannot be relaxed"):
        load_reliability_recovery_declaration(
            _write(tmp_path, payload),
            project_root=PROJECT_ROOT,
            verify_evidence=False,
        )


def test_evidence_digest_is_fail_closed(tmp_path: Path) -> None:
    payload = _payload()
    provenance = payload["provenance"]
    assert isinstance(provenance, dict)
    evidence = provenance["evidence"]
    assert isinstance(evidence, list)
    row = evidence[0]
    assert isinstance(row, dict)
    row["sha256"] = "0" * 64

    with pytest.raises(ReliabilityRecoveryFrontierError, match="provenance has drifted"):
        load_reliability_recovery_declaration(
            _write(tmp_path, payload),
            project_root=PROJECT_ROOT,
            verify_evidence=False,
        )
