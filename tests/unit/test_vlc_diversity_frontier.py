"""VD0 declaration and zero-frame dry-run tests for VLC diversity."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from hybrid_v2x_rl.agents.vlc_diversity_frontier import (
    VLC_DIVERSITY_FRONTIER_DECLARATION_SCHEMA,
    VlcDiversityFrontierError,
    load_vlc_diversity_frontier_declaration,
    structural_vlc_diversity_dry_run,
)
from hybrid_v2x_rl.config.loader import load_yaml_file

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DECLARATION_PATH = Path("configs/evaluation/vlc_diversity_frontier.yaml")


def _declaration():  # type: ignore[no-untyped-def]
    return load_vlc_diversity_frontier_declaration(
        DECLARATION_PATH,
        project_root=PROJECT_ROOT,
        verify_evidence=False,
    )


def _payload() -> dict[str, object]:
    loaded = load_yaml_file(PROJECT_ROOT / DECLARATION_PATH)
    assert isinstance(loaded, dict)
    return deepcopy(loaded)


def _write(tmp_path: Path, payload: dict[str, object]) -> Path:
    path = tmp_path / "vlc-diversity.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_canonical_declaration_freezes_objective_provenance_and_order() -> None:
    declaration = _declaration()

    assert declaration.payload_bytes == 300
    assert declaration.deadline_s == pytest.approx(0.010)
    assert declaration.miss_budget == pytest.approx(1e-4)
    assert declaration.densities == (10.0, 20.0, 30.0)
    assert declaration.environment_seed == 20260728
    assert len(declaration.artifacts) == 5
    assert len(declaration.config_layers) == 10
    assert [stage.stage_id for stage in declaration.stages] == ["A", "B", "C", "D", "E"]
    assert declaration.candidate_ids == (
        "A0-direct-2p4ms-control",
        "A1-direct-4p8ms-coded",
        "A2-direct-7p2ms-coded",
        "A3-direct-9p6ms-coded",
        "B0-single-wide-60deg-control",
        "B1-predeclared-narrow-FOV-receiver-bank",
        "C0-single-rear-placement-control",
        "C1-two-placement-shared-blockage",
        "C2-two-placement-partially-correlated-blockage",
        "C3-two-placement-independent-blockage-optimistic-bound",
        "D0-single-headlamp-control",
        "D1-declared-auxiliary-transmitter-pattern",
        "E1-smallest-predeclared-stage-survivor-combination",
    )
    assert declaration.physical_candidate_execution_authorized is False
    assert declaration.training_authorized is False


def test_stage_a_is_one_longer_block_not_fake_retransmission_diversity() -> None:
    declaration = _declaration()
    stage_a = declaration.stages[0]

    assert [candidate.airtime_s for candidate in stage_a.duration_candidates] == [
        pytest.approx(0.0024),
        pytest.approx(0.0048),
        pytest.approx(0.0072),
        pytest.approx(0.0096),
    ]
    assert [candidate.code_rate for candidate in stage_a.duration_candidates] == [
        pytest.approx(0.25),
        pytest.approx(0.125),
        pytest.approx(1.0 / 12.0),
        pytest.approx(0.0625),
    ]
    assert all(
        candidate.independent_decoding_draws == 1
        for candidate in stage_a.duration_candidates
    )
    assert all(
        candidate.airtime_s <= declaration.deadline_s
        for candidate in stage_a.duration_candidates
    )


def test_structural_dry_run_verifies_sources_without_evaluating_frames() -> None:
    declaration = _declaration()
    if any(not artifact.path.is_file() for artifact in declaration.artifacts):
        pytest.skip("frozen evaluation evidence is not present in this checkout")

    verified = load_vlc_diversity_frontier_declaration(
        DECLARATION_PATH,
        project_root=PROJECT_ROOT,
        verify_evidence=True,
    )
    report = structural_vlc_diversity_dry_run(
        verified,
        project_root=PROJECT_ROOT,
    )

    assert report["schema"] == VLC_DIVERSITY_FRONTIER_DECLARATION_SCHEMA
    assert report["validation_windows"] == 9
    assert report["validation_frames_declared"] == 144
    assert report["baseline_artifacts_verified"] == 5
    assert report["config_layers_verified"] == 10
    assert report["blocked_physical_stages"] == ["B", "C", "D"]
    assert report["channel_frames_evaluated"] == 0
    assert report["training_performed"] is False
    assert report["test_split_opened"] is False
    assert report["physical_candidate_execution_authorized"] is False
    assert report["training_authorized"] is False


def test_exact_target_cannot_be_relaxed_in_place(tmp_path: Path) -> None:
    payload = _payload()
    objective = payload["objective"]
    assert isinstance(objective, dict)
    objective["miss_budget"] = 0.02

    with pytest.raises(VlcDiversityFrontierError, match="objective has drifted"):
        load_vlc_diversity_frontier_declaration(
            _write(tmp_path, payload),
            project_root=PROJECT_ROOT,
            verify_evidence=False,
        )


def test_artifact_digest_cannot_drift_in_place(tmp_path: Path) -> None:
    payload = _payload()
    provenance = payload["provenance"]
    assert isinstance(provenance, dict)
    artifacts = provenance["baseline_artifacts"]
    assert isinstance(artifacts, list)
    first = artifacts[0]
    assert isinstance(first, dict)
    first["sha256"] = "0" * 64

    with pytest.raises(VlcDiversityFrontierError, match="provenance has drifted"):
        load_vlc_diversity_frontier_declaration(
            _write(tmp_path, payload),
            project_root=PROJECT_ROOT,
            verify_evidence=False,
        )


def test_candidate_order_cannot_be_adapted_after_freeze(tmp_path: Path) -> None:
    payload = _payload()
    hierarchy = payload["candidate_hierarchy"]
    assert isinstance(hierarchy, dict)
    stages = hierarchy["stages"]
    assert isinstance(stages, list)
    stage_b = stages[1]
    assert isinstance(stage_b, dict)
    candidates = stage_b["candidate_order"]
    assert isinstance(candidates, list)
    candidates.reverse()

    with pytest.raises(VlcDiversityFrontierError, match="candidate order has drifted"):
        load_vlc_diversity_frontier_declaration(
            _write(tmp_path, payload),
            project_root=PROJECT_ROOT,
            verify_evidence=False,
        )


def test_vd0_cannot_authorize_physical_execution_or_training(tmp_path: Path) -> None:
    payload = _payload()
    decision = payload["decision"]
    assert isinstance(decision, dict)
    decision["physical_candidate_execution_authorized"] = True

    with pytest.raises(VlcDiversityFrontierError, match="cannot authorize"):
        load_vlc_diversity_frontier_declaration(
            _write(tmp_path, payload),
            project_root=PROJECT_ROOT,
            verify_evidence=False,
        )


def test_stages_b_through_d_remain_blocked_pending_physical_contract() -> None:
    declaration = _declaration()

    assert [stage.contract_status for stage in declaration.stages[1:4]] == [
        "blocked-pending-VD2-contract",
        "blocked-pending-VD2-contract",
        "blocked-pending-VD2-contract-and-pattern-evidence",
    ]
