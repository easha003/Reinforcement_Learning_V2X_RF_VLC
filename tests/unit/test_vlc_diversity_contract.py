"""Structural and mutation tests for the VD2 physical contract."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from hybrid_v2x_rl.agents.vlc_diversity_contract import (
    VLC_DIVERSITY_PHYSICAL_CONTRACT_SCHEMA,
    VlcDiversityContractError,
    load_vlc_diversity_physical_contract,
    structural_vlc_diversity_contract_report,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONTRACT = Path("configs/evaluation/vlc_diversity_contract_v1.yaml")


def _payload() -> dict[str, object]:
    loaded = yaml.safe_load((PROJECT_ROOT / CONTRACT).read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _write(tmp_path: Path, payload: dict[str, object]) -> Path:
    path = tmp_path / "contract.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_contract_structural_validation_evaluates_no_frames() -> None:
    contract = load_vlc_diversity_physical_contract(
        CONTRACT,
        project_root=PROJECT_ROOT,
        verify_evidence=True,
    )
    report = structural_vlc_diversity_contract_report(contract)

    assert report["schema"] == VLC_DIVERSITY_PHYSICAL_CONTRACT_SCHEMA
    assert report["verified_evidence_files"] == 3
    assert report["receiver_branches"] == 5
    assert report["candidate_profiles"] == 8
    assert report["blockage_profiles"] == 4
    assert report["canonical_actions"] == 9
    assert report["receiver_only_action_contract_preserved"] is True
    assert report["auxiliary_transmitter_authorized"] is False
    assert report["channel_frames_evaluated"] == 0
    assert report["training_performed"] is False
    assert report["test_split_opened"] is False


def test_auxiliary_transmitter_cannot_be_silently_authorized(tmp_path: Path) -> None:
    payload = _payload()
    execution = payload["execution"]
    assert isinstance(execution, dict)
    execution["auxiliary_transmitter_authorized"] = True

    with pytest.raises(VlcDiversityContractError, match="has drifted"):
        load_vlc_diversity_physical_contract(
            _write(tmp_path, payload),
            project_root=PROJECT_ROOT,
            verify_evidence=False,
        )


def test_receiver_diversity_cannot_add_transmitter_power(tmp_path: Path) -> None:
    payload = _payload()
    source = payload["common_optical_source"]
    assert isinstance(source, dict)
    source["radiant_power_multiplier"] = 2.0

    with pytest.raises(VlcDiversityContractError, match="may not add optical power"):
        load_vlc_diversity_physical_contract(
            _write(tmp_path, payload),
            project_root=PROJECT_ROOT,
            verify_evidence=False,
        )


def test_undeclared_independent_blockage_is_rejected(tmp_path: Path) -> None:
    payload = _payload()
    blockage = payload["blockage_profiles"]
    assert isinstance(blockage, dict)
    blockage["undeclared_independence_prohibited"] = False

    with pytest.raises(VlcDiversityContractError, match="must be prohibited"):
        load_vlc_diversity_physical_contract(
            _write(tmp_path, payload),
            project_root=PROJECT_ROOT,
            verify_evidence=False,
        )


def test_fov_gain_rule_is_branch_specific(tmp_path: Path) -> None:
    payload = _payload()
    hardware = payload["receiver_hardware"]
    assert isinstance(hardware, dict)
    hardware["gain_rule"] = "reuse-wide-gain"

    with pytest.raises(VlcDiversityContractError, match="derived per branch FOV"):
        load_vlc_diversity_physical_contract(
            _write(tmp_path, payload),
            project_root=PROJECT_ROOT,
            verify_evidence=False,
        )


def test_candidate_must_fit_deadline(tmp_path: Path) -> None:
    payload = _payload()
    timing = payload["timing"]
    assert isinstance(timing, dict)
    candidates = timing["candidates"]
    assert isinstance(candidates, list)
    assert isinstance(candidates[-1], dict)
    candidates[-1]["airtime_s"] = 0.010

    with pytest.raises(VlcDiversityContractError, match="grid has drifted"):
        load_vlc_diversity_physical_contract(
            _write(tmp_path, payload),
            project_root=PROJECT_ROOT,
            verify_evidence=False,
        )


def test_evidence_drift_fails_closed(tmp_path: Path) -> None:
    payload = _payload()
    evidence = payload["evidence"]
    assert isinstance(evidence, dict)
    vd1 = evidence["vd1_audit"]
    assert isinstance(vd1, dict)
    vd1["sha256"] = "0" * 64

    with pytest.raises(VlcDiversityContractError, match="SHA-256 has drifted"):
        load_vlc_diversity_physical_contract(
            _write(tmp_path, payload),
            project_root=PROJECT_ROOT,
            verify_evidence=True,
        )
