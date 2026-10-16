"""Fail-closed VD2 physical contract for receiver-side VLC diversity.

Loading this contract performs structural and frozen-evidence validation only.
It deliberately evaluates no trace frame and authorizes neither training nor
the auxiliary-transmitter candidate.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

from hybrid_v2x_rl.config.loader import load_yaml_file
from hybrid_v2x_rl.core.errors import HybridV2XError
from hybrid_v2x_rl.core.policy_actions import POLICY_ACTION_ORDER

VLC_DIVERSITY_PHYSICAL_CONTRACT_SCHEMA: Final = (
    "hybrid-rf-vlc-rl.vlc-diversity-physical-contract.v1"
)

_EXPECTED_TOP_LEVEL_KEYS: Final = {
    "schema",
    "frozen_date",
    "objective",
    "evidence",
    "action_contract",
    "timing",
    "coordinate_frame",
    "common_optical_source",
    "receiver_hardware",
    "receiver_branches",
    "combining",
    "randomness",
    "blockage_profiles",
    "candidate_profiles",
    "execution",
    "decision",
}
_EXPECTED_BRANCH_IDS: Final = (
    "rx-rear-wide",
    "rx-rear-narrow-left",
    "rx-rear-narrow-center",
    "rx-rear-narrow-right",
    "rx-upper-rear-wide",
)
_EXPECTED_PROFILE_IDS: Final = (
    "B0-single-wide-60deg-control",
    "B1-predeclared-narrow-FOV-receiver-bank",
    "C0-single-rear-placement-control",
    "C1-two-placement-shared-blockage",
    "C2-two-placement-partially-correlated-blockage",
    "C3-two-placement-independent-blockage-optimistic-bound",
    "D0-single-headlamp-control",
    "D1-declared-auxiliary-transmitter-pattern",
)
_EXPECTED_BLOCKAGE_IDS: Final = (
    "single-branch-current",
    "two-placement-shared",
    "two-placement-scene-correlated",
    "two-placement-independent-optimistic-bound",
)
_EXPECTED_AIRTIME: Final = (0.0024, 0.0048, 0.0072, 0.0096)


class VlcDiversityContractError(HybridV2XError):
    """The VD2 physical contract is invalid or its evidence has drifted."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _mapping(value: object, *, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise VlcDiversityContractError(f"{name} must be a mapping")
    return cast(Mapping[str, object], value)


def _sequence(value: object, *, name: str) -> tuple[object, ...]:
    if not isinstance(value, list | tuple) or not value:
        raise VlcDiversityContractError(f"{name} must be a nonempty array")
    return tuple(value)


def _text(value: object, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise VlcDiversityContractError(f"{name} must be nonempty text")
    return value


def _number(value: object, *, name: str) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise VlcDiversityContractError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise VlcDiversityContractError(f"{name} must be finite")
    return result


def _boolean(value: object, *, name: str) -> bool:
    if type(value) is not bool:
        raise VlcDiversityContractError(f"{name} must be boolean")
    return value


def _resolve(root: Path, value: object, *, name: str) -> Path:
    supplied = Path(_text(value, name=name)).expanduser()
    return (supplied if supplied.is_absolute() else root / supplied).resolve(strict=False)


def _verify_evidence(
    evidence: Mapping[str, object],
    *,
    project_root: Path,
) -> tuple[Path, ...]:
    expected_keys = {"frontier_declaration", "vd1_audit", "primary_pattern"}
    if set(evidence) != expected_keys:
        raise VlcDiversityContractError("evidence fields do not match VD2 schema")
    paths: list[Path] = []
    for evidence_id in ("frontier_declaration", "vd1_audit", "primary_pattern"):
        row = _mapping(evidence[evidence_id], name=f"evidence.{evidence_id}")
        required = {"path", "sha256", "schema"}
        if evidence_id == "primary_pattern":
            required |= {"pattern_id", "evidence_status"}
        if set(row) != required:
            raise VlcDiversityContractError(
                f"evidence.{evidence_id} fields do not match VD2 schema"
            )
        path = _resolve(project_root, row["path"], name=f"evidence.{evidence_id}.path")
        if not path.is_file():
            raise VlcDiversityContractError(
                f"evidence.{evidence_id} is missing", artifact_path=path
            )
        expected_digest = _text(row["sha256"], name=f"evidence.{evidence_id}.sha256")
        if _sha256(path) != expected_digest:
            raise VlcDiversityContractError(
                f"evidence.{evidence_id} SHA-256 has drifted", artifact_path=path
            )
        if path.suffix == ".json":
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise VlcDiversityContractError(
                    f"evidence.{evidence_id} is unreadable", artifact_path=path
                ) from error
            payload_mapping = _mapping(payload, name=f"evidence.{evidence_id} payload")
            if payload_mapping.get("schema") != row["schema"]:
                raise VlcDiversityContractError(
                    f"evidence.{evidence_id} schema has drifted", artifact_path=path
                )
        paths.append(path)
    primary = _mapping(evidence["primary_pattern"], name="evidence.primary_pattern")
    if primary["evidence_status"] != "modelled-regulatory-construction-not-measured":
        raise VlcDiversityContractError("primary pattern must not be labelled measured")
    return tuple(paths)


def _validate_action_and_timing(payload: Mapping[str, object]) -> None:
    action = _mapping(payload["action_contract"], name="action_contract")
    names = tuple(
        str(value) for value in _sequence(action.get("canonical_actions"), name="canonical actions")
    )
    if names != tuple(POLICY_ACTION_ORDER):
        raise VlcDiversityContractError("canonical action order has drifted")
    required_values = {
        "version": "1.0.0",
        "max_rf_attempts": 4,
        "no_observation_fallback_action": "DUP-4",
        "receiver_only_vlc_activations": 1,
        "receiver_only_normalized_vlc_cost": 1.0,
        "receiver_branch_hardware_count_is_reported": True,
        "receiver_only_preserves_nine_action_meaning": True,
        "auxiliary_transmitter_requires_new_action_contract": True,
        "auxiliary_transmitter_requires_separate_activation_cost": True,
    }
    for key, expected in required_values.items():
        if action.get(key) != expected:
            raise VlcDiversityContractError(f"action_contract.{key} has drifted")

    timing = _mapping(payload["timing"], name="timing")
    if timing.get("construction") != "one-coded-block-per-VLC-activation":
        raise VlcDiversityContractError("VLC timing must use one coded block")
    if timing.get("decoding_draws_per_branch") != 1:
        raise VlcDiversityContractError("each receiver branch must use one decoding draw")
    if _boolean(timing.get("repeated_blockage_draws"), name="repeated blockage draws"):
        raise VlcDiversityContractError("persistent blockage cannot be redrawn")
    candidates = _sequence(timing.get("candidates"), name="timing candidates")
    if len(candidates) != len(_EXPECTED_AIRTIME):
        raise VlcDiversityContractError("timing candidate count has drifted")
    objective = _mapping(payload["objective"], name="objective")
    deadline = _number(objective.get("deadline_s"), name="objective.deadline_s")
    lead = _number(objective.get("predecision_lead_s"), name="objective.predecision_lead_s")
    for row_value, expected_airtime in zip(candidates, _EXPECTED_AIRTIME, strict=True):
        row = _mapping(row_value, name="timing candidate")
        airtime = _number(row.get("airtime_s"), name="candidate airtime")
        if not math.isclose(airtime, expected_airtime, rel_tol=0.0, abs_tol=1e-15):
            raise VlcDiversityContractError("timing candidate grid has drifted")
        if lead + airtime > deadline + 1e-15:
            raise VlcDiversityContractError("a VLC candidate exceeds the service deadline")


def _validate_branches_and_profiles(payload: Mapping[str, object]) -> None:
    hardware = _mapping(payload["receiver_hardware"], name="receiver_hardware")
    if hardware.get("gain_rule") != (
        "n_squared_divided_by_sine_squared_of_each_branch_fov_half_angle"
    ):
        raise VlcDiversityContractError("receiver gain must be derived per branch FOV")

    branches = _sequence(payload["receiver_branches"], name="receiver_branches")
    branch_rows = tuple(_mapping(value, name="receiver branch") for value in branches)
    branch_ids = tuple(_text(row.get("branch_id"), name="branch_id") for row in branch_rows)
    if branch_ids != _EXPECTED_BRANCH_IDS or len(set(branch_ids)) != len(branch_ids):
        raise VlcDiversityContractError("receiver branch identity or order has drifted")
    for row in branch_rows:
        fov = _number(row.get("fov_half_angle_deg"), name="branch FOV")
        if not 0.0 < fov < 90.0:
            raise VlcDiversityContractError("branch FOV must be a physical semi-angle")
        for key in (
            "longitudinal_offset_vehicle_lengths",
            "lateral_offset_m",
            "height_m",
            "yaw_offset_deg",
        ):
            _number(row.get(key), name=f"receiver branch {key}")

    blockage = _mapping(payload["blockage_profiles"], name="blockage_profiles")
    if not _boolean(
        blockage.get("undeclared_independence_prohibited"),
        name="undeclared independence prohibition",
    ):
        raise VlcDiversityContractError("undeclared blockage independence must be prohibited")
    blockage_rows = tuple(
        _mapping(value, name="blockage profile")
        for value in _sequence(blockage.get("profiles"), name="blockage profiles")
    )
    blockage_ids = tuple(
        _text(row.get("profile_id"), name="blockage profile id") for row in blockage_rows
    )
    if blockage_ids != _EXPECTED_BLOCKAGE_IDS:
        raise VlcDiversityContractError("blockage profile identity or order has drifted")

    profiles = tuple(
        _mapping(value, name="candidate profile")
        for value in _sequence(payload["candidate_profiles"], name="candidate profiles")
    )
    profile_ids = tuple(
        _text(row.get("profile_id"), name="candidate profile id") for row in profiles
    )
    if profile_ids != _EXPECTED_PROFILE_IDS:
        raise VlcDiversityContractError("candidate profile identity or order has drifted")
    known_branches = set(branch_ids)
    known_blockage = set(blockage_ids)
    for row in profiles:
        declared = {
            str(value)
            for value in _sequence(row.get("receiver_branch_ids"), name="profile branches")
        }
        if not declared <= known_branches:
            raise VlcDiversityContractError("candidate references an unknown receiver branch")
        if row.get("blockage_profile_id") not in known_blockage:
            raise VlcDiversityContractError("candidate references unknown blockage profile")
    if profiles[-1].get("status") != (
        "blocked-awaiting-pattern-and-versioned-action-cost-contract"
    ):
        raise VlcDiversityContractError("the auxiliary transmitter must remain blocked")


def _validate_combining_randomness_and_execution(payload: Mapping[str, object]) -> None:
    combining = _mapping(payload["combining"], name="combining")
    if combining.get("rule") != "selection-decoding":
        raise VlcDiversityContractError("VD2 supports selection decoding only")
    for key, expected in (
        ("optical_power_summing", False),
        ("mrc_enabled", False),
        ("shared_failures_are_not_redrawn", True),
    ):
        if _boolean(combining.get(key), name=f"combining.{key}") is not expected:
            raise VlcDiversityContractError(f"combining.{key} has drifted")

    source = _mapping(payload["common_optical_source"], name="common_optical_source")
    if _number(source.get("radiant_power_multiplier"), name="radiant power") != 1.0:
        raise VlcDiversityContractError("receiver diversity may not add optical power")
    if _boolean(
        source.get("receiver_diversity_adds_transmitter_power"),
        name="receiver diversity transmitter power",
    ):
        raise VlcDiversityContractError("receiver diversity may not add optical power")

    randomness = _mapping(payload["randomness"], name="randomness")
    if randomness.get("existing_tape_schema") != "hybrid-rf-vlc-rl.matched-packet-tape.v1":
        raise VlcDiversityContractError("existing matched-tape schema has drifted")
    if randomness.get("extension_namespace") != ("hybrid-rf-vlc-rl.vlc-diversity-tape.v1"):
        raise VlcDiversityContractError("diversity namespace has drifted")
    for key in (
        "primary_branch_uses_existing_vlc_draw",
        "preserve_existing_rf_draws_bit_for_bit",
        "action_independent_draws",
    ):
        if not _boolean(randomness.get(key), name=f"randomness.{key}"):
            raise VlcDiversityContractError(f"randomness.{key} must remain true")

    execution = _mapping(payload["execution"], name="execution")
    required = {
        "validation_only": True,
        "actor_used": False,
        "checkpoint_used": False,
        "training_authorized": False,
        "test_split_opened": False,
        "stage_a_authorized_for_VD3": True,
        "receiver_only_profiles_authorized_for_VD3": True,
        "auxiliary_transmitter_authorized": False,
        "independent_blockage_profile_authorized_as_bound_only": True,
        "undeclared_profile_execution_prohibited": True,
    }
    for key, expected in required.items():
        if _boolean(execution.get(key), name=f"execution.{key}") is not expected:
            raise VlcDiversityContractError(f"execution.{key} has drifted")


@dataclass(frozen=True, slots=True)
class VlcDiversityPhysicalContract:
    """Validated VD2 contract plus its immutable source identity."""

    path: Path
    sha256: str
    payload: Mapping[str, object]
    evidence_paths: tuple[Path, ...]

    @property
    def receiver_branches(self) -> tuple[Mapping[str, object], ...]:
        return tuple(
            _mapping(value, name="receiver branch")
            for value in cast(Sequence[object], self.payload["receiver_branches"])
        )

    @property
    def candidate_profiles(self) -> tuple[Mapping[str, object], ...]:
        return tuple(
            _mapping(value, name="candidate profile")
            for value in cast(Sequence[object], self.payload["candidate_profiles"])
        )


def load_vlc_diversity_physical_contract(
    path: str | Path,
    *,
    project_root: str | Path,
    verify_evidence: bool = True,
) -> VlcDiversityPhysicalContract:
    """Load and validate the complete VD2 declaration without evaluating frames."""

    root = Path(project_root).expanduser().resolve()
    resolved = _resolve(root, str(path), name="contract path")
    raw = load_yaml_file(resolved)
    payload = _mapping(raw, name="VD2 contract")
    if set(payload) != _EXPECTED_TOP_LEVEL_KEYS:
        raise VlcDiversityContractError("VD2 top-level fields do not match schema")
    if payload.get("schema") != VLC_DIVERSITY_PHYSICAL_CONTRACT_SCHEMA:
        raise VlcDiversityContractError("VD2 schema has drifted")
    _validate_action_and_timing(payload)
    _validate_branches_and_profiles(payload)
    _validate_combining_randomness_and_execution(payload)
    evidence = _mapping(payload["evidence"], name="evidence")
    evidence_paths = _verify_evidence(evidence, project_root=root) if verify_evidence else ()
    return VlcDiversityPhysicalContract(
        path=resolved,
        sha256=_sha256(resolved),
        payload=payload,
        evidence_paths=evidence_paths,
    )


def structural_vlc_diversity_contract_report(
    contract: VlcDiversityPhysicalContract,
) -> dict[str, object]:
    """Return the zero-frame VD2 closure report."""

    blockage = _mapping(contract.payload["blockage_profiles"], name="blockage_profiles")
    return {
        "schema": VLC_DIVERSITY_PHYSICAL_CONTRACT_SCHEMA,
        "contract_path": str(contract.path),
        "contract_sha256": contract.sha256,
        "verified_evidence_files": len(contract.evidence_paths),
        "receiver_branches": len(contract.receiver_branches),
        "candidate_profiles": len(contract.candidate_profiles),
        "blockage_profiles": len(_sequence(blockage.get("profiles"), name="blockage profiles")),
        "canonical_actions": len(POLICY_ACTION_ORDER),
        "receiver_only_action_contract_preserved": True,
        "auxiliary_transmitter_authorized": False,
        "channel_frames_evaluated": 0,
        "actor_used": False,
        "training_performed": False,
        "test_split_opened": False,
    }


__all__ = [
    "VLC_DIVERSITY_PHYSICAL_CONTRACT_SCHEMA",
    "VlcDiversityContractError",
    "VlcDiversityPhysicalContract",
    "load_vlc_diversity_physical_contract",
    "structural_vlc_diversity_contract_report",
]
