"""Frozen VD0 declaration for the VLC-diversity side project.

This module deliberately stops at provenance and experiment structure.  It
loads no population frame, evaluates no optical channel, and cannot authorize
training.  Stage-A coding-duration sensitivities are frozen here.  The later
angular, spatial, and transmitter candidates remain fail-closed until VD2
adds their physical contract in a new declaration version.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

from hybrid_v2x_rl.config.hashing import config_hash
from hybrid_v2x_rl.config.loader import load_config, load_yaml_file
from hybrid_v2x_rl.core.errors import HybridV2XError

VLC_DIVERSITY_FRONTIER_DECLARATION_SCHEMA: Final = (
    "hybrid-rf-vlc-rl.vlc-diversity-frontier-declaration.v1"
)

_EXPECTED_ARTIFACTS: Final = (
    (
        "state-regime-validation-windows",
        "artifacts/evaluations/phase8_state_regime_audit.json",
        "35b240c2fc58b46f02999d225663b6a91803509309cf098b4927e19aa6a7b2a7",
        "hybrid-rf-vlc-rl.state-regime-audit.v3",
    ),
    (
        "global-local-accounting-ab",
        "artifacts/evaluations/phase8_global_local_accounting_ab.json",
        "554f5a71966a00124c8ffa929b176f8912b4615cfae3d578fd3fb63decec107a",
        "hybrid-rf-vlc-rl.global-local-accounting-ab-result.v1",
    ),
    (
        "propagation-tail-decomposition",
        "artifacts/evaluations/phase8_propagation_tail_decomposition.json",
        "fc7141c10877f841d24e16a18adbf306a7e273ceb525c9ffed21fdd7ac087e0f",
        "hybrid-rf-vlc-rl.propagation-tail-decomposition-result.v1",
    ),
    (
        "combined-receiver-block-frontier",
        "artifacts/evaluations/phase8_combined_receiver_block_frontier.json",
        "3dfbc332123ff2c202af36e02e69d6be38ae4231364a127638564c8e0c2445f3",
        "hybrid-rf-vlc-rl.combined-receiver-block-frontier-result.v1",
    ),
    (
        "exploratory-joint-baseline",
        "artifacts/evaluations/phase8_exploratory_joint_override.json",
        "7c463a464246ed15af6f7f634e2776c1587cef3315c142cc8a1121ebcdd643a4",
        "hybrid-rf-vlc-rl.exploratory-joint-override-result.v1",
    ),
)

_EXPECTED_CONFIG_LAYERS: Final = (
    (
        "configs/project/default.yaml",
        "8489543afba51fed0b8cd826790b55f583ce4e557e0ee5d72ff50c510beae44a",
    ),
    (
        "configs/mobility/synthetic_manhattan.yaml",
        "c851e12c16289c8ecd07669eb4d6390fe1074bfe2a90127ec10a0310900e7118",
    ),
    (
        "configs/service/ev2x_300B_10ms_1e-4.yaml",
        "5604610853806bbf92cb40dc54b9555ce43d1071cd95eeba20c0a91332e3b5bf",
    ),
    (
        "configs/channel/rf_nr_v2x.yaml",
        "fb1c46abf2dcbd5ea9e1b67b26c078763ed289de4b4da8426da2ceb3dd3d82bb",
    ),
    (
        "configs/channel/rf_qpsk_2ms_ideal_mrc_4x_nominal.yaml",
        "3511eb7acff66cb17b7995c093151d42f0d1ddfb5799570b6dfb60023d7b2384",
    ),
    (
        "configs/channel/vlc_vehicle.yaml",
        "d850ef818fa215ea9ae6ab35fc8b6912e9833e5efb88a9329dfd8ae4cab4a42d",
    ),
    (
        "configs/observation/causal_200ms_forecast.yaml",
        "0e129e30d801f01743b108a94f1217c3e9987b7ac0555aec90c310cffcfa3f37",
    ),
    (
        "configs/training/primal_dual_ppo.yaml",
        "42bca8e40154120764bbd09db58a17abae90cdfc6df6ca47178eb20c24738c96",
    ),
    (
        "configs/training/exploratory_10ms_ppo.yaml",
        "c8fe8020a274f32b4679f0863050903f4d743c6290a0733b98c32273017f6d63",
    ),
    (
        "configs/evaluation/primary.yaml",
        "9842802d98fe95b2ca3e109c0d717df3107775f7334ae252646c400f6cb5e5bb",
    ),
)

_EXPECTED_STAGE_METADATA: Final = (
    (
        "A",
        "optical-coding-duration",
        "always-after-VD1-reconciliation",
        "frozen",
        (
            "A0-direct-2p4ms-control",
            "A1-direct-4p8ms-coded",
            "A2-direct-7p2ms-coded",
            "A3-direct-9p6ms-coded",
        ),
    ),
    (
        "B",
        "angular-receiver-diversity",
        "only-if-VD1-identifies-material-receiver-FOV-outage",
        "blocked-pending-VD2-contract",
        (
            "B0-single-wide-60deg-control",
            "B1-predeclared-narrow-FOV-receiver-bank",
        ),
    ),
    (
        "C",
        "spatial-receiver-diversity",
        "only-if-stage-B-survivor-leaves-material-occlusion-outage",
        "blocked-pending-VD2-contract",
        (
            "C0-single-rear-placement-control",
            "C1-two-placement-shared-blockage",
            "C2-two-placement-partially-correlated-blockage",
            "C3-two-placement-independent-blockage-optimistic-bound",
        ),
    ),
    (
        "D",
        "transmitter-coverage-sensitivity",
        "only-if-prior-survivor-leaves-material-beam-not-aimed-outage",
        "blocked-pending-VD2-contract-and-pattern-evidence",
        (
            "D0-single-headlamp-control",
            "D1-declared-auxiliary-transmitter-pattern",
        ),
    ),
    (
        "E",
        "minimal-combined-candidate",
        "only-after-stages-A-through-D-complete-or-stop",
        "deterministic-selection-rule",
        ("E1-smallest-predeclared-stage-survivor-combination",),
    ),
)


class VlcDiversityFrontierError(HybridV2XError):
    """The frozen VD0 declaration or its source evidence has drifted."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _mapping(value: object, *, name: str, keys: set[str]) -> Mapping[str, object]:
    if (
        not isinstance(value, Mapping)
        or set(value) != keys
        or any(not isinstance(key, str) for key in value)
    ):
        raise VlcDiversityFrontierError(
            f"{name} fields do not match the frozen declaration schema"
        )
    return cast(Mapping[str, object], value)


def _sequence(value: object, *, name: str) -> tuple[object, ...]:
    if not isinstance(value, list | tuple) or not value:
        raise VlcDiversityFrontierError(f"{name} must be a nonempty array")
    return tuple(value)


def _text(value: object, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise VlcDiversityFrontierError(f"{name} must be nonempty text")
    return value


def _number(value: object, *, name: str) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise VlcDiversityFrontierError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise VlcDiversityFrontierError(f"{name} must be finite")
    return result


def _integer(value: object, *, name: str, minimum: int = 1) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise VlcDiversityFrontierError(f"{name} must be an integer >= {minimum}")
    return value


def _boolean(value: object, *, name: str) -> bool:
    if type(value) is not bool:
        raise VlcDiversityFrontierError(f"{name} must be boolean")
    return value


def _digest(value: object, *, name: str) -> str:
    result = _text(value, name=name)
    if len(result) != 64 or any(character not in "0123456789abcdef" for character in result):
        raise VlcDiversityFrontierError(f"{name} must be a lowercase SHA-256")
    return result


def _resolve(root: Path, value: object, *, name: str) -> Path:
    supplied = Path(_text(value, name=name)).expanduser()
    return (supplied if supplied.is_absolute() else root / supplied).resolve(strict=False)


def _json_mapping(path: Path, *, name: str) -> Mapping[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise VlcDiversityFrontierError(
            f"{name} is unreadable", artifact_path=path
        ) from error
    if not isinstance(payload, Mapping):
        raise VlcDiversityFrontierError(f"{name} must contain a JSON object")
    return cast(Mapping[str, object], payload)


@dataclass(frozen=True, slots=True)
class FrozenReference:
    reference_id: str
    path: Path
    relative_path: str
    sha256: str
    schema: str | None = None


@dataclass(frozen=True, slots=True)
class DurationCandidate:
    profile_id: str
    role: str
    airtime_s: float
    code_rate: float
    construction: str
    independent_decoding_draws: int


@dataclass(frozen=True, slots=True)
class CandidateStage:
    stage_id: str
    name: str
    run_condition: str
    contract_status: str
    candidate_ids: tuple[str, ...]
    duration_candidates: tuple[DurationCandidate, ...] = ()


@dataclass(frozen=True, slots=True)
class ValidationWindowSpec:
    source_artifact_id: str
    windows_per_density: int
    frames_per_window: int
    expected_windows: int


@dataclass(frozen=True, slots=True)
class VlcDiversityFrontierDeclaration:
    path: Path
    sha256: str
    frozen_date: str
    payload_bytes: int
    deadline_s: float
    miss_budget: float
    densities: tuple[float, ...]
    environment_seed: int
    artifacts: tuple[FrozenReference, ...]
    config_layers: tuple[FrozenReference, ...]
    validation_windows: ValidationWindowSpec
    baseline_config_hash: str
    baseline_rf_profile_id: str
    baseline_optical_profile_id: str
    baseline_joint_risks: tuple[float, ...]
    baseline_joint_worst_risk: float
    stages: tuple[CandidateStage, ...]
    output_paths: Mapping[str, Path]
    physical_candidate_execution_authorized: bool
    training_authorized: bool

    @property
    def candidate_ids(self) -> tuple[str, ...]:
        return tuple(candidate_id for stage in self.stages for candidate_id in stage.candidate_ids)


def _parse_artifacts(value: object, *, root: Path) -> tuple[FrozenReference, ...]:
    parsed: list[FrozenReference] = []
    for index, raw in enumerate(_sequence(value, name="baseline artifacts")):
        row = _mapping(
            raw,
            name=f"baseline artifact {index}",
            keys={"id", "path", "sha256", "schema"},
        )
        relative_path = _text(row["path"], name="artifact path")
        parsed.append(
            FrozenReference(
                reference_id=_text(row["id"], name="artifact ID"),
                path=_resolve(root, relative_path, name="artifact path"),
                relative_path=relative_path,
                sha256=_digest(row["sha256"], name="artifact SHA-256"),
                schema=_text(row["schema"], name="artifact schema"),
            )
        )
    result = tuple(parsed)
    actual = tuple(
        (row.reference_id, row.relative_path, row.sha256, row.schema) for row in result
    )
    if actual != _EXPECTED_ARTIFACTS:
        raise VlcDiversityFrontierError("baseline artifact provenance has drifted")
    return result


def _parse_config_layers(value: object, *, root: Path) -> tuple[FrozenReference, ...]:
    parsed: list[FrozenReference] = []
    for index, raw in enumerate(_sequence(value, name="config layers")):
        row = _mapping(raw, name=f"config layer {index}", keys={"path", "sha256"})
        relative_path = _text(row["path"], name="config-layer path")
        parsed.append(
            FrozenReference(
                reference_id=f"config-layer-{index:02d}",
                path=_resolve(root, relative_path, name="config-layer path"),
                relative_path=relative_path,
                sha256=_digest(row["sha256"], name="config-layer SHA-256"),
            )
        )
    result = tuple(parsed)
    if tuple((row.relative_path, row.sha256) for row in result) != _EXPECTED_CONFIG_LAYERS:
        raise VlcDiversityFrontierError("ordered baseline config layers have drifted")
    return result


def _parse_duration_candidates(value: object, *, deadline_s: float) -> tuple[DurationCandidate, ...]:
    parsed: list[DurationCandidate] = []
    for index, raw in enumerate(_sequence(value, name="Stage-A candidate order")):
        row = _mapping(
            raw,
            name=f"Stage-A candidate {index}",
            keys={
                "profile_id",
                "role",
                "airtime_s",
                "code_rate",
                "construction",
                "independent_decoding_draws",
            },
        )
        parsed.append(
            DurationCandidate(
                profile_id=_text(row["profile_id"], name="duration profile ID"),
                role=_text(row["role"], name="duration role"),
                airtime_s=_number(row["airtime_s"], name="duration airtime"),
                code_rate=_number(row["code_rate"], name="duration code rate"),
                construction=_text(row["construction"], name="duration construction"),
                independent_decoding_draws=_integer(
                    row["independent_decoding_draws"],
                    name="independent decoding draws",
                ),
            )
        )
    result = tuple(parsed)
    expected_ids = _EXPECTED_STAGE_METADATA[0][4]
    if (
        tuple(candidate.profile_id for candidate in result) != expected_ids
        or tuple(candidate.role for candidate in result)
        != ("control", "intervention", "intervention", "intervention")
        or tuple(candidate.construction for candidate in result)
        != (
            "single-coded-block",
            "single-longer-coded-block",
            "single-longer-coded-block",
            "single-longer-coded-block",
        )
        or any(candidate.independent_decoding_draws != 1 for candidate in result)
    ):
        raise VlcDiversityFrontierError("Stage-A coded-duration contract has drifted")
    expected_airtimes = (0.0024, 0.0048, 0.0072, 0.0096)
    expected_rates = (0.25, 0.125, 1.0 / 12.0, 0.0625)
    if any(
        not math.isclose(candidate.airtime_s, airtime, rel_tol=0.0, abs_tol=1e-15)
        or not math.isclose(candidate.code_rate, rate, rel_tol=0.0, abs_tol=1e-15)
        or candidate.airtime_s > deadline_s
        for candidate, airtime, rate in zip(
            result, expected_airtimes, expected_rates, strict=True
        )
    ):
        raise VlcDiversityFrontierError("Stage-A duration values have drifted")
    return result


def _parse_stages(value: object, *, deadline_s: float) -> tuple[CandidateStage, ...]:
    section = _mapping(value, name="candidate hierarchy", keys={"stage_order", "stages"})
    stage_order = tuple(
        _text(raw, name="stage ID")
        for raw in _sequence(section["stage_order"], name="stage order")
    )
    if stage_order != ("A", "B", "C", "D", "E"):
        raise VlcDiversityFrontierError("candidate stage order has drifted")

    stages: list[CandidateStage] = []
    for index, raw in enumerate(_sequence(section["stages"], name="candidate stages")):
        expected = _EXPECTED_STAGE_METADATA[index] if index < len(_EXPECTED_STAGE_METADATA) else None
        if expected is None:
            raise VlcDiversityFrontierError("undeclared candidate stage was added")
        stage_id = expected[0]
        keys = {
            "stage_id",
            "name",
            "run_condition",
            "contract_status",
            "candidate_order",
        }
        if stage_id == "A":
            keys.add("shared_failure_rule")
        row = _mapping(raw, name=f"candidate stage {index}", keys=keys)
        actual_metadata = (
            _text(row["stage_id"], name="stage ID"),
            _text(row["name"], name="stage name"),
            _text(row["run_condition"], name="stage run condition"),
            _text(row["contract_status"], name="stage contract status"),
        )
        if actual_metadata != expected[:4]:
            raise VlcDiversityFrontierError(f"Stage-{stage_id} metadata has drifted")
        if stage_id == "A":
            duration_candidates = _parse_duration_candidates(
                row["candidate_order"], deadline_s=deadline_s
            )
            candidate_ids = tuple(candidate.profile_id for candidate in duration_candidates)
            shared_rule = _text(row["shared_failure_rule"], name="shared failure rule")
            if shared_rule != (
                "geometry and blockage remain fixed for the complete coded block; "
                "no retransmission diversity is credited"
            ):
                raise VlcDiversityFrontierError("Stage-A shared-failure rule has drifted")
        else:
            duration_candidates = ()
            candidate_ids = tuple(
                _text(candidate, name=f"Stage-{stage_id} candidate ID")
                for candidate in _sequence(
                    row["candidate_order"], name=f"Stage-{stage_id} candidate order"
                )
            )
        if candidate_ids != expected[4]:
            raise VlcDiversityFrontierError(f"Stage-{stage_id} candidate order has drifted")
        stages.append(
            CandidateStage(
                stage_id=stage_id,
                name=actual_metadata[1],
                run_condition=actual_metadata[2],
                contract_status=actual_metadata[3],
                candidate_ids=candidate_ids,
                duration_candidates=duration_candidates,
            )
        )
    result = tuple(stages)
    if len(result) != len(_EXPECTED_STAGE_METADATA):
        raise VlcDiversityFrontierError("candidate stage count has drifted")
    candidate_ids = tuple(candidate for stage in result for candidate in stage.candidate_ids)
    if len(candidate_ids) != len(set(candidate_ids)):
        raise VlcDiversityFrontierError("candidate profile IDs must be globally unique")
    return result


def _verify_sources(
    *,
    artifacts: tuple[FrozenReference, ...],
    config_layers: tuple[FrozenReference, ...],
) -> None:
    for reference in (*config_layers, *artifacts):
        if not reference.path.is_file() or _sha256(reference.path) != reference.sha256:
            raise VlcDiversityFrontierError(
                f"{reference.reference_id} is absent or has drifted",
                artifact_path=reference.path,
            )
    for artifact in artifacts:
        payload = _json_mapping(artifact.path, name=artifact.reference_id)
        if payload.get("schema") != artifact.schema:
            raise VlcDiversityFrontierError(
                f"{artifact.reference_id} schema has drifted"
            )
        if payload.get("test_split_opened") is not False:
            raise VlcDiversityFrontierError(
                f"{artifact.reference_id} opened or omitted the test-split safety flag"
            )
        if "training_run_performed" in payload and payload["training_run_performed"] is not False:
            raise VlcDiversityFrontierError(
                f"{artifact.reference_id} training safety flag has drifted"
            )


def load_vlc_diversity_frontier_declaration(
    path: str | Path,
    *,
    project_root: str | Path,
    verify_evidence: bool = True,
) -> VlcDiversityFrontierDeclaration:
    """Load and fail-closed validate the VD0 machine-readable declaration."""

    root = Path(project_root).expanduser().resolve(strict=False)
    declaration_path = _resolve(root, str(path), name="VLC-diversity declaration")
    top = _mapping(
        load_yaml_file(declaration_path),
        name="VLC-diversity declaration",
        keys={
            "schema",
            "frozen_date",
            "objective",
            "provenance",
            "baseline_profile",
            "candidate_hierarchy",
            "gates",
            "execution",
            "decision",
        },
    )
    if top["schema"] != VLC_DIVERSITY_FRONTIER_DECLARATION_SCHEMA:
        raise VlcDiversityFrontierError("VLC-diversity declaration schema is unsupported")

    objective = _mapping(
        top["objective"],
        name="objective",
        keys={
            "payload_bytes",
            "deadline_s",
            "miss_budget",
            "densities_vehicles_per_lane_km",
            "required_split",
            "reliability_definition",
            "interpretation",
        },
    )
    payload_bytes = _integer(objective["payload_bytes"], name="payload bytes")
    deadline_s = _number(objective["deadline_s"], name="deadline")
    miss_budget = _number(objective["miss_budget"], name="miss budget")
    densities = tuple(
        _number(raw, name="density")
        for raw in _sequence(
            objective["densities_vehicles_per_lane_km"], name="densities"
        )
    )
    if (
        payload_bytes != 300
        or not math.isclose(deadline_s, 0.010, rel_tol=0.0, abs_tol=1e-15)
        or not math.isclose(miss_budget, 1e-4, rel_tol=0.0, abs_tol=1e-15)
        or densities != (10.0, 20.0, 30.0)
        or objective["required_split"] != "validation"
        or objective["reliability_definition"]
        != "mean conditional end-to-end packet deadline-miss probability"
    ):
        raise VlcDiversityFrontierError("VLC-diversity objective has drifted")
    _text(objective["interpretation"], name="objective interpretation")

    provenance = _mapping(
        top["provenance"],
        name="provenance",
        keys={
            "environment_seed",
            "actor_used",
            "checkpoint_used",
            "test_split_opened",
            "baseline_artifacts",
            "config_layers",
            "validation_windows",
        },
    )
    environment_seed = _integer(provenance["environment_seed"], name="environment seed")
    if environment_seed != 20260728:
        raise VlcDiversityFrontierError("environment seed has drifted")
    for flag in ("actor_used", "checkpoint_used", "test_split_opened"):
        if _boolean(provenance[flag], name=flag) is not False:
            raise VlcDiversityFrontierError(f"{flag} must remain false")
    artifacts = _parse_artifacts(provenance["baseline_artifacts"], root=root)
    config_layers = _parse_config_layers(provenance["config_layers"], root=root)
    window_raw = _mapping(
        provenance["validation_windows"],
        name="validation-window declaration",
        keys={
            "source_artifact_id",
            "windows_per_density",
            "frames_per_window",
            "expected_windows",
        },
    )
    windows = ValidationWindowSpec(
        source_artifact_id=_text(
            window_raw["source_artifact_id"], name="window source artifact ID"
        ),
        windows_per_density=_integer(
            window_raw["windows_per_density"], name="windows per density"
        ),
        frames_per_window=_integer(
            window_raw["frames_per_window"], name="frames per window"
        ),
        expected_windows=_integer(
            window_raw["expected_windows"], name="expected windows"
        ),
    )
    if windows != ValidationWindowSpec(
        source_artifact_id="state-regime-validation-windows",
        windows_per_density=3,
        frames_per_window=16,
        expected_windows=9,
    ):
        raise VlcDiversityFrontierError("validation-window contract has drifted")

    baseline = _mapping(
        top["baseline_profile"],
        name="baseline profile",
        keys={
            "config_hash",
            "rf_profile_id",
            "optical_profile_id",
            "contention_model",
            "half_duplex_model",
            "fallback_action",
            "canonical_action_count",
            "propagation_only_worst_density_mean",
            "nominal_joint_risk_by_density",
            "nominal_joint_worst_density_mean",
            "exact_target_met",
        },
    )
    baseline_config_hash = _digest(baseline["config_hash"], name="baseline config hash")
    rf_profile_id = _text(baseline["rf_profile_id"], name="RF profile ID")
    optical_profile_id = _text(
        baseline["optical_profile_id"], name="optical profile ID"
    )
    risks_raw = _mapping(
        baseline["nominal_joint_risk_by_density"],
        name="nominal joint risks",
        keys={"10", "20", "30"},
    )
    baseline_risks = tuple(
        _number(risks_raw[str(int(density))], name=f"density-{density:g} risk")
        for density in densities
    )
    worst_risk = _number(
        baseline["nominal_joint_worst_density_mean"], name="worst joint risk"
    )
    propagation_mean = _number(
        baseline["propagation_only_worst_density_mean"], name="propagation mean"
    )
    if (
        baseline_config_hash
        != "f654d1e573d905b369aeaf8e3a127fc77be0112d440d820b57a661f07bd39513"
        or rf_profile_id
        != "qpsk-2p0ms__rx2-mrc-independent-ideal-zero-loss__rf-capacity-4x__nominal"
        or optical_profile_id
        != "vlc-direct-wide-60deg__ook-4p5mbps__2p4ms__rate-1of4"
        or baseline["contention_model"] != "pair-local-200m"
        or baseline["half_duplex_model"] != "endpoint-specific"
        or baseline["fallback_action"] != "DUP-4"
        or _integer(baseline["canonical_action_count"], name="action count") != 9
        or not math.isclose(
            propagation_mean, 0.0001182919226271053, rel_tol=0.0, abs_tol=1e-18
        )
        or any(
            not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12)
            for actual, expected in zip(
                baseline_risks,
                (
                    0.0008577270842049645,
                    0.007473536273655897,
                    0.013031727623604678,
                ),
                strict=True,
            )
        )
        or not math.isclose(
            worst_risk, 0.013031727623604678, rel_tol=0.0, abs_tol=1e-18
        )
        or _boolean(baseline["exact_target_met"], name="exact target flag") is not False
    ):
        raise VlcDiversityFrontierError("frozen baseline profile has drifted")

    stages = _parse_stages(top["candidate_hierarchy"], deadline_s=deadline_s)

    gates = _mapping(
        top["gates"],
        name="gates",
        keys={
            "vd1_reconciliation",
            "propagation",
            "joint_feasibility",
            "density_aggregation",
            "ppo",
            "physical_contract",
        },
    )
    for key, value in gates.items():
        _text(value, name=f"{key} gate")

    execution = _mapping(
        top["execution"],
        name="execution",
        keys={
            "no_adaptive_axis_expansion",
            "no_training_during_frontier",
            "no_test_split",
            "dry_run_evaluates_channel_frames",
            "output_paths",
        },
    )
    for flag in (
        "no_adaptive_axis_expansion",
        "no_training_during_frontier",
        "no_test_split",
    ):
        if _boolean(execution[flag], name=flag) is not True:
            raise VlcDiversityFrontierError(f"{flag} must remain true")
    if _integer(
        execution["dry_run_evaluates_channel_frames"],
        name="dry-run frame count",
        minimum=0,
    ) != 0:
        raise VlcDiversityFrontierError("VD0 dry run must evaluate zero channel frames")
    output_raw = _mapping(
        execution["output_paths"],
        name="output paths",
        keys={
            "structural_report",
            "baseline_audit",
            "propagation_frontier",
            "joint_frontier",
            "final_summary",
        },
    )
    output_paths = {
        key: _resolve(root, value, name=f"{key} output path")
        for key, value in output_raw.items()
    }

    decision = _mapping(
        top["decision"],
        name="decision",
        keys={
            "physical_candidate_execution_authorized",
            "training_authorized",
            "claim_boundary",
        },
    )
    physical_authorized = _boolean(
        decision["physical_candidate_execution_authorized"],
        name="physical-candidate authorization",
    )
    training_authorized = _boolean(
        decision["training_authorized"], name="training authorization"
    )
    if physical_authorized or training_authorized:
        raise VlcDiversityFrontierError("VD0 cannot authorize execution or training")
    _text(decision["claim_boundary"], name="claim boundary")

    if verify_evidence:
        _verify_sources(artifacts=artifacts, config_layers=config_layers)

    return VlcDiversityFrontierDeclaration(
        path=declaration_path,
        sha256=_sha256(declaration_path),
        frozen_date=_text(top["frozen_date"], name="frozen date"),
        payload_bytes=payload_bytes,
        deadline_s=deadline_s,
        miss_budget=miss_budget,
        densities=densities,
        environment_seed=environment_seed,
        artifacts=artifacts,
        config_layers=config_layers,
        validation_windows=windows,
        baseline_config_hash=baseline_config_hash,
        baseline_rf_profile_id=rf_profile_id,
        baseline_optical_profile_id=optical_profile_id,
        baseline_joint_risks=baseline_risks,
        baseline_joint_worst_risk=worst_risk,
        stages=stages,
        output_paths=output_paths,
        physical_candidate_execution_authorized=physical_authorized,
        training_authorized=training_authorized,
    )


def _validation_window_rows(
    declaration: VlcDiversityFrontierDeclaration,
) -> tuple[Mapping[str, object], ...]:
    matches = tuple(
        artifact
        for artifact in declaration.artifacts
        if artifact.reference_id == declaration.validation_windows.source_artifact_id
    )
    if len(matches) != 1:
        raise VlcDiversityFrontierError("validation-window source is not unique")
    payload = _json_mapping(matches[0].path, name="validation-window source")
    raw_windows = _sequence(payload.get("sampled_windows"), name="sampled windows")
    rows: list[Mapping[str, object]] = []
    for index, raw in enumerate(raw_windows):
        if not isinstance(raw, Mapping):
            raise VlcDiversityFrontierError(f"sampled window {index} is not an object")
        row = cast(Mapping[str, object], raw)
        if row.get("split") == "validation":
            rows.append(row)
    result = tuple(rows)
    spec = declaration.validation_windows
    density_counts: Counter[float] = Counter()
    for index, row in enumerate(result):
        required = {
            "density_vehicles_per_lane_km",
            "frames",
            "split",
            "start_frame_index",
            "trace_id",
        }
        if set(row) != required:
            raise VlcDiversityFrontierError(
                f"validation window {index} fields have drifted"
            )
        density = _number(
            row["density_vehicles_per_lane_km"], name="validation density"
        )
        frames = _integer(row["frames"], name="validation frames")
        if density not in declaration.densities or frames != spec.frames_per_window:
            raise VlcDiversityFrontierError("validation-window shape has drifted")
        density_counts[density] += 1
        _integer(row["start_frame_index"], name="window start", minimum=0)
        _text(row["trace_id"], name="validation trace ID")
    if (
        len(result) != spec.expected_windows
        or tuple(density_counts[density] for density in declaration.densities)
        != (spec.windows_per_density,) * len(declaration.densities)
    ):
        raise VlcDiversityFrontierError("validation-window count has drifted")
    return result


def structural_vlc_diversity_dry_run(
    declaration: VlcDiversityFrontierDeclaration,
    *,
    project_root: str | Path,
) -> dict[str, object]:
    """Validate provenance and wiring without evaluating a channel frame."""

    root = Path(project_root).expanduser().resolve(strict=False)
    config = load_config(
        tuple(layer.path for layer in declaration.config_layers),
        project_root=root,
    )
    effective_hash = config_hash(config)
    if (
        effective_hash != declaration.baseline_config_hash
        or config.service.payload_bytes != declaration.payload_bytes
        or not math.isclose(
            config.service.deadline_s, declaration.deadline_s, rel_tol=0.0, abs_tol=1e-15
        )
        or not math.isclose(
            config.service.miss_budget, declaration.miss_budget, rel_tol=0.0, abs_tol=1e-15
        )
        or config.rf.modulation != "qpsk"
        or config.rf.full_carrier_resources != 4
        or config.rf.sensing_band != "nominal"
        or config.rf.receive_diversity.antenna_count != 2
        or config.rf.receive_diversity.combining_rule != "maximum-ratio-combining"
        or config.rf.receive_diversity.branch_correlation != 0.0
        or config.rf.receive_diversity.implementation_loss_db != 0.0
        or not math.isclose(config.rf.timing.airtime_s, 0.002, abs_tol=1e-15)
        or config.vlc.modulation != "ook"
        or not math.isclose(config.vlc.receiver_fov_deg, 60.0, abs_tol=1e-15)
        or not math.isclose(config.vlc.timing.airtime_s, 0.0024, abs_tol=1e-15)
        or not config.vlc.complete_blockage_main
        or config.vlc.residual_optical_floor_enabled
        or config.environment.no_observation_fallback_action != "DUP-4"
        or len(config.environment.actions) != 9
    ):
        raise VlcDiversityFrontierError("effective frozen baseline configuration has drifted")

    windows = _validation_window_rows(declaration)
    joint_artifact = next(
        artifact
        for artifact in declaration.artifacts
        if artifact.reference_id == "exploratory-joint-baseline"
    )
    joint_payload = _json_mapping(joint_artifact.path, name="exploratory joint baseline")
    decision = joint_payload.get("decision")
    if not isinstance(decision, Mapping):
        raise VlcDiversityFrontierError("exploratory joint decision is absent")
    raw_cells = _sequence(joint_payload.get("cells"), name="exploratory joint cells")
    nominal_cells = tuple(
        cast(Mapping[str, object], cell)
        for cell in raw_cells
        if isinstance(cell, Mapping)
        and cell.get("cell_id")
        == "rf-capacity-4x__wide-60deg__nominal__contract-dup4"
    )
    if len(nominal_cells) != 1:
        raise VlcDiversityFrontierError("nominal exploratory joint cell is not unique")
    density_rows = _sequence(
        nominal_cells[0].get("densities"), name="nominal joint density rows"
    )
    if len(density_rows) != len(declaration.densities):
        raise VlcDiversityFrontierError("nominal joint density-row count has drifted")
    observed_risks: list[float] = []
    for density, raw_row in zip(declaration.densities, density_rows, strict=True):
        if not isinstance(raw_row, Mapping):
            raise VlcDiversityFrontierError("nominal joint density row is malformed")
        row = cast(Mapping[str, object], raw_row)
        if not math.isclose(
            _number(row.get("density_vehicles_per_lane_km"), name="joint density"),
            density,
            rel_tol=0.0,
            abs_tol=1e-15,
        ):
            raise VlcDiversityFrontierError("nominal joint density order has drifted")
        observed_risks.append(
            _number(
                row.get("mean_pair_local_candidate_conditional_miss_risk"),
                name="joint density risk",
            )
        )
    if (
        decision.get("exact_system_target_met") is not False
        or any(
            not math.isclose(observed, frozen, rel_tol=0.0, abs_tol=1e-18)
            for observed, frozen in zip(
                observed_risks, declaration.baseline_joint_risks, strict=True
            )
        )
        or not math.isclose(
            _number(
                decision.get("nominal_training_worst_density_mean"),
                name="nominal joint worst-density mean",
            ),
            declaration.baseline_joint_worst_risk,
            rel_tol=0.0,
            abs_tol=1e-15,
        )
    ):
        raise VlcDiversityFrontierError("exploratory joint baseline decision has drifted")

    return {
        "schema": VLC_DIVERSITY_FRONTIER_DECLARATION_SCHEMA,
        "declaration_sha256": declaration.sha256,
        "baseline_config_hash": effective_hash,
        "environment_seed": declaration.environment_seed,
        "densities_vehicles_per_lane_km": list(declaration.densities),
        "validation_windows": len(windows),
        "validation_frames_declared": sum(
            _integer(row["frames"], name="validation frames") for row in windows
        ),
        "baseline_artifacts_verified": len(declaration.artifacts),
        "config_layers_verified": len(declaration.config_layers),
        "stage_order": [stage.stage_id for stage in declaration.stages],
        "candidate_order": list(declaration.candidate_ids),
        "stage_candidate_counts": {
            stage.stage_id: len(stage.candidate_ids) for stage in declaration.stages
        },
        "blocked_physical_stages": [
            stage.stage_id
            for stage in declaration.stages
            if stage.contract_status.startswith("blocked-pending")
        ],
        "output_paths": {
            key: str(path.relative_to(root))
            for key, path in declaration.output_paths.items()
        },
        "channel_frames_evaluated": 0,
        "training_performed": False,
        "test_split_opened": False,
        "physical_candidate_execution_authorized": (
            declaration.physical_candidate_execution_authorized
        ),
        "training_authorized": declaration.training_authorized,
    }


__all__ = [
    "CandidateStage",
    "DurationCandidate",
    "FrozenReference",
    "VLC_DIVERSITY_FRONTIER_DECLARATION_SCHEMA",
    "ValidationWindowSpec",
    "VlcDiversityFrontierDeclaration",
    "VlcDiversityFrontierError",
    "load_vlc_diversity_frontier_declaration",
    "structural_vlc_diversity_dry_run",
]
