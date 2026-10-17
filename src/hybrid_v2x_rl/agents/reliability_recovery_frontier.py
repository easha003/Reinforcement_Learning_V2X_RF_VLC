"""Frozen declaration for the diagnostic reliability-recovery frontier.

RR0 is deliberately structural.  It verifies provenance and the predeclared
counterfactual axes without loading a population frame, evaluating a channel,
or authorizing training.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

from hybrid_v2x_rl.config.loader import load_yaml_file
from hybrid_v2x_rl.core.errors import HybridV2XError

RELIABILITY_RECOVERY_DECLARATION_SCHEMA: Final = (
    "hybrid-rf-vlc-rl.reliability-recovery-frontier-declaration.v1"
)

_EXPECTED_EVIDENCE: Final = (
    (
        "validation-windows",
        "artifacts/evaluations/phase8_state_regime_audit.json",
        "35b240c2fc58b46f02999d225663b6a91803509309cf098b4927e19aa6a7b2a7",
        "hybrid-rf-vlc-rl.state-regime-audit.v3",
    ),
    (
        "vlc-baseline-audit",
        "artifacts/evaluations/vlc_diversity_baseline_audit.json",
        "dc4dd91077748cf4b0e14bd658b9e7745c98688d8c002acbf95fd6148cfd673a",
        "hybrid-rf-vlc-rl.vlc-diversity-baseline-audit.v1",
    ),
    (
        "exploratory-joint-baseline",
        "artifacts/evaluations/phase8_exploratory_joint_override.json",
        "7c463a464246ed15af6f7f634e2776c1587cef3315c142cc8a1121ebcdd643a4",
        "hybrid-rf-vlc-rl.exploratory-joint-override-result.v1",
    ),
    (
        "vlc-diversity-propagation-frontier",
        "artifacts/evaluations/vlc_diversity_propagation_frontier.json",
        "98d02f1f05f0841f88613140d250c1a38976522314433ec3a4e141d4f07b8492",
        "hybrid-rf-vlc-rl.vlc-diversity-propagation-frontier.v1",
    ),
    (
        "vlc-diversity-frontier-declaration",
        "configs/evaluation/vlc_diversity_frontier.yaml",
        "771ee8e8d264c48851118940b9a9f44ad7ab52d357f8f14364d03c7198333e24",
        None,
    ),
    (
        "vlc-diversity-physical-contract",
        "configs/evaluation/vlc_diversity_contract_v1.yaml",
        "2043c9f60dd084a5ca01ceaaa7fb8909275eec516b3d54726aa3de0d59f3b967",
        None,
    ),
)

_EXPECTED_OPTICAL_LEVELS: Final = (
    ("aux-none", 1.0, 0.0),
    ("aux-rescue-90pct", 0.1, 0.9),
    ("aux-rescue-99pct", 0.01, 0.99),
    ("aux-rescue-99p9pct", 0.001, 0.999),
    ("aux-rescue-99p99pct", 0.0001, 0.9999),
    ("aux-perfect-bound", 0.0, 1.0),
)

_EXPECTED_COORDINATION_REGIMES: Final = (
    ("current-access", 1.0, 1.0),
    ("collision-removed-bound", 0.0, 1.0),
    ("half-duplex-removed-bound", 1.0, 0.0),
    ("collision-and-half-duplex-removed-bound", 0.0, 0.0),
)

_EXPECTED_STAGES: Final = (
    "RR0",
    "RR1",
    "RR2",
    "RR3",
    "RR4",
)


class ReliabilityRecoveryFrontierError(HybridV2XError):
    """The recovery-frontier declaration or its evidence has drifted."""


def _mapping(value: object, *, name: str, keys: set[str]) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or set(value) != keys:
        raise ReliabilityRecoveryFrontierError(
            f"{name} fields do not match the frozen schema"
        )
    return cast(Mapping[str, object], value)


def _sequence(value: object, *, name: str) -> tuple[object, ...]:
    if not isinstance(value, list | tuple) or not value:
        raise ReliabilityRecoveryFrontierError(f"{name} must be a nonempty array")
    return tuple(value)


def _text(value: object, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ReliabilityRecoveryFrontierError(f"{name} must be nonempty text")
    return value


def _number(value: object, *, name: str) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise ReliabilityRecoveryFrontierError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ReliabilityRecoveryFrontierError(f"{name} must be finite")
    return result


def _integer(value: object, *, name: str, minimum: int = 1) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ReliabilityRecoveryFrontierError(
            f"{name} must be an integer >= {minimum}"
        )
    return value


def _boolean(value: object, *, name: str) -> bool:
    if type(value) is not bool:
        raise ReliabilityRecoveryFrontierError(f"{name} must be boolean")
    return value


def _digest(value: object, *, name: str) -> str:
    result = _text(value, name=name)
    if len(result) != 64 or any(character not in "0123456789abcdef" for character in result):
        raise ReliabilityRecoveryFrontierError(f"{name} must be a lowercase SHA-256")
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve(root: Path, relative_path: str) -> Path:
    return (root / relative_path).resolve(strict=False)


@dataclass(frozen=True, slots=True)
class RecoveryEvidence:
    evidence_id: str
    relative_path: str
    path: Path
    sha256: str
    schema: str | None


@dataclass(frozen=True, slots=True)
class OpticalAuxiliaryLevel:
    level_id: str
    residual_miss_factor: float
    rescue_probability: float

    def __post_init__(self) -> None:
        if not self.level_id or not 0.0 <= self.residual_miss_factor <= 1.0:
            raise ReliabilityRecoveryFrontierError("optical level is invalid")
        if not math.isclose(
            self.rescue_probability,
            1.0 - self.residual_miss_factor,
            rel_tol=0.0,
            abs_tol=1e-15,
        ):
            raise ReliabilityRecoveryFrontierError(
                "optical rescue and residual factors do not reconcile"
            )


@dataclass(frozen=True, slots=True)
class RFCoordinationRegime:
    regime_id: str
    collision_residual_factor: float
    half_duplex_residual_factor: float

    def __post_init__(self) -> None:
        if not self.regime_id or any(
            value not in (0.0, 1.0)
            for value in (
                self.collision_residual_factor,
                self.half_duplex_residual_factor,
            )
        ):
            raise ReliabilityRecoveryFrontierError(
                "RF coordination regime must be a declared mechanism corner"
            )


@dataclass(frozen=True, slots=True)
class ReliabilityRecoveryDeclaration:
    path: Path
    sha256: str
    payload_bytes: int
    deadline_s: float
    miss_budget: float
    densities: tuple[float, ...]
    environment_seed: int
    evidence: tuple[RecoveryEvidence, ...]
    optical_levels: tuple[OpticalAuxiliaryLevel, ...]
    coordination_regimes: tuple[RFCoordinationRegime, ...]
    stage_ids: tuple[str, ...]
    validation_windows: int
    frames_per_window: int
    heavy_run_monitor_interval_minutes: int
    propagation_output_path: Path
    joint_output_path: Path
    final_report_path: Path

    @property
    def declared_validation_frames(self) -> int:
        return self.validation_windows * self.frames_per_window


def _load_evidence(
    rows: object,
    *,
    project_root: Path,
    verify: bool,
) -> tuple[RecoveryEvidence, ...]:
    result: list[RecoveryEvidence] = []
    for index, raw in enumerate(_sequence(rows, name="evidence")):
        row = _mapping(
            raw,
            name=f"evidence[{index}]",
            keys={"id", "path", "sha256", "schema"},
        )
        relative_path = _text(row["path"], name="evidence path")
        schema_value = row["schema"]
        if schema_value is not None and not isinstance(schema_value, str):
            raise ReliabilityRecoveryFrontierError("evidence schema is invalid")
        item = RecoveryEvidence(
            evidence_id=_text(row["id"], name="evidence id"),
            relative_path=relative_path,
            path=_resolve(project_root, relative_path),
            sha256=_digest(row["sha256"], name="evidence SHA-256"),
            schema=schema_value,
        )
        if verify:
            if not item.path.is_file() or _sha256(item.path) != item.sha256:
                raise ReliabilityRecoveryFrontierError(
                    "frozen evidence is absent or has drifted",
                    artifact_path=item.path,
                )
            if item.schema is not None:
                try:
                    payload = json.loads(item.path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as error:
                    raise ReliabilityRecoveryFrontierError(
                        "JSON evidence is unreadable", artifact_path=item.path
                    ) from error
                if not isinstance(payload, Mapping) or payload.get("schema") != item.schema:
                    raise ReliabilityRecoveryFrontierError(
                        "evidence schema has drifted", artifact_path=item.path
                    )
        result.append(item)
    actual = tuple(
        (row.evidence_id, row.relative_path, row.sha256, row.schema) for row in result
    )
    if actual != _EXPECTED_EVIDENCE:
        raise ReliabilityRecoveryFrontierError("frozen evidence provenance has drifted")
    return tuple(result)


def load_reliability_recovery_declaration(
    path: str | Path,
    *,
    project_root: str | Path,
    verify_evidence: bool = True,
) -> ReliabilityRecoveryDeclaration:
    """Load and strictly validate the RR0 declaration."""

    root = Path(project_root).expanduser().resolve(strict=False)
    declaration_path = Path(path).expanduser()
    if not declaration_path.is_absolute():
        declaration_path = root / declaration_path
    declaration_path = declaration_path.resolve(strict=False)
    top = _mapping(
        load_yaml_file(declaration_path),
        name="declaration",
        keys={
            "schema",
            "frozen_date",
            "objective",
            "provenance",
            "frozen_baseline",
            "counterfactual_axes",
            "stages",
            "execution",
            "claim_boundary",
        },
    )
    if top["schema"] != RELIABILITY_RECOVERY_DECLARATION_SCHEMA:
        raise ReliabilityRecoveryFrontierError("declaration schema is unsupported")
    if top["frozen_date"] != "2026-10-16":
        raise ReliabilityRecoveryFrontierError("frozen date has drifted")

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
            "purpose",
        },
    )
    payload_bytes = _integer(objective["payload_bytes"], name="payload bytes")
    deadline_s = _number(objective["deadline_s"], name="deadline")
    miss_budget = _number(objective["miss_budget"], name="miss budget")
    densities = tuple(
        _number(value, name="density")
        for value in _sequence(
            objective["densities_vehicles_per_lane_km"], name="densities"
        )
    )
    if (
        payload_bytes != 300
        or not math.isclose(deadline_s, 0.010, abs_tol=1e-15)
        or not math.isclose(miss_budget, 1e-4, abs_tol=1e-15)
        or densities != (10.0, 20.0, 30.0)
        or objective["required_split"] != "validation"
    ):
        raise ReliabilityRecoveryFrontierError("objective has drifted")
    _text(objective["reliability_definition"], name="reliability definition")
    _text(objective["purpose"], name="purpose")

    provenance = _mapping(
        top["provenance"],
        name="provenance",
        keys={
            "branch_point_commit",
            "environment_seed",
            "actor_used",
            "checkpoint_used",
            "training_performed",
            "test_split_opened",
            "evidence",
        },
    )
    if provenance["branch_point_commit"] != "450afebd6d6bf019716cf71b99e56ffba29ced53":
        raise ReliabilityRecoveryFrontierError("branch point has drifted")
    environment_seed = _integer(provenance["environment_seed"], name="seed")
    if environment_seed != 20260728 or any(
        _boolean(provenance[name], name=name)
        for name in (
            "actor_used",
            "checkpoint_used",
            "training_performed",
            "test_split_opened",
        )
    ):
        raise ReliabilityRecoveryFrontierError(
            "RR0 cannot use an actor, checkpoint, training, or test data"
        )
    evidence = _load_evidence(
        provenance["evidence"], project_root=root, verify=verify_evidence
    )

    baseline = _mapping(
        top["frozen_baseline"],
        name="frozen baseline",
        keys={
            "service",
            "rf_profile",
            "optical_profile",
            "contention_model",
            "half_duplex_model",
            "fallback_action",
            "propagation_worst_density_mean",
            "joint_risk_by_density",
        },
    )
    joint_risk = _mapping(
        baseline["joint_risk_by_density"],
        name="baseline joint risks",
        keys={"10", "20", "30"},
    )
    expected_risks = {
        "10": 0.0008577270842049645,
        "20": 0.007473536273655897,
        "30": 0.013031727623604678,
    }
    if (
        baseline["service"] != "300B-10ms-1e-4"
        or baseline["contention_model"] != "pair-local-200m"
        or baseline["half_duplex_model"] != "endpoint-specific"
        or baseline["fallback_action"] != "DUP-4"
        or not math.isclose(
            _number(
                baseline["propagation_worst_density_mean"],
                name="propagation baseline",
            ),
            0.0001182919226271053,
            abs_tol=1e-18,
        )
        or any(
            not math.isclose(
                _number(joint_risk[key], name=f"joint risk {key}"),
                expected,
                abs_tol=1e-18,
            )
            for key, expected in expected_risks.items()
        )
    ):
        raise ReliabilityRecoveryFrontierError("baseline evidence has drifted")
    _text(baseline["rf_profile"], name="RF profile")
    _text(baseline["optical_profile"], name="optical profile")

    axes = _mapping(
        top["counterfactual_axes"],
        name="counterfactual axes",
        keys={"optical_auxiliary", "rf_coordination"},
    )
    optical = _mapping(
        axes["optical_auxiliary"],
        name="optical axis",
        keys={
            "interpretation",
            "combination_rule",
            "evaluation_order",
            "physical_claim_allowed",
        },
    )
    if _boolean(optical["physical_claim_allowed"], name="physical claim allowed"):
        raise ReliabilityRecoveryFrontierError("counterfactual optical axis cannot make a physical claim")
    _text(optical["interpretation"], name="optical interpretation")
    if optical["combination_rule"] != (
        "p_vlc_combined = p_vlc_primary * auxiliary_residual_miss_factor"
    ):
        raise ReliabilityRecoveryFrontierError("optical combination rule has drifted")
    optical_levels: list[OpticalAuxiliaryLevel] = []
    for index, raw in enumerate(
        _sequence(optical["evaluation_order"], name="optical levels")
    ):
        row = _mapping(
            raw,
            name=f"optical level {index}",
            keys={
                "id",
                "auxiliary_residual_miss_factor",
                "optical_rescue_probability",
            },
        )
        optical_levels.append(
            OpticalAuxiliaryLevel(
                level_id=_text(row["id"], name="optical level id"),
                residual_miss_factor=_number(
                    row["auxiliary_residual_miss_factor"], name="optical residual"
                ),
                rescue_probability=_number(
                    row["optical_rescue_probability"], name="optical rescue"
                ),
            )
        )
    if tuple(
        (row.level_id, row.residual_miss_factor, row.rescue_probability)
        for row in optical_levels
    ) != _EXPECTED_OPTICAL_LEVELS:
        raise ReliabilityRecoveryFrontierError("optical axis order has drifted")

    coordination = _mapping(
        axes["rf_coordination"],
        name="RF coordination axis",
        keys={"interpretation", "evaluation_order", "scheduler_claim_allowed"},
    )
    if _boolean(
        coordination["scheduler_claim_allowed"], name="scheduler claim allowed"
    ):
        raise ReliabilityRecoveryFrontierError("RF bounds cannot make a scheduler claim")
    _text(coordination["interpretation"], name="RF interpretation")
    regimes: list[RFCoordinationRegime] = []
    for index, raw in enumerate(
        _sequence(coordination["evaluation_order"], name="RF regimes")
    ):
        row = _mapping(
            raw,
            name=f"RF regime {index}",
            keys={
                "id",
                "collision_residual_factor",
                "half_duplex_residual_factor",
            },
        )
        regimes.append(
            RFCoordinationRegime(
                regime_id=_text(row["id"], name="RF regime id"),
                collision_residual_factor=_number(
                    row["collision_residual_factor"], name="collision residual"
                ),
                half_duplex_residual_factor=_number(
                    row["half_duplex_residual_factor"], name="half-duplex residual"
                ),
            )
        )
    if tuple(
        (
            row.regime_id,
            row.collision_residual_factor,
            row.half_duplex_residual_factor,
        )
        for row in regimes
    ) != _EXPECTED_COORDINATION_REGIMES:
        raise ReliabilityRecoveryFrontierError("RF coordination order has drifted")

    stages = _sequence(top["stages"], name="stages")
    stage_ids: list[str] = []
    for index, raw in enumerate(stages):
        if not isinstance(raw, Mapping) or "id" not in raw:
            raise ReliabilityRecoveryFrontierError(f"stage {index} is invalid")
        stage_ids.append(_text(raw["id"], name=f"stage {index} id"))
    if tuple(stage_ids) != _EXPECTED_STAGES:
        raise ReliabilityRecoveryFrontierError("stage order has drifted")

    execution = _mapping(
        top["execution"],
        name="execution",
        keys={
            "validation_windows",
            "windows_per_density",
            "frames_per_window",
            "exact_assignment_cap",
            "max_search_iterations",
            "no_adaptive_axis_expansion",
            "no_training_during_frontier",
            "no_test_split",
            "heavy_run_monitor_interval_minutes",
            "output_paths",
        },
    )
    validation_windows = _integer(execution["validation_windows"], name="windows")
    windows_per_density = _integer(
        execution["windows_per_density"], name="windows per density"
    )
    frames_per_window = _integer(
        execution["frames_per_window"], name="frames per window"
    )
    monitor_minutes = _integer(
        execution["heavy_run_monitor_interval_minutes"], name="monitor interval"
    )
    if (
        validation_windows != 9
        or windows_per_density != 3
        or validation_windows != windows_per_density * len(densities)
        or frames_per_window != 16
        or _integer(execution["exact_assignment_cap"], name="assignment cap") != 100000
        or _integer(execution["max_search_iterations"], name="search iterations") != 16
        or not all(
            _boolean(execution[name], name=name)
            for name in (
                "no_adaptive_axis_expansion",
                "no_training_during_frontier",
                "no_test_split",
            )
        )
        or monitor_minutes != 60
    ):
        raise ReliabilityRecoveryFrontierError("execution controls have drifted")
    output = _mapping(
        execution["output_paths"],
        name="output paths",
        keys={"propagation", "joint", "final_report"},
    )

    claims = _mapping(
        top["claim_boundary"],
        name="claim boundary",
        keys={
            "exact_target_required_per_density",
            "counterfactual_is_not_implementation",
            "counterfactual_cannot_authorize_training",
            "physical_candidate_requires_calibrated_pattern_power_cost_and_correlation",
            "scheduler_candidate_requires_explicit_conflict_timing_and_resource_contract",
        },
    )
    if not all(_boolean(value, name=key) for key, value in claims.items()):
        raise ReliabilityRecoveryFrontierError("claim boundary cannot be relaxed")

    return ReliabilityRecoveryDeclaration(
        path=declaration_path,
        sha256=_sha256(declaration_path),
        payload_bytes=payload_bytes,
        deadline_s=deadline_s,
        miss_budget=miss_budget,
        densities=densities,
        environment_seed=environment_seed,
        evidence=evidence,
        optical_levels=tuple(optical_levels),
        coordination_regimes=tuple(regimes),
        stage_ids=tuple(stage_ids),
        validation_windows=validation_windows,
        frames_per_window=frames_per_window,
        heavy_run_monitor_interval_minutes=monitor_minutes,
        propagation_output_path=_resolve(
            root, _text(output["propagation"], name="propagation output")
        ),
        joint_output_path=_resolve(root, _text(output["joint"], name="joint output")),
        final_report_path=_resolve(
            root, _text(output["final_report"], name="final report")
        ),
    )


def structural_reliability_recovery_dry_run(
    declaration: ReliabilityRecoveryDeclaration,
) -> dict[str, object]:
    """Return the zero-frame RR0 proof."""

    if not isinstance(declaration, ReliabilityRecoveryDeclaration):
        raise ReliabilityRecoveryFrontierError(
            "dry run requires a validated recovery declaration"
        )
    return {
        "schema": RELIABILITY_RECOVERY_DECLARATION_SCHEMA,
        "declaration_sha256": declaration.sha256,
        "objective": {
            "payload_bytes": declaration.payload_bytes,
            "deadline_s": declaration.deadline_s,
            "miss_budget": declaration.miss_budget,
            "densities_vehicles_per_lane_km": list(declaration.densities),
        },
        "evidence_artifacts_verified": len(declaration.evidence),
        "optical_levels_frozen": len(declaration.optical_levels),
        "rf_coordination_regimes_frozen": len(declaration.coordination_regimes),
        "maximum_declared_joint_cells_before_stop_rules": (
            len(declaration.optical_levels) * len(declaration.coordination_regimes)
        ),
        "validation_windows_declared": declaration.validation_windows,
        "validation_frames_declared": declaration.declared_validation_frames,
        "heavy_run_monitor_interval_minutes": (
            declaration.heavy_run_monitor_interval_minutes
        ),
        "channel_frames_evaluated": 0,
        "training_performed": False,
        "test_split_opened": False,
        "physical_or_scheduler_claim_allowed": False,
        "training_authorized": False,
        "next_stage": "RR1-counterfactual-risk-kernel-and-invariants",
    }


__all__ = [
    "RELIABILITY_RECOVERY_DECLARATION_SCHEMA",
    "OpticalAuxiliaryLevel",
    "RFCoordinationRegime",
    "RecoveryEvidence",
    "ReliabilityRecoveryDeclaration",
    "ReliabilityRecoveryFrontierError",
    "load_reliability_recovery_declaration",
    "structural_reliability_recovery_dry_run",
]
