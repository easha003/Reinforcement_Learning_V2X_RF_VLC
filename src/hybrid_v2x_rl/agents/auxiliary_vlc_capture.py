"""AV1: provenance-checked validation snapshots for the isolated optical study."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from hybrid_v2x_rl.agents.vlc_diversity_baseline_audit import _config, _validation_windows
from hybrid_v2x_rl.agents.vlc_diversity_frontier import load_vlc_diversity_frontier_declaration
from hybrid_v2x_rl.config.models import ProjectConfig
from hybrid_v2x_rl.core.pair_geometry import pair_geometry
from hybrid_v2x_rl.core.policy_actions import PolicyAction
from hybrid_v2x_rl.mean_field.action_ledger import FrameActionLedger
from hybrid_v2x_rl.mean_field.deterministic_rollout import run_policy_rollout_with_state
from hybrid_v2x_rl.mean_field.frames import TraceCatalog
from hybrid_v2x_rl.mean_field.normalization import ObservationNormalizer
from hybrid_v2x_rl.mean_field.policy_interface import (
    OracleChannelTruth,
    PolicyProposal,
    PopulationPolicyFrame,
)

DECLARATION = Path("configs/evaluation/auxiliary_vlc_offload.yaml")
SNAPSHOT_SCHEMA = "hybrid-rf-vlc-rl.auxiliary-vlc-snapshot.v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    """Publish complete artifacts atomically; optionally compress large scenes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(temporary, "wt", encoding="utf-8") as stream:
            json.dump(payload, stream, sort_keys=True, allow_nan=False, default=_scalar)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"unsupported artifact value: {type(value)}")


def read_json(path: Path) -> Any:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def load_contract(root: Path) -> tuple[dict[str, Any], ProjectConfig]:
    payload = yaml.safe_load((root / DECLARATION).read_text())
    if payload["schema"] != "hybrid-rf-vlc-rl.auxiliary-vlc-offload.v1":
        raise ValueError("AV declaration schema mismatch")
    for path, expected in (
        (payload["source_declaration"], payload["source_declaration_sha256"]),
        (payload["optical"]["pattern"], payload["optical"]["pattern_sha256"]),
    ):
        if sha256(root / path) != expected:
            raise ValueError(f"AV source drift: {path}")
    objective = payload["objective"]
    if objective != {
        "payload_bytes": 300, "deadline_s": 0.010, "generation_period_s": 0.100,
        "miss_budget": 1e-4, "densities": [10, 20, 30], "split": "validation",
        "windows": 9, "frames_per_window": 16,
    }:
        raise ValueError("AV objective drift")
    if payload["execution"]["training_authorized"] or payload["execution"]["test_split_authorized"]:
        raise ValueError("AV is validation only")
    source = load_vlc_diversity_frontier_declaration(
        payload["source_declaration"], project_root=root, verify_evidence=True,
    )
    return dict(payload), _config(source, project_root=root)


@dataclass
class CapturePolicy:
    """Fixed DUP-4 action; observes truth without using it to choose actions."""

    frames: list[dict[str, Any]] = field(default_factory=list)
    name: str = "av1-validation-snapshot-fixed-dup4"
    requires_oracle_truth: bool = True

    def select_actions(
        self, decision: PopulationPolicyFrame, *, channel_truth: OracleChannelTruth | None,
    ) -> tuple[PolicyProposal, ...]:
        if decision.frame.split != "validation" or channel_truth is None:
            raise ValueError("AV capture requires validation truth")
        frame = decision.frame
        ledger = FrameActionLedger.from_frame(
            frame, dict.fromkeys(frame.active_pair_ids, PolicyAction.DUP_4),
            resource_map=decision.resource_map,
        )
        physics = decision.local_rf_model.evaluate(
            decision.local_rf_context, ledger,
            propagation_by_pair={key: value.rf_propagation for key, value in channel_truth.items()},
        )
        rows = []
        for pair, actor in zip(frame.pairs, decision.actor_frame.rows, strict=True):
            truth = channel_truth[pair.pair_id]
            geometry = pair_geometry(pair.transmitter, pair.receiver)
            rf = physics.attempt_risks.risk_for(pair.pair_id)
            rows.append({
                "pair_id": pair.pair_id,
                "tx": pair.transmitter.vehicle_id, "rx": pair.receiver.vehicle_id,
                "episode_step": pair.episode_step, "lifecycle": asdict(pair.lifecycle),
                "usable": actor.usable,
                "geometry": asdict(geometry),
                "rf": {**asdict(truth.rf_propagation),
                       "propagation_state": truth.rf_propagation.propagation_state.value},
                "primary": {**asdict(truth.vlc_result),
                            "failure_cause": truth.vlc_result.failure_cause.value},
                "dup4_collision": rf.collision_probability,
                "dup4_half_duplex": rf.half_duplex_probability,
                "dup4_risk": rf.total_failure_probability**4 * truth.vlc_result.total_failure_probability,
                "dup4_local_utilization": rf.local_response.pool_utilization,
            })
        self.frames.append({
            "trace_id": frame.trace_id, "density": frame.density,
            "frame_index": frame.index, "time_s": frame.time_s,
            "vehicles": [asdict(v) for v in frame.vehicles],
            "rows": rows,
        })
        return tuple(PolicyAction.DUP_4 if row.usable else None for row in decision.actor_frame.rows)


def capture(root: Path, trace_root: Path) -> Path:
    declaration, config = load_contract(root)
    source = load_vlc_diversity_frontier_declaration(
        declaration["source_declaration"], project_root=root, verify_evidence=True,
    )
    windows = _validation_windows(source)
    catalog = TraceCatalog.from_splits(trace_root, config.environment.splits)
    output = root / str(declaration["execution"]["output_directory"])
    provenance = {
        "schema": SNAPSHOT_SCHEMA, "declaration_sha256": sha256(root / DECLARATION),
        "capture_code_sha256": sha256(Path(__file__)),
        "environment_seed": source.environment_seed,
    }
    inventory = []
    for index, window in enumerate(windows):
        path = output / f"window-{index:02d}.json.gz"
        window_record = asdict(window)
        if path.is_file():
            stored = read_json(path)
            if stored["provenance"] != provenance or stored["window"] != window_record:
                raise ValueError(f"snapshot provenance drift: {path}")
        else:
            print(f"AV1 window {index + 1}/{len(windows)} {window.trace_id}", flush=True)
            policy = CapturePolicy()
            normalizer = ObservationNormalizer.from_config(config).freeze()
            result = run_policy_rollout_with_state(
                config, catalog.source(window.trace_id), policy=policy,
                environment_seed=source.environment_seed, policy_seed=0,
                start_frame_index=window.start_frame_index, max_frames=window.frames,
                normalization_state=normalizer, oracle_controls_unusable_rows=False,
            )
            if result.normalization_state != normalizer or len(policy.frames) != window.frames:
                raise ValueError("capture normalization or frame count drift")
            stored = {"provenance": provenance, "window": window_record, "frames": policy.frames}
            atomic_json(path, stored)
        inventory.append({"file": path.name, "sha256": sha256(path),
                          "rows": sum(len(frame["rows"]) for frame in stored["frames"])})
    manifest = output / "snapshot_manifest.json"
    atomic_json(manifest, {"provenance": provenance, "windows": inventory,
                          "test_split_opened": False, "training_performed": False})
    print(f"AV1 snapshots complete: {manifest}", flush=True)
    return manifest
