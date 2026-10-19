"""Frozen pilot declaration, matched profiles, and source/data provenance."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from hybrid_v2x_rl.agents.causal_teacher import (
    TRAIN_TRACE_IDS,
    optical_guidance_weight,
)
from hybrid_v2x_rl.config import config_hash

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "run_causal_teacher_pilot", ROOT / "scripts/run_causal_teacher_pilot.py"
)
assert SPEC is not None and SPEC.loader is not None
pilot = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = pilot
SPEC.loader.exec_module(pilot)


def test_guided_and_unguided_use_matched_primary_physics_but_distinct_checkpoints():
    settings = pilot.declaration(ROOT)
    assert settings["transition_budget_per_policy"] == 300_000
    assert not settings["test_split_authorized"]
    assert not settings["automatic_full_authorized"]
    guided = pilot.pilot_config(ROOT, guided=True)
    unguided = pilot.pilot_config(ROOT, guided=False)
    assert guided.vlc.execution_profile == unguided.vlc.execution_profile == "primary-serial-v1"
    assert guided.service == unguided.service
    assert guided.rf == unguided.rf
    assert guided.training == unguided.training
    assert config_hash(guided) != config_hash(unguided)
    assert tuple(stage.miss_budget for stage in guided.training.curriculum) == (
        0.01, 0.005, 0.003
    )


def test_teacher_weight_decays_once_and_does_not_reappear():
    assert optical_guidance_weight(0) == pytest.approx(0.05)
    assert optical_guidance_weight(75_000) == pytest.approx(0.025)
    assert optical_guidance_weight(150_000) == 0.0
    assert optical_guidance_weight(300_000) == 0.0
    with pytest.raises(ValueError):
        optical_guidance_weight(-1)


def test_manifest_has_only_nine_training_traces_and_detects_drift(tmp_path: Path):
    for trace_id in TRAIN_TRACE_IDS:
        trace = tmp_path / trace_id
        trace.mkdir()
        (trace / "manifest.json").write_text(json.dumps({"trace_id": trace_id}))
    first = pilot.input_manifest(ROOT, tmp_path)
    assert set(first["train_trace_manifest_sha256"]) == TRAIN_TRACE_IDS
    assert first["test_split_opened"] is False
    assert first["full_training_authorized"] is False
    assert first["guided_config_sha256"] != first["unguided_config_sha256"]
    changed = tmp_path / sorted(TRAIN_TRACE_IDS)[0] / "manifest.json"
    changed.write_text(json.dumps({"trace_id": changed.parent.name, "changed": True}))
    second = pilot.input_manifest(ROOT, tmp_path)
    assert second["train_trace_manifest_sha256"] != first["train_trace_manifest_sha256"]
