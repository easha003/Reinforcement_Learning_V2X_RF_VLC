"""The new paper campaign is isolated from the stopped guided pilot."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from hybrid_v2x_rl.agents.causal_teacher import TRAIN_TRACE_IDS
from hybrid_v2x_rl.config import config_hash

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "run_paper_three_arm_training", ROOT / "scripts/run_paper_three_arm_training.py"
)
assert SPEC is not None and SPEC.loader is not None
paper = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = paper
SPEC.loader.exec_module(paper)


def test_paper_training_keeps_primary_service_and_5e3_final_budget() -> None:
    settings = paper.declaration(ROOT)
    assert settings["evaluation_miss_budget"] == 0.005
    assert settings["policy_seeds"] == [1101, 1102, 1103, 1104, 1105]
    assert settings["test_split_authorized"] is False
    for seed in settings["policy_seeds"]:
        guided = paper.campaign_config(ROOT, arm="guided", seed=seed)
        unguided = paper.campaign_config(ROOT, arm="unguided", seed=seed)
        assert guided.training == unguided.training
        assert guided.service == unguided.service
        assert guided.rf == unguided.rf
        assert guided.vlc == unguided.vlc
        assert guided.training.total_transitions_per_seed == 300_000
        assert tuple(stage.miss_budget for stage in guided.training.curriculum) == (0.01, 0.005)
        assert guided.vlc.execution_profile == "primary-serial-v1"
        assert guided.service.payload_bytes == 300
        assert guided.service.deadline_s == 0.01
        assert guided.project.experiment != unguided.project.experiment
        assert config_hash(guided) != config_hash(unguided)
        assert "pilot" not in str(paper.run_root(ROOT, arm="guided", seed=seed))


def test_paper_manifest_uses_training_traces_only_and_detects_drift(tmp_path: Path) -> None:
    for trace_id in TRAIN_TRACE_IDS:
        trace = tmp_path / trace_id
        trace.mkdir()
        (trace / "manifest.json").write_text(json.dumps({"trace_id": trace_id}))
    first = paper.input_manifest(ROOT, tmp_path)
    assert set(first["train_trace_manifest_sha256"]) == TRAIN_TRACE_IDS
    assert first["test_split_opened"] is False
    assert len(first["config_sha256"]) == 10
    changed = tmp_path / sorted(TRAIN_TRACE_IDS)[0] / "manifest.json"
    changed.write_text(json.dumps({"trace_id": changed.parent.name, "changed": True}))
    second = paper.input_manifest(ROOT, tmp_path)
    assert second["train_trace_manifest_sha256"] != first["train_trace_manifest_sha256"]


def test_undeclared_arm_or_seed_is_rejected() -> None:
    with pytest.raises(ValueError, match="undeclared"):
        paper.campaign_config(ROOT, arm="guided", seed=1001)
    with pytest.raises(ValueError, match="undeclared"):
        paper.campaign_config(ROOT, arm="other", seed=1101)
