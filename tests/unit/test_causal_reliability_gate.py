"""Causal boundaries, probability fitting, own-rollout execution and fail-closed gates."""

from __future__ import annotations

import importlib.util
import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hybrid_v2x_rl.agents.optimistic_vlc_ppo import load_profile
from hybrid_v2x_rl.artifacts.store import ArtifactStore
from hybrid_v2x_rl.config import config_hash
from hybrid_v2x_rl.core.policy_actions import PolicyAction
from hybrid_v2x_rl.mean_field.baselines import (
    OPTICAL_ESTIMATOR_FEATURES,
    SupervisedOpticalRiskEstimator,
)
from hybrid_v2x_rl.mean_field.congestion_feedback import ActorObservationSchema
from hybrid_v2x_rl.mean_field.deterministic_rollout import run_policy_rollout_with_state
from hybrid_v2x_rl.mean_field.frames import FrameTraceSource
from hybrid_v2x_rl.mean_field.normalization import ObservationNormalizer
from hybrid_v2x_rl.mobility.trace_io import MobilityTraceWriter, VehicleTraceRecord
from hybrid_v2x_rl.observation.builder import ObservationBuilder

ROOT = Path(__file__).resolve().parents[2]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


models = load_script("causal_risk_models")
gate = load_script("run_causal_reliability_gate")
SETTINGS = json.loads((ROOT / gate.DECLARATION).read_text())


def test_group_weights_give_equal_trace_weight():
    weights = models.group_weights(["a", "b", "b", "b"])
    assert weights[0] == pytest.approx(weights[1:].sum())
    assert weights.mean() == pytest.approx(1)
    with pytest.raises(ValueError):
        models.group_weights([])


@pytest.mark.parametrize("split", ["validation", "test"])
def test_training_roles_reject_nontraining_traces(split):
    source = FrameTraceSource.discover(f"synthetic-d10-{split}-000")
    with pytest.raises(ValueError, match="only training"):
        gate.trace_role(source, SETTINGS)


def test_training_roles_are_disjoint_by_whole_trace():
    for replica, role in enumerate(("fit", "calibration", "selection")):
        for density in (10, 20, 30):
            source = FrameTraceSource.discover(f"synthetic-d{density}-train-{replica:03d}")
            assert gate.trace_role(source, SETTINGS) == role


@pytest.mark.parametrize("key,value", [("benchmark", .05), ("automatic_ppo_authorized", True),
                                     ("test_split_authorized", True), ("fresh_replicates", [0, 1, 2]),
                                     ("monitor_interval_s", 30)])
def test_contract_rejects_relaxation_or_training_authority(key, value):
    settings = {**SETTINGS, key: value}
    with pytest.raises(ValueError):
        gate.validate_contract(settings)


@pytest.mark.parametrize("kind", models.MODELS)
def test_feature_extractor_is_column_addressed_and_ignores_truth(kind):
    columns = (*OPTICAL_ESTIMATOR_FEATURES, *models.HISTORY, "exact_vlc_channel_state")
    x = np.arange(2 * len(columns), dtype=float).reshape(2, -1)
    expected = models.feature_matrix(x, columns, kind)
    x[:, -1] += 1000
    assert np.array_equal(expected, models.feature_matrix(x, columns, kind))
    assert np.array_equal(expected, models.feature_matrix(x[:, ::-1], columns[::-1], kind))
    with pytest.raises(ValueError):
        models.feature_matrix(x[:, :-1], columns, kind)


def test_probability_loss_recovers_mean_in_identical_feature_example():
    raw = np.zeros((40, len(OPTICAL_ESTIMATOR_FEATURES)))
    target = np.asarray([0.] * 36 + [1.] * 4)
    settings = {**SETTINGS, "epochs": 400, "learning_rate": .05}
    model = models.fit_model("context-linear", raw, target, OPTICAL_ESTIMATOR_FEATURES, ["fit"] * 40, settings)
    before = {k: v.clone() for k, v in model.network.state_dict().items()}
    assert model.predict(raw[:1], columns=OPTICAL_ESTIMATOR_FEATURES)[0] == pytest.approx(.1, abs=.005)
    models.calibrate(model, raw, target, OPTICAL_ESTIMATOR_FEATURES, ["calibration"] * 40)
    assert all(torch.equal(v, model.network.state_dict()[k]) for k, v in before.items())
    assert model.calibration_slope > 0
    restored = models.RiskModel.from_dict(model.as_dict())
    assert np.array_equal(model.predict(raw, columns=OPTICAL_ESTIMATOR_FEATURES), restored.predict(raw, columns=OPTICAL_ESTIMATOR_FEATURES))


def fake_decision(ages=(.05, -.1, .5), usable=True):
    return SimpleNamespace(columns=("vlc_quality_age",), actor_frame=SimpleNamespace(rows=[
        SimpleNamespace(pair_id=str(i), usable=usable, values=(age,) if usable else None) for i, age in enumerate(ages)]))


def fake_model(kind):
    return SimpleNamespace(kind=kind, predict=lambda x, **kwargs: np.full(len(x), 1e-5))


def test_controller_rejects_truth_and_handles_missing_own_history():
    controller = gate.CausalController(fake_model(models.MODELS[2]), True, 1e-4, PolicyAction.RF_4, .25)
    with pytest.raises(ValueError, match="must not receive truth"):
        controller.select_actions(None, channel_truth={})
    assert controller.select_actions(fake_decision(), channel_truth=None) == (PolicyAction.VLC, PolicyAction.DUP_4, PolicyAction.DUP_4)
    assert controller.last_history_fallbacks == 2
    assert controller.select_actions(fake_decision(usable=False), channel_truth=None) == (None, None, None)


@pytest.mark.parametrize("backup", tuple(PolicyAction)[1:])
def test_backup_family_covers_every_rf_and_dup_action(backup):
    model = SimpleNamespace(kind="context-linear", predict=lambda x, **kwargs: np.ones(len(x)))
    controller = gate.CausalController(model, True, 1e-4, backup, .25)
    assert controller.select_actions(fake_decision(), channel_truth=None) == (backup,) * 3


def gate_windows():
    windows = []
    for density in (10, 20, 30):
        for replica in SETTINGS["fresh_replicates"]:
            for start in SETTINGS["starts"]:
                frames = []
                for index in range(start, start + SETTINGS["fresh_frames"]):
                    frames.append({"trace_id": f"synthetic-d{density}-validation-{replica:03d}", "frame_index": index,
                        "density": density, "packets": 10000, "risk_sum": 1., "misses": 1, "cost_sum": 10000.,
                        "rf_attempts": 0, "action_counts": {"VLC": 10000}, "unsafe_vlc_only": 1,
                        "optical_service_denied": 0, "history_probe_fallbacks": 0, "unusable_observations": 0,
                        "comparators": {"original_causal": {"risk_sum": 10.}, "fixed_dup4": {"risk_sum": 20.}}})
                windows.append({"frames": frames})
    return windows


def test_gate_pass_is_not_training_authority_or_certificate():
    result = gate.gate_statistics(gate_windows(), SETTINGS)
    assert result["verdict"] == "PASS"
    assert not result["automatic_ppo_authorized"]
    assert not result["real_world_or_rare_event_certification"]
    assert all(d["trace_bootstrap_upper95"] == pytest.approx(1e-4) for d in result["densities"])


@pytest.mark.parametrize("field,value", [("risk_sum", 10.), ("misses", 10), ("rf_attempts", 40000),
                                       ("action_counts", {"DUP-4": 10000})])
def test_gate_holds_when_one_density_fails(field, value):
    windows = gate_windows()
    for window in windows:
        for frame in window["frames"]:
            if frame["density"] == 20:
                frame[field] = value
    result = gate.gate_statistics(windows, SETTINGS)
    assert result["verdict"] == "HOLD"
    assert not all(result["densities"][1]["checks"].values())


@pytest.mark.parametrize("mode", ["missing", "duplicate", "old_trace"])
def test_gate_refuses_missing_duplicate_or_reused_validation(mode):
    windows = gate_windows()
    if mode == "missing":
        windows.pop()
    elif mode == "duplicate":
        windows.append(deepcopy(windows[-1]))
    else:
        windows[-1]["frames"][0]["trace_id"] = "synthetic-d30-validation-000"
    with pytest.raises(ValueError, match="fresh validation"):
        gate.gate_statistics(windows, SETTINGS)


def tiny_source(tmp_path, config, trace="synthetic-d10-validation-901", artifact_root=None):
    vehicles = [VehicleTraceRecord(trace_id=trace, time_s=.05 * step, vehicle_id=f"v{i}",
        x_m=8.*i+.2*step, y_m=0., heading_rad=0., speed_mps=4., acceleration_mps2=0.,
        length_m=4.5, width_m=1.8, height_m=1.5, lane_id="lane", edge_id="edge", route_id="route", vehicle_type="passenger")
        for step in range(9) for i in range(4)]
    pairs = [{"trace_id": trace, "pair_id": f"p{i}", "tx_id": f"v{i}", "rx_id": f"v{i+1}",
        "start_s": 0., "end_s": .4, "duration_s": .4, "initial_distance_m": 8., "route_id": "route",
        "eligibility_reason": "trace_end", "has_intervening_vehicle": False} for i in range(3)]
    artifact = MobilityTraceWriter(ArtifactStore(artifact_root or tmp_path / "artifacts"), rows_per_part=9).write(
        trace_id=trace, vehicles=vehicles, signals=(), pairs=pairs, network_definition="{}", route_definition="{}",
        resolved_config_yaml="test: causal-gate\n", config_hash=config_hash(config), code_version="test", random_seeds={"mobility": 3})
    return FrameTraceSource.discover(artifact.path, expected_split="validation")


@pytest.mark.parametrize("history", [False, True])
@pytest.mark.parametrize("backup", [PolicyAction.RF_3, PolicyAction.DUP_4])
def test_real_sequential_rollout_and_diagnostic_comparators(tmp_path, history, backup):
    config = load_profile(ROOT, profile="primary-serial-v1")
    source = tiny_source(tmp_path, config)
    columns = ActorObservationSchema(local=ObservationBuilder.from_config(config.observation).schema).columns
    kind = "optical-history-mlp" if history else "context-linear"
    width = len(models.feature_names(kind)) + (6 if history else 0)
    network = models.make_network(kind, width)
    with torch.no_grad():
        for p in network.parameters():
            p.zero_()
    model = models.RiskModel(kind, columns, np.zeros(width), np.ones(width), network)
    controller = gate.CausalController(model, True, 1e-4, backup, .25)
    original = SupervisedOpticalRiskEstimator.fit(np.zeros((40, len(columns))), np.full(40, .5), columns=columns)
    wrapper = gate.MatchedBaselines(controller, config, original)
    observer = gate.GateObserver(controller)
    result = run_policy_rollout_with_state(config, source, policy=wrapper, max_frames=4,
        normalization_state=ObservationNormalizer.from_config(config).freeze(), frame_observer=observer)
    assert len(observer.frames) == len(wrapper.frames) == 4
    assert sum(f["packets"] for f in observer.frames) == result.report.transitions
    assert sum(f["risk_sum"] for f in observer.frames) == pytest.approx(result.report.conditional_risk_sum)
    assert sum(f["rf_attempts"] for f in observer.frames) == result.report.reserved_rf_attempts
    assert sum(f["misses"] for f in observer.frames) == result.report.misses
    assert all(set(f) == {"fixed_dup4", "original_causal"} for f in wrapper.frames)
    assert controller.requires_oracle_truth is False


def test_frozen_manifest_does_not_include_new_campaign_files():
    from hybrid_v2x_rl.agents.optimistic_vlc_ppo import source_manifest
    manifest = source_manifest(ROOT)
    assert all(str(p) not in manifest for p in gate.SOURCES)


def test_history_features_use_newest_not_padding_only_columns():
    assert models.HISTORY[-4:] == tuple(f"vlc_quality_history[{i}]" for i in range(4, 8))
    assert "vlc_quality_history[0]" not in models.feature_names("optical-history-mlp")


def test_campaign_cache_fails_closed(tmp_path):
    campaign = gate.Campaign.__new__(gate.Campaign)
    campaign.provenance = {"source": "fixture"}
    path = tmp_path / "cache.json.gz"
    campaign.save(path, {"window": 1}, metric=2)
    assert campaign.cached(path, {"window": 1})["metric"] == 2
    with pytest.raises(ValueError, match="provenance drift"):
        campaign.cached(path, {"window": 2})
    campaign.provenance = {"source": "changed"}
    with pytest.raises(ValueError, match="provenance drift"):
        campaign.cached(path, {"window": 1})


def test_fresh_trace_orchestration_and_resume_with_real_rollouts(tmp_path, monkeypatch):
    """Tiny generated artifact substitutes only mobility generation, not policy physics."""
    from hybrid_v2x_rl.mean_field.frames import TraceCatalog

    campaign = gate.Campaign.__new__(gate.Campaign)
    campaign.root = ROOT
    campaign.output = tmp_path / "study"
    campaign.output.mkdir()
    campaign.settings = {**SETTINGS, "densities": [10], "fresh_replicates": [101], "starts": [0], "fresh_frames": 4}
    campaign.config = load_profile(ROOT, profile="primary-serial-v1")
    campaign.catalog = TraceCatalog(())
    campaign.provenance = {"fixture": True}
    columns = ActorObservationSchema(local=ObservationBuilder.from_config(campaign.config.observation).schema).columns
    network = models.make_network("context-linear", len(OPTICAL_ESTIMATOR_FEATURES))
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.zero_()
    model = models.RiskModel("context-linear", columns, np.zeros(len(OPTICAL_ESTIMATOR_FEATURES)), np.ones(len(OPTICAL_ESTIMATOR_FEATURES)), network)
    campaign.original = SupervisedOpticalRiskEstimator.fit(np.zeros((40, len(columns))), np.full(40, .5), columns=columns)
    selected = {"name": "fixture", "model": model.as_dict(), "calibrated": True, "threshold": 1e-4, "backup": "DUP-4"}
    gate.atomic_json(campaign.output / "selected-controller.json", selected)
    calls = []

    def generate(pipeline, density, *, split, replicate):
        calls.append((density, split, replicate))
        trace = f"synthetic-d{density}-validation-{replicate:03d}"
        tiny_source(tmp_path, pipeline.config, trace=trace, artifact_root=pipeline.plan.output_root)
        return SimpleNamespace(to_record=lambda: {"passed": True, "trace_id": trace})

    monkeypatch.setattr(gate.GridTracePipeline, "run_density", generate)
    monkeypatch.setattr(gate.shutil, "disk_usage", lambda path: SimpleNamespace(free=16*1024**3))
    windows = campaign.validate(selected)
    assert len(windows) == 1
    assert windows[0]["own_sequential_history"]
    assert len(windows[0]["frames"]) == 4
    assert all("comparators" in f for f in windows[0]["frames"])
    # Reports contain tuples in memory and arrays after JSON restoration.
    assert campaign.validate(selected) == json.loads(json.dumps(windows))
    assert calls == [(10, "validation", 101)]


def test_gate_report_includes_failed_checks_and_no_ppo_authority(tmp_path):
    result = gate.gate_statistics(gate_windows(), SETTINGS)
    result["selected_controller"] = "fixture"
    (tmp_path / "docs").mkdir()
    gate.write_report(tmp_path, result, {"backup_trials": []})
    report = (tmp_path / "docs/CAUSAL_RELIABILITY_GATE_RESULTS.md").read_text()
    assert "not certification" in report
    assert "does not authorize resuming" in report
    assert "three trace" in report
