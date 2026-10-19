"""Train-only teacher labels, causal imitation, and real sequential feedback."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hybrid_v2x_rl.agents.causal_teacher import (
    TRAIN_TRACE_IDS,
    OpticalImitationNetwork,
    OpticalImitationPolicy,
    OpticalTeacherLabelCollector,
    OpticalTeacherSample,
    TeacherGuidedTracePPOCollector,
    collect_fixed_dup4_teacher_samples,
    fit_optical_imitation,
    imitation_artifact_payload,
    restore_imitation_artifact,
)
from hybrid_v2x_rl.agents.dual_ascent import PerDensityDualAscent
from hybrid_v2x_rl.agents.optimistic_vlc_ppo import load_profile
from hybrid_v2x_rl.agents.ppo import PPOUpdater
from hybrid_v2x_rl.agents.trace_training import optimize_ppo, prepare_rollout
from hybrid_v2x_rl.artifacts.store import ArtifactStore
from hybrid_v2x_rl.config import config_hash
from hybrid_v2x_rl.core.policy_actions import PolicyAction
from hybrid_v2x_rl.mean_field.critic_observations import CentralizedCriticBuilder
from hybrid_v2x_rl.mean_field.deterministic_rollout import run_policy_rollout_with_state
from hybrid_v2x_rl.mean_field.frames import FrameTraceSource
from hybrid_v2x_rl.mean_field.normalization import ObservationNormalizer
from hybrid_v2x_rl.mobility.trace_io import MobilityTraceWriter, VehicleTraceRecord

ROOT = Path(__file__).resolve().parents[2]


def fake_decision(*, split="train", usable=(True, True, False), masked_vlc=False):
    pair_ids = ("p0", "p1", "p2")
    masks = np.ones((3, len(PolicyAction)), dtype=np.bool_)
    if masked_vlc:
        masks[1, int(PolicyAction.VLC)] = False
    return SimpleNamespace(
        frame=SimpleNamespace(split=split, trace_id=f"synthetic-d10-{split}-000", index=3),
        actor_frame=SimpleNamespace(
            rows=tuple(
                SimpleNamespace(pair_id=pair_id, usable=active)
                for pair_id, active in zip(pair_ids, usable, strict=True)
            )
        ),
        observation=SimpleNamespace(
            pair_ids=pair_ids,
            actor_observations=np.zeros((3, 37), dtype=np.float32),
            action_masks=masks,
        ),
        population_size=3,
    )


def fake_truth():
    return {
        pair_id: SimpleNamespace(
            vlc_result=SimpleNamespace(total_failure_probability=risk)
        )
        for pair_id, risk in zip(("p0", "p1", "p2"), (1e-5, 1e-2, 0.5), strict=True)
    }


def test_teacher_collects_only_train_labels_and_always_acts_dup4():
    collector = OpticalTeacherLabelCollector()
    proposals = collector.select_actions(fake_decision(), channel_truth=fake_truth())
    assert proposals == (PolicyAction.DUP_4, PolicyAction.DUP_4, None)
    assert tuple(sample.admit_vlc for sample in collector.samples) == (True, False)
    assert all(len(sample.actor_observation) == 37 for sample in collector.samples)
    assert all(set(sample.__dataclass_fields__) == {
        "trace_id", "frame_index", "pair_id", "actor_observation", "admit_vlc"
    } for sample in collector.samples)


@pytest.mark.parametrize("split", ["validation", "test"])
def test_teacher_rejects_nontraining_splits(split):
    with pytest.raises(ValueError, match="training split"):
        OpticalTeacherLabelCollector().select_actions(
            fake_decision(split=split), channel_truth=fake_truth()
        )


def test_teacher_rejects_missing_or_unaligned_truth():
    collector = OpticalTeacherLabelCollector()
    with pytest.raises(ValueError, match="requires channel truth"):
        collector.select_actions(fake_decision(), channel_truth=None)
    with pytest.raises(ValueError, match="align"):
        collector.select_actions(fake_decision(), channel_truth={"p0": fake_truth()["p0"]})
    undeclared = fake_decision()
    undeclared.frame.trace_id = "synthetic-d10-train-999"
    with pytest.raises(ValueError, match="declared training trace"):
        collector.select_actions(undeclared, channel_truth=fake_truth())


def test_imitation_fit_is_deterministic_and_rejects_validation_rows():
    samples = tuple(
        OpticalTeacherSample(
            trace_id="synthetic-d10-train-000",
            frame_index=index,
            pair_id=f"p{index}",
            actor_observation=(float(index % 2),) + (0.0,) * 36,
            admit_vlc=bool(index % 2),
        )
        for index in range(20)
    )
    first = fit_optical_imitation(samples, epochs=3, batch_size=8)
    second = fit_optical_imitation(samples, epochs=3, batch_size=8)
    assert all(
        torch.equal(value, second.state_dict()[key])
        for key, value in first.state_dict().items()
    )
    invalid = OpticalTeacherSample(
        trace_id="synthetic-d10-validation-000", frame_index=0, pair_id="bad",
        actor_observation=(0.0,) * 37, admit_vlc=False,
    )
    with pytest.raises(ValueError, match="non-training"):
        fit_optical_imitation((*samples, invalid), epochs=1)


def test_imitation_policy_never_receives_truth_and_respects_action_masks():
    network = OpticalImitationNetwork()
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.zero_()
        network.layers[-1].bias.fill_(10.0)
    policy = OpticalImitationPolicy(network)
    decision = fake_decision(masked_vlc=True)
    assert policy.select_actions(decision, channel_truth=None) == (
        PolicyAction.VLC, PolicyAction.DUP_4, None
    )
    with pytest.raises(ValueError, match="cannot receive channel truth"):
        policy.select_actions(decision, channel_truth=fake_truth())
    assert not policy.requires_oracle_truth
    with torch.no_grad():
        network.layers[-1].bias.fill_(-10.0)
    decision = fake_decision()
    decision.observation.action_masks[0, int(PolicyAction.DUP_4)] = False
    decision.observation.action_masks[1, int(PolicyAction.DUP_4)] = False
    decision.observation.action_masks[1, int(PolicyAction.VLC)] = False
    assert policy.select_actions(decision, channel_truth=None) == (
        PolicyAction.VLC, None, None
    )


def test_primary_profile_does_not_share_roof_checkpoint_config():
    primary = load_profile(ROOT, profile="primary-serial-v1")
    roof = load_profile(ROOT, profile="roof-eight-serial-v1")
    assert config_hash(primary) != config_hash(roof)


def tiny_training_source(tmp_path: Path, config: object) -> FrameTraceSource:
    trace = "synthetic-d10-train-000"
    vehicles = [
        VehicleTraceRecord(
            trace_id=trace, time_s=0.05 * step, vehicle_id=f"v{index}",
            x_m=8.0 * index + 0.2 * step, y_m=0.0, heading_rad=0.0,
            speed_mps=4.0, acceleration_mps2=0.0, length_m=4.5,
            width_m=1.8, height_m=1.5, lane_id="lane", edge_id="edge",
            route_id="route", vehicle_type="passenger",
        )
        for step in range(9)
        for index in range(4)
    ]
    pairs = [
        {
            "trace_id": trace, "pair_id": f"p{index}", "tx_id": f"v{index}",
            "rx_id": f"v{index+1}", "start_s": 0.0, "end_s": 0.4,
            "duration_s": 0.4, "initial_distance_m": 8.0, "route_id": "route",
            "eligibility_reason": "trace_end", "has_intervening_vehicle": False,
        }
        for index in range(3)
    ]
    artifact = MobilityTraceWriter(
        ArtifactStore(tmp_path / "artifacts"), rows_per_part=9
    ).write(
        trace_id=trace, vehicles=vehicles, signals=(), pairs=pairs,
        network_definition="{}", route_definition="{}",
        resolved_config_yaml="test: causal-teacher\n", config_hash=config_hash(config),
        code_version="test", random_seeds={"mobility": 3},
    )
    return FrameTraceSource.discover(artifact.path, expected_split="train")


def test_real_train_collection_and_own_feedback_imitation_rollout(tmp_path):
    config = load_profile(ROOT, profile="primary-serial-v1")
    source = tiny_training_source(tmp_path, config)
    collector = OpticalTeacherLabelCollector()
    collected = run_policy_rollout_with_state(
        config, source, policy=collector, max_frames=4,
        freeze_normalization_at_end=True,
    )
    assert len(collector.samples) == collected.report.usable_transitions > 0
    assert set(collected.report.action_counts[i] for i in range(8)) == {0}
    samples = collect_fixed_dup4_teacher_samples(
        config=config, source=source, normalization_state=collected.normalization_state,
        max_frames=4,
    )
    assert len(samples) == collected.report.usable_transitions
    with pytest.raises(ValueError, match="frozen training normalization"):
        collect_fixed_dup4_teacher_samples(
            config=config, source=source,
            normalization_state=ObservationNormalizer.from_config(config).snapshot(),
            max_frames=4,
        )
    network = fit_optical_imitation(samples, epochs=2, batch_size=8)
    hashes = {trace_id: f"{index + 1:064x}" for index, trace_id in enumerate(sorted(TRAIN_TRACE_IDS))}
    artifact = imitation_artifact_payload(
        network, config=config, normalization_state=collected.normalization_state,
        train_trace_hashes=hashes, protocol_sha256="a" * 64,
    )
    artifact = json.loads(json.dumps(artifact))
    restored, restored_normalization = restore_imitation_artifact(
        artifact, config=config, train_trace_hashes=hashes, protocol_sha256="a" * 64,
    )
    assert restored_normalization == collected.normalization_state
    assert all(torch.equal(value, restored.state_dict()[key]) for key, value in network.state_dict().items())
    with pytest.raises(ValueError, match="provenance"):
        restore_imitation_artifact(
            artifact, config=config, train_trace_hashes=hashes, protocol_sha256="b" * 64,
        )
    changed_hashes = {**hashes, sorted(hashes)[0]: "c" * 64}
    with pytest.raises(ValueError, match="provenance"):
        restore_imitation_artifact(
            artifact, config=config, train_trace_hashes=changed_hashes,
            protocol_sha256="a" * 64,
        )
    with pytest.raises(ValueError, match="provenance"):
        restore_imitation_artifact(
            artifact, config=load_profile(ROOT, profile="roof-eight-serial-v1"),
            train_trace_hashes=hashes, protocol_sha256="a" * 64,
        )
    policy = OpticalImitationPolicy(network)
    evaluated = run_policy_rollout_with_state(
        config, source, policy=policy, max_frames=4,
        normalization_state=collected.normalization_state,
    )
    assert evaluated.report.transitions == collected.report.transitions
    assert evaluated.report.normalization_frozen
    assert sum(evaluated.report.action_counts) == evaluated.report.transitions
    assert not policy.requires_oracle_truth


def test_guided_ppo_collector_keeps_truth_out_of_actor_batch(tmp_path):
    config = load_profile(ROOT, profile="primary-serial-v1")
    source = tiny_training_source(tmp_path, config)
    schema = CentralizedCriticBuilder.from_config(config).schema
    updater = PPOUpdater.from_config(
        actor_observation_width=schema.actor_width,
        critic_observation_width=schema.critic_width,
        training=config.training,
    )
    guided = TeacherGuidedTracePPOCollector(
        config=config, updater=updater,
        action_generator=torch.Generator().manual_seed(1001),
    )
    result = run_policy_rollout_with_state(
        config, source, policy=guided, max_frames=4, frame_observer=guided,
    )
    assert result.report.transitions > 0
    prepared = prepare_rollout(
        frames=guided.frames, config=config, updater=updater,
        dual_ascent=PerDensityDualAscent.from_config(config.training),
        density_veh_per_lane_km=10.0,
    )
    targets = guided.learning_labels(frames=guided.frames, batch=prepared.batch)
    assert targets.shape == (prepared.batch.batch_size,)
    assert set(targets.tolist()) <= {0.0, 1.0}
    assert prepared.batch.actor_observations.shape[1] == 37
    assert prepared.batch.critic_observations.shape[1] == 78
    assert prepared.batch.action_masks.shape[1] == len(PolicyAction)
    assert torch.equal(
        prepared.batch.critic_observations[:, :37],
        prepared.batch.actor_observations,
    )
    updates = optimize_ppo(
        updater=updater, batch=prepared.batch, update_epochs=1,
        minibatch_size=8, generator=torch.Generator().manual_seed(1002),
        optical_labels=targets, optical_guidance_weight=0.05,
    )
    assert updates and all(np.isfinite(update.actor_loss) for update in updates)
    altered = prepared.batch.actor_observations.clone()
    altered[0, 0] += 1.0
    with pytest.raises(ValueError, match="do not align"):
        guided.learning_labels(
            frames=guided.frames,
            batch=replace(prepared.batch, actor_observations=altered),
        )
    with pytest.raises(ValueError, match="training split"):
        guided.select_actions(fake_decision(split="validation"), channel_truth=fake_truth())
