"""Integrated deterministic-rollout checks over a tiny immutable trace."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from hybrid_v2x_rl.agents.vlc_diversity_contract import (
    load_vlc_diversity_physical_contract,
)
from hybrid_v2x_rl.artifacts.store import ArtifactStore
from hybrid_v2x_rl.channels.rf.collision import SensitivityBand
from hybrid_v2x_rl.channels.rf.diversity import RFReceiveDiversity
from hybrid_v2x_rl.config.hashing import config_hash
from hybrid_v2x_rl.config.loader import (
    load_exploratory_ppo_config,
    load_headline_config,
)
from hybrid_v2x_rl.core.policy_actions import PolicyAction
from hybrid_v2x_rl.mean_field.baselines import (
    BASELINE_ALWAYS_RF,
    BASELINE_ALWAYS_VLC,
    BASELINE_CONTEXTUAL,
    BASELINE_DUPLICATE_ALL,
    BASELINE_GEOMETRY_THRESHOLD,
    BASELINE_ORACLE,
    CONTEXTUAL_FEATURES,
    OPTICAL_ESTIMATOR_FEATURES,
    BaselinePolicyError,
    SupervisedOpticalRiskEstimator,
    baseline_policy,
    run_baseline_rollout,
)
from hybrid_v2x_rl.mean_field.congestion_feedback import ActorObservationSchema
from hybrid_v2x_rl.mean_field.deterministic_rollout import (
    DeterministicRolloutError,
    canonical_policy_name,
    run_deterministic_rollout,
    run_policy_rollout_with_state,
)
from hybrid_v2x_rl.mean_field.frames import FrameTraceSource
from hybrid_v2x_rl.mean_field.normalization import ObservationNormalizer
from hybrid_v2x_rl.mobility.trace_io import MobilityTraceWriter, VehicleTraceRecord
from hybrid_v2x_rl.observation.builder import ObservationBuilder

TRACE_ID = "synthetic-d10-train-900"


def _vehicle(time_s: float, index: int) -> VehicleTraceRecord:
    return VehicleTraceRecord(
        trace_id=TRACE_ID,
        time_s=time_s,
        vehicle_id=f"veh-{index}",
        x_m=8.0 * index + 4.0 * time_s,
        y_m=0.0,
        heading_rad=0.0,
        speed_mps=4.0,
        acceleration_mps2=0.0,
        length_m=4.5,
        width_m=1.8,
        height_m=1.5,
        lane_id="edge-0_0",
        edge_id="edge-0",
        route_id="route-0",
        vehicle_type="passenger",
    )


def _pair(
    pair_id: str,
    tx_id: str,
    rx_id: str,
    start_s: float,
    end_s: float,
    reason: str,
) -> dict[str, object]:
    return {
        "trace_id": TRACE_ID,
        "pair_id": pair_id,
        "tx_id": tx_id,
        "rx_id": rx_id,
        "start_s": start_s,
        "end_s": end_s,
        "duration_s": end_s - start_s,
        "initial_distance_m": 8.0,
        "route_id": "route-0",
        "eligibility_reason": reason,
        "has_intervening_vehicle": False,
    }


@pytest.fixture(scope="module")
def config():
    return load_headline_config(Path.cwd())


@pytest.fixture()
def source(tmp_path: Path, config) -> FrameTraceSource:
    times = tuple(0.05 * index for index in range(7))
    vehicles = [
        _vehicle(time_s, vehicle_index) for time_s in times for vehicle_index in range(1, 5)
    ]
    pairs = (
        _pair("pair-a", "veh-1", "veh-2", 0.0, 0.3, "route_diverged"),
        _pair("pair-b", "veh-2", "veh-3", 0.1, 0.3, "trace_end"),
        _pair("pair-c", "veh-3", "veh-4", 0.0, 0.2, "max_duration"),
    )
    artifact = MobilityTraceWriter(
        ArtifactStore(tmp_path / "artifacts"),
        rows_per_part=7,
    ).write(
        trace_id=TRACE_ID,
        vehicles=vehicles,
        signals=(),
        pairs=pairs,
        network_definition="{}",
        route_definition="{}",
        resolved_config_yaml="test: deterministic-rollout\n",
        config_hash=config_hash(config),
        code_version="test",
        random_seeds={"mobility": 13},
    )
    return FrameTraceSource.discover(artifact.path, expected_split="train")


def test_random_rollout_is_bit_replayable_and_seed_addressed(config, source) -> None:
    first = run_deterministic_rollout(
        config,
        source,
        policy="random",
        environment_seed=81,
        policy_seed=92,
    )
    repeated = run_deterministic_rollout(
        config,
        source,
        policy="random",
        environment_seed=81,
        policy_seed=92,
    )
    changed = run_deterministic_rollout(
        config,
        source,
        policy="random",
        environment_seed=81,
        policy_seed=93,
    )

    assert repeated == first
    assert first.source_exhausted
    assert first.frames == first.available_frames == 4
    assert first.transitions == 10
    assert first.usable_transitions + first.fallback_transitions == first.transitions
    assert first.usable_transitions > 0
    assert first.normalization_training_rows == first.usable_transitions
    assert first.internal_truncations == 1
    assert first.natural_terminations == 1
    assert first.trace_end_truncations == 1
    assert changed.fingerprint != first.fingerprint


def test_nonzero_trace_window_is_replayable_and_reported_in_physical_coordinates(
    config,
    source,
) -> None:
    first = run_deterministic_rollout(
        config,
        source,
        policy="random",
        environment_seed=81,
        policy_seed=92,
        start_frame_index=1,
        max_frames=2,
    )
    repeated = run_deterministic_rollout(
        config,
        source,
        policy="random",
        environment_seed=81,
        policy_seed=92,
        start_frame_index=1,
        max_frames=2,
    )
    shifted = run_deterministic_rollout(
        config,
        source,
        policy="random",
        environment_seed=81,
        policy_seed=92,
        start_frame_index=2,
        max_frames=2,
    )

    assert repeated == first
    assert first.requested_start_frame_index == 1
    assert first.first_frame_index == 1
    assert first.last_frame_index == 2
    assert first.frames == 2
    assert first.available_frames == 4
    assert not first.source_exhausted
    assert first.transitions == 6
    assert shifted.fingerprint != first.fingerprint


@pytest.mark.parametrize("start", (-1, True))
def test_rollout_rejects_an_invalid_trace_window_start(config, source, start: object) -> None:
    with pytest.raises(DeterministicRolloutError, match="start_frame_index"):
        run_deterministic_rollout(
            config,
            source,
            policy="cycle",
            start_frame_index=start,  # type: ignore[arg-type]
            max_frames=2,
        )


def test_scripted_cycle_composes_shared_pool_and_cutoff(config, source) -> None:
    report = run_deterministic_rollout(
        config,
        source,
        policy="cycle",
        environment_seed=81,
        policy_seed=92,
        max_frames=3,
    )

    assert report.frames == 3
    assert not report.source_exhausted
    assert report.reserved_rf_attempts > 0
    assert report.vlc_activations > 0
    assert report.max_population == 3
    assert report.max_pool_utilization >= 0.0


def test_rollout_observer_receives_numeric_internal_truncation_final_row(
    config,
    source,
) -> None:
    class Policy:
        name = "final-observation-probe"
        requires_oracle_truth = False

        def select_actions(self, decision, *, channel_truth):
            assert channel_truth is None
            return tuple(
                PolicyAction.VLC if row.usable else None
                for row in decision.actor_frame.rows
            )

    class Observer:
        def __init__(self) -> None:
            self.final = {}

        def observe_frame(
            self,
            *,
            decision,
            actions,
            outcomes,
            boundary,
            final_observation,
        ):
            del decision, actions, outcomes
            assert tuple(final_observation) == boundary.bootstrap_pair_ids
            self.final.update(final_observation)

    observer = Observer()
    result = run_policy_rollout_with_state(
        config,
        source,
        policy=Policy(),
        environment_seed=81,
        policy_seed=92,
        frame_observer=observer,
    )

    assert result.report.internal_truncations == 1
    assert tuple(observer.final) == ("pair-c",)
    final = observer.final["pair-c"]
    assert final.pair_ids == ("pair-c",)
    assert final.frame_index == 3
    assert final.actor_observations.shape == (1, 37)


def test_policy_names_accept_fixed_actions_and_reject_unknown_names() -> None:
    assert canonical_policy_name("rf_2") == "RF-2"
    assert canonical_policy_name("DUP-4") == "DUP-4"
    with pytest.raises(DeterministicRolloutError, match="unknown validation policy"):
        canonical_policy_name("oracle-truth")


def _fitted_estimator(config) -> SupervisedOpticalRiskEstimator:
    columns = ActorObservationSchema(
        local=ObservationBuilder.from_config(config.observation).schema
    ).columns
    rows = np.zeros((64, len(columns)), dtype=np.float64)
    distance = np.linspace(3.0, 35.0, len(rows))
    rows[:, columns.index("neighbor_count")] = np.linspace(20.0, 180.0, len(rows))
    rows[:, columns.index("pair_distance")] = distance
    rows[:, columns.index("pair_bearing")] = np.linspace(-0.2, 0.2, len(rows))
    rows[:, columns.index("relative_speed")] = np.sin(distance)
    rows[:, columns.index("heading_difference")] = np.linspace(0.0, 0.5, len(rows))
    rows[:, columns.index("optical_fov_margin")] = np.linspace(1.1, -0.1, len(rows))
    rows[:, columns.index("distance_to_junction")] = np.linspace(50.0, 0.0, len(rows))
    rows[:, columns.index("path_spans_junction")] = (distance > 28.0).astype(float)
    rows[:, columns.index("predicted_blockage_probability")] = np.linspace(
        0.001, 0.9, len(rows)
    )
    rows[:, columns.index("predictor_confidence")] = np.linspace(0.95, 0.6, len(rows))
    rows[:, columns.index("track_age")] = np.linspace(0.0, 0.1, len(rows))
    risks = np.clip(1.0 / (1.0 + np.exp(-(distance - 14.0))), 1e-6, 1.0 - 1e-6)
    return SupervisedOpticalRiskEstimator.fit(rows, risks, columns=columns)


@pytest.mark.parametrize(
    ("name", "rf_attempts", "uses_vlc"),
    [
        (BASELINE_ALWAYS_VLC, 0, True),
        *((name, attempts, False) for attempts, name in enumerate(BASELINE_ALWAYS_RF, 1)),
        (BASELINE_DUPLICATE_ALL, 4, True),
    ],
)
def test_fixed_baselines_share_fallback_and_resource_accounting(
    config,
    source,
    name: str,
    rf_attempts: int,
    uses_vlc: bool,
) -> None:
    report = run_baseline_rollout(
        config,
        source,
        policy=baseline_policy(name),
        environment_seed=81,
        max_frames=2,
    )

    # Every unusable row takes the contract fallback DUP-4; all other rows
    # carry the baseline action through the common action ledger.
    assert report.policy == name
    assert report.reserved_rf_attempts == (
        report.usable_transitions * rf_attempts + report.fallback_transitions * 4
    )
    assert report.vlc_activations == (
        report.usable_transitions * int(uses_vlc) + report.fallback_transitions
    )


@pytest.mark.parametrize(
    "name",
    [BASELINE_GEOMETRY_THRESHOLD, BASELINE_CONTEXTUAL, BASELINE_ORACLE],
)
def test_rule_and_oracle_baselines_run_through_complete_population_path(
    config,
    source,
    name: str,
) -> None:
    report = run_baseline_rollout(
        config,
        source,
        policy=baseline_policy(name),
        environment_seed=81,
        max_frames=2,
    )

    assert report.policy == name
    assert report.frames == 2
    assert report.transitions > 0
    assert report.normalization_training_rows == report.usable_transitions


def test_supervised_baseline_requires_training_fit_and_runs_common_path(config, source) -> None:
    with pytest.raises(BaselinePolicyError, match="training-fitted estimator"):
        baseline_policy("supervised-risk-allocation")

    estimator = _fitted_estimator(config)
    report = run_baseline_rollout(
        config,
        source,
        policy=baseline_policy(
            "supervised-risk-allocation",
            supervised_estimator=estimator,
        ),
        environment_seed=81,
        max_frames=2,
    )

    assert report.policy == "supervised-risk-allocation"
    assert report.transitions > 0
    assert estimator.training_rows == 64


def test_supervised_estimator_artifact_round_trip(config) -> None:
    estimator = _fitted_estimator(config)

    restored = SupervisedOpticalRiskEstimator.from_dict(estimator.as_dict())

    assert restored == estimator
    corrupted = estimator.as_dict()
    corrupted["schema"] = "wrong"
    with pytest.raises(BaselinePolicyError, match="schema"):
        SupervisedOpticalRiskEstimator.from_dict(corrupted)


def test_shared_runner_never_passes_truth_to_a_causal_policy(config, source) -> None:
    class CausalProbe:
        name = "causal-truth-boundary-probe"
        requires_oracle_truth = False

        def __init__(self) -> None:
            self.calls = 0

        def select_actions(self, decision, *, channel_truth):
            assert channel_truth is None
            self.calls += 1
            return tuple(
                PolicyAction.VLC if row.usable else None
                for row in decision.actor_frame.rows
            )

    probe = CausalProbe()
    run_baseline_rollout(
        config,
        source,
        policy=probe,
        environment_seed=81,
        max_frames=2,
    )

    assert probe.calls == 2


def test_non_deployable_oracle_can_control_unusable_rows_only_when_explicit(
    config,
    source,
) -> None:
    class AllRowsOracle:
        name = "all-rows-evaluation-probe"
        requires_oracle_truth = True

        def select_actions(self, decision, *, channel_truth):
            assert channel_truth is not None
            return (PolicyAction.VLC,) * decision.population_size

    frozen_identity = ObservationNormalizer.from_config(config).freeze()
    result = run_policy_rollout_with_state(
        config,
        source,
        policy=AllRowsOracle(),
        environment_seed=81,
        max_frames=1,
        normalization_state=frozen_identity,
        sensitivity_band=SensitivityBand.PESSIMISTIC,
        collision_subchannels=8,
        oracle_controls_unusable_rows=True,
    )

    assert result.report.transitions > 0
    assert result.report.fallback_transitions > 0
    assert result.report.action_counts[int(PolicyAction.VLC)] == (
        result.report.transitions
    )
    assert result.normalization_state == frozen_identity


def test_receive_diversity_flows_through_the_authoritative_pair_local_path(
    config,
    source,
) -> None:
    class TruthProbe:
        name = "receive-diversity-truth-probe"
        requires_oracle_truth = True

        def __init__(self) -> None:
            self.propagation = {}

        def select_actions(self, decision, *, channel_truth):
            assert channel_truth is not None
            self.propagation.update(
                {
                    pair_id: evaluation.rf_propagation
                    for pair_id, evaluation in channel_truth.items()
                }
            )
            return tuple(
                PolicyAction.RF_1 if row.usable else None
                for row in decision.actor_frame.rows
            )

    siso_probe = TruthProbe()
    diversity_probe = TruthProbe()
    siso = run_policy_rollout_with_state(
        config,
        source,
        policy=siso_probe,
        environment_seed=81,
        max_frames=1,
    )
    diversity = run_policy_rollout_with_state(
        config,
        source,
        policy=diversity_probe,
        environment_seed=81,
        max_frames=1,
        receive_diversity=RFReceiveDiversity.two_branch_mrc(
            branch_correlation=math.sqrt(0.03),
            implementation_loss_db=3.5,
        ),
    )

    assert siso.report.matched_tape_fingerprint == (
        diversity.report.matched_tape_fingerprint
    )
    assert siso.report.fingerprint != diversity.report.fingerprint
    assert tuple(siso_probe.propagation) == tuple(diversity_probe.propagation)
    for pair_id, mrc in diversity_probe.propagation.items():
        baseline = siso_probe.propagation[pair_id]
        assert baseline.receive_antenna_count == 1
        assert mrc.receive_antenna_count == 2
        assert mrc.branch_fading_power_gains[0] == pytest.approx(
            baseline.fading_gain_linear
        )
        assert mrc.fading_gain_linear > baseline.fading_gain_linear
        assert mrc.decoding_failure_probability <= (
            baseline.decoding_failure_probability
        )


def test_vlc_diversity_flows_through_truth_outcomes_without_actor_leakage(
    config,
    source,
) -> None:
    class TruthProbe:
        name = "vlc-diversity-truth-probe"
        requires_oracle_truth = True

        def __init__(self) -> None:
            self.truth = {}

        def select_actions(self, decision, *, channel_truth):
            assert channel_truth is not None
            self.truth.update(channel_truth)
            return tuple(
                PolicyAction.VLC if row.usable else None
                for row in decision.actor_frame.rows
            )

    contract = load_vlc_diversity_physical_contract(
        Path("configs/evaluation/vlc_diversity_contract_v1.yaml"),
        project_root=Path.cwd(),
        verify_evidence=True,
    )
    probe = TruthProbe()
    result = run_policy_rollout_with_state(
        config,
        source,
        policy=probe,
        environment_seed=81,
        max_frames=1,
        vlc_diversity_contract=contract,
        vlc_diversity_profile_id="B1-predeclared-narrow-FOV-receiver-bank",
    )
    repeated = run_policy_rollout_with_state(
        config,
        source,
        policy=TruthProbe(),
        environment_seed=81,
        max_frames=1,
        vlc_diversity_contract=contract,
        vlc_diversity_profile_id="B1-predeclared-narrow-FOV-receiver-bank",
    )
    control = run_policy_rollout_with_state(
        config,
        source,
        policy=TruthProbe(),
        environment_seed=81,
        max_frames=1,
    )

    assert result.report.transitions > 0
    assert result.report == repeated.report
    assert result.report.matched_tape_fingerprint == control.report.matched_tape_fingerprint
    assert result.report.vlc_activations == result.report.transitions
    assert probe.truth
    assert all(
        evaluation.vlc_diversity_result is not None
        and evaluation.vlc_diversity_result.branch_count == 3
        and evaluation.vlc_result
        is evaluation.vlc_diversity_result.aggregate
        for evaluation in probe.truth.values()
    )

    class CausalProbe:
        name = "vlc-diversity-causal-probe"
        requires_oracle_truth = False

        def select_actions(self, decision, *, channel_truth):
            assert channel_truth is None
            return tuple(
                PolicyAction.VLC if row.usable else None
                for row in decision.actor_frame.rows
            )

    run_policy_rollout_with_state(
        config,
        source,
        policy=CausalProbe(),
        environment_seed=81,
        max_frames=1,
        vlc_diversity_contract=contract,
        vlc_diversity_profile_id="B1-predeclared-narrow-FOV-receiver-bank",
    )


def test_exploratory_physics_is_used_without_evaluation_only_overrides(
    tmp_path: Path,
) -> None:
    class FixedRF:
        name = "configured-exploratory-rf-probe"
        requires_oracle_truth = False

        def select_actions(self, decision, *, channel_truth):
            assert channel_truth is None
            return tuple(
                PolicyAction.RF_1 if row.usable else None
                for row in decision.actor_frame.rows
            )

    config = load_exploratory_ppo_config(Path.cwd())
    times = tuple(0.05 * index for index in range(7))
    artifact = MobilityTraceWriter(
        ArtifactStore(tmp_path / "exploratory-artifacts"),
        rows_per_part=7,
    ).write(
        trace_id=TRACE_ID,
        vehicles=[
            _vehicle(time_s, vehicle_index)
            for time_s in times
            for vehicle_index in range(1, 5)
        ],
        signals=(),
        pairs=(
            _pair("pair-a", "veh-1", "veh-2", 0.0, 0.3, "route_diverged"),
            _pair("pair-b", "veh-2", "veh-3", 0.1, 0.3, "trace_end"),
            _pair("pair-c", "veh-3", "veh-4", 0.0, 0.2, "max_duration"),
        ),
        network_definition="{}",
        route_definition="{}",
        resolved_config_yaml="test: exploratory-configured-rollout\n",
        config_hash=config_hash(config),
        code_version="test",
        random_seeds={"mobility": 13},
    )
    exploratory_source = FrameTraceSource.discover(
        artifact.path,
        expected_split="train",
    )
    configured = run_policy_rollout_with_state(
        config,
        exploratory_source,
        policy=FixedRF(),
        environment_seed=81,
        max_frames=2,
    )
    explicit = run_policy_rollout_with_state(
        config,
        exploratory_source,
        policy=FixedRF(),
        environment_seed=81,
        max_frames=2,
        sensitivity_band=SensitivityBand.NOMINAL,
        collision_subchannels=4,
        receive_diversity=RFReceiveDiversity.two_branch_mrc(
            branch_correlation=0.0,
            implementation_loss_db=0.0,
        ),
    )

    assert configured.report == explicit.report
    assert configured.normalization_state == explicit.normalization_state


def test_causal_policy_cannot_request_control_of_unusable_rows(config, source) -> None:
    class CausalProbe:
        name = "causal-all-rows-probe"
        requires_oracle_truth = False

        def select_actions(self, decision, *, channel_truth):
            return (PolicyAction.VLC,) * decision.population_size

    with pytest.raises(
        DeterministicRolloutError,
        match="only a declared non-deployable oracle",
    ):
        run_policy_rollout_with_state(
            config,
            source,
            policy=CausalProbe(),
            oracle_controls_unusable_rows=True,
        )


def test_contextual_and_supervised_features_exclude_temporal_link_history() -> None:
    forbidden = {
        "rf_quality",
        "rf_quality_age",
        "vlc_quality",
        "vlc_quality_age",
        "previous_action",
        "last_delivery_outcome",
        "consecutive_miss_count",
        "delayed_mean_rf_attempt_fraction",
        "mean_field_valid",
    }
    for features in (CONTEXTUAL_FEATURES, OPTICAL_ESTIMATOR_FEATURES):
        assert forbidden.isdisjoint(features)
        assert not any("_history[" in name for name in features)


def test_optical_execution_serves_finite_packets_without_truth_or_feedback_leakage(
    tmp_path: Path, monkeypatch,
) -> None:
    from dataclasses import replace

    from hybrid_v2x_rl.agents.optimistic_vlc_ppo import load_profile
    from hybrid_v2x_rl.core.enums import FailureCause, Link
    from hybrid_v2x_rl.mean_field import deterministic_rollout as rollout_module
    from hybrid_v2x_rl.mean_field.seeding import EnvironmentSeedState

    config = load_profile(Path.cwd(), final_budget=0.01)
    artifact = MobilityTraceWriter(ArtifactStore(tmp_path / "optical"), rows_per_part=20).write(
        trace_id=TRACE_ID,
        vehicles=[_vehicle(t * 0.05, v) for t in range(7) for v in range(1, 5)], signals=(),
        pairs=tuple(_pair(f"pair-{v}", "veh-1", f"veh-{v}", 0, 0.3, "trace_end")
                    for v in (2, 3, 4)),
        network_definition="{}", route_definition="{}", resolved_config_yaml="test: optical\n",
        config_hash=config_hash(config), code_version="test", random_seeds={"mobility": 13},
    )
    source = FrameTraceSource.discover(artifact.path, expected_split="train")

    class Probe:
        name = "optical-causal-integration-probe"
        requires_oracle_truth = False

        def __init__(self):
            self.observations = []
            self.denied = 0
            self.usable = 0

        def select_actions(self, decision, *, channel_truth):
            assert channel_truth is None
            self.observations.append(decision.observation.actor_observations.copy())
            self.usable += sum(decision.actor_frame.usable_mask)
            assert decision.observation.actor_observations.shape[1] == 37
            return tuple(PolicyAction.VLC if row.usable else None for row in decision.actor_frame.rows)

        def observe_frame(self, *, decision, outcomes, **kwargs):
            randomness = EnvironmentSeedState.from_config(config).for_trace(decision.frame.trace_id)
            tapes = randomness.packet_tapes(decision.frame)
            for outcome in outcomes.pair_outcomes:
                if outcome.vlc_result.failure_cause is FailureCause.DECODING_LATE:
                    self.denied += 1
                    assert outcome.vlc_miss_probability == 1
                    assert not outcome.vlc_delivered
                    assert Link.VLC not in randomness.feedback_measurements(outcome, tapes[outcome.pair_id])

    first = Probe()
    initial = run_policy_rollout_with_state(config, source, policy=first, frame_observer=first, max_frames=3)
    assert first.denied == 3
    assert first.usable > 0
    assert initial.report.transitions == 9
    assert initial.report.reward_sum <= -81
    original = rollout_module.bundle_result

    def altered(primary, **kwargs):
        value = original(primary, **kwargs)
        if math.isclose(kwargs["transmitter"].time_s, 0.1):
            return replace(value, total_failure_probability=1.0, decoding_failure_probability=1.0,
                           success=False, occluded=True, failure_cause=FailureCause.VLC_OCCLUSION)
        return value

    monkeypatch.setattr(rollout_module, "bundle_result", altered)
    second = Probe()
    run_policy_rollout_with_state(config, source, policy=second, frame_observer=second, max_frames=3)
    # Current channel changes cannot change that frame's already assembled input.
    np.testing.assert_array_equal(first.observations[1], second.observations[1])
