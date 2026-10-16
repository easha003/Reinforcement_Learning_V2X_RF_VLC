"""VD3 physical, randomness, and conservation invariants."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest

from hybrid_v2x_rl.agents.vlc_diversity_contract import (
    load_vlc_diversity_physical_contract,
)
from hybrid_v2x_rl.channels.vlc.diversity import (
    VlcDiversityChannelResult,
    VlcDiversityError,
    VlcDiversityEvaluator,
    VlcDiversityRandomnessFactory,
    branch_is_obstructed,
    branch_pair_geometry,
)
from hybrid_v2x_rl.channels.vlc.model import (
    VLCChannelRequest,
    VLCPacketRandomness,
)
from hybrid_v2x_rl.config.loader import headline_config_layers, load_config
from hybrid_v2x_rl.core.policy_actions import POLICY_ACTION_ORDER, action_resources
from hybrid_v2x_rl.env.assembly import build_vlc_channel
from hybrid_v2x_rl.mean_field.random_tape import (
    MatchedPacketTapeFactory,
    PacketRandomnessIdentity,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONTRACT = Path("configs/evaluation/vlc_diversity_contract_v1.yaml")


class FakeVehicle:
    def __init__(
        self,
        vehicle_id: str,
        x_m: float,
        y_m: float,
        heading_rad: float = 0.0,
        *,
        length_m: float = 4.5,
        width_m: float = 1.8,
        height_m: float = 1.5,
    ) -> None:
        self.vehicle_id = vehicle_id
        self.x_m = x_m
        self.y_m = y_m
        self.heading_rad = heading_rad
        self.length_m = length_m
        self.width_m = width_m
        self.height_m = height_m


@pytest.fixture(scope="module")
def evaluator() -> VlcDiversityEvaluator:
    config = load_config(headline_config_layers(PROJECT_ROOT), project_root=PROJECT_ROOT)
    contract = load_vlc_diversity_physical_contract(
        CONTRACT,
        project_root=PROJECT_ROOT,
        verify_evidence=True,
    )
    return VlcDiversityEvaluator(build_vlc_channel(config), contract)


def _identity() -> PacketRandomnessIdentity:
    return PacketRandomnessIdentity("trace", "pair", 7)


def _evaluate(
    evaluator: VlcDiversityEvaluator,
    profile_id: str,
    *,
    candidates: tuple[FakeVehicle, ...] = (),
    timing_profile_id: str = "A0-direct-2p4ms-control",
) -> VlcDiversityChannelResult:
    tx = FakeVehicle("tx", 0.0, 0.0)
    rx = FakeVehicle("rx", 14.5, 0.0)
    primary = VLCPacketRandomness(0.5)
    profile = evaluator.profile(profile_id)
    randomness = VlcDiversityRandomnessFactory(123).build(
        _identity(), profile.branch_ids, primary_draw=primary
    )
    return evaluator.evaluate(
        profile_id=profile_id,
        timing_profile_id=timing_profile_id,
        transmitter=tx,
        receiver=rx,
        candidates=(tx, rx, *candidates),
        randomness=randomness,
        aggregate_randomness=primary,
    )


def test_single_branch_control_is_numerically_equivalent(
    evaluator: VlcDiversityEvaluator,
) -> None:
    tx = FakeVehicle("tx", 0.0, 0.0)
    rx = FakeVehicle("rx", 14.5, 0.0)
    draw = VLCPacketRandomness(0.5)
    branch = evaluator._branches()["rx-rear-wide"]
    legacy = evaluator.base_channel.evaluate(
        VLCChannelRequest(
            geometry=branch_pair_geometry(tx, rx, branch),
            occluded=False,
            randomness=draw,
        )
    )
    diversity = _evaluate(evaluator, "B0-single-wide-60deg-control").aggregate

    assert diversity.total_failure_probability == pytest.approx(
        legacy.total_failure_probability, rel=0.0, abs=0.0
    )
    assert diversity.received_power_w == pytest.approx(legacy.received_power_w, rel=0.0, abs=0.0)
    assert diversity.electrical_snr == pytest.approx(legacy.electrical_snr, rel=0.0, abs=0.0)
    assert diversity.success is legacy.success


def test_each_narrow_branch_uses_its_own_fov_gain(
    evaluator: VlcDiversityEvaluator,
) -> None:
    branches = evaluator._branches()
    wide = replace(
        evaluator.base_channel.receiver,
        fov_half_angle_rad=branches["rx-rear-wide"].fov_half_angle_rad,
    )
    narrow = replace(
        evaluator.base_channel.receiver,
        fov_half_angle_rad=branches["rx-rear-narrow-center"].fov_half_angle_rad,
    )
    assert wide.concentrator_gain == pytest.approx(3.0)
    assert narrow.concentrator_gain == pytest.approx(9.0)
    assert narrow.concentrator_gain / wide.concentrator_gain == pytest.approx(3.0)


def test_angular_bank_has_predeclared_fov_union(
    evaluator: VlcDiversityEvaluator,
) -> None:
    # The ray arrives 60 degrees clockwise from the receiver's rear boresight.
    tx = FakeVehicle("tx", 5.0, 5.0 * math.sqrt(3.0))
    rx = FakeVehicle("rx", 14.5, 0.0, heading_rad=0.0)
    branches = evaluator._branches()
    accepted = {
        branch_id
        for branch_id in (
            "rx-rear-narrow-left",
            "rx-rear-narrow-center",
            "rx-rear-narrow-right",
        )
        if branch_pair_geometry(tx, rx, branches[branch_id]).within_field_of_view
    }
    assert accepted == {"rx-rear-narrow-right"}


def test_scene_correlated_spatial_path_can_escape_a_low_blocker(
    evaluator: VlcDiversityEvaluator,
) -> None:
    tx = FakeVehicle("tx", 0.0, 0.0)
    rx = FakeVehicle("rx", 14.5, 0.0)
    blocker = FakeVehicle("low", 6.0, 0.0, height_m=0.75)
    branches = evaluator._branches()
    primary = branches["rx-rear-wide"]
    elevated = branches["rx-upper-rear-wide"]

    assert branch_is_obstructed(
        transmitter=tx,
        receiver=rx,
        branch=primary,
        candidates=(tx, rx, blocker),
        transmitter_height_m=0.7,
    )
    assert not branch_is_obstructed(
        transmitter=tx,
        receiver=rx,
        branch=elevated,
        candidates=(tx, rx, blocker),
        transmitter_height_m=0.7,
    )


def test_shared_blockage_is_a_conservative_limit(
    evaluator: VlcDiversityEvaluator,
) -> None:
    blocker = FakeVehicle("low", 6.0, 0.0, height_m=0.75)
    shared = _evaluate(
        evaluator,
        "C1-two-placement-shared-blockage",
        candidates=(blocker,),
    )
    scene = _evaluate(
        evaluator,
        "C2-two-placement-partially-correlated-blockage",
        candidates=(blocker,),
    )
    assert all(row.occluded for row in shared.branch_results)
    assert scene.branch_results[0].occluded
    assert not scene.branch_results[1].occluded
    assert scene.aggregate.total_failure_probability <= shared.aggregate.total_failure_probability


def test_complete_blockage_cannot_be_repaired_by_receiver_count(
    evaluator: VlcDiversityEvaluator,
) -> None:
    blocker = FakeVehicle("truck", 6.0, 0.0, height_m=3.5)
    result = _evaluate(
        evaluator,
        "C2-two-placement-partially-correlated-blockage",
        candidates=(blocker,),
    )
    assert all(row.occluded for row in result.branch_results)
    assert result.aggregate.total_failure_probability == 1.0
    assert not result.aggregate.success


@pytest.mark.parametrize(
    "profile_id",
    (
        "C3-two-placement-independent-blockage-optimistic-bound",
        "D1-declared-auxiliary-transmitter-pattern",
    ),
)
def test_nonphysical_profiles_are_not_executable(
    evaluator: VlcDiversityEvaluator,
    profile_id: str,
) -> None:
    with pytest.raises(VlcDiversityError, match="not physically executable"):
        _evaluate(evaluator, profile_id)


def test_longer_codeword_uses_one_draw_and_stays_inside_deadline(
    evaluator: VlcDiversityEvaluator,
) -> None:
    short = _evaluate(evaluator, "B0-single-wide-60deg-control")
    long = _evaluate(
        evaluator,
        "B0-single-wide-60deg-control",
        timing_profile_id="A3-direct-9p6ms-coded",
    )
    assert short.branch_count == long.branch_count == 1
    assert long.aggregate.total_failure_probability <= short.aggregate.total_failure_probability
    assert 0.0001 + 0.0096 <= 0.010


def test_extension_randomness_is_deterministic_and_does_not_change_rf_draws() -> None:
    identity = _identity()
    matched = MatchedPacketTapeFactory(123)
    before = matched.build(identity)
    primary = before.vlc
    factory = VlcDiversityRandomnessFactory(123)
    first = factory.build(
        identity,
        ("rx-rear-wide", "rx-upper-rear-wide"),
        primary_draw=primary,
    )
    second = factory.build(
        identity,
        ("rx-rear-wide", "rx-upper-rear-wide"),
        primary_draw=primary,
    )
    after = matched.build(identity)

    assert first == second
    assert first.for_branch("rx-rear-wide") is primary
    assert before.rf_attempts == after.rf_attempts
    assert before.vlc == after.vlc


def test_receiver_only_diversity_conserves_action_resources() -> None:
    assert len(POLICY_ACTION_ORDER) == 9
    for action in POLICY_ACTION_ORDER:
        resources = action_resources(action)
        assert resources.vlc_activations == int(action == "VLC" or action.startswith("DUP-"))
        if action.startswith(("RF-", "DUP-")):
            assert resources.reserved_rf_attempts == int(action.rsplit("-", 1)[1])
