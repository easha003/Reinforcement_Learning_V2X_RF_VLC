"""Executable checks for optimistic optical propagation and endpoint service."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest

from hybrid_v2x_rl.agents.roof_capacity_v2 import load_capacity_profile
from hybrid_v2x_rl.agents.roof_parallel_v3 import load_parallel_profile
from hybrid_v2x_rl.channels.vlc.auxiliary import evaluate_ray, obstruction, sector_mount
from hybrid_v2x_rl.channels.vlc.model import VLCChannelResult
from hybrid_v2x_rl.config import config_hash, load_exploratory_ppo_config
from hybrid_v2x_rl.core.enums import FailureCause
from hybrid_v2x_rl.core.geometry import OrientedRectangle, Point
from hybrid_v2x_rl.core.policy_actions import ActionResourceMap, PolicyAction
from hybrid_v2x_rl.env.assembly import build_vlc_channel
from hybrid_v2x_rl.geometry.spatial_index import SpatialIndex
from hybrid_v2x_rl.mean_field.action_ledger import FrameActionLedger
from hybrid_v2x_rl.mean_field.frames import (
    FrameTraceSource,
    PairLifecycle,
    PopulationFrame,
    PopulationPair,
)
from hybrid_v2x_rl.mean_field.optical_execution import (
    bundle_airtime_s,
    bundle_result,
    serve_optical_packets,
    validate_optical_execution,
)
from hybrid_v2x_rl.mean_field.packet_outcomes import _validate_vlc_result
from hybrid_v2x_rl.mean_field.random_tape import MatchedPacketTapeFactory
from hybrid_v2x_rl.mobility.trace_io import VehicleTraceRecord

ROOT = Path(__file__).resolve().parents[2]
TRACE = "synthetic-d10-train-000"


def vehicle(key: str, x: float, y: float = 0, heading: float = 0) -> VehicleTraceRecord:
    return VehicleTraceRecord(
        trace_id=TRACE, time_s=0, vehicle_id=key, x_m=x, y_m=y, heading_rad=heading,
        speed_mps=0, acceleration_mps2=0, length_m=4.5, width_m=1.8, height_m=1.5,
        lane_id="lane", edge_id="edge", route_id="route", vehicle_type="passenger",
    )


def result(miss: float = 0.0) -> VLCChannelResult:
    return VLCChannelResult(1.0, 10.0, True, False, 0.0, miss, miss,
                            miss == 0, FailureCause.NONE if miss == 0 else FailureCause.VLC_CHANNEL)


def frame(*, shared_receiver: bool = False, index: int = 0) -> PopulationFrame:
    common = replace(vehicle("shared", 0), time_s=index * 0.1)
    others = tuple(replace(vehicle(f"v{i}", 10 + 10 * i), time_s=index * 0.1) for i in range(3))
    pairs = tuple(PopulationPair(
        f"p{i}", 0, other if shared_receiver else common,
        common if shared_receiver else other, PairLifecycle(born=True),
    ) for i, other in enumerate(others))
    return PopulationFrame(FrameTraceSource(Path(TRACE), TRACE, "train", 10, 0),
                           index, index * 0.1, (common, *others), pairs)


@pytest.mark.parametrize("shared_receiver", [False, True])
def test_optical_service_never_overbooks_either_endpoint(shared_receiver: bool) -> None:
    f = frame(shared_receiver=shared_receiver)
    resources = ActionResourceMap("1.0.0", 1.0, 9.0)
    ledger = FrameActionLedger.from_frame(f, dict.fromkeys(f.active_pair_ids, PolicyAction.VLC),
                                         resource_map=resources)
    values = dict.fromkeys(f.active_pair_ids, result())
    service = serve_optical_packets(f, ledger, values, profile="roof-eight-serial-v1", deadline_s=0.01)
    assert tuple(service.slots.values()) == (0, 1)
    assert service.denied_pair_ids == ("p2",)
    assert service.completion_s == {"p0": 0.0048, "p1": 0.0096, "p2": 0.01}
    assert service.results["p2"].total_failure_probability == 1
    assert service.results["p2"].failure_cause is FailureCause.DECODING_LATE
    tape = MatchedPacketTapeFactory(12).for_population_pair(f, f.pairs[2])
    _validate_vlc_result(pair_id="p2", result=service.results["p2"], tape=tape)
    assert ledger.total_activation_cost == 27


def test_priority_rotates_and_does_not_read_channel_risk() -> None:
    def service_for(index: int, miss: float):
        f = frame(index=index)
        ledger = FrameActionLedger.from_frame(
            f, dict.fromkeys(f.active_pair_ids, PolicyAction.DUP_4),
            resource_map=ActionResourceMap("1.0.0", 1.0, 9.0),
        )
        return serve_optical_packets(f, ledger, dict.fromkeys(f.active_pair_ids, result(miss)),
                                    profile="roof-eight-serial-v1", deadline_s=0.01)

    assert service_for(0, 0).slots == service_for(0, 1).slots
    assert service_for(1, 0).denied_pair_ids == ("p0",)
    assert service_for(2, 0).denied_pair_ids == ("p1",)


def test_rf_only_requests_do_not_consume_optical_slots() -> None:
    f = frame()
    ledger = FrameActionLedger.from_frame(
        f, {"p0": PolicyAction.RF_4, "p1": PolicyAction.VLC, "p2": PolicyAction.DUP_4},
        resource_map=ActionResourceMap("1.0.0", 1.0, 9.0),
    )
    service = serve_optical_packets(f, ledger, {"p1": result(), "p2": result()},
                                    profile="roof-eight-serial-v1", deadline_s=0.01)
    assert service.denied_pair_ids == ()
    assert set(service.slots) == {"p1", "p2"}
    with pytest.raises(ValueError, match="exactly"):
        serve_optical_packets(f, ledger, {"p1": result()},
                              profile="roof-eight-serial-v1", deadline_s=0.01)


def test_capacity_v2_repairs_a_greedy_denial_without_changing_deadline() -> None:
    names = ("A", "B", "x", "y", "z")
    vehicles = {name: vehicle(name, index * 10.0) for index, name in enumerate(names)}
    links = (("a", "A", "x"), ("b", "B", "z"),
             ("c", "B", "y"), ("d", "A", "y"))
    f = PopulationFrame(
        FrameTraceSource(Path(TRACE), TRACE, "train", 10, 0), 0, 0.0,
        tuple(vehicles.values()),
        tuple(PopulationPair(key, 0, vehicles[tx], vehicles[rx], PairLifecycle(born=True))
              for key, tx, rx in links),
    )
    ledger = FrameActionLedger.from_frame(
        f, dict.fromkeys(f.active_pair_ids, PolicyAction.DUP_4),
        resource_map=ActionResourceMap("1.0.0", 1.0, 9.0),
    )
    harmless = dict.fromkeys(f.active_pair_ids, result(0))
    risky = dict.fromkeys(f.active_pair_ids, result(1))
    old = serve_optical_packets(f, ledger, harmless,
                                profile="roof-eight-serial-v1", deadline_s=0.01)
    new = serve_optical_packets(f, ledger, harmless,
                                profile="roof-eight-capacity-v2", deadline_s=0.01)
    new_risky = serve_optical_packets(f, ledger, risky,
                                      profile="roof-eight-capacity-v2", deadline_s=0.01)
    assert len(old.denied_pair_ids) == 1
    assert new.denied_pair_ids == ()
    assert new.slots == new_risky.slots
    assert all(completion <= 0.01 for completion in new.completion_s.values())
    for tx_or_rx in (1, 2):
        for endpoint in names:
            assigned = [new.slots[key] for key, tx, rx in links
                        if (tx if tx_or_rx == 1 else rx) == endpoint]
            assert len(assigned) == len(set(assigned))


def test_capacity_v2_keeps_genuine_endpoint_overload_finite() -> None:
    f = frame()
    ledger = FrameActionLedger.from_frame(
        f, dict.fromkeys(f.active_pair_ids, PolicyAction.VLC),
        resource_map=ActionResourceMap("1.0.0", 1.0, 9.0),
    )
    service = serve_optical_packets(
        f, ledger, dict.fromkeys(f.active_pair_ids, result()),
        profile="roof-eight-capacity-v2", deadline_s=0.01,
    )
    assert len(service.slots) == 2
    assert len(service.denied_pair_ids) == 1


def test_parallel_v3_has_four_finite_slots_and_no_channel_truth_access() -> None:
    f = frame()
    ledger = FrameActionLedger.from_frame(
        f, dict.fromkeys(f.active_pair_ids, PolicyAction.VLC),
        resource_map=ActionResourceMap("1.0.0", 1.0, 9.0),
    )
    clear = serve_optical_packets(
        f, ledger, dict.fromkeys(f.active_pair_ids, result(0)),
        profile="roof-eight-parallel-v3", deadline_s=0.01,
    )
    blocked = serve_optical_packets(
        f, ledger, dict.fromkeys(f.active_pair_ids, result(1)),
        profile="roof-eight-parallel-v3", deadline_s=0.01,
    )
    assert clear.denied_pair_ids == ()
    assert clear.slots == blocked.slots
    assert sorted(clear.completion_s.values()) == [0.0024, 0.0048, 0.0072]


def test_parallel_v3_still_denies_a_fifth_shared_endpoint_request() -> None:
    f = frame()
    common = f.vehicles[0]
    extra = tuple(vehicle(f"v{i}", 10 + 10 * i) for i in (3, 4))
    extended = tuple(f.pairs) + tuple(PopulationPair(
        f"p{i}", 0, common, extra[i - 3], PairLifecycle(born=True),
    ) for i in (3, 4))
    f = replace(f, vehicles=(*f.vehicles, *extra), pairs=extended)
    ledger = FrameActionLedger.from_frame(
        f, dict.fromkeys(f.active_pair_ids, PolicyAction.DUP_4),
        resource_map=ActionResourceMap("1.0.0", 1.0, 9.0),
    )
    service = serve_optical_packets(
        f, ledger, dict.fromkeys(f.active_pair_ids, result()),
        profile="roof-eight-parallel-v3", deadline_s=0.01,
    )
    assert len(service.slots) == 4
    assert len(service.denied_pair_ids) == 1


@pytest.mark.parametrize("angle", [0, 12, 45, 89, 135, 180, 225, 270, 340])
def test_fast_roof_selection_matches_exhaustive_av_rays(angle: int) -> None:
    base = build_vlc_channel(load_exploratory_ppo_config(ROOT))
    tx = vehicle("tx", 0)
    rx = vehicle("rx", 20 * math.cos(math.radians(angle)), 20 * math.sin(math.radians(angle)), 0.7)
    vehicles = (tx, rx)
    primary = result(1)
    actual = bundle_result(primary, profile="roof-eight-serial-v1", base=base,
                           transmitter=tx, receiver=rx, spatial=SpatialIndex.build(vehicles),
                           buildings=(), draw=0.5)
    capacity_v2 = bundle_result(primary, profile="roof-eight-capacity-v2", base=base,
                                transmitter=tx, receiver=rx,
                                spatial=SpatialIndex.build(vehicles),
                                buildings=(), draw=0.5)
    expected = 1.0
    for yaw in range(0, 360, 45):
        for rx_yaw in (0, 90, 180, 270):
            a, b = sector_mount(tx, yaw, "roof"), sector_mount(rx, rx_yaw, "roof", receiver=True)
            blocked = obstruction(a, b, vehicles=vehicles, buildings=(), endpoint_ids=("tx", "rx"))
            expected = min(expected, evaluate_ray(a, b, base=base, blocked=blocked).miss)
    assert actual.total_failure_probability == pytest.approx(expected, rel=1e-12, abs=1e-15)
    assert capacity_v2 == actual
    parallel_v3 = bundle_result(primary, profile="roof-eight-parallel-v3", base=base,
                                transmitter=tx, receiver=rx,
                                spatial=SpatialIndex.build(vehicles),
                                buildings=(), draw=0.5)
    assert parallel_v3 == actual


def test_building_cannot_be_rescued_by_roof_profile() -> None:
    base = build_vlc_channel(load_exploratory_ppo_config(ROOT))
    tx, rx = vehicle("tx", 0), vehicle("rx", 20)
    outcome = bundle_result(result(), profile="roof-eight-serial-v1", base=base,
                            transmitter=tx, receiver=rx, spatial=SpatialIndex.build((tx, rx)),
                            buildings=(OrientedRectangle(Point(10, 0), 0, 3, 3),), draw=0.5)
    assert outcome.total_failure_probability == 1 and not outcome.success


def test_profile_timing_cost_validation_and_hash_isolation() -> None:
    config = load_exploratory_ppo_config(ROOT)
    assert config_hash(config) == "f654d1e573d905b369aeaf8e3a127fc77be0112d440d820b57a661f07bd39513"
    new = config.model_copy(update={"vlc": config.vlc.model_copy(
        update={"execution_profile": "roof-eight-serial-v1"})})
    assert config_hash(new) != config_hash(config)
    with pytest.raises(ValueError, match="costs"):
        validate_optical_execution(new)
    new = new.model_copy(update={"cost": new.cost.model_copy(update={"vlc_activation": 9.0})})
    validate_optical_execution(new)
    assert bundle_airtime_s("primary-serial-v1") == 0.0024
    capacity = load_capacity_profile(ROOT)
    assert capacity.vlc.execution_profile == "roof-eight-capacity-v2"
    assert capacity.service.deadline_s == 0.01
    assert bundle_airtime_s("roof-eight-capacity-v2") == 0.0048
    assert config_hash(capacity) != config_hash(new)
    parallel = load_parallel_profile(ROOT)
    assert parallel.vlc.execution_profile == "roof-eight-parallel-v3"
    assert bundle_airtime_s("roof-eight-parallel-v3") == 0.0024
    assert parallel.service.deadline_s == 0.01
    assert config_hash(parallel) != config_hash(capacity)
    with pytest.raises(ValueError):
        bundle_airtime_s("invented")
