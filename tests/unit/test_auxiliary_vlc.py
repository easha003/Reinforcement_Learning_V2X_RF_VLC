"""Physical and scheduler invariants needed before the AV diagnostic campaign."""

from __future__ import annotations

import math
from dataclasses import dataclass

import pytest

from hybrid_v2x_rl.channels.vlc.auxiliary import (
    OpticalMount,
    evaluate_ray,
    obstruction,
    sector_mount,
    selection_miss,
)
from hybrid_v2x_rl.channels.vlc.headlamp_pattern import LambertianPattern
from hybrid_v2x_rl.channels.vlc.model import VVLCChannel
from hybrid_v2x_rl.channels.vlc.receiver import OpticalReceiver
from hybrid_v2x_rl.core.geometry import OrientedRectangle, Point
from hybrid_v2x_rl.mean_field.auxiliary_schedule import (
    Reservation,
    SchedulingFlow,
    schedule_flows,
    verify_reservations,
)


@dataclass(frozen=True)
class Vehicle:
    vehicle_id: str
    x_m: float
    y_m: float = 0.0
    heading_rad: float = 0.0
    length_m: float = 4.0
    width_m: float = 2.0
    height_m: float = 1.5


def test_selection_does_not_invent_decoding_independence() -> None:
    assert selection_miss(0.1, (0.1, 0.1)) == 0.1
    assert selection_miss(1.0, (1.0, 1.0)) == 1.0
    with pytest.raises(ValueError):
        selection_miss(0.1, (math.nan,))


def test_roof_clears_short_blocker_but_not_truck_or_building() -> None:
    a, b = Vehicle("a", 0), Vehicle("b", 20)
    tx, rx = sector_mount(a, 0, "roof"), sector_mount(b, 180, "roof", receiver=True)
    assert obstruction(tx, rx, vehicles=(a, b, Vehicle("c", 10)), buildings=(),
                       endpoint_ids=("a", "b")) == (False, False, False)
    assert obstruction(tx, rx, vehicles=(Vehicle("c", 10, height_m=3),), buildings=(),
                       endpoint_ids=("a", "b")) == (False, True, False)
    building = OrientedRectangle(Point(10, 0), 0, 2, 2)
    assert obstruction(tx, rx, vehicles=(), buildings=(building,),
                       endpoint_ids=("a", "b"))[0]


def test_bumper_ray_through_own_body_is_blocked() -> None:
    a, b = Vehicle("a", 0), Vehicle("b", -20)
    tx, rx = sector_mount(a, 0, "bumper"), sector_mount(b, 0, "bumper", receiver=True)
    assert obstruction(tx, rx, vehicles=(a, b), buildings=(),
                       endpoint_ids=("a", "b"))[2]


def test_ray_uses_slant_distance_and_consistent_fov() -> None:
    base = VVLCChannel(LambertianPattern(10, math.pi / 4), OpticalReceiver(),
                       5e6, 300, 32, 0.25)
    tx = OpticalMount(Point(0, 0), 1, 0)
    rx = OpticalMount(Point(10, 0), 1, math.pi)
    ray = evaluate_ray(tx, rx, base=base, blocked=(False, False, False))
    farther = evaluate_ray(tx, OpticalMount(Point(20, 0), 1, math.pi),
                           base=base, blocked=(False, False, False))
    assert ray.power_w / farther.power_w == pytest.approx(4)
    away = evaluate_ray(tx, OpticalMount(Point(10, 0), 1, 0),
                        base=base, blocked=(False, False, False))
    assert away.miss == 1 and not away.in_fov
    assert evaluate_ray(tx, rx, base=base, blocked=(True, False, False)).miss == 1


def test_half_duplex_applies_across_different_carriers() -> None:
    flows = (SchedulingFlow("ab", "a", "b", 1, 0.1, 1),
             SchedulingFlow("bc", "b", "c", 1, 0.1, 1))
    graph = (frozenset(), frozenset())
    with pytest.raises(ValueError, match="half-duplex"):
        verify_reservations(flows, graph, (Reservation(0, 0, 0), Reservation(1, 0, 1)),
                            slots=5, carriers=4)
    result = schedule_flows(flows, graph)
    assert result.served_attempts == (1, 1)
    assert len({r.slot for r in result.reservations}) == 2


def test_missing_reservations_preserve_failure_and_endpoint_certificate() -> None:
    flows = tuple(SchedulingFlow(str(i), "shared", f"b{i}", 4, 0.5, 1)
                  for i in range(2))
    result = schedule_flows(flows, (frozenset(), frozenset()))
    assert result.unserved_attempts == 3
    assert result.endpoint_demand_exceeds_slots
    assert result.risks == tuple(0.5**n for n in result.served_attempts)


def test_spatial_reuse_means_neighborhood_load_is_not_a_clique_bound() -> None:
    # A--B--C: endpoints A and C share a neighborhood but can share a resource.
    flows = tuple(SchedulingFlow(str(i), f"t{i}", f"r{i}", 1, 0.01, 1)
                  for i in range(3))
    graph = (frozenset({1}), frozenset({0, 2}), frozenset({1}))
    result = schedule_flows(flows, graph, deadline_s=0.004, carriers=1)
    assert result.unserved_attempts == 0
    assert result.maximum_verified_clique_demand == 2


def test_overfull_clique_has_valid_lower_bound_and_zero_service_is_failure() -> None:
    flows = tuple(SchedulingFlow(str(i), f"t{i}", f"r{i}", 1, 0.1, 1)
                  for i in range(3))
    graph = tuple(frozenset(set(range(3)) - {i}) for i in range(3))
    result = schedule_flows(flows, graph, deadline_s=0.002, carriers=1)
    assert result.verified_clique_demand_exceeds_capacity
    assert result.unserved_attempts == 2
    assert sorted(result.risks) == [0.1, 1, 1]


def test_all_optical_traffic_has_zero_rf_demand() -> None:
    flow = SchedulingFlow("a", "t", "r", 0, 1, 1e-5)
    result = schedule_flows((flow,), (frozenset(),))
    assert result.reservations == ()
    assert result.risks == (1e-5,)
