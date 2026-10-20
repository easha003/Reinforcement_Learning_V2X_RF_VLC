"""Exact finite-slot coloring for the optimistic parallel roof profile."""

from __future__ import annotations

import random

import pytest

from hybrid_v2x_rl.mean_field.optical_capacity import (
    OpticalRequest,
    assign_slots,
    maximum_capacity_served,
)


def test_four_slot_recoloring_repairs_greedy_collision() -> None:
    requests = [
        OpticalRequest("a", "A", "x"),
        OpticalRequest("b", "B", "z"),
        OpticalRequest("c", "B", "y"),
        OpticalRequest("d", "A", "y"),
    ]
    slots = assign_slots(requests, slots=4)
    assert len(slots) == 4
    for side in ("transmitter_id", "receiver_id"):
        for endpoint in {getattr(request, side) for request in requests}:
            values = [slots[request.pair_id] for request in requests
                      if getattr(request, side) == endpoint]
            assert len(values) == len(set(values))


def test_four_slot_coloring_matches_capacity_selection_on_random_graphs() -> None:
    rng = random.Random(20261020)
    for _ in range(150):
        requests = [OpticalRequest(str(i), f"t{rng.randrange(5)}", f"r{rng.randrange(5)}")
                    for i in range(rng.randrange(1, 22))]
        selected = maximum_capacity_served(requests, slots=4)
        admitted = [request for request in requests if request.pair_id in selected]
        assigned = assign_slots(admitted, slots=4)
        assert set(assigned) == selected
        for request in admitted:
            assert 0 <= assigned[request.pair_id] < 4


def test_four_slot_coloring_rejects_real_overload() -> None:
    requests = [OpticalRequest(str(i), "A", f"r{i}") for i in range(5)]
    with pytest.raises(ValueError, match="capacity"):
        assign_slots(requests, slots=4)
