"""Small exact-capacity cases for the roof-service audit."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from audit_roof_vlc_capacity import PairEdge, audit_frame, maximum_capacity_served  # noqa: E402

from hybrid_v2x_rl.mean_field.optical_capacity import assign_two_slots  # noqa: E402


def test_greedy_can_deny_a_capacity_feasible_path() -> None:
    edges = [PairEdge("a", "A", "x"), PairEdge("b", "B", "z"),
             PairEdge("c", "B", "y"), PairEdge("d", "A", "y")]
    result = audit_frame(edges, slots=2, frame_index=0)
    assert result == {
        "packets": 4, "max_endpoint_degree": 2, "greedy_denials": 1,
        "capacity_unavoidable_denials": 0, "greedy_avoidable_denials": 1,
    }
    coloring = assign_two_slots(edges)
    assert set(coloring) == {"a", "b", "c", "d"}
    assert coloring["a"] != coloring["d"]
    assert coloring["b"] != coloring["c"]
    assert coloring["c"] != coloring["d"]


def test_overloaded_endpoint_requires_a_third_slot() -> None:
    edges = [PairEdge("a", "A", "x"), PairEdge("b", "A", "y"),
             PairEdge("c", "A", "z")]
    result = audit_frame(edges, slots=2, frame_index=0)
    assert result["capacity_unavoidable_denials"] == 1
    assert len(maximum_capacity_served(edges, slots=3)) == 3


def test_empty_frame() -> None:
    assert audit_frame([], slots=2, frame_index=0) == {
        "packets": 0, "max_endpoint_degree": 0, "greedy_denials": 0,
        "capacity_unavoidable_denials": 0, "greedy_avoidable_denials": 0,
    }


def test_two_slot_color_rejects_overload() -> None:
    edges = [PairEdge("a", "A", "x"), PairEdge("b", "A", "y"),
             PairEdge("c", "A", "z")]
    with pytest.raises(ValueError, match="exceeds"):
        assign_two_slots(edges)
