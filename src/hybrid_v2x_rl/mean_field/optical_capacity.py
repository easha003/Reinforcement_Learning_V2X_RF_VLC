"""Deterministic finite-bank optical admission without channel-truth access."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class OpticalRequest:
    pair_id: str
    transmitter_id: str
    receiver_id: str


@dataclass(slots=True)
class _FlowEdge:
    to: int
    reverse_index: int
    residual_capacity: int


def _add_edge(graph: list[list[_FlowEdge]], start: int, end: int, capacity: int) -> _FlowEdge:
    forward = _FlowEdge(end, len(graph[end]), capacity)
    backward = _FlowEdge(start, len(graph[start]), 0)
    graph[start].append(forward)
    graph[end].append(backward)
    return forward


def greedy_served(
    requests: list[OpticalRequest], *, slots: int, frame_index: int,
) -> set[str]:
    """Mirror v1's rotating pair-ID first-free-slot allocation."""
    if slots < 1:
        raise ValueError("optical slots must be positive")
    ordered = sorted(requests, key=lambda request: request.pair_id)
    if ordered:
        offset = frame_index % len(ordered)
        ordered = ordered[offset:] + ordered[:offset]
    tx_busy: set[tuple[str, int]] = set()
    rx_busy: set[tuple[str, int]] = set()
    served: set[str] = set()
    for request in ordered:
        slot = next((index for index in range(slots)
                     if (request.transmitter_id, index) not in tx_busy
                     and (request.receiver_id, index) not in rx_busy), None)
        if slot is not None:
            tx_busy.add((request.transmitter_id, slot))
            rx_busy.add((request.receiver_id, slot))
            served.add(request.pair_id)
    return served


def maximum_capacity_served(requests: list[OpticalRequest], *, slots: int) -> set[str]:
    """Maximum bipartite b-matching under separate TX/RX endpoint capacities.

    Input order breaks ties between maximum-cardinality solutions. Callers can
    rotate that order by frame for causal, deterministic priority variation.
    """
    if slots < 1 or len({request.pair_id for request in requests}) != len(requests):
        raise ValueError("capacity slots must be positive and pair IDs unique")
    transmitters = list(dict.fromkeys(request.transmitter_id for request in requests))
    receivers = list(dict.fromkeys(request.receiver_id for request in requests))
    source = 0
    tx_nodes = {value: index + 1 for index, value in enumerate(transmitters)}
    rx_nodes = {
        value: index + 1 + len(transmitters)
        for index, value in enumerate(receivers)
    }
    sink = 1 + len(transmitters) + len(receivers)
    graph: list[list[_FlowEdge]] = [[] for _ in range(sink + 1)]
    for node in tx_nodes.values():
        _add_edge(graph, source, node, slots)
    pair_edges = {
        request.pair_id: _add_edge(
            graph, tx_nodes[request.transmitter_id], rx_nodes[request.receiver_id], 1
        )
        for request in requests
    }
    for node in rx_nodes.values():
        _add_edge(graph, node, sink, slots)

    flow = 0
    while True:
        parents: list[tuple[int, int] | None] = [None] * len(graph)
        parents[source] = (-1, -1)
        queue: deque[int] = deque([source])
        while queue and parents[sink] is None:
            current = queue.popleft()
            for index, item in enumerate(graph[current]):
                if item.residual_capacity > 0 and parents[item.to] is None:
                    parents[item.to] = (current, index)
                    queue.append(item.to)
                    if item.to == sink:
                        break
        if parents[sink] is None:
            break
        current = sink
        while current != source:
            parent = parents[current]
            assert parent is not None
            previous, index = parent
            item = graph[previous][index]
            item.residual_capacity -= 1
            graph[current][item.reverse_index].residual_capacity += 1
            current = previous
        flow += 1
    selected = {pair_id for pair_id, item in pair_edges.items()
                if item.residual_capacity == 0}
    if len(selected) != flow:
        raise ValueError("maximum-flow packet count did not reconcile")
    return selected


def assign_two_slots(requests: list[OpticalRequest]) -> dict[str, int]:
    """Two-color an admitted bipartite request graph with degree at most two."""
    if len({request.pair_id for request in requests}) != len(requests):
        raise ValueError("optical pair IDs must be unique")
    incident: dict[tuple[str, str], list[str]] = {}
    endpoints: dict[str, tuple[tuple[str, str], tuple[str, str]]] = {}
    for request in requests:
        tx = ("tx", request.transmitter_id)
        rx = ("rx", request.receiver_id)
        endpoints[request.pair_id] = (tx, rx)
        incident.setdefault(tx, []).append(request.pair_id)
        incident.setdefault(rx, []).append(request.pair_id)
    if any(len(ids) > 2 for ids in incident.values()):
        raise ValueError("admitted graph exceeds two endpoint slots")
    colors: dict[str, int] = {}
    for request in requests:
        if request.pair_id in colors:
            continue
        colors[request.pair_id] = 0
        stack = [request.pair_id]
        while stack:
            pair_id = stack.pop()
            other_color = 1 - colors[pair_id]
            for endpoint in endpoints[pair_id]:
                for other_pair_id in incident[endpoint]:
                    if other_pair_id == pair_id:
                        continue
                    previous = colors.get(other_pair_id)
                    if previous is None:
                        colors[other_pair_id] = other_color
                        stack.append(other_pair_id)
                    elif previous != other_color:
                        raise ValueError("admitted graph is not two-slot colorable")
    if len(colors) != len(requests):
        raise ValueError("two-slot allocation missed an admitted optical request")
    return colors


def assign_slots(requests: list[OpticalRequest], *, slots: int) -> dict[str, int]:
    """Edge-color a bipartite admitted graph using finite endpoint slots.

    Each color is one simultaneous service slot. An alternating-color path
    permits recoloring when an edge's endpoints have no common free color.
    This is deterministic and uses request identities only, never link truth.
    """
    if slots < 1 or len({request.pair_id for request in requests}) != len(requests):
        raise ValueError("capacity slots must be positive and pair IDs unique")
    incident: dict[tuple[str, str], list[str]] = {}
    endpoints: dict[str, tuple[tuple[str, str], tuple[str, str]]] = {}
    colors: dict[str, int] = {}
    palette = set(range(slots))
    for request in requests:
        tx = ("tx", request.transmitter_id)
        rx = ("rx", request.receiver_id)
        missing_tx = palette - {colors[key] for key in incident.get(tx, ())}
        missing_rx = palette - {colors[key] for key in incident.get(rx, ())}
        if not missing_tx or not missing_rx:
            raise ValueError("admitted graph exceeds endpoint slot capacity")
        common = missing_tx & missing_rx
        if common:
            color = min(common)
        else:
            alpha, beta = min(missing_tx), min(missing_rx)
            current = tx
            target = beta
            path: list[str] = []
            while True:
                following = next((key for key in incident[current]
                                  if colors[key] == target), None)
                if following is None:
                    break
                path.append(following)
                left, right = endpoints[following]
                current = right if current == left else left
                target = alpha if target == beta else beta
            if rx == current or any(rx in endpoints[key] for key in path):
                raise ValueError("bipartite recoloring path unexpectedly reached receiver")
            for key in path:
                colors[key] = alpha if colors[key] == beta else beta
            color = beta
        endpoints[request.pair_id] = (tx, rx)
        incident.setdefault(tx, []).append(request.pair_id)
        incident.setdefault(rx, []).append(request.pair_id)
        colors[request.pair_id] = color
    if any(len({colors[key] for key in keys}) != len(keys)
           for keys in incident.values()):
        raise ValueError("optical slot assignment reused an endpoint")
    return colors
