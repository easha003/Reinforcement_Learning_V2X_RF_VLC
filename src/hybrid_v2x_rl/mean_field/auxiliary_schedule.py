"""AV7 explicit centralized reservation diagnostic, isolated from PPO.

Successful allocations are conflict-free in the declared graph. Greedy failure
does not prove infeasibility; only endpoint and verified-clique demand bounds do.
Missing RF attempts retain their loss through p_decode ** delivered_attempts.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class SchedulingFlow:
    pair_id: str
    transmitter: str
    receiver: str
    attempts: int
    rf_miss: float
    optical_miss: float

    def __post_init__(self) -> None:
        if (not self.pair_id or not self.transmitter or not self.receiver
                or self.transmitter == self.receiver or type(self.attempts) is not int
                or not 0 <= self.attempts <= 4):
            raise ValueError("invalid scheduling flow")
        if any(not math.isfinite(p) or not 0 <= p <= 1
               for p in (self.rf_miss, self.optical_miss)):
            raise ValueError("invalid scheduling probability")


@dataclass(frozen=True)
class Reservation:
    flow: int
    slot: int
    carrier: int


@dataclass(frozen=True)
class ScheduleResult:
    reservations: tuple[Reservation, ...]
    served_attempts: tuple[int, ...]
    risks: tuple[float, ...]
    unserved_attempts: int
    endpoint_demand_exceeds_slots: bool
    verified_clique_demand_exceeds_capacity: bool
    maximum_endpoint_demand: int
    maximum_verified_clique_demand: int
    slots: int
    carriers: int


def _validate_graph(flows: Sequence[SchedulingFlow], conflicts: Sequence[frozenset[int]]) -> None:
    if len(flows) != len(conflicts) or len({f.pair_id for f in flows}) != len(flows):
        raise ValueError("flow/graph identity mismatch")
    for i, neighbors in enumerate(conflicts):
        if i in neighbors or any(j < 0 or j >= len(flows) or i not in conflicts[j]
                                 for j in neighbors):
            raise ValueError("conflict graph must be symmetric with no self loops")


def verify_reservations(
    flows: Sequence[SchedulingFlow], conflicts: Sequence[frozenset[int]],
    reservations: Sequence[Reservation], *, slots: int, carriers: int,
) -> tuple[int, ...]:
    """Independent audit of timing, demand, half-duplex, and resource conflicts."""
    _validate_graph(flows, conflicts)
    served = [0] * len(flows)
    endpoints: set[tuple[int, str]] = set()
    occupied: dict[tuple[int, int], set[int]] = defaultdict(set)
    for r in reservations:
        if not 0 <= r.flow < len(flows) or not 0 <= r.slot < slots or not 0 <= r.carrier < carriers:
            raise ValueError("reservation outside schedule")
        f = flows[r.flow]
        if any((r.slot, endpoint) in endpoints for endpoint in (f.transmitter, f.receiver)):
            raise ValueError("endpoint/half-duplex conflict")
        if occupied[r.slot, r.carrier] & conflicts[r.flow]:
            raise ValueError("cochannel spatial conflict")
        occupied[r.slot, r.carrier].add(r.flow)
        endpoints.update(((r.slot, f.transmitter), (r.slot, f.receiver)))
        served[r.flow] += 1
        if served[r.flow] > f.attempts:
            raise ValueError("overallocated RF flow")
    return tuple(served)


def schedule_flows(
    flows: Sequence[SchedulingFlow], conflicts: Sequence[frozenset[int]], *,
    deadline_s: float = 0.010, airtime_s: float = 0.002, carriers: int = 4,
) -> ScheduleResult:
    """Three deterministic reservation searches, preserving every unscheduled loss."""
    _validate_graph(flows, conflicts)
    if (not math.isfinite(deadline_s) or not math.isfinite(airtime_s)
            or min(deadline_s, airtime_s) <= 0 or type(carriers) is not int or carriers < 1):
        raise ValueError("invalid RF resource contract")
    slots = math.floor((deadline_s + 1e-12) / airtime_s)
    if slots < 1:
        raise ValueError("no complete RF attempt fits")
    active = [i for i, f in enumerate(flows) if f.attempts]
    def degree(i: int) -> int:
        return len(conflicts[i])
    orders = (
        sorted(active, key=lambda i: (-flows[i].optical_miss, -flows[i].rf_miss,
                                     -degree(i), flows[i].pair_id)),
        sorted(active, key=lambda i: (-degree(i), -flows[i].attempts, flows[i].pair_id)),
        sorted(active, key=lambda i: flows[i].pair_id),
    )
    best: tuple[float, int, tuple[Reservation, ...], tuple[int, ...], tuple[float, ...]] | None = None
    for order in orders:
        reservations = []
        endpoints: set[tuple[int, str]] = set()
        occupied: dict[tuple[int, int], set[int]] = defaultdict(set)
        for attempt_index in range(4):
            for i in order:
                f = flows[i]
                if attempt_index >= f.attempts:
                    continue
                allocated = False
                for slot in range(slots):
                    if any((slot, e) in endpoints for e in (f.transmitter, f.receiver)):
                        continue
                    for carrier in range(carriers):
                        if conflicts[i] & occupied[slot, carrier]:
                            continue
                        reservations.append(Reservation(i, slot, carrier))
                        endpoints.update(((slot, f.transmitter), (slot, f.receiver)))
                        occupied[slot, carrier].add(i)
                        allocated = True
                        break
                    if allocated:
                        break
        served = verify_reservations(flows, conflicts, reservations, slots=slots, carriers=carriers)
        risks = tuple(f.optical_miss * f.rf_miss**n for f, n in zip(flows, served, strict=True))
        candidate = (math.fsum(risks), -sum(served), tuple(reservations), served, risks)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    assert best is not None
    endpoint_load: dict[str, int] = defaultdict(int)
    for f in flows:
        endpoint_load[f.transmitter] += f.attempts
        endpoint_load[f.receiver] += f.attempts
    max_endpoint = max(endpoint_load.values(), default=0)
    # Greedily find actual cliques; their demands are valid lower bounds even
    # though finding the maximum-weight clique is not attempted.
    max_clique = 0
    for start in active:
        clique = [start]
        for other in sorted(conflicts[start], key=lambda j: (-flows[j].attempts, j)):
            if flows[other].attempts and all(other in conflicts[j] for j in clique):
                clique.append(other)
        max_clique = max(max_clique, sum(flows[j].attempts for j in clique))
    return ScheduleResult(
        best[2], best[3], best[4], sum(f.attempts for f in flows) - sum(best[3]),
        max_endpoint > slots, max_clique > slots * carriers,
        max_endpoint, max_clique, slots, carriers,
    )
