"""Optimistic v1 optical bundle and finite endpoint service for population RL.

Propagation is action-independent and private to the environment. Service uses
only joint requests and endpoint identities, never hidden channel quality.
Separate TX/RX banks and RF/VLC can operate concurrently; cross-user optical
interference, switching and coordination overhead remain declared omissions.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from hybrid_v2x_rl.channels.vlc.auxiliary import evaluate_ray, obstruction, sector_mount
from hybrid_v2x_rl.channels.vlc.model import VLCChannelResult, VVLCChannel
from hybrid_v2x_rl.channels.vlc.ook import evaluate
from hybrid_v2x_rl.config.models import ProjectConfig
from hybrid_v2x_rl.core.enums import FailureCause
from hybrid_v2x_rl.core.geometry import OrientedRectangle, Segment, segment_intersects_rectangle
from hybrid_v2x_rl.core.link_endpoints import optical_link_path
from hybrid_v2x_rl.core.pair_geometry import wrap_to_pi
from hybrid_v2x_rl.geometry.spatial_index import SpatialIndex
from hybrid_v2x_rl.geometry.vehicle_occlusion import OccludingVehicle
from hybrid_v2x_rl.mean_field.action_ledger import FrameActionLedger
from hybrid_v2x_rl.mean_field.frames import PopulationFrame
from hybrid_v2x_rl.mean_field.optical_capacity import (
    OpticalRequest,
    assign_slots,
    assign_two_slots,
    maximum_capacity_served,
)


def bundle_airtime_s(profile: str) -> float:
    if profile in ("primary-serial-v1", "roof-eight-parallel-v3"):
        return 0.0024
    if profile in ("roof-eight-serial-v1", "roof-eight-capacity-v2"):
        return 0.0048
    raise ValueError("unknown optical execution profile")


def validate_optical_execution(config: ProjectConfig) -> None:
    profile = config.vlc.execution_profile
    if profile is None:
        return
    expected_cost = 1.0 if profile == "primary-serial-v1" else 9.0
    if (config.service.payload_bytes != 300
            or not math.isclose(config.service.deadline_s, 0.010)
            or not math.isclose(config.vlc.timing.airtime_s, 0.0024)
            or not math.isclose(config.vlc.receiver_fov_deg, 60)
            or not math.isclose(config.cost.vlc_activation, expected_cost)
            or not math.isclose(config.cost.rf_activation, 1.0)):
        raise ValueError("optical v1 execution requires its frozen timing, receiver and costs")


def bundle_result(
    primary: VLCChannelResult, *, profile: str, base: VVLCChannel,
    transmitter: OccludingVehicle, receiver: OccludingVehicle,
    spatial: SpatialIndex, buildings: Sequence[OrientedRectangle], draw: float,
) -> VLCChannelResult:
    """Return the AV best-branch model, without fabricated decoding diversity.

    All roof TX sectors share one point, as do all roof RX directions. Occlusion
    is consequently identical. The maximum TX intensity and maximum RX gain
    can be selected separately before the expensive SNR/decoder calculation.
    This is equivalent to the exhaustive 8 x 4 AV ray screen, not an independent
    noise or blockage gain. The optimized selection is tested against that screen.
    """
    bundle_airtime_s(profile)  # reject unknown profiles even when primary passes
    if not 0 <= draw <= 1:
        raise ValueError("invalid optical decoding draw")
    segment = optical_link_path(transmitter, receiver).segment
    if any(segment_intersects_rectangle(segment, b) for b in buildings):
        primary = replace(primary, occluded=True, received_power_w=0.0, electrical_snr=0.0,
                          bit_error_rate=0.5, decoding_failure_probability=1.0,
                          total_failure_probability=1.0, success=False,
                          failure_cause=FailureCause.VLC_OCCLUSION)
    if profile == "primary-serial-v1":
        return primary
    roof_tx = sector_mount(transmitter, 0, "roof")
    roof_rx = sector_mount(receiver, 0, "roof", receiver=True)
    roof_segment = Segment(roof_tx.position, roof_rx.position)
    blocked = obstruction(roof_tx, roof_rx, vehicles=spatial.candidates(roof_segment),
                          buildings=buildings,
                          endpoint_ids=(transmitter.vehicle_id, receiver.vehicle_id))
    if any(blocked):
        return primary
    dx = roof_rx.position.x_m - roof_tx.position.x_m
    dy = roof_rx.position.y_m - roof_tx.position.y_m
    bearing = math.atan2(dy, dx)
    elevation = math.atan2(roof_rx.height_m - roof_tx.height_m, math.hypot(dx, dy))
    candidates = []
    for yaw in range(0, 360, 45):
        mount = sector_mount(transmitter, yaw, "roof")
        azimuth = -wrap_to_pi(bearing - mount.yaw_rad)
        if base.pattern.covers(azimuth, elevation):
            candidates.append((base.pattern.radiant_intensity_w_per_sr(azimuth, elevation),
                               yaw, mount))
    if not candidates:
        return primary
    tx = max(candidates, key=lambda item: item[0])[2]
    rx = min((sector_mount(receiver, yaw, "roof", receiver=True) for yaw in (0, 90, 180, 270)),
             key=lambda mount: abs(wrap_to_pi(bearing + math.pi - mount.yaw_rad)))
    ray = evaluate_ray(tx, rx, base=base, blocked=blocked)
    if ray.miss >= primary.total_failure_probability:
        return primary
    decoded = evaluate(ray.snr, payload_bytes=base.payload_bytes, framing_bytes=base.framing_bytes,
                       code_rate=base.code_rate, correctable_fraction=base.correctable_fraction)
    success = not (draw < ray.miss)
    return VLCChannelResult(
        received_power_w=ray.power_w, electrical_snr=ray.snr,
        within_field_of_view=ray.in_fov, occluded=ray.occluded,
        bit_error_rate=decoded.bit_error_rate, decoding_failure_probability=ray.miss,
        total_failure_probability=ray.miss, success=success,
        failure_cause=FailureCause.NONE if success else FailureCause.VLC_CHANNEL,
        beam_aimed=ray.in_beam, decoding_draw_used=draw,
    )


@dataclass(frozen=True)
class OpticalService:
    results: Mapping[str, VLCChannelResult]
    completion_s: Mapping[str, float]
    slots: Mapping[str, int]
    denied_pair_ids: tuple[str, ...]


def serve_optical_packets(
    frame: PopulationFrame, ledger: FrameActionLedger,
    results: Mapping[str, VLCChannelResult], *, profile: str, deadline_s: float,
) -> OpticalService:
    """Reserve complete fixed-length blocks on separate finite TX/RX banks.

    All requests are simultaneous within a frame. A cyclic permutation of all
    stable pair IDs rotates priority without reading channels or policy features.
    Counts are bounded per physical transmitter AND receiver. A denied bundle
    cannot deliver even if its physical path would have been perfect.
    """
    airtime = bundle_airtime_s(profile)
    if (ledger.trace_id != frame.trace_id or ledger.frame_index != frame.index
            or not math.isclose(ledger.time_s, frame.time_s)
            or tuple(r.pair_id for r in ledger.pair_accounting) != frame.active_pair_ids):
        raise ValueError("optical ledger belongs to a different frame")
    slot_count = int(math.floor((deadline_s + 1e-12) / airtime))
    selected = {row.pair_id for row in ledger.pair_accounting if row.uses_vlc}
    if set(results) != selected:
        raise ValueError("optical service requires exactly the selected optical results")
    pairs = {p.pair_id: p for p in frame.pairs}
    ordered = sorted(pairs)
    if ordered:
        offset = frame.index % len(ordered)
        ordered = ordered[offset:] + ordered[:offset]
    capacity_slots: dict[str, int] | None = None
    if profile in ("roof-eight-capacity-v2", "roof-eight-parallel-v3"):
        expected_slots = 2 if profile == "roof-eight-capacity-v2" else 4
        if slot_count != expected_slots:
            raise ValueError("roof capacity profile has an unexpected slot count")
        requests = [
            OpticalRequest(key, pairs[key].transmitter.vehicle_id,
                           pairs[key].receiver.vehicle_id)
            for key in ordered if key in selected
        ]
        quick_slots: dict[str, int] = {}
        quick_tx_busy: set[tuple[str, int]] = set()
        quick_rx_busy: set[tuple[str, int]] = set()
        for request in requests:
            slot = next((s for s in range(expected_slots)
                         if (request.transmitter_id, s) not in quick_tx_busy
                         and (request.receiver_id, s) not in quick_rx_busy), None)
            if slot is not None:
                quick_slots[request.pair_id] = slot
                quick_tx_busy.add((request.transmitter_id, slot))
                quick_rx_busy.add((request.receiver_id, slot))
        if len(quick_slots) == len(requests):
            capacity_slots = quick_slots
        else:
            admitted = maximum_capacity_served(requests, slots=expected_slots)
            admitted_requests = [request for request in requests if request.pair_id in admitted]
            capacity_slots = (assign_two_slots(admitted_requests) if expected_slots == 2
                              else assign_slots(admitted_requests, slots=expected_slots))
    tx_busy: set[tuple[str, int]] = set()
    rx_busy: set[tuple[str, int]] = set()
    served: dict[str, VLCChannelResult] = {}
    completion: dict[str, float] = {}
    slots: dict[str, int] = {}
    denied = []
    for key in ordered:
        if key not in selected:
            continue
        pair = pairs[key]
        tx, rx = pair.transmitter.vehicle_id, pair.receiver.vehicle_id
        free = (capacity_slots.get(key) if capacity_slots is not None
                else next((s for s in range(slot_count)
                           if (tx, s) not in tx_busy and (rx, s) not in rx_busy), None))
        if free is None:
            denied.append(key)
            completion[key] = deadline_s
            served[key] = replace(results[key], received_power_w=0.0, electrical_snr=0.0,
                                  decoding_failure_probability=1.0,
                                  total_failure_probability=1.0, success=False,
                                  failure_cause=FailureCause.DECODING_LATE)
        else:
            if (tx, free) in tx_busy or (rx, free) in rx_busy:
                raise ValueError("capacity v2 assigned the same endpoint slot twice")
            tx_busy.add((tx, free))
            rx_busy.add((rx, free))
            slots[key] = free
            completion[key] = (free + 1) * airtime
            served[key] = results[key]
    if any(value > deadline_s + 1e-12 for value in completion.values()):
        raise ValueError("optical service exceeded deadline")
    return OpticalService(served, completion, slots, tuple(sorted(denied)))
