"""AV3 direct auxiliary rays with explicit mounts and common-scene obstruction.

These are model sensitivities using the existing regulatory intensity envelope.
Receiver selection never multiplies failure probabilities: no independence gain
is awarded. Added transmitters carry the same symbol block on a separate 2.4 ms
phase after the primary phase. Optical cross-user interference remains omitted
as in the inherited channel, so a pass is an optimistic model result.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

from hybrid_v2x_rl.channels.vlc.diversity import _intersection_interval
from hybrid_v2x_rl.channels.vlc.model import VVLCChannel
from hybrid_v2x_rl.channels.vlc.noise import electrical_snr
from hybrid_v2x_rl.channels.vlc.ook import evaluate
from hybrid_v2x_rl.core.geometry import (
    OrientedRectangle,
    Point,
    Segment,
    segment_intersects_rectangle,
)
from hybrid_v2x_rl.core.pair_geometry import wrap_to_pi
from hybrid_v2x_rl.geometry.vehicle_occlusion import OccludingVehicle


@dataclass(frozen=True)
class OpticalMount:
    position: Point
    height_m: float
    yaw_rad: float


@dataclass(frozen=True)
class AuxiliaryRay:
    miss: float
    power_w: float
    snr: float
    occluded: bool
    building_blocked: bool
    vehicle_blocked: bool
    self_blocked: bool
    in_fov: bool
    in_beam: bool
    distance_m: float
    incidence_rad: float
    emission_rad: float
    elevation_rad: float


def sector_mount(vehicle: OccludingVehicle, yaw_deg: float, placement: str, *,
                 receiver: bool = False) -> OpticalMount:
    """Put bumper sectors at the body's outward edge, roof sectors above centre."""
    yaw = math.radians(yaw_deg)
    longitudinal = -vehicle.length_m / 2
    lateral = 0.0
    if placement == "bumper":
        # Intersect an outward ray from body centre with its rectangular boundary.
        radial = min(
            vehicle.length_m / (2 * max(abs(math.cos(yaw)), 1e-15)),
            vehicle.width_m / (2 * max(abs(math.sin(yaw)), 1e-15)),
        ) + 0.01
        longitudinal += radial * math.cos(yaw)
        lateral = radial * math.sin(yaw)
        height = 0.55 if receiver else 0.70
    elif placement == "roof":
        height = vehicle.height_m + 0.05
    else:
        raise ValueError("unknown auxiliary mount")
    heading = vehicle.heading_rad
    return OpticalMount(
        Point(vehicle.x_m + longitudinal * math.cos(heading) - lateral * math.sin(heading),
              vehicle.y_m + longitudinal * math.sin(heading) + lateral * math.cos(heading)),
        height, wrap_to_pi(heading + yaw),
    )


def obstruction(
    tx: OpticalMount, rx: OpticalMount, *, vehicles: Sequence[OccludingVehicle],
    buildings: Sequence[OrientedRectangle], endpoint_ids: tuple[str, str],
) -> tuple[bool, bool, bool]:
    """Include endpoint bodies; outward mounts and roof clearance avoid false exits."""
    segment = Segment(tx.position, rx.position)
    building = any(segment_intersects_rectangle(segment, b) for b in buildings)
    other = False
    own = False
    for vehicle in vehicles:
        interval = _intersection_interval(segment, vehicle)
        if interval is None:
            continue
        first, last = interval
        if last - first < 1e-10:
            continue
        minimum_height = min(tx.height_m + t * (rx.height_m - tx.height_m)
                             for t in (first, last))
        if minimum_height <= vehicle.height_m:
            if vehicle.vehicle_id in endpoint_ids:
                own = True
            else:
                other = True
    return building, other, own


def evaluate_ray(
    tx: OpticalMount, rx: OpticalMount, *, base: VVLCChannel,
    blocked: tuple[bool, bool, bool],
) -> AuxiliaryRay:
    """Three-dimensional distance/incidence, signed non-Lambertian beam sampling."""
    dx, dy = rx.position.x_m - tx.position.x_m, rx.position.y_m - tx.position.y_m
    horizontal_distance = math.hypot(dx, dy)
    dz = rx.height_m - tx.height_m
    distance = math.hypot(horizontal_distance, dz)
    bearing = math.atan2(dy, dx)
    emission = wrap_to_pi(bearing - tx.yaw_rad)
    elevation = math.atan2(dz, horizontal_distance)
    cosine_incidence = math.cos(wrap_to_pi(bearing + math.pi - rx.yaw_rad)) * math.cos(elevation)
    incidence = math.acos(min(1.0, max(-1.0, cosine_incidence)))
    receiver = replace(base.receiver, height_m=rx.height_m)
    in_fov = incidence <= receiver.fov_half_angle_rad + 1e-12
    in_beam = base.pattern.covers(-emission, elevation)
    occluded = any(blocked)
    power = 0.0
    snr = 0.0
    miss = 1.0
    if not occluded and in_fov and in_beam:
        power = (base.pattern.radiant_intensity_w_per_sr(-emission, elevation)
                 * receiver.effective_area_m2(incidence) / max(distance, 1.0)**2)
        snr = electrical_snr(receiver=receiver, received_optical_power_w=power,
                             bandwidth_hz=base.electrical_bandwidth_hz, ambient=base.ambient)
        miss = evaluate(snr, payload_bytes=base.payload_bytes, framing_bytes=base.framing_bytes,
                        code_rate=base.code_rate,
                        correctable_fraction=base.correctable_fraction).packet_error_rate
    return AuxiliaryRay(float(miss), float(power), float(snr), occluded, *blocked,
                        in_fov, in_beam, distance, incidence, emission, elevation)


def selection_miss(primary: float, auxiliaries: Sequence[float]) -> float:
    """Selection is valid without assuming independent noise or blockage."""
    values = (primary, *auxiliaries)
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in values):
        raise ValueError("optical risks must lie in [0,1]")
    return min(values)
