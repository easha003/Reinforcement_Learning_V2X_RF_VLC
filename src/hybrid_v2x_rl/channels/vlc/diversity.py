"""Branch-resolved, receiver-only VLC diversity under the VD2 contract.

The evaluator keeps the optical source common, derives each receiver's FOV
gain from that branch's own semi-angle, applies blockage against the same scene,
and collapses the selected branches to one equivalent Bernoulli VLC leg.  The
equivalent draw is the existing primary VLC draw, preserving matched
counterfactuals and every RF draw.  Branch-specific draws remain available as
diagnostics and demonstrate that adding a receiver does not advance a shared
random stream.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Final, Protocol, cast

from hybrid_v2x_rl.agents.vlc_diversity_contract import VlcDiversityPhysicalContract
from hybrid_v2x_rl.channels.vlc.model import (
    VLCChannelRequest,
    VLCChannelResult,
    VLCPacketRandomness,
    VVLCChannel,
)
from hybrid_v2x_rl.core.enums import FailureCause
from hybrid_v2x_rl.core.errors import HybridV2XError
from hybrid_v2x_rl.core.geometry import (
    Point,
    Segment,
    VehicleFootprintSource,
    vehicle_rectangle,
)
from hybrid_v2x_rl.core.pair_geometry import PairGeometry, wrap_to_pi
from hybrid_v2x_rl.core.randomness import make_generator
from hybrid_v2x_rl.geometry.vehicle_occlusion import OccludingVehicle
from hybrid_v2x_rl.mean_field.random_tape import PacketRandomnessIdentity

VLC_DIVERSITY_TAPE_SCHEMA: Final = "hybrid-rf-vlc-rl.vlc-diversity-tape.v1"


class VlcDiversityError(HybridV2XError):
    """A receiver branch or VD2 diversity evaluation is inconsistent."""


class _SizedVehicle(VehicleFootprintSource, Protocol):
    @property
    def vehicle_id(self) -> str: ...


def _number(row: Mapping[str, object], key: str) -> float:
    value = row.get(key)
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise VlcDiversityError(f"{key} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise VlcDiversityError(f"{key} must be finite")
    return result


def _text(row: Mapping[str, object], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise VlcDiversityError(f"{key} must be nonempty text")
    return value


@dataclass(frozen=True, slots=True)
class ReceiverBranchSpec:
    """One named photodiode placement and orientation."""

    branch_id: str
    placement_id: str
    longitudinal_offset_vehicle_lengths: float
    lateral_offset_m: float
    height_m: float
    yaw_offset_rad: float
    fov_half_angle_rad: float

    def __post_init__(self) -> None:
        if not self.branch_id or not self.placement_id:
            raise VlcDiversityError("receiver branch identifiers must be nonempty")
        values = (
            self.longitudinal_offset_vehicle_lengths,
            self.lateral_offset_m,
            self.height_m,
            self.yaw_offset_rad,
            self.fov_half_angle_rad,
        )
        if not all(math.isfinite(value) for value in values):
            raise VlcDiversityError("receiver branch geometry must be finite")
        if self.height_m < 0.0 or not 0.0 < self.fov_half_angle_rad < 0.5 * math.pi:
            raise VlcDiversityError("receiver branch height or FOV is invalid")


@dataclass(frozen=True, slots=True)
class VlcDiversityProfile:
    """Executable receiver branch set and its blockage rule."""

    profile_id: str
    branch_ids: tuple[str, ...]
    blockage_profile_id: str
    status: str

    def __post_init__(self) -> None:
        if (
            not self.profile_id
            or not self.branch_ids
            or len(set(self.branch_ids)) != len(self.branch_ids)
        ):
            raise VlcDiversityError("diversity profile branch identities are invalid")


@dataclass(frozen=True, slots=True)
class VlcDiversityRandomness:
    """Action-independent receiver decoding draws for one packet."""

    identity: PacketRandomnessIdentity
    by_branch: Mapping[str, VLCPacketRandomness]

    def for_branch(self, branch_id: str) -> VLCPacketRandomness:
        try:
            value = self.by_branch[branch_id]
        except KeyError as error:
            raise VlcDiversityError(
                "diversity randomness does not cover a selected branch",
                context={"branch_id": branch_id},
            ) from error
        if not isinstance(value, VLCPacketRandomness):
            raise VlcDiversityError("diversity randomness contains an invalid draw")
        return value


@dataclass(frozen=True, slots=True)
class VlcBranchEvaluation:
    """One physical receiver branch and its hidden channel truth."""

    branch: ReceiverBranchSpec
    geometry: PairGeometry
    occluded: bool
    result: VLCChannelResult


@dataclass(frozen=True, slots=True)
class VlcDiversityChannelResult:
    """Branch diagnostics plus the equivalent selected VLC result."""

    profile: VlcDiversityProfile
    timing_profile_id: str
    branch_results: tuple[VlcBranchEvaluation, ...]
    aggregate: VLCChannelResult

    @property
    def branch_count(self) -> int:
        return len(self.branch_results)


@dataclass(frozen=True, slots=True)
class VlcDiversityRandomnessFactory:
    """Derive extension draws without mutating matched-tape V1."""

    root_seed: int

    def build(
        self,
        identity: PacketRandomnessIdentity,
        branch_ids: Sequence[str],
        *,
        primary_draw: VLCPacketRandomness,
    ) -> VlcDiversityRandomness:
        if not isinstance(identity, PacketRandomnessIdentity):
            raise VlcDiversityError("diversity randomness requires packet identity")
        if not isinstance(primary_draw, VLCPacketRandomness):
            raise VlcDiversityError("primary VLC draw is invalid")
        values: dict[str, VLCPacketRandomness] = {}
        for branch_id in branch_ids:
            if not isinstance(branch_id, str) or not branch_id:
                raise VlcDiversityError("branch identity must be nonempty text")
            if branch_id == "rx-rear-wide":
                values[branch_id] = primary_draw
                continue
            generator = make_generator(
                self.root_seed,
                f"{VLC_DIVERSITY_TAPE_SCHEMA}.{branch_id}.decoding",
                trace_id=identity.trace_id,
                episode_id=identity.pair_episode_id,
                packet_index=identity.packet_index,
            )
            values[branch_id] = VLCPacketRandomness(float(generator.random()))
        return VlcDiversityRandomness(identity=identity, by_branch=values)


def branch_receiver_position(
    receiver: VehicleFootprintSource,
    branch: ReceiverBranchSpec,
) -> Point:
    """Place a branch in the declared receiver body frame."""

    longitudinal = branch.longitudinal_offset_vehicle_lengths * receiver.length_m
    cos_h = math.cos(receiver.heading_rad)
    sin_h = math.sin(receiver.heading_rad)
    return Point(
        receiver.x_m + longitudinal * cos_h - branch.lateral_offset_m * sin_h,
        receiver.y_m + longitudinal * sin_h + branch.lateral_offset_m * cos_h,
    )


def branch_pair_geometry(
    transmitter: VehicleFootprintSource,
    receiver: VehicleFootprintSource,
    branch: ReceiverBranchSpec,
) -> PairGeometry:
    """Resolve a declared branch without changing transmitter geometry."""

    lamp = Point(transmitter.x_m, transmitter.y_m)
    diode = branch_receiver_position(receiver, branch)
    dx = diode.x_m - lamp.x_m
    dy = diode.y_m - lamp.y_m
    bearing = math.atan2(dy, dx)
    arrival = wrap_to_pi(bearing + math.pi)
    boresight = wrap_to_pi(receiver.heading_rad + math.pi + branch.yaw_offset_rad)
    incidence = abs(wrap_to_pi(arrival - boresight))
    return PairGeometry(
        separation_m=math.hypot(
            receiver.x_m - transmitter.x_m,
            receiver.y_m - transmitter.y_m,
        ),
        optical_path_length_m=math.hypot(dx, dy),
        bearing_rad=bearing,
        relative_bearing_rad=wrap_to_pi(bearing - transmitter.heading_rad),
        relative_heading_rad=wrap_to_pi(receiver.heading_rad - transmitter.heading_rad),
        emission_angle_rad=abs(wrap_to_pi(bearing - transmitter.heading_rad)),
        incidence_angle_rad=incidence,
        fov_half_angle_rad=branch.fov_half_angle_rad,
    )


def _intersection_interval(
    segment: Segment, vehicle: VehicleFootprintSource
) -> tuple[float, float] | None:
    """Return the normalized segment interval inside a vehicle footprint."""

    rectangle = vehicle_rectangle(vehicle)
    start = rectangle.to_local(segment.start)
    end = rectangle.to_local(segment.end)
    dx = end.x_m - start.x_m
    dy = end.y_m - start.y_m
    lower = 0.0
    upper = 1.0
    for origin, direction, half_extent in (
        (start.x_m, dx, rectangle.half_length_m),
        (start.y_m, dy, rectangle.half_width_m),
    ):
        if abs(direction) <= 1e-12:
            if abs(origin) > half_extent:
                return None
            continue
        first = (-half_extent - origin) / direction
        second = (half_extent - origin) / direction
        enter, leave = min(first, second), max(first, second)
        lower = max(lower, enter)
        upper = min(upper, leave)
        if lower > upper:
            return None
    return lower, upper


def branch_is_obstructed(
    *,
    transmitter: _SizedVehicle,
    receiver: _SizedVehicle,
    branch: ReceiverBranchSpec,
    candidates: Sequence[OccludingVehicle],
    transmitter_height_m: float,
) -> bool:
    """Test an elevated ray against the same physical blocker scene."""

    segment = Segment(
        Point(transmitter.x_m, transmitter.y_m),
        branch_receiver_position(receiver, branch),
    )
    excluded = {transmitter.vehicle_id, receiver.vehicle_id}
    for candidate in candidates:
        if candidate.vehicle_id in excluded:
            continue
        interval = _intersection_interval(segment, candidate)
        if interval is None:
            continue
        first, last = interval
        first_height = transmitter_height_m + first * (branch.height_m - transmitter_height_m)
        last_height = transmitter_height_m + last * (branch.height_m - transmitter_height_m)
        if candidate.height_m >= min(first_height, last_height):
            return True
    return False


def _aggregate_result(
    branches: Sequence[VlcBranchEvaluation],
    *,
    aggregate_draw: float,
) -> VLCChannelResult:
    if not branches:
        raise VlcDiversityError("selection decoding requires at least one branch")
    risk = math.prod(row.result.total_failure_probability for row in branches)
    risk = min(1.0, max(0.0, risk))
    physically_available = tuple(row for row in branches if not row.result.is_geometric_failure)
    if physically_available:
        occluded = False
        within_fov = True
        beam_aimed = True
        failed = aggregate_draw < risk
        cause = FailureCause.VLC_CHANNEL if failed else FailureCause.NONE
    else:
        failed = True
        if all(row.result.occluded for row in branches):
            occluded = True
            within_fov = True
            beam_aimed = True
            cause = FailureCause.VLC_OCCLUSION
        elif all(not row.result.within_field_of_view for row in branches):
            occluded = False
            within_fov = False
            beam_aimed = True
            cause = FailureCause.VLC_ALIGNMENT
        else:
            occluded = False
            within_fov = True
            beam_aimed = False
            cause = FailureCause.VLC_ALIGNMENT
    best = max(branches, key=lambda row: row.result.electrical_snr).result
    return VLCChannelResult(
        received_power_w=max(row.result.received_power_w for row in branches),
        electrical_snr=best.electrical_snr,
        within_field_of_view=within_fov,
        occluded=occluded,
        bit_error_rate=min(row.result.bit_error_rate for row in branches),
        decoding_failure_probability=risk,
        total_failure_probability=risk,
        success=not failed,
        failure_cause=cause,
        beam_aimed=beam_aimed,
        decoding_draw_used=aggregate_draw,
    )


@dataclass(frozen=True, slots=True)
class VlcDiversityEvaluator:
    """Evaluate only receiver-side profiles authorized by VD2."""

    base_channel: VVLCChannel
    contract: VlcDiversityPhysicalContract

    def _branches(self) -> dict[str, ReceiverBranchSpec]:
        result: dict[str, ReceiverBranchSpec] = {}
        for row in self.contract.receiver_branches:
            branch = ReceiverBranchSpec(
                branch_id=_text(row, "branch_id"),
                placement_id=_text(row, "placement_id"),
                longitudinal_offset_vehicle_lengths=_number(
                    row, "longitudinal_offset_vehicle_lengths"
                ),
                lateral_offset_m=_number(row, "lateral_offset_m"),
                height_m=_number(row, "height_m"),
                yaw_offset_rad=math.radians(_number(row, "yaw_offset_deg")),
                fov_half_angle_rad=math.radians(_number(row, "fov_half_angle_deg")),
            )
            result[branch.branch_id] = branch
        return result

    def profile(self, profile_id: str) -> VlcDiversityProfile:
        for row in self.contract.candidate_profiles:
            if row.get("profile_id") != profile_id:
                continue
            branch_values = row.get("receiver_branch_ids")
            if not isinstance(branch_values, list | tuple):
                raise VlcDiversityError("candidate receiver branches are malformed")
            return VlcDiversityProfile(
                profile_id=profile_id,
                branch_ids=tuple(str(value) for value in branch_values),
                blockage_profile_id=_text(row, "blockage_profile_id"),
                status=_text(row, "status"),
            )
        raise VlcDiversityError("unknown diversity profile", context={"profile_id": profile_id})

    def _code_rate(self, timing_profile_id: str) -> float:
        timing = cast(Mapping[str, object], self.contract.payload["timing"])
        rows = cast(Sequence[Mapping[str, object]], timing["candidates"])
        for row in rows:
            if row.get("profile_id") == timing_profile_id:
                return _number(row, "code_rate")
        raise VlcDiversityError("unknown timing profile", context={"profile_id": timing_profile_id})

    def evaluate(
        self,
        *,
        profile_id: str,
        timing_profile_id: str,
        transmitter: _SizedVehicle,
        receiver: _SizedVehicle,
        candidates: Sequence[OccludingVehicle],
        randomness: VlcDiversityRandomness,
        aggregate_randomness: VLCPacketRandomness,
    ) -> VlcDiversityChannelResult:
        profile = self.profile(profile_id)
        if profile.status in {
            "analysis-only",
            "blocked-awaiting-pattern-and-versioned-action-cost-contract",
        }:
            raise VlcDiversityError(
                "profile is not physically executable",
                context={"profile_id": profile.profile_id, "status": profile.status},
            )
        branches = self._branches()
        selected = tuple(branches[branch_id] for branch_id in profile.branch_ids)
        primary = branches["rx-rear-wide"]
        primary_occluded = branch_is_obstructed(
            transmitter=transmitter,
            receiver=receiver,
            branch=primary,
            candidates=candidates,
            transmitter_height_m=self.base_channel.transmitter_height_m,
        )
        code_rate = self._code_rate(timing_profile_id)
        evaluated: list[VlcBranchEvaluation] = []
        for branch in selected:
            if profile.blockage_profile_id == "two-placement-shared":
                occluded = primary_occluded
            elif profile.blockage_profile_id in {
                "single-branch-current",
                "two-placement-scene-correlated",
            }:
                occluded = branch_is_obstructed(
                    transmitter=transmitter,
                    receiver=receiver,
                    branch=branch,
                    candidates=candidates,
                    transmitter_height_m=self.base_channel.transmitter_height_m,
                )
            else:
                raise VlcDiversityError(
                    "blockage profile is not executable",
                    context={"profile_id": profile.blockage_profile_id},
                )
            geometry = branch_pair_geometry(transmitter, receiver, branch)
            branch_receiver = replace(
                self.base_channel.receiver,
                fov_half_angle_rad=branch.fov_half_angle_rad,
                height_m=branch.height_m,
            )
            channel = replace(
                self.base_channel,
                receiver=branch_receiver,
                code_rate=code_rate,
            )
            channel_result = channel.evaluate(
                VLCChannelRequest(
                    geometry=geometry,
                    occluded=occluded,
                    randomness=randomness.for_branch(branch.branch_id),
                )
            )
            evaluated.append(
                VlcBranchEvaluation(
                    branch=branch,
                    geometry=geometry,
                    occluded=occluded,
                    result=channel_result,
                )
            )
        aggregate = _aggregate_result(
            evaluated,
            aggregate_draw=aggregate_randomness.decoding_draw,
        )
        return VlcDiversityChannelResult(
            profile=profile,
            timing_profile_id=timing_profile_id,
            branch_results=tuple(evaluated),
            aggregate=aggregate,
        )


__all__ = [
    "VLC_DIVERSITY_TAPE_SCHEMA",
    "ReceiverBranchSpec",
    "VlcBranchEvaluation",
    "VlcDiversityChannelResult",
    "VlcDiversityError",
    "VlcDiversityEvaluator",
    "VlcDiversityProfile",
    "VlcDiversityRandomness",
    "VlcDiversityRandomnessFactory",
    "branch_is_obstructed",
    "branch_pair_geometry",
    "branch_receiver_position",
]
