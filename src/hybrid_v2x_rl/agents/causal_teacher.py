"""Training-only optical teacher and causal binary-imitation comparator.

The teacher may inspect channel truth only while collecting *training* rows.
The imitation policy sees the existing normalized 37-column actor observation,
never teacher labels or channel truth, during deployment-time rollouts.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from hybrid_v2x_rl.agents.ppo import PPOBatch, PPOUpdater
from hybrid_v2x_rl.agents.trace_training import ObservedFrameSample, TracePPOCollector
from hybrid_v2x_rl.config import config_hash
from hybrid_v2x_rl.config.models import ProjectConfig
from hybrid_v2x_rl.core.policy_actions import PolicyAction
from hybrid_v2x_rl.mean_field.deterministic_rollout import run_policy_rollout_with_state
from hybrid_v2x_rl.mean_field.environment_api import CONTRACT_ACTOR_WIDTH
from hybrid_v2x_rl.mean_field.frames import FrameTraceSource
from hybrid_v2x_rl.mean_field.normalization import (
    ObservationNormalizationState,
    ObservationNormalizer,
)
from hybrid_v2x_rl.mean_field.policy_interface import (
    OracleChannelTruth,
    PolicyProposal,
    PopulationPolicyFrame,
)

OPTICAL_TEACHER_THRESHOLD: Final = 1e-4
IMITATION_PROBABILITY_THRESHOLD: Final = 0.5
GUIDED_PILOT_EXPERIMENT: Final = "causal-teacher-guided-pilot-v1"
GUIDED_PAPER_EXPERIMENT: Final = "paper-three-arm-guided-v1"
GUIDANCE_INITIAL_WEIGHT: Final = 0.05
GUIDANCE_DECAY_TRANSITIONS: Final = 150_000
TRAIN_TRACE_IDS: Final = frozenset(
    f"synthetic-d{density}-train-{replica:03d}"
    for density in (10, 20, 30)
    for replica in range(3)
)
IMITATION_ARTIFACT_SCHEMA: Final = "hybrid-rf-vlc-rl.causal-optical-imitation.v1"


def _sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _module_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def optical_guidance_weight(completed_environment_transitions: int) -> float:
    """Linearly decay teacher pressure to zero halfway through the fixed pilot."""

    if (
        not isinstance(completed_environment_transitions, int)
        or isinstance(completed_environment_transitions, bool)
        or completed_environment_transitions < 0
    ):
        raise ValueError("completed environment transitions must be nonnegative")
    remaining = max(0.0, 1.0 - completed_environment_transitions / GUIDANCE_DECAY_TRANSITIONS)
    return GUIDANCE_INITIAL_WEIGHT * remaining


def training_optical_labels(
    decision: PopulationPolicyFrame,
    channel_truth: OracleChannelTruth | None,
) -> tuple[bool | None, ...]:
    """Derive teacher targets without modifying causal observations or actions."""

    if decision.frame.split != "train":
        raise ValueError("optical teacher labels require the training split")
    if decision.frame.trace_id not in TRAIN_TRACE_IDS:
        raise ValueError("optical teacher labels require a declared training trace")
    if channel_truth is None:
        raise ValueError("optical teacher label collection requires channel truth")
    if set(channel_truth) != set(decision.observation.pair_ids):
        raise ValueError("teacher truth does not align with the decision population")
    if decision.observation.actor_observations.shape[1] != CONTRACT_ACTOR_WIDTH:
        raise ValueError("teacher collector actor width does not match the causal contract")
    labels: list[bool | None] = []
    for row in decision.actor_frame.rows:
        if not row.usable:
            labels.append(None)
            continue
        optical_risk = channel_truth[row.pair_id].vlc_result.total_failure_probability
        if not math.isfinite(optical_risk) or not 0.0 <= optical_risk <= 1.0:
            raise ValueError("teacher optical risk must be a probability")
        labels.append(optical_risk <= OPTICAL_TEACHER_THRESHOLD)
    return tuple(labels)


@dataclass(frozen=True, slots=True)
class OpticalTeacherSample:
    """A causal actor row paired with a separate, training-only target."""

    trace_id: str
    frame_index: int
    pair_id: str
    actor_observation: tuple[float, ...]
    admit_vlc: bool

    def __post_init__(self) -> None:
        if not self.trace_id or not self.pair_id or self.frame_index < 0:
            raise ValueError("teacher sample identity is invalid")
        if len(self.actor_observation) != CONTRACT_ACTOR_WIDTH or not all(
            math.isfinite(value) for value in self.actor_observation
        ):
            raise ValueError("teacher sample must contain one finite causal actor row")
        if type(self.admit_vlc) is not bool:
            raise ValueError("teacher target must be boolean")


@dataclass(slots=True)
class OpticalTeacherLabelCollector:
    """Collect labels on a fixed-DUP-4 training rollout, without oracle actions."""

    name: str = "training-only-optical-teacher-labels"
    requires_oracle_truth: bool = True
    samples: list[OpticalTeacherSample] = field(default_factory=list)

    def select_actions(
        self,
        decision: PopulationPolicyFrame,
        *,
        channel_truth: OracleChannelTruth | None,
    ) -> tuple[PolicyProposal, ...]:
        labels = training_optical_labels(decision, channel_truth)
        proposals: list[PolicyProposal] = []
        for index, (row, admit_vlc) in enumerate(
            zip(decision.actor_frame.rows, labels, strict=True)
        ):
            if admit_vlc is None:
                proposals.append(None)
                continue
            self.samples.append(
                OpticalTeacherSample(
                    trace_id=decision.frame.trace_id,
                    frame_index=decision.frame.index,
                    pair_id=row.pair_id,
                    actor_observation=tuple(
                        float(value)
                        for value in decision.observation.actor_observations[index]
                    ),
                    admit_vlc=admit_vlc,
                )
            )
            proposals.append(PolicyAction.DUP_4)
        return tuple(proposals)


def collect_fixed_dup4_teacher_samples(
    *,
    config: ProjectConfig,
    source: FrameTraceSource,
    normalization_state: ObservationNormalizationState,
    start_frame_index: int = 0,
    max_frames: int,
    policy_seed: int = 1001,
) -> tuple[OpticalTeacherSample, ...]:
    """Collect consistent, frozen-normalization BC rows on training only."""

    if source.split != "train" or source.trace_id not in TRAIN_TRACE_IDS:
        raise ValueError("imitation samples require a declared training trace")
    if not normalization_state.frozen:
        raise ValueError("imitation sample collection requires frozen training normalization")
    collector = OpticalTeacherLabelCollector()
    result = run_policy_rollout_with_state(
        config,
        source,
        policy=collector,
        start_frame_index=start_frame_index,
        max_frames=max_frames,
        normalization_state=normalization_state,
        policy_seed=policy_seed,
    )
    if result.report.normalization_updates_enabled:
        raise ValueError("imitation collection unexpectedly updated normalization")
    if len(collector.samples) != result.report.usable_transitions:
        raise ValueError("teacher sample count does not match usable rollout rows")
    return tuple(collector.samples)


class TeacherGuidedTracePPOCollector(TracePPOCollector):
    """Label the learner's own training trajectory, then use causal PPO actions."""

    requires_oracle_truth = True

    def __init__(
        self,
        *,
        config: ProjectConfig,
        updater: PPOUpdater,
        action_generator: torch.Generator,
    ) -> None:
        super().__init__(
            config=config,
            updater=updater,
            action_generator=action_generator,
            policy_name="train-only-teacher-guided-ppo",
        )
        self._labels: dict[tuple[str, int], tuple[bool | None, ...]] = {}

    def select_actions(
        self,
        decision: PopulationPolicyFrame,
        *,
        channel_truth: OracleChannelTruth | None,
    ) -> tuple[PolicyProposal, ...]:
        labels = training_optical_labels(decision, channel_truth)
        key = (decision.frame.trace_id, decision.frame.index)
        if key in self._labels:
            raise ValueError("teacher labels were collected twice for one physical frame")
        # The existing PPO collector rejects truth. Only the causal decision
        # object reaches its actor/critic and action-sampling code.
        actions = super().select_actions(decision, channel_truth=None)
        self._labels[key] = labels
        return actions

    def learning_labels(
        self,
        *,
        frames: tuple[ObservedFrameSample, ...],
        batch: PPOBatch,
    ) -> torch.Tensor:
        """Align teacher targets to the exact PPO learning rows, fail closed."""

        if len(frames) < 2:
            raise ValueError("teacher alignment requires at least two rollout frames")
        labels: list[float] = []
        actors: list[torch.Tensor] = []
        for current in frames[:-1]:
            observation = current.policy.observation
            key = (observation.trace_id, observation.frame_index)
            try:
                frame_labels = self._labels[key]
            except KeyError as error:
                raise ValueError("teacher labels are missing for a PPO frame") from error
            if len(frame_labels) != observation.population_size:
                raise ValueError("teacher targets do not align with PPO population")
            for index, learn in enumerate(current.boundary.learn_mask):
                if not bool(learn):
                    continue
                label = frame_labels[index]
                if label is None:
                    raise ValueError("a PPO learning row is missing its teacher label")
                labels.append(float(label))
                actors.append(current.policy.actor_observations[index])
        if len(labels) != batch.batch_size or not torch.equal(
            torch.stack(actors), batch.actor_observations
        ):
            raise ValueError("teacher targets do not align with PPO actor batch")
        return torch.tensor(labels, dtype=batch.actor_observations.dtype)


class OpticalImitationNetwork(nn.Module):
    """Small fixed-width binary optical-admission model."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(CONTRACT_ACTOR_WIDTH, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, actor_observations: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.layers(actor_observations).squeeze(-1))


def fit_optical_imitation(
    samples: tuple[OpticalTeacherSample, ...],
    *,
    seed: int = 1001,
    epochs: int = 40,
    batch_size: int = 1024,
    learning_rate: float = 1e-3,
) -> OpticalImitationNetwork:
    """Fit with equal total weight per training trajectory; no validation tuning."""

    if not samples or any(not isinstance(sample, OpticalTeacherSample) for sample in samples):
        raise ValueError("imitation fitting requires validated training-only samples")
    if any(sample.trace_id not in TRAIN_TRACE_IDS for sample in samples):
        raise ValueError("imitation fitting rejects non-training trace IDs")
    if seed < 0 or epochs < 1 or batch_size < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("imitation fitting parameters are invalid")

    actors = torch.tensor([sample.actor_observation for sample in samples], dtype=torch.float32)
    labels = torch.tensor([float(sample.admit_vlc) for sample in samples], dtype=torch.float32)
    trace_counts = Counter(sample.trace_id for sample in samples)
    weights = torch.tensor(
        [1.0 / trace_counts[sample.trace_id] for sample in samples], dtype=torch.float32
    )
    weights = weights * (len(samples) / float(weights.sum()))
    shuffle = torch.Generator(device="cpu").manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        network = OpticalImitationNetwork()
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    network.train()
    for _ in range(epochs):
        order = torch.randperm(len(samples), generator=shuffle)
        for offset in range(0, len(samples), batch_size):
            indices = order[offset : offset + batch_size]
            losses = nn.functional.binary_cross_entropy_with_logits(
                network(actors[indices]), labels[indices], reduction="none"
            )
            loss = (weights[indices] * losses).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
    network.eval()
    return network


def imitation_artifact_payload(
    network: OpticalImitationNetwork,
    *,
    config: ProjectConfig,
    normalization_state: ObservationNormalizationState,
    train_trace_hashes: Mapping[str, str],
    protocol_sha256: str,
) -> dict[str, object]:
    """Build a JSON-safe model artifact with strict data/config/code provenance."""

    if not normalization_state.frozen:
        raise ValueError("imitation artifact requires frozen training normalization")
    if not any(normalization_state.count):
        raise ValueError("imitation artifact normalization has no training observations")
    ObservationNormalizer.from_state_dict(config, normalization_state.as_dict())
    if set(train_trace_hashes) != TRAIN_TRACE_IDS or not all(
        _sha256(value) for value in train_trace_hashes.values()
    ):
        raise ValueError("imitation artifact requires hashes of all nine training traces")
    if not _sha256(protocol_sha256):
        raise ValueError("imitation artifact requires a protocol SHA-256 digest")
    return {
        "schema": IMITATION_ARTIFACT_SCHEMA,
        "config_sha256": config_hash(config),
        "module_sha256": _module_sha256(),
        "protocol_sha256": protocol_sha256,
        "train_trace_hashes": dict(sorted(train_trace_hashes.items())),
        "normalization_state": normalization_state.as_dict(),
        "state_dict": {
            key: value.detach().cpu().tolist()
            for key, value in network.state_dict().items()
        },
        "teacher_threshold": OPTICAL_TEACHER_THRESHOLD,
        "decision_threshold": IMITATION_PROBABILITY_THRESHOLD,
    }


def restore_imitation_artifact(
    payload: Mapping[str, object],
    *,
    config: ProjectConfig,
    train_trace_hashes: Mapping[str, str],
    protocol_sha256: str,
) -> tuple[OpticalImitationNetwork, ObservationNormalizationState]:
    """Fail closed on a stale model or any changed training-data provenance."""

    if (
        payload.get("schema") != IMITATION_ARTIFACT_SCHEMA
        or payload.get("config_sha256") != config_hash(config)
        or payload.get("module_sha256") != _module_sha256()
        or payload.get("protocol_sha256") != protocol_sha256
        or not _sha256(protocol_sha256)
        or payload.get("train_trace_hashes") != dict(sorted(train_trace_hashes.items()))
        or set(train_trace_hashes) != TRAIN_TRACE_IDS
        or not all(_sha256(value) for value in train_trace_hashes.values())
        or payload.get("teacher_threshold") != OPTICAL_TEACHER_THRESHOLD
        or payload.get("decision_threshold") != IMITATION_PROBABILITY_THRESHOLD
    ):
        raise ValueError("imitation artifact provenance does not match this experiment")
    raw_normalization = payload.get("normalization_state")
    raw_weights = payload.get("state_dict")
    if not isinstance(raw_normalization, Mapping) or not isinstance(raw_weights, Mapping):
        raise ValueError("imitation artifact payload is incomplete")
    normalization_state = ObservationNormalizationState.from_dict(raw_normalization)
    if not normalization_state.frozen:
        raise ValueError("imitation artifact normalization must be frozen")
    if not any(normalization_state.count):
        raise ValueError("imitation artifact normalization has no training observations")
    ObservationNormalizer.from_state_dict(config, normalization_state.as_dict())
    network = OpticalImitationNetwork()
    template = network.state_dict()
    if set(raw_weights) != set(template):
        raise ValueError("imitation artifact weights do not match the architecture")
    state: dict[str, torch.Tensor] = {}
    for key, expected in template.items():
        actual = torch.tensor(raw_weights[key], dtype=expected.dtype)
        if actual.shape != expected.shape or not bool(torch.isfinite(actual).all().item()):
            raise ValueError("imitation artifact weights are invalid")
        state[key] = actual
    network.load_state_dict(state, strict=True)
    network.eval()
    return network, normalization_state


@dataclass(slots=True)
class OpticalImitationPolicy:
    """Causal imitation-only VLC/DUP-4 comparator under its own feedback."""

    network: OpticalImitationNetwork
    name: str = "causal-optical-imitation-only"
    requires_oracle_truth: bool = False

    def select_actions(
        self,
        decision: PopulationPolicyFrame,
        *,
        channel_truth: OracleChannelTruth | None,
    ) -> tuple[PolicyProposal, ...]:
        if channel_truth is not None:
            raise ValueError("imitation policy cannot receive channel truth")
        observations: NDArray[np.float32] = decision.observation.actor_observations
        if observations.shape[1] != CONTRACT_ACTOR_WIDTH:
            raise ValueError("imitation actor width does not match the causal contract")
        usable = [index for index, row in enumerate(decision.actor_frame.rows) if row.usable]
        if not usable:
            return (None,) * decision.population_size
        with torch.no_grad():
            logits = self.network(torch.as_tensor(observations[usable], dtype=torch.float32))
            probabilities = torch.sigmoid(logits).tolist()
        proposals: list[PolicyProposal] = [None] * decision.population_size
        for index, probability in zip(usable, probabilities, strict=True):
            mask = decision.observation.action_masks[index]
            predicted = (
                PolicyAction.VLC
                if probability >= IMITATION_PROBABILITY_THRESHOLD
                else PolicyAction.DUP_4
            )
            if mask[int(predicted)]:
                proposals[index] = predicted
            elif mask[int(PolicyAction.DUP_4)]:
                proposals[index] = PolicyAction.DUP_4
            elif mask[int(PolicyAction.VLC)]:
                proposals[index] = PolicyAction.VLC
        return tuple(proposals)


__all__ = [
    "IMITATION_PROBABILITY_THRESHOLD",
    "IMITATION_ARTIFACT_SCHEMA",
    "GUIDANCE_DECAY_TRANSITIONS",
    "GUIDANCE_INITIAL_WEIGHT",
    "GUIDED_PILOT_EXPERIMENT",
    "GUIDED_PAPER_EXPERIMENT",
    "OPTICAL_TEACHER_THRESHOLD",
    "TRAIN_TRACE_IDS",
    "OpticalImitationNetwork",
    "OpticalImitationPolicy",
    "OpticalTeacherLabelCollector",
    "OpticalTeacherSample",
    "TeacherGuidedTracePPOCollector",
    "collect_fixed_dup4_teacher_samples",
    "fit_optical_imitation",
    "imitation_artifact_payload",
    "optical_guidance_weight",
    "restore_imitation_artifact",
    "training_optical_labels",
]
