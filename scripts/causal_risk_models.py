"""Small CPU-only probability models, isolated from the paused PPO package."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from hybrid_v2x_rl.mean_field.baselines import OPTICAL_ESTIMATOR_FEATURES

Array = NDArray[np.float64]
# The observation stores eight readings oldest first with left padding. Use
# the four newest: these can fill within the eight-frame fitting windows.
# Training on the oldest padded-only columns would create a deployment shift.
HISTORY = ("vlc_quality", "vlc_quality_age", *(f"vlc_quality_history[{i}]" for i in range(4, 8)))
MODELS = ("context-linear", "context-mlp", "optical-history-mlp")


def feature_names(kind: str) -> tuple[str, ...]:
    if kind not in MODELS:
        raise ValueError("unknown causal risk model")
    return (*OPTICAL_ESTIMATOR_FEATURES, *HISTORY) if kind == MODELS[2] else OPTICAL_ESTIMATOR_FEATURES


def feature_matrix(raw: Array, columns: tuple[str, ...], kind: str) -> Array:
    x = np.asarray(raw, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(columns) or not np.isfinite(x).all():
        raise ValueError("invalid actor matrix")
    if len(set(columns)) != len(columns):
        raise ValueError("duplicate actor columns")
    values = x[:, [columns.index(k) for k in feature_names(kind)]]
    if kind != MODELS[0]:
        bearing = x[:, columns.index("pair_bearing")]
        heading = x[:, columns.index("heading_difference")]
        # Transform measured causal geometry only; no hidden endpoints or labels.
        values = np.column_stack((values, np.abs(bearing), np.sin(bearing), np.cos(bearing),
                                  np.abs(heading), np.sin(heading), np.cos(heading)))
    return values


def group_weights(groups: list[str]) -> Array:
    """Each whole trace has equal total training/calibration weight."""
    if not groups:
        raise ValueError("empty training groups")
    names, counts = np.unique(groups, return_counts=True)
    weights = dict(zip(names, counts, strict=True))
    result = np.asarray([1 / weights[g] for g in groups], dtype=np.float64)
    return np.asarray(result / result.mean(), dtype=np.float64)


def make_network(kind: str, width: int) -> nn.Sequential:
    if kind == MODELS[0]:
        return nn.Sequential(nn.Linear(width, 1))
    return nn.Sequential(nn.Linear(width, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))


def sigmoid(values: Array) -> Array:
    return np.asarray(1 / (1 + np.exp(-np.clip(values, -60, 60))), dtype=np.float64)


@dataclass
class RiskModel:
    kind: str
    columns: tuple[str, ...]
    mean: Array
    scale: Array
    network: nn.Sequential
    calibration_slope: float = 1.0
    calibration_intercept: float = 0.0

    def logits(self, raw: Array, *, columns: tuple[str, ...]) -> Array:
        features = feature_matrix(raw, columns, self.kind)
        x = np.clip((features - self.mean) / self.scale, -10, 10).astype(np.float32)
        self.network.eval()
        with torch.no_grad():
            return np.asarray(self.network(torch.from_numpy(x)).flatten().numpy(), dtype=np.float64)

    def predict(self, raw: Array, *, columns: tuple[str, ...], calibrated: bool = True) -> Array:
        logits = self.logits(raw, columns=columns)
        if calibrated:
            logits = self.calibration_slope * logits + self.calibration_intercept
        return sigmoid(logits)

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "columns": list(self.columns), "mean": self.mean.tolist(),
                "scale": self.scale.tolist(), "state": {k: v.detach().tolist() for k, v in self.network.state_dict().items()},
                "calibration_slope": self.calibration_slope, "calibration_intercept": self.calibration_intercept}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RiskModel:
        if data["kind"] not in MODELS:
            raise ValueError("unknown serialized model")
        mean, scale = np.asarray(data["mean"]), np.asarray(data["scale"])
        if not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("invalid model normalization")
        net = make_network(data["kind"], len(mean))
        net.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in data["state"].items()})
        slope, intercept = data["calibration_slope"], data["calibration_intercept"]
        if not np.isfinite([slope, intercept]).all() or slope <= 0:
            raise ValueError("invalid monotone calibration")
        if any(not torch.isfinite(p).all() for p in net.parameters()):
            raise ValueError("nonfinite model parameter")
        return cls(data["kind"], tuple(data["columns"]), mean, scale, net, slope, intercept)


def fit_model(kind: str, raw: Array, targets: Array, columns: tuple[str, ...], groups: list[str], settings: dict[str, Any]) -> RiskModel:
    if len(raw) != len(targets) or len(groups) != len(targets) or not np.isfinite(targets).all() or ((targets < 0) | (targets > 1)).any():
        raise ValueError("invalid fitting targets or groups")
    torch.set_num_threads(1)
    torch.manual_seed(settings["seed"])
    features = feature_matrix(raw, columns, kind)
    weights = group_weights(groups)
    mean = np.average(features, axis=0, weights=weights)
    scale = np.sqrt(np.average((features - mean)**2, axis=0, weights=weights))
    scale[scale < 1e-6] = 1.0
    x = torch.tensor(np.clip((features - mean) / scale, -10, 10), dtype=torch.float32)
    y = torch.tensor(targets, dtype=torch.float32)
    weight = torch.tensor(weights, dtype=torch.float32)
    net = make_network(kind, x.shape[1])
    optimizer = torch.optim.Adam(net.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    # Fixed epochs; no validation-guided early stopping or class reweighting.
    for _ in range(settings["epochs"]):
        order = torch.randperm(len(y))
        for start in range(0, len(y), settings["batch_size"]):
            ids = order[start:start + settings["batch_size"]]
            optimizer.zero_grad()
            loss = (nn.functional.binary_cross_entropy_with_logits(net(x[ids]).flatten(), y[ids], reduction="none") * weight[ids]).mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite estimator fitting loss")
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
    return RiskModel(kind, columns, mean, scale, net)


def calibrate(model: RiskModel, raw: Array, targets: Array, columns: tuple[str, ...], groups: list[str]) -> None:
    """Monotone Platt calibration on separate whole training trajectories."""
    if len(raw) != len(targets) or len(groups) != len(targets) or not np.isfinite(targets).all() or ((targets < 0) | (targets > 1)).any():
        raise ValueError("invalid calibration targets or groups")
    z = torch.tensor(model.logits(raw, columns=columns), dtype=torch.float64)
    y = torch.tensor(targets, dtype=torch.float64)
    w = torch.tensor(group_weights(groups), dtype=torch.float64)
    parameters = nn.Parameter(torch.tensor([0.5413248546, 0.0], dtype=torch.float64))
    optimizer = torch.optim.LBFGS([parameters], max_iter=100, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        slope = nn.functional.softplus(parameters[0]) + 1e-6
        predicted = slope * z + parameters[1]
        loss = (nn.functional.binary_cross_entropy_with_logits(predicted, y, reduction="none") * w).mean() + 1e-6 * parameters.square().sum()
        loss.backward()  # type: ignore[no-untyped-call]
        return loss

    optimizer.step(closure)  # type: ignore[no-untyped-call]
    model.calibration_slope = float(nn.functional.softplus(parameters[0]).detach()) + 1e-6
    model.calibration_intercept = float(parameters[1].detach())
    if not np.isfinite([model.calibration_slope, model.calibration_intercept]).all():
        raise ValueError("nonfinite calibration")


def prediction_metrics(p: Array, y: Array, groups: list[str], thresholds: list[float]) -> dict[str, Any]:
    w = group_weights(groups)
    clipped = np.clip(p, 1e-12, 1 - 1e-12)
    result: dict[str, Any] = {"rows": len(y), "macro_trace_brier": float(np.average((p-y)**2, weights=w)),
        "macro_trace_log_loss": float(np.average(-y*np.log(clipped)-(1-y)*np.log1p(-clipped), weights=w)), "thresholds": []}
    for threshold in thresholds:
        admitted = p <= threshold
        result["thresholds"].append({"threshold": threshold, "admitted": int(admitted.sum()),
            "mean_optical_truth_admitted": float(y[admitted].mean()) if admitted.any() else None,
            "unsafe_admissions": int(((y > 1e-4) & admitted).sum()),
            "missed_safe_offloads": int(((y <= 1e-4) & ~admitted).sum()),
            "optical_risk_contribution": float(y[admitted].sum()/len(y))})
    return result
