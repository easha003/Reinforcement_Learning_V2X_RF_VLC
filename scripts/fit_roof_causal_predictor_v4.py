#!/usr/bin/env python3
"""Train-only causal roof-risk ranking and validation optical-admission audit."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json, sha256
from hybrid_v2x_rl.mean_field.baselines import SupervisedOpticalRiskEstimator

ROOT = Path(__file__).resolve().parents[1]
DECLARATION = ROOT / "configs/evaluation/roof_vlc_causal_predictor_v4.json"
CAPTURE = ROOT / "artifacts/evaluations/roof_causal_observation_v4/result.json"
OUTPUT = ROOT / "artifacts/evaluations/roof_causal_predictor_v4"
RIDGE = Path("artifacts/archive/optimistic-vlc-ppo-roof-seed1001-20261017"
             "/optimistic_vlc_ppo_evaluations/estimator-roof-eight-serial-v1.json")


def _settings() -> dict[str, Any]:
    settings: dict[str, Any] = json.loads(DECLARATION.read_text())
    if settings != {
        "schema": "hybrid-rf-vlc-rl.roof-causal-predictor.v4",
        "fit_replicates": [0, 1], "selection_replicate": 2,
        "validation_replicate": 0,
        "predictors": ["frozen-ridge-context11", "mlp-full-actor"],
        "mlp_hidden_units": [64, 64], "mlp_seed": 20261020,
        "mlp_max_epochs": 30, "mlp_batch_size": 2048,
        "mlp_learning_rate": 0.001, "mlp_weight_decay": 0.0001,
        "mlp_early_stopping_patience": 6,
        "offload_fractions": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        "optical_risk_cutoff": 0.0001,
        "target_miss_probability": 0.0005,
        "frozen_ridge_sha256": "ddff83217b543fae7e2e051aa6131c7d222bc8ba7200cd2e196ad290c588968e",
        "test_split_authorized": False, "ppo_training_authorized": False,
    }:
        raise ValueError("roof causal predictor declaration changed")
    return settings


def _rows(capture: dict[str, Any], *, split: str,
          replicates: set[int] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
    matrices: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    densities: list[np.ndarray] = []
    columns: tuple[str, ...] = ()
    for item in capture["windows"]:
        if item["split"] != split or (replicates is not None and item["replicate"] not in replicates):
            continue
        path = ROOT / item["path"]
        window = json.loads(path.read_text())
        if (window["split"] != split or window["density"] != item["density"]
                or len(window["targets"]) != item["rows"]):
            raise ValueError("captured window roster changed")
        current = tuple(window["columns"])
        if columns and current != columns:
            raise ValueError("captured actor columns changed")
        columns = current
        matrix = np.asarray(window["observations"], dtype=np.float64)
        y = np.asarray(window["targets"], dtype=np.float64)
        if matrix.shape != (len(y), len(columns)) or not np.all(np.isfinite(matrix)):
            raise ValueError("captured actor matrix is invalid")
        if not np.all(np.isfinite(y)) or np.any((y < 0.0) | (y > 1.0)):
            raise ValueError("captured optical labels are invalid")
        matrices.append(matrix)
        targets.append(y)
        densities.append(np.full(len(y), item["density"], dtype=np.int64))
    if not matrices:
        raise ValueError("no captured rows for requested split and replicates")
    return np.vstack(matrices), np.concatenate(targets), np.concatenate(densities), columns


def _network(width: int, hidden: list[int]) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(width, hidden[0]), nn.ReLU(),
        nn.Linear(hidden[0], hidden[1]), nn.ReLU(),
        nn.Linear(hidden[1], 1),
    )


def _predict_mlp(model: nn.Module, x: np.ndarray, mean: np.ndarray,
                 scale: np.ndarray) -> np.ndarray:
    model.eval()
    values = torch.as_tensor(((x - mean) / scale).astype(np.float32))
    with torch.no_grad():
        scores = torch.sigmoid(model(values).reshape(-1)).cpu().numpy()
    return np.asarray(scores, dtype=np.float64)


def load_fitted_mlp(path: Path) -> tuple[nn.Sequential, np.ndarray,
                                          np.ndarray, tuple[str, ...]]:
    """Restore the JSON-only frozen predictor for causal policy rollouts."""
    payload = json.loads(path.read_text())
    if (payload["schema"] != _settings()["schema"]
            or payload["model"] != "mlp-full-actor"
            or payload["declaration_sha256"] != sha256(DECLARATION)
            or payload["capture_result_sha256"] != sha256(CAPTURE)):
        raise ValueError("fitted roof predictor provenance changed")
    columns = tuple(payload["columns"])
    mean = np.asarray(payload["mean"], dtype=np.float64)
    scale = np.asarray(payload["scale"], dtype=np.float64)
    if (len(columns) == 0 or mean.shape != (len(columns),)
            or scale.shape != (len(columns),)
            or np.any(scale <= 0.0)):
        raise ValueError("fitted roof predictor feature statistics changed")
    model = _network(len(columns), payload["hidden_units"])
    state = {name: torch.as_tensor(np.asarray(value, dtype=np.float32))
             for name, value in payload["state_dict"].items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, mean, scale, columns


def _fit_mlp(x_fit: np.ndarray, y_fit: np.ndarray, x_select: np.ndarray,
             y_select: np.ndarray, settings: dict[str, Any]) -> tuple[nn.Sequential, np.ndarray,
                                                                      np.ndarray, dict[str, Any]]:
    torch.manual_seed(settings["mlp_seed"])
    torch.set_num_threads(2)
    mean = x_fit.mean(axis=0)
    scale = x_fit.std(axis=0)
    scale[scale < 1e-6] = 1.0
    fit_x = torch.as_tensor(((x_fit - mean) / scale).astype(np.float32))
    fit_y = torch.as_tensor(y_fit.astype(np.float32)).reshape(-1, 1)
    select_x = torch.as_tensor(((x_select - mean) / scale).astype(np.float32))
    select_y = torch.as_tensor(y_select.astype(np.float32)).reshape(-1, 1)
    model = _network(x_fit.shape[1], settings["mlp_hidden_units"])
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["mlp_learning_rate"],
                                 weight_decay=settings["mlp_weight_decay"])
    criterion = nn.BCEWithLogitsLoss()
    best = math.inf
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float | int]] = []
    for epoch in range(settings["mlp_max_epochs"]):
        model.train()
        permutation = torch.randperm(len(fit_x))
        for start in range(0, len(fit_x), settings["mlp_batch_size"]):
            indices = permutation[start:start + settings["mlp_batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(fit_x[indices]), fit_y[indices])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            selected_loss = float(criterion(model(select_x), select_y).item())
            fitted_loss = float(criterion(model(fit_x), fit_y).item())
        history.append({"epoch": epoch + 1, "fit_bce": fitted_loss,
                        "selection_bce": selected_loss})
        print(f"roof predictor epoch {epoch + 1}: fit={fitted_loss:.6f} "
              f"selection={selected_loss:.6f}", flush=True)
        if selected_loss < best - 1e-6:
            best = selected_loss
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
        if epoch + 1 - best_epoch >= settings["mlp_early_stopping_patience"]:
            break
    assert best_state is not None
    model.load_state_dict(best_state)
    return model, mean, scale, {"best_epoch": best_epoch, "selection_bce": best,
                                "history": history, "fit_rows": len(x_fit),
                                "selection_rows": len(x_select)}


def _quantile_threshold(scores: np.ndarray, fraction: float) -> float:
    if len(scores) == 0 or not 0.0 < fraction < 1.0:
        raise ValueError("invalid offload quantile")
    return float(np.quantile(scores, fraction, method="higher"))


def _risk_rows(name: str, settings: dict[str, Any], select_scores: np.ndarray,
               select_densities: np.ndarray, validation_scores: np.ndarray,
               validation_y: np.ndarray, validation_densities: np.ndarray,
               validation_packet_totals: dict[int, int]) -> list[dict[str, Any]]:
    rows = []
    for density in (10, 20, 30):
        selected = select_scores[select_densities == density]
        current_scores = validation_scores[validation_densities == density]
        current_y = validation_y[validation_densities == density]
        packets = validation_packet_totals[density]
        if len(selected) == 0 or len(current_y) == 0 or packets < len(current_y):
            raise ValueError("predictor audit missing a density")
        for fraction in settings["offload_fractions"]:
            threshold = _quantile_threshold(selected, fraction)
            admitted = current_scores <= threshold
            count = int(np.sum(admitted))
            true_oracle_count = np.sort(current_y)[:count]
            rows.append({
                "predictor": name, "density": density,
                "training_selection_offload_fraction": fraction,
                "score_threshold": threshold,
                "validation_packets": packets,
                "validation_usable_actor_rows": len(current_y),
                "validation_admitted": count,
                "validation_offload_fraction": count / packets,
                "usable_row_offload_fraction": count / len(current_y),
                "optical_miss_contribution": float(np.sum(current_y[admitted]) / packets),
                "oracle_same_count_optical_contribution": float(
                    np.sum(true_oracle_count) / packets
                ),
                "admitted_risk_above_1e_4": int(np.sum(
                    admitted & (current_y > settings["optical_risk_cutoff"])
                )),
            })
    return rows


def run(reference_root: Path) -> dict[str, Any]:
    settings = _settings()
    capture: dict[str, Any] = json.loads(CAPTURE.read_text())
    if (capture["test_split_opened"] is not False
            or capture["ppo_training_started"] is not False
            or len(capture["windows"]) != 18):
        raise ValueError("causal observation capture is incomplete or not development-only")
    x_fit, y_fit, _, columns = _rows(capture, split="train", replicates={0, 1})
    x_select, y_select, density_select, select_columns = _rows(
        capture, split="train", replicates={settings["selection_replicate"]}
    )
    x_validation, y_validation, density_validation, validation_columns = _rows(
        capture, split="validation", replicates={settings["validation_replicate"]}
    )
    if columns != select_columns or columns != validation_columns:
        raise ValueError("train/validation actor schemas differ")
    ridge_path = reference_root / RIDGE
    if sha256(ridge_path) != settings["frozen_ridge_sha256"]:
        raise ValueError("frozen ridge predictor changed")
    wrapper = json.loads(ridge_path.read_text())
    if wrapper["training_split_only"] is not True:
        raise ValueError("ridge predictor is not training-only")
    ridge = SupervisedOpticalRiskEstimator.from_dict(wrapper["estimator"])
    model, mean, scale, fit_report = _fit_mlp(
        x_fit, y_fit, x_select, y_select, settings,
    )
    predictions = {
        "frozen-ridge-context11": (
            ridge.predict(x_select, columns=columns),
            ridge.predict(x_validation, columns=columns),
        ),
        "mlp-full-actor": (
            _predict_mlp(model, x_select, mean, scale),
            _predict_mlp(model, x_validation, mean, scale),
        ),
    }
    validation_packet_totals = {
        density: sum(item["packets"] for item in capture["windows"]
                     if item["split"] == "validation" and item["density"] == density)
        for density in (10, 20, 30)
    }
    risk_rows = [row for name, (selection_scores, validation_scores) in predictions.items()
                 for row in _risk_rows(name, settings, selection_scores, density_select,
                                       validation_scores, y_validation, density_validation,
                                       validation_packet_totals)]
    state = {name: value.detach().cpu().numpy().tolist()
             for name, value in model.state_dict().items()}
    artifact = {
        "schema": settings["schema"], "model": "mlp-full-actor",
        "columns": list(columns), "mean": mean.tolist(), "scale": scale.tolist(),
        "hidden_units": settings["mlp_hidden_units"], "state_dict": state,
        "fit_report": fit_report, "fit_replicates": settings["fit_replicates"],
        "selection_replicate": settings["selection_replicate"],
        "declaration_sha256": sha256(DECLARATION),
        "source_sha256": sha256(Path(__file__).resolve()),
        "capture_result_sha256": sha256(CAPTURE),
        "frozen_ridge_sha256": settings["frozen_ridge_sha256"],
        "test_split_opened": False,
    }
    atomic_json(OUTPUT / "mlp-full-actor.json", artifact)
    result = {
        "schema": settings["schema"],
        "declaration_sha256": sha256(DECLARATION),
        "source_sha256": sha256(Path(__file__).resolve()),
        "capture_result_sha256": sha256(CAPTURE),
        "frozen_ridge_sha256": settings["frozen_ridge_sha256"],
        "model_sha256": sha256(OUTPUT / "mlp-full-actor.json"),
        "fit_report": fit_report, "risk_rows": risk_rows,
        "validation_rows": len(y_validation),
        "development_only": True, "test_split_opened": False,
        "ppo_training_started": False,
        "interpretation": "Optical-only admission lower bound under fixed-DUP4 measurement histories; not a joint RF/VLC result.",
    }
    atomic_json(OUTPUT / "result.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.reference_root)
    print(json.dumps({"fit_report": result["fit_report"],
                      "risk_rows": result["risk_rows"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
