#!/usr/bin/env python3
"""Development-only trace-variability inputs for a one-time test design."""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from analyze_paper_three_arm_development import audit
from run_paper_three_arm_development import OUTPUT, ROOT


def _trace_rates(root: Path, name: str) -> dict[int, dict[str, dict[str, float]]]:
    totals: dict[int, dict[str, dict[str, float]]] = defaultdict(
        lambda: defaultdict(lambda: {"packets": 0.0, "risk": 0.0, "rf": 0.0})
    )
    for path in sorted((root / OUTPUT / "windows" / name).glob("*.json")):
        window = json.loads(path.read_text(encoding="utf-8"))
        for frame in window["frames"]:
            item = totals[int(frame["density"])][frame["trace_id"]]
            item["packets"] += frame["packets"]
            item["risk"] += frame["risk_sum"]
            item["rf"] += frame["rf_reservations"]
    return {
        density: {
            trace: {
                "miss": item["risk"] / item["packets"],
                "rf": item["rf"] / item["packets"],
            }
            for trace, item in traces.items()
        }
        for density, traces in totals.items()
    }


def plan_inputs(root: Path = ROOT) -> dict[str, Any]:
    audited = audit(root)
    selected = audited["selections"]
    causal = _trace_rates(root, "causal-t4-DUP-2")
    rates = {key: _trace_rates(root, item["selected"]) for key, item in selected.items()}
    result: dict[str, Any] = {}
    for density in (10, 20, 30):
        trace_ids = sorted(causal[density])
        if len(trace_ids) != 4 or any(
            set(item[density]) != set(trace_ids) for item in rates.values()
        ):
            raise ValueError("expected exactly four paired development traces per density")
        metrics: dict[str, list[float]] = defaultdict(list)
        for trace in trace_ids:
            for arm in ("guided", "unguided"):
                for metric in ("miss", "rf"):
                    mean = (
                        math.fsum(
                            rates[f"{arm}-{seed}"][density][trace][metric]
                            for seed in range(1101, 1106)
                        )
                        / 5
                    )
                    metrics[f"{arm}_{metric}"].append(mean)
            metrics["causal_miss"].append(causal[density][trace]["miss"])
            metrics["causal_rf"].append(causal[density][trace]["rf"])
        for metric in ("miss", "rf"):
            metrics[f"guided_minus_unguided_{metric}"] = [
                guided - unguided
                for guided, unguided in zip(
                    metrics[f"guided_{metric}"], metrics[f"unguided_{metric}"], strict=True
                )
            ]
            metrics[f"guided_minus_causal_{metric}"] = [
                guided - baseline
                for guided, baseline in zip(
                    metrics[f"guided_{metric}"], metrics[f"causal_{metric}"], strict=True
                )
            ]
            metrics[f"unguided_minus_causal_{metric}"] = [
                unguided - baseline
                for unguided, baseline in zip(
                    metrics[f"unguided_{metric}"], metrics[f"causal_{metric}"], strict=True
                )
            ]
        result[str(density)] = {
            name: {
                "mean": statistics.mean(values),
                "sample_sd_across_four_traces": statistics.stdev(values),
            }
            for name, values in metrics.items()
        }
        result[str(density)]["maximum_individual_seed_miss_sd"] = {
            "sample_sd_across_four_traces": max(
                statistics.stdev([rates[key][density][trace]["miss"] for trace in trace_ids])
                for key in sorted(rates)
            )
        }
    return {
        "scope": "development-only; planning inputs, not a power guarantee",
        "independent_development_traces_per_density": 4,
        "matched_windows_per_trace": 3,
        "variability": result,
    }


if __name__ == "__main__":
    print(json.dumps(plan_inputs(), indent=2, sort_keys=True))
