"""The independent-test launch boundary cannot be crossed accidentally."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from analyze_paper_three_arm_independent import analyze, claim_gates, paired_intervals
from run_paper_three_arm_independent import (
    _check_window,
    inspect_trace_metadata,
    prepare_traces,
    run,
    trace_path,
)

from hybrid_v2x_rl.config.hashing import scope_hash
from hybrid_v2x_rl.core.randomness import derive_seed
from hybrid_v2x_rl.mean_field.frames import FrameTraceSource


def test_test_execution_and_trace_generation_need_separate_explicit_flags(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--authorize-test"):
        run(tmp_path)
    with pytest.raises(ValueError, match="--authorize-generation"):
        prepare_traces(tmp_path)
    assert not list(tmp_path.iterdir())


def test_trace_roster_keeps_existing_and_new_roots_separate(tmp_path: Path) -> None:
    spec = {
        "existing_replicates": [0, 1, 2],
        "new_replicates": list(range(3, 12)),
        "existing_trace_root": "/fixed/old",
        "new_trace_root": "fresh/traces",
    }
    assert trace_path(tmp_path, spec, 20, 2) == Path("/fixed/old/synthetic-d20-test-002")
    assert trace_path(tmp_path, spec, 20, 3) == tmp_path / "fresh/traces/synthetic-d20-test-003"
    with pytest.raises(ValueError, match="outside preregistered"):
        trace_path(tmp_path, spec, 20, 12)


def test_metadata_preflight_checks_scope_seed_and_identity_without_mobility_rows(
    tmp_path: Path,
) -> None:
    trace_id = "synthetic-d10-test-003"
    trace = tmp_path / trace_id
    trace.mkdir()
    archived = {"mobility": {"step_s": 0.1}, "training": {"root_seed": 20260728}}
    scope = scope_hash(archived, "mobility_trace")
    (trace / "resolved_config.yaml").write_text(yaml.safe_dump(archived), encoding="utf-8")
    manifest = {
        "artifact_id": trace_id,
        "artifact_type": "mobility_trace",
        "random_seeds": {
            "mobility": derive_seed(20260728, "mobility", trace_id=trace_id) % (2**63)
        },
        "code_version": "paper-three-arm-test-v1",
    }
    (trace / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    result = inspect_trace_metadata(
        trace,
        trace_id=trace_id,
        mobility_scope=scope,
        root_seed=20260728,
        new_code_version="paper-three-arm-test-v1",
    )
    assert result["trace_id"] == trace_id
    assert result["mobility_seed"] == manifest["random_seeds"]["mobility"]
    with pytest.raises(ValueError, match="incompatible"):
        inspect_trace_metadata(
            trace,
            trace_id=trace_id,
            mobility_scope="0" * 64,
            root_seed=20260728,
            new_code_version="paper-three-arm-test-v1",
        )
    with pytest.raises(ValueError, match="incompatible"):
        inspect_trace_metadata(
            trace,
            trace_id=trace_id,
            mobility_scope=scope,
            root_seed=1,
            new_code_version="paper-three-arm-test-v1",
        )


def test_cached_window_cannot_change_policy_or_frame_coverage(tmp_path: Path) -> None:
    source = FrameTraceSource.discover(tmp_path / "synthetic-d20-test-003", expected_split="test")
    window = {
        "manifest_sha256": "a" * 64,
        "policy": "causal-t4-DUP-2",
        "trace_id": source.trace_id,
        "start": 4492,
        "own_sequential_feedback": True,
        "frames": [
            {
                "trace_id": source.trace_id,
                "density": 20,
                "frame_index": 4492,
                "packets": 1,
                "action_counts": {"VLC": 1},
                "risk_sum": 0.1,
                "action_risk_sum": {"VLC": 0.1},
            },
        ],
    }
    _check_window(
        window, digest="a" * 64, policy="causal-t4-DUP-2", source=source, start=4492, count=1
    )
    window["policy"] = "guided-s1101-i009"
    with pytest.raises(ValueError, match="identity/coverage changed"):
        _check_window(
            window, digest="a" * 64, policy="causal-t4-DUP-2", source=source, start=4492, count=1
        )


def test_analysis_refuses_to_open_test_before_result_exists(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        analyze(tmp_path)
    assert not list(tmp_path.iterdir())


def test_paired_intervals_resample_traces_not_packets() -> None:
    totals = {}
    for name in [
        "geometry-vlc-rf2",
        "causal-t4-DUP-2",
        *(f"guided-s{seed}-i010" for seed in range(1101, 1106)),
        *(f"unguided-s{seed}-i010" for seed in range(1101, 1106)),
    ]:
        miss = (
            0.005 if name == "geometry-vlc-rf2" else
            0.002 if name.startswith("causal") else
            0.004 if name.startswith("guided") else 0.006
        )
        rf = (
            1.3 if name == "geometry-vlc-rf2" else
            1.2 if name.startswith("causal") else
            1.0 if name.startswith("guided") else 0.9
        )
        totals[name] = {
            density: {
                f"synthetic-d{density}-test-{replicate:03d}": {
                    "risk": miss * 100,
                    "rf": rf * 100,
                    "packets": 100.0,
                }
                for replicate in range(12)
            }
            for density in (10, 20, 30)
        }
    result = paired_intervals(totals, replicates=100, seed=7)
    assert result["by_density"]["20"]["guided"]["mean_arm_miss"] == pytest.approx(0.004)
    assert result["equal_density_rf_saving"]["guided"]["point"] == pytest.approx(0.3)
    assert result["equal_density_rf_saving"]["guided"]["lower95"] == pytest.approx(0.3)
    causal = paired_intervals(totals, replicates=100, seed=7, baseline="causal-t4-DUP-2")
    assert causal["equal_density_rf_saving"]["guided"]["point"] == pytest.approx(0.2)


def test_primary_claim_gate_requires_simple_baseline_and_ppo_to_meet_budget() -> None:
    selected = {
        f"{arm}-{seed}": {"policy": f"{arm}-s{seed}-i010"}
        for arm in ("guided", "unguided") for seed in range(1101, 1106)
    }
    results = {
        name: {str(d): {"conditional_miss": 0.004} for d in (10, 20, 30)}
        for name in ("geometry-vlc-rf2", *(row["policy"] for row in selected.values()))
    }
    intervals = {
        "by_density": {
            str(d): {arm: {"mean_arm_miss": 0.004} for arm in ("guided", "unguided")}
            for d in (10, 20, 30)
        },
        "equal_density_rf_saving": {
            arm: {"point": 0.2, "lower95": 0.1} for arm in ("guided", "unguided")
        },
    }
    passed = claim_gates(
        results, intervals, selected, baseline="geometry-vlc-rf2", budget=0.005
    )
    assert passed["guided"]["positive_exploratory_matched_budget_claim_gate"]
    results["geometry-vlc-rf2"]["20"]["conditional_miss"] = 0.006
    failed = claim_gates(
        results, intervals, selected, baseline="geometry-vlc-rf2", budget=0.005
    )
    assert not failed["guided"]["positive_exploratory_matched_budget_claim_gate"]
