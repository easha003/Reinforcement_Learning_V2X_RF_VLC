#!/usr/bin/env python3
"""Evaluate the one frozen geometry heuristic on examined development only."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
from pathlib import Path
from typing import Any

import torch
from analyze_paper_three_arm_development import audit as audit_paper_development
from paper_geometry_heuristic import DECLARATION, policy_from_declaration
from run_causal_teacher_t3 import ScreenObserver, aggregate, sha256
from run_paper_three_arm_development import (
    OUTPUT as REFERENCE_OUTPUT,
)
from run_paper_three_arm_development import development_inputs

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json
from hybrid_v2x_rl.agents.optimistic_vlc_ppo import load_profile
from hybrid_v2x_rl.mean_field.deterministic_rollout import run_policy_rollout_with_state
from hybrid_v2x_rl.mean_field.frames import FrameTraceSource
from hybrid_v2x_rl.mean_field.normalization import ObservationNormalizer

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("artifacts/evaluations/paper_geometry_development_v1")
REFERENCE_POLICY = "causal-t4-DUP-2"
POLICY_SEED = 1001


def preflight(root: Path = ROOT) -> dict[str, Any]:
    if (
        (root / "artifacts/evaluations/paper_three_arm_independent_v1/result.json").exists()
        or any(
            (root / "artifacts/evaluations/paper_three_arm_independent_v1/windows").glob(
                "*/*.json"
            )
        )
    ):
        raise ValueError("independent test was opened before heuristic development freeze")
    audited = audit_paper_development(root)
    inputs = development_inputs(root)
    reference = root / REFERENCE_OUTPUT
    reference_manifest = reference / "manifest.json"
    reference_result = reference / "result.json"
    if audited["manifest_sha256"] != sha256(reference_manifest):
        raise ValueError("paper development audit/reference mismatch")
    config = load_profile(root, profile="primary-serial-v1")
    policy = policy_from_declaration(root)
    normalization = ObservationNormalizer.from_config(config).freeze()
    sources: tuple[FrameTraceSource, ...] = inputs["sources"]
    if (
        len(sources) != 12
        or {source.density for source in sources} != {10, 20, 30}
        or any(source.split != "validation" for source in sources)
        or inputs["window_starts"] != [0, 4492, 8984]
        or inputs["frames_per_window"] != 8
        or config.service.payload_bytes != 300
        or config.service.deadline_s != 0.01
    ):
        raise ValueError("paper heuristic development comparison does not match protocol")
    return {
        "config": config,
        "policy": policy,
        "normalization": normalization,
        "sources": sources,
        "starts": inputs["window_starts"],
        "frames_per_window": inputs["frames_per_window"],
        "manifest": {
            "schema": "hybrid-rf-vlc-rl.paper-geometry-development.v1",
            "scope": "examined validation only; no independent test or PPO training",
            "policy": policy.name,
            "policy_declaration_sha256": sha256(root / DECLARATION),
            "policy_implementation_sha256": sha256(root / "scripts/paper_geometry_heuristic.py"),
            "runner_sha256": sha256(Path(__file__)),
            "reference_manifest_sha256": sha256(reference_manifest),
            "reference_result_sha256": sha256(reference_result),
            "development_trace_hashes": {
                source.trace_id: sha256(source.path / "manifest.json") for source in sources
            },
            "window_starts": inputs["window_starts"],
            "frames_per_window": inputs["frames_per_window"],
            "policy_seed": POLICY_SEED,
            "test_split_opened": False,
        },
    }


def _reference_tape(root: Path, source: FrameTraceSource, start: int) -> str:
    key = f"{source.trace_id}--{start}"
    path = root / REFERENCE_OUTPUT / "windows" / REFERENCE_POLICY / f"{key}.json"
    window = json.loads(path.read_text(encoding="utf-8"))
    if (
        window["policy"] != REFERENCE_POLICY
        or window["trace_id"] != source.trace_id
        or window["start"] != start
        or window["own_sequential_feedback"] is not True
    ):
        raise ValueError(f"reference policy window changed: {key}")
    return str(window["matched_tape_fingerprint"])


def _check_window(
    window: dict[str, Any], *, digest: str, source: FrameTraceSource, start: int,
    frame_count: int, reference_tape: str,
) -> None:
    frames = window["frames"]
    if (
        window["manifest_sha256"] != digest
        or window["policy"] != "geometry-vlc-rf2"
        or window["trace_id"] != source.trace_id
        or window["start"] != start
        or window["own_sequential_feedback"] is not True
        or window["matched_tape_fingerprint"] != reference_tape
        or len(frames) != frame_count
        or [frame["frame_index"] for frame in frames] != list(range(start, start + frame_count))
        or any(
            frame["trace_id"] != source.trace_id
            or frame["density"] != source.density
            or sum(frame["action_counts"].values()) != frame["packets"]
            # Unusable actor rows are executed with the environment's DUP-4
            # no-observation fallback, even though this rule proposes only
            # VLC or RF-2 for usable rows.
            or set(frame["action_counts"]) - {"VLC", "RF-2", "DUP-4"}
            for frame in frames
        )
    ):
        raise ValueError(f"heuristic window identity/coverage/tape changed: {source.trace_id} {start}")


def smoke(root: Path = ROOT) -> dict[str, Any]:
    checked = preflight(root)
    source = checked["sources"][0]
    observer = ScreenObserver()
    rollout = run_policy_rollout_with_state(
        checked["config"], source, policy=checked["policy"],
        start_frame_index=0, max_frames=1, policy_seed=POLICY_SEED,
        normalization_state=checked["normalization"], frame_observer=observer,
    )
    if (
        len(observer.frames) != 1
        or rollout.normalization_state != checked["normalization"]
        or sum(observer.frames[0]["action_counts"].values()) != observer.frames[0]["packets"]
    ):
        raise ValueError("heuristic development smoke did not reconcile")
    return {"trace_id": source.trace_id, "frames": 1, "test_split_opened": False}


def run(root: Path = ROOT) -> Path:
    torch.set_num_threads(1)
    checked = preflight(root)
    output = root / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = output / "manifest.json"
        manifest = checked["manifest"]
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("heuristic development manifest drifted")
        else:
            atomic_json(manifest_path, manifest)
        digest = sha256(manifest_path)
        windows: list[dict[str, Any]] = []
        total = len(checked["sources"]) * len(checked["starts"])
        for source in checked["sources"]:
            for start in checked["starts"]:
                key = f"{source.trace_id}--{start}"
                path = output / "windows" / "geometry-vlc-rf2" / f"{key}.json"
                reference_tape = _reference_tape(root, source, start)
                if path.exists():
                    window = json.loads(path.read_text(encoding="utf-8"))
                else:
                    observer = ScreenObserver()
                    rollout = run_policy_rollout_with_state(
                        checked["config"], source, policy=checked["policy"],
                        start_frame_index=start, max_frames=checked["frames_per_window"],
                        policy_seed=POLICY_SEED,
                        normalization_state=checked["normalization"],
                        frame_observer=observer,
                    )
                    if (
                        rollout.normalization_state != checked["normalization"]
                        or len(observer.frames) != checked["frames_per_window"]
                        or not math.isclose(
                            math.fsum(frame["risk_sum"] for frame in observer.frames),
                            rollout.report.conditional_risk_sum,
                            rel_tol=1e-12, abs_tol=1e-12,
                        )
                    ):
                        raise ValueError("heuristic rollout normalization/risk mismatch")
                    window = {
                        "manifest_sha256": digest,
                        "policy": checked["policy"].name,
                        "trace_id": source.trace_id,
                        "start": start,
                        "frames": observer.frames,
                        "matched_tape_fingerprint": rollout.report.matched_tape_fingerprint,
                        "own_sequential_feedback": True,
                    }
                    _check_window(
                        window, digest=digest, source=source, start=start,
                        frame_count=checked["frames_per_window"], reference_tape=reference_tape,
                    )
                    atomic_json(path, window)
                _check_window(
                    window, digest=digest, source=source, start=start,
                    frame_count=checked["frames_per_window"], reference_tape=reference_tape,
                )
                windows.append(window)
                atomic_json(output / "progress.json", {
                    "completed_windows": len(windows), "total_windows": total,
                    "current_window": key, "test_split_opened": False,
                })
                print(f"heuristic development window {len(windows)}/{total}: {key}", flush=True)
        atomic_json(output / "result.json", {
            "schema": manifest["schema"],
            "manifest_sha256": digest,
            "policy": checked["policy"].name,
            "by_density": aggregate(windows),
            "development_only": True,
            "test_split_opened": False,
        })
        return output / "result.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "smoke", "run"))
    parser.add_argument("--project-root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.project_root.expanduser().resolve(strict=True)
    if args.command == "preflight":
        checked = preflight(root)
        print(json.dumps({"manifest": checked["manifest"], "windows": 36}, indent=2))
    elif args.command == "smoke":
        print(json.dumps(smoke(root), indent=2))
    else:
        print(run(root))


if __name__ == "__main__":
    main()
