#!/usr/bin/env python3
"""P2: matched development comparison; reuse frozen T3 PPO rollouts, never test."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
from audit_paper_causal_frontier import audit
from run_causal_teacher_t3 import (
    OUTPUT as T3_OUTPUT,
)
from run_causal_teacher_t3 import (
    ScreenObserver,
    aggregate,
    development_sources,
    sha256,
)
from run_causal_teacher_t3 import (
    settings as t3_settings,
)
from run_paper_causal_frontier import (
    OUTPUT as P1_OUTPUT,
)
from run_paper_causal_frontier import (
    ROOT,
    candidate_specs,
    load_inputs,
    metrics,
    policy_for,
)

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import atomic_json
from hybrid_v2x_rl.agents.optimistic_vlc_ppo import load_profile
from hybrid_v2x_rl.mean_field.deterministic_rollout import run_policy_rollout_with_state
from hybrid_v2x_rl.mean_field.normalization import ObservationNormalizer

OUTPUT = Path("artifacts/evaluations/paper_causal_development_v1")


def _check_window(
    window: dict[str, Any], *, manifest_digest: str, name: str,
    trace_id: str, density: int, start: int, frames: int,
) -> None:
    identity = window.get("policy", window.get("spec", {}).get("name"))
    if (
        window["manifest_sha256"] != manifest_digest
        or identity != name
        or window["trace_id"] != trace_id
        or window["start"] != start
        or window.get("own_sequential_feedback") is not True
        or [frame["frame_index"] for frame in window["frames"]]
        != list(range(start, start + frames))
        or any(
            frame["trace_id"] != trace_id or frame["density"] != density
            for frame in window["frames"]
        )
    ):
        raise ValueError(f"development window identity/coverage invalid: {name} {trace_id} {start}")


def _cached_t3(
    root: Path, sources: tuple[Any, ...], starts: list[int], frames: int,
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    manifest_path = root / T3_OUTPUT / "manifest.json"
    result_path = root / T3_OUTPUT / "result.json"
    manifest_digest = sha256(manifest_path)
    report = json.loads(result_path.read_text())
    if (
        report["manifest_sha256"] != manifest_digest
        or report["development_only"] is not True
        or report["test_split_opened"] is not False
        or report["decision"]["verdict"] != "STOP_AFTER_T3"
        or report["window_count_per_policy"] != len(sources) * len(starts)
    ):
        raise ValueError("T3 result is not the completed frozen development pilot")
    expected_names = {
        *(f"unguided-{i:03d}" for i in range(1, 10)),
        *(f"guided-{i:03d}" for i in range(1, 10)),
        "causal", "fixed-dup4", "imitation",
    }
    if set(report["results"]) != expected_names:
        raise ValueError("T3 comparator roster changed")
    references: dict[str, dict[str, str]] = {}
    for name in sorted(expected_names):
        windows = []
        for source in sources:
            for start in starts:
                key = f"{source.trace_id}--{start}"
                path = root / T3_OUTPUT / "windows" / name / f"{key}.json"
                window = json.loads(path.read_text())
                _check_window(
                    window, manifest_digest=manifest_digest, name=name,
                    trace_id=source.trace_id, density=source.density,
                    start=start, frames=frames,
                )
                references.setdefault(key, {})[name] = window["matched_tape_fingerprint"]
                windows.append(window)
        rebuilt = aggregate(windows)
        for density, row in rebuilt.items():
            recorded = report["results"][name][str(density)]
            for key in ("conditional_miss", "rf_reservations", "mean_cost", "packets"):
                if not math.isclose(row[key], recorded[key], rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError(f"T3 cached-window aggregate mismatch: {name} d{density} {key}")
    if any(len(set(fingerprints.values())) != 1 for fingerprints in references.values()):
        raise ValueError("T3 comparator tapes do not match")
    return report, references


def preflight(root: Path = ROOT) -> dict[str, Any]:
    p1_report = audit(root)
    frozen_p1 = json.loads((root / P1_OUTPUT / "p1_audit.json").read_text())
    if p1_report != frozen_p1:
        raise ValueError("P1 audit/finalist freeze changed")
    settings, selected, _ = load_inputs(root)
    t3_manifest_path = root / T3_OUTPUT / "manifest.json"
    t3_manifest = json.loads(t3_manifest_path.read_text())
    t3_decl = t3_settings(root)
    if (
        settings["development_replicates"] != t3_decl["development_replicates"]
        or settings["development_window_starts"] != t3_decl["window_starts"]
        or settings["development_frames_per_window"] != t3_decl["frames_per_window"]
        or settings["policy_seed"] != 1001
    ):
        raise ValueError("P1 and frozen T3 development protocols differ")
    trace_root = Path(t3_manifest["trace_root"]).resolve(strict=True)
    historical_root = Path(t3_manifest["historical_root"]).resolve(strict=True)
    sources = development_sources(trace_root, historical_root, t3_decl)
    trace_hashes = {
        source.trace_id: sha256(source.path / "manifest.json") for source in sources
    }
    if trace_hashes != t3_manifest["development_trace_hashes"]:
        raise ValueError("T3 development trace provenance changed")
    t3_report, tapes = _cached_t3(
        root, sources, settings["development_window_starts"],
        settings["development_frames_per_window"],
    )
    specs = {row["name"]: row for row in candidate_specs(settings)}
    finalists = p1_report["development_finalists"]
    if len(finalists) != 5 or any(specs[name]["kind"] != "causal" for name in finalists):
        raise ValueError("P1 finalist roster changed")
    return {
        "settings": settings,
        "selected": selected,
        "sources": sources,
        "specs": [specs[name] for name in finalists],
        "t3_report": t3_report,
        "tapes": tapes,
        "manifest": {
            "schema": "hybrid-rf-vlc-rl.paper-causal-development.v1",
            "scope": "previously examined validation-000,101..103 only; no PPO training or test",
            "script_sha256": sha256(Path(__file__)),
            "p1_selection_sha256": p1_report["selection_sha256"],
            "p1_audit_sha256": sha256(root / P1_OUTPUT / "p1_audit.json"),
            "t3_manifest_sha256": sha256(t3_manifest_path),
            "t3_result_sha256": sha256(root / T3_OUTPUT / "result.json"),
            "development_trace_hashes": trace_hashes,
            "finalists": finalists,
            "test_split_opened": False,
            "ppo_training_started": False,
        },
    }


def _summary(results: dict[str, Any], budgets: list[float]) -> dict[str, Any]:
    rows = {
        name: metrics({int(density): item for density, item in values.items()})
        for name, values in results.items()
    }
    summary: dict[str, Any] = {}
    for budget in budgets:
        feasible = {
            name: value for name, value in rows.items()
            if value["worst_density_miss"] <= budget
        }
        best: dict[str, str | None] = {}
        for group, names in {
            "causal": [name for name in feasible if name.startswith("causal-") or name == "causal"],
            "unguided_ppo": [name for name in feasible if name.startswith("unguided-")],
            "guided_ppo_descriptive": [name for name in feasible if name.startswith("guided-")],
        }.items():
            best[group] = min(
                names, key=lambda name: (rows[name]["equal_density_rf"], name), default=None
            )
        baseline = best["causal"]
        unguided = best["unguided_ppo"]
        saving = None
        if baseline is not None and unguided is not None:
            saving = 1 - rows[unguided]["equal_density_rf"] / rows[baseline]["equal_density_rf"]
        summary[str(budget)] = {
            "feasible_by_group": {
                group: len(names) for group, names in {
                    "causal": [name for name in feasible if name.startswith("causal-") or name == "causal"],
                    "unguided_ppo": [name for name in feasible if name.startswith("unguided-")],
                    "guided_ppo_descriptive": [name for name in feasible if name.startswith("guided-")],
                }.items()
            },
            "lowest_rf_feasible": best,
            "unguided_rf_saving_fraction_vs_causal": saving,
            "selection_split": "previously examined validation; exploratory only",
        }
    return {"metrics": rows, "budgets": summary}


def run(root: Path = ROOT) -> None:
    checked = preflight(root)
    settings = checked["settings"]
    config = load_profile(root, profile=settings["profile"])
    if config.service.payload_bytes != 300 or config.service.deadline_s != 0.01:
        raise ValueError("P2 physical profile changed")
    normalization = ObservationNormalizer.from_config(config).freeze()
    output = root / OUTPUT
    manifest_path = output / "manifest.json"
    manifest = checked["manifest"]
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("P2 manifest drift; preserve previous windows")
    else:
        atomic_json(manifest_path, manifest)
    manifest_digest = sha256(manifest_path)
    all_results: dict[str, Any] = {}
    tape_reference = {
        key: next(iter(fingerprints.values())) for key, fingerprints in checked["tapes"].items()
    }
    for index, spec in enumerate(checked["specs"], start=1):
        name = spec["name"]
        print(f"P2 matched development {index}/{len(checked['specs'])}: {name}", flush=True)
        policy = policy_for(spec, checked["selected"], settings)
        windows = []
        for source in checked["sources"]:
            for start in settings["development_window_starts"]:
                key = f"{source.trace_id}--{start}"
                destination = output / "windows" / name / f"{key}.json"
                if destination.exists():
                    window = json.loads(destination.read_text())
                else:
                    observer = ScreenObserver()
                    rollout = run_policy_rollout_with_state(
                        config, source, policy=policy, start_frame_index=start,
                        max_frames=settings["development_frames_per_window"],
                        policy_seed=settings["policy_seed"],
                        normalization_state=normalization, frame_observer=observer,
                    )
                    if (
                        rollout.normalization_state != normalization
                        or len(observer.frames) != settings["development_frames_per_window"]
                        or not math.isclose(
                            math.fsum(frame["risk_sum"] for frame in observer.frames),
                            rollout.report.conditional_risk_sum,
                            rel_tol=1e-12, abs_tol=1e-12,
                        )
                    ):
                        raise ValueError("P2 rollout normalization/risk/coverage mismatch")
                    window = {
                        "manifest_sha256": manifest_digest,
                        "policy": name,
                        "trace_id": source.trace_id,
                        "start": start,
                        "frames": observer.frames,
                        "matched_tape_fingerprint": rollout.report.matched_tape_fingerprint,
                        "own_sequential_feedback": True,
                    }
                    atomic_json(destination, window)
                _check_window(
                    window, manifest_digest=manifest_digest, name=name,
                    trace_id=source.trace_id, density=source.density,
                    start=start, frames=settings["development_frames_per_window"],
                )
                if window["matched_tape_fingerprint"] != tape_reference[key]:
                    raise ValueError(f"P2 causal/T3 PPO matched-tape mismatch: {key}")
                windows.append(window)
        all_results[name] = aggregate(windows)
        atomic_json(output / "progress.json", {
            "completed_finalists": list(all_results),
            "total_finalists": len(checked["specs"]),
            "test_split_opened": False,
            "ppo_training_started": False,
        })
    combined = {
        **checked["t3_report"]["results"],
        **all_results,
    }
    conclusion = _summary(combined, settings["budget_points"])
    atomic_json(output / "result.json", {
        "schema": manifest["schema"],
        "manifest_sha256": manifest_digest,
        "causal_finalist_results": all_results,
        "t3_comparator_result_sha256": manifest["t3_result_sha256"],
        "analysis": conclusion,
        "development_only": True,
        "test_split_opened": False,
        "ppo_training_started": False,
        "uncertainty_caveat": "Four previously examined traces per density; no independent confirmation or rare-event certification.",
    })
    print(f"P2 development result: {output / 'result.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-development", action="store_true", help="run the five causal rollouts")
    args = parser.parse_args()
    torch.set_num_threads(1)
    checked = preflight()
    print({
        "finalists": checked["manifest"]["finalists"],
        "matched_development_traces": len(checked["sources"]),
        "windows_per_finalist": len(checked["tapes"]),
        "cached_t3_comparators": len(checked["t3_report"]["results"]),
        "test_split_opened": False,
        "ppo_training_started": False,
    }, flush=True)
    if args.run_development:
        run()


if __name__ == "__main__":
    main()
