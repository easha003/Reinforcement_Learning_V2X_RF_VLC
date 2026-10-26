#!/usr/bin/env python3
"""Generate the fresh, never-examined test mobility for the final paper comparison.

Mobility only: no policy is evaluated and no outcome is computed. The trace IDs
synthetic-d{10,20,30}-test-201..212 have never been used. Each mobility seed is
derived from its trace ID and checked against the seed of every existing train,
development and test trace before anything is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from hybrid_v2x_rl.agents.optimistic_vlc_ppo import load_profile
from hybrid_v2x_rl.config.hashing import scope_hash
from hybrid_v2x_rl.core.randomness import derive_seed
from hybrid_v2x_rl.mobility.pipeline import GridTracePipeline, TraceCampaignPlan

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("artifacts/evaluations/paper_final_test_v1/fresh")
STATE = Path("artifacts/logs/paper-final-test-traces/state.json")
DENSITIES = (10, 20, 30)
REPLICATES = tuple(range(201, 213))
CODE_VERSION = "paper-final-test-v1"
MIN_FREE_BYTES = 10 * 1024**3
# Every directory that holds a trace used anywhere so far (train, development, test).
EXISTING_TRACE_ROOTS = (
    Path("/Users/eashraque/Documents/RL_Hybrid/Hybrid_RF_VLC_RL/artifacts/traces"),
    Path("/Users/eashraque/Documents/RL_Hybrid/CMDP_PPO/vlc-diversity-frontier-worktree"
         "/artifacts/evaluations/causal_reliability_gate/fresh/traces"),
    Path("/Users/eashraque/Documents/RL_Hybrid/CMDP_PPO/causal-teacher-ppo-worktree"
         "/artifacts/evaluations/paper_three_arm_independent_v1/fresh/traces"),
)


def trace_ids() -> tuple[str, ...]:
    return tuple(f"synthetic-d{density}-test-{replicate:03d}"
                 for replicate in REPLICATES for density in DENSITIES)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def existing_seeds() -> dict[int, str]:
    seeds: dict[int, str] = {}
    for trace_root in EXISTING_TRACE_ROOTS:
        for manifest in sorted(trace_root.resolve(strict=True).glob("*/manifest.json")):
            data = json.loads(manifest.read_text(encoding="utf-8"))
            seeds[int(data["random_seeds"]["mobility"])] = data["artifact_id"]
    return seeds


def write_state(root: Path, payload: dict[str, Any]) -> None:
    path = root / STATE
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def generate(root: Path = ROOT) -> dict[str, Any]:
    base = load_profile(root, profile="primary-serial-v1")
    ids = trace_ids()
    splits = base.environment.splits.model_copy(update={"test": ids})
    config = base.model_copy(
        update={"environment": base.environment.model_copy(update={"splits": splits})}
    )
    mobility_scope = scope_hash(base, "mobility_trace")
    if scope_hash(config, "mobility_trace") != mobility_scope:
        raise ValueError("extending the test roster changed the mobility physics")
    used = existing_seeds()
    planned = {
        trace_id: derive_seed(base.training.root_seed, "mobility", trace_id=trace_id) % (2**63)
        for trace_id in ids
    }
    clashes = {trace_id: used[seed] for trace_id, seed in planned.items() if seed in used}
    if clashes or len(set(planned.values())) != len(planned):
        raise ValueError(f"fresh test mobility seeds are not new: {clashes}")
    generator = GridTracePipeline(
        config, TraceCampaignPlan(root / OUTPUT, code_version=CODE_VERSION,
                                  validation_sample_period_s=1.0),
    )
    traces = root / OUTPUT / "traces"
    state: dict[str, Any] = {"pid": os.getpid(), "running": True, "started_unix": time.time(),
                             "total": len(ids), "generated": [], "current": None}
    write_state(root, state)
    try:
        for trace_id in ids:
            path = traces / trace_id
            if (path / "manifest.json").exists():
                state["generated"].append(trace_id)
                continue
            if path.exists():
                raise ValueError(f"partial fresh trace exists, inspect before rerunning: {path}")
            if shutil.disk_usage(root).free < MIN_FREE_BYTES:
                raise ValueError("fewer than 10 GiB free before fresh test mobility generation")
            state.update({"current": trace_id, "current_started_unix": time.time()})
            write_state(root, state)
            density = int(trace_id.split("-")[1][1:])
            replicate = int(trace_id.rsplit("-", 1)[1])
            result = generator.run_density(density, split="test", replicate=replicate)
            if not result.passed:
                raise ValueError(f"fresh test mobility validation failed: {trace_id}")
            manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
            if int(manifest["random_seeds"]["mobility"]) != planned[trace_id]:
                raise ValueError(f"fresh trace seed differs from the plan: {trace_id}")
            state["generated"].append(trace_id)
            state["current"] = None
            write_state(root, state)
            print(f"generated mobility only: {trace_id}", flush=True)
    except Exception as error:
        state.update({"running": False, "failed": state.get("current"), "error": repr(error),
                      "finished_unix": time.time()})
        write_state(root, state)
        raise
    record = {
        "schema": "hybrid-rf-vlc-rl.paper-final-test-traces.v1",
        "code_version": CODE_VERSION,
        "mobility_replay_scope_sha256": mobility_scope,
        "traces": {
            trace_id: {"manifest_sha256": sha256(traces / trace_id / "manifest.json"),
                       "mobility_seed": planned[trace_id]}
            for trace_id in ids
        },
        "checked_against_existing_traces": len(used),
        "outcomes_opened": False,
    }
    (root / OUTPUT / "traces_manifest.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    state.update({"running": False, "exit_code": 0, "finished_unix": time.time()})
    write_state(root, state)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "generate"))
    args = parser.parse_args()
    if args.command == "plan":
        base = load_profile(ROOT, profile="primary-serial-v1")
        used = existing_seeds()
        seeds = {trace_id: derive_seed(base.training.root_seed, "mobility", trace_id=trace_id)
                 % (2**63) for trace_id in trace_ids()}
        print(json.dumps({"traces": len(seeds), "existing_traces_checked": len(used),
                          "clashes": [t for t, s in seeds.items() if s in used],
                          "free_gib": round(shutil.disk_usage(ROOT).free / 1024**3, 1)}),
              flush=True)
        return
    print(json.dumps({"generated": len(generate()["traces"])}), flush=True)


if __name__ == "__main__":
    main()
