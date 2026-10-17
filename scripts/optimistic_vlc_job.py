#!/usr/bin/env python3
"""Detached CPU-job supervisor and terminal status for optimistic VLC PPO.

The supervisor reads progress hourly, not every few seconds. The status command
is an explicit on-demand read. Both fail/exit records and logs remain local.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def status(root: Path) -> dict:
    state_path = root / "artifacts/logs/optimistic-vlc-job/state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    run = root / "artifacts/logs/optimistic-vlc-ppo-full-seed1001"
    reports = sorted((run / "iterations").glob("iteration-*.json"))
    if reports:
        latest = json.loads(reports[-1].read_text())
        transitions = latest["cumulative_counters"]["environment_transitions"]
        state.update({"phase": "full", "iteration": latest["iteration"],
                      "transitions": transitions, "target": 10_000_000,
                      "percentage": 100 * transitions / 10_000_000,
                      "curriculum": latest["curriculum"],
                      "miss_by_density": {str(d["density_veh_per_lane_km"]): d["conditional_miss_estimate"]
                                          for d in latest["training_iteration"]["densities"]},
                      "entropy": latest["training_iteration"]["ppo"]["entropy"],
                      "checkpoint": latest["checkpoint"]["path"]})
    elif run.exists():
        state["phase"] = "full-first-iteration"
    elif (root / "artifacts/evaluations/optimistic_vlc_ppo/smoke.json").exists():
        state["phase"] = "smoke-passed"
    elif (root / "artifacts/evaluations/optimistic_vlc_ppo/preflight.json").exists():
        state["phase"] = "smoke"
    else:
        state["phase"] = "preparation"
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("launch", "supervise", "status"))
    parser.add_argument("--trace-root", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    destination = root / "artifacts/logs/optimistic-vlc-job"
    if args.command == "status":
        print(json.dumps(status(root), indent=2, sort_keys=True))
        return
    if args.trace_root is None:
        parser.error("launch/supervise requires --trace-root")
    trace_root = args.trace_root.expanduser().resolve(strict=True)
    if args.command == "launch":
        destination.mkdir(parents=True, exist_ok=False)
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(root / "src")
        # Prevent library thread oversubscription on the CPU-bound simulator.
        environment.setdefault("OMP_NUM_THREADS", "1")
        environment.setdefault("OPENBLAS_NUM_THREADS", "1")
        environment.setdefault("VECLIB_MAXIMUM_THREADS", "1")
        with (destination / "supervisor.log").open("x") as log:
            child = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "supervise", "--trace-root", str(trace_root)],
                cwd=root, env=environment, stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True)
        print(json.dumps({"supervisor_pid": child.pid, "directory": str(destination)}))
        return
    command = [sys.executable, str(root / "scripts/run_optimistic_vlc_ppo.py"), "pipeline",
               "--project-root", str(root), "--trace-root", str(trace_root)]
    if sys.platform == "darwin" and Path("/usr/bin/caffeinate").exists():
        command = ["/usr/bin/caffeinate", "-i", *command]
    with (destination / "pipeline.log").open("x") as log:
        process = subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT)
        state = {"supervisor_pid": os.getpid(), "process_pid": process.pid,
                 "started_unix": time.time(), "interval_seconds": 3600, "running": True,
                 "command": command, "log": str(destination / "pipeline.log")}
        write_json(destination / "state.json", state)
        while True:
            try:
                code = process.wait(timeout=3600)
                break
            except subprocess.TimeoutExpired:
                snapshot = {"checked_unix": time.time(), **status(root)}
                with (destination / "hourly-status.jsonl").open("a") as stream:
                    stream.write(json.dumps(snapshot, sort_keys=True) + "\n")
                print(json.dumps(snapshot, sort_keys=True), flush=True)
        state.update({"running": False, "finished_unix": time.time(), "exit_code": code})
        write_json(destination / "state.json", state)
        print(json.dumps(state, sort_keys=True), flush=True)
        raise SystemExit(code)


if __name__ == "__main__":
    main()
