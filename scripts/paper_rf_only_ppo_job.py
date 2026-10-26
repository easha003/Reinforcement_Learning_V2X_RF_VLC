#!/usr/bin/env python3
"""Run the RF-only PPO campaign detached: smoke -> two parallel lambda lanes -> analysis.

Each lane trains its three seeds and then evaluates them on development traces.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from run_paper_rf_only_ppo import DEVELOPMENT, EVIDENCE, LAMBDAS, RUNS, SEEDS, status

JOB_DIR = Path("artifacts/logs/paper-rf-only-ppo-job")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def base_command(root: Path) -> list[str]:
    return [sys.executable, str(root / "scripts/run_paper_rf_only_ppo.py")]


def lane_stages(root: Path, trace_root: Path, penalty: int) -> list[tuple[str, list[str], Path]]:
    base = base_command(root)
    runs = [f"lambda{penalty}-seed{seed}" for seed in SEEDS]
    if any(run not in RUNS for run in runs):
        raise ValueError("lane runs are not declared")
    plan = [(f"train-{run}", [*base, "train", "--trace-root", str(trace_root), "--run", run],
             root / EVIDENCE / f"train-{run}.json") for run in runs]
    plan += [(f"development-{run}", [*base, "evaluate", "--run", run],
              root / DEVELOPMENT / f"result-{run}.json") for run in runs]
    return plan


def run_stage(root: Path, destination: Path, name: str, command: list[str]) -> int:
    if sys.platform == "darwin" and Path("/usr/bin/caffeinate").exists():
        command = ["/usr/bin/caffeinate", "-i", *command]
    with (destination / f"{name}.log").open("a", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT)
        return process.wait()


def run_lane(root: Path, trace_root: Path, destination: Path, penalty: int) -> None:
    path = destination / f"lane-lambda{penalty}.json"
    state: dict[str, Any] = {"lane_pid": os.getpid(), "started_unix": time.time(),
                             "running": True, "completed": [], "current": None}
    write_json(path, state)
    for name, command, marker in lane_stages(root, trace_root, penalty):
        if marker.exists():
            state["completed"].append(f"{name} (already complete)")
            continue
        state.update({"current": name, "stage_started_unix": time.time()})
        write_json(path, state)
        exit_code = run_stage(root, destination, name, command)
        if exit_code != 0:
            state.update({"running": False, "failed": name, "exit_code": exit_code,
                          "finished_unix": time.time()})
            write_json(path, state)
            raise SystemExit(exit_code)
        state["completed"].append(name)
        state["current"] = None
        write_json(path, state)
    state.update({"running": False, "exit_code": 0, "finished_unix": time.time()})
    write_json(path, state)


def supervise(root: Path, trace_root: Path, destination: Path) -> None:
    state: dict[str, Any] = {"supervisor_pid": os.getpid(), "started_unix": time.time(),
                             "running": True, "completed": [], "current": None}
    write_json(destination / "state.json", state)

    def fail(name: str, exit_code: int) -> None:
        state.update({"running": False, "failed": name, "exit_code": exit_code,
                      "finished_unix": time.time()})
        write_json(destination / "state.json", state)
        raise SystemExit(exit_code)

    if not (root / EVIDENCE / "smoke.json").exists():
        state["current"] = "smoke"
        write_json(destination / "state.json", state)
        command = [*base_command(root), "smoke", "--trace-root", str(trace_root)]
        exit_code = run_stage(root, destination, "smoke", command)
        if exit_code != 0:
            fail("smoke", exit_code)
    state["completed"].append("smoke")
    state["current"] = "lanes"
    write_json(destination / "state.json", state)
    lanes = {
        penalty: subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "lane", "--lambda", str(penalty),
             "--trace-root", str(trace_root)],
            cwd=root, stdin=subprocess.DEVNULL,
            stdout=(destination / f"lane-lambda{penalty}.log").open("a", encoding="utf-8"),
            stderr=subprocess.STDOUT,
        )
        for penalty in LAMBDAS
    }
    state["lane_pids"] = {str(penalty): process.pid for penalty, process in lanes.items()}
    write_json(destination / "state.json", state)
    codes = {penalty: process.wait() for penalty, process in lanes.items()}
    failed = [penalty for penalty, code in codes.items() if code != 0]
    if failed:
        fail(f"lane-lambda{failed[0]}", codes[failed[0]])
    state["completed"].append("lanes")
    state["current"] = "analyze"
    write_json(destination / "state.json", state)
    exit_code = run_stage(root, destination, "analyze", [*base_command(root), "analyze"])
    if exit_code != 0:
        fail("analyze", exit_code)
    state["completed"].append("analyze")
    state.update({"current": None, "running": False, "exit_code": 0,
                  "finished_unix": time.time()})
    write_json(destination / "state.json", state)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("launch", "supervise", "lane", "status"))
    parser.add_argument("--trace-root", type=Path)
    parser.add_argument("--lambda", dest="penalty", type=int, choices=LAMBDAS)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    destination = root / JOB_DIR
    if args.command == "status":
        state: dict[str, Any] = {}
        if (destination / "state.json").exists():
            state = json.loads((destination / "state.json").read_text(encoding="utf-8"))
        for penalty in LAMBDAS:
            lane = destination / f"lane-lambda{penalty}.json"
            if lane.exists():
                state[f"lane-lambda{penalty}"] = json.loads(lane.read_text(encoding="utf-8"))
        state["runs"] = status(root)
        print(json.dumps(state, indent=2, sort_keys=True), flush=True)
        return
    if args.trace_root is None:
        parser.error("launch/supervise/lane requires --trace-root")
    trace_root = args.trace_root.expanduser().resolve(strict=True)
    if args.command == "lane":
        if args.penalty is None:
            parser.error("lane requires --lambda")
        run_lane(root, trace_root, destination, args.penalty)
        return
    if args.command == "launch":
        destination.mkdir(parents=True, exist_ok=False)
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(root / "src") + os.pathsep + str(root / "scripts")
        for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            environment[variable] = "1"
        with (destination / "supervisor.log").open("x", encoding="utf-8") as log:
            child = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "supervise",
                 "--trace-root", str(trace_root)],
                cwd=root, env=environment, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
        print(json.dumps({"supervisor_pid": child.pid, "directory": str(destination)}), flush=True)
        return
    supervise(root, trace_root, destination)


if __name__ == "__main__":
    main()
