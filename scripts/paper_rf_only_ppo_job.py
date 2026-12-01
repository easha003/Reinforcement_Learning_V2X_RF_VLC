#!/usr/bin/env python3
"""Run the RF-only PPO campaign detached: smoke -> two parallel lanes -> analysis.

The runs are dealt round-robin (ordered by seed, then lambda) to two lanes. Each
lane trains its runs and then evaluates them on development traces.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from run_paper_rf_only_ppo import DEVELOPMENT, EVIDENCE, LAMBDAS, RUNS, SEEDS, run_root, status

JOB_DIR = Path("artifacts/logs/paper-rf-only-ppo-job")
ARCHIVE = Path("artifacts/logs/archive")
WATCH = Path("artifacts/logs/paper-final-watch/rf-analyze")
# A nondeterministic recheck failure seen once (2026-10-26 19:31); retried once from scratch.
TRANSIENT = "ConstraintDiagnosticsError: diagnostic actor no longer matches the rollout policy"
MAX_ATTEMPTS = 2
ORDER = tuple(f"lambda{penalty}-seed{seed}" for seed in SEEDS for penalty in LAMBDAS)
LANES = {"a": ORDER[0::2], "b": ORDER[1::2]}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def base_command(root: Path) -> list[str]:
    return [sys.executable, str(root / "scripts/run_paper_rf_only_ppo.py")]


def lane_stages(root: Path, trace_root: Path, lane: str) -> list[tuple[str, list[str], Path]]:
    base = base_command(root)
    runs = LANES[lane]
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


def run_lane(root: Path, trace_root: Path, destination: Path, lane: str) -> None:
    path = destination / f"lane-{lane}.json"
    state: dict[str, Any] = {"lane_pid": os.getpid(), "started_unix": time.time(),
                             "running": True, "completed": [], "current": None}
    write_json(path, state)
    for name, command, marker in lane_stages(root, trace_root, lane):
        if marker.exists():
            state["completed"].append(f"{name} (already complete)")
            continue
        for attempt in range(1, MAX_ATTEMPTS + 1):
            state.update({"current": name, "stage_started_unix": time.time(), "attempt": attempt})
            write_json(path, state)
            exit_code = run_stage(root, destination, name, command)
            if exit_code == 0:
                break
            log = (destination / f"{name}.log").read_text(encoding="utf-8")
            if attempt < MAX_ATTEMPTS and TRANSIENT in log.rsplit("Traceback", 1)[-1]:
                stamp = time.strftime("%Y%m%d-%H%M%S")
                target = root / ARCHIVE / f"failed-{stamp}-{name}"
                target.mkdir(parents=True)
                shutil.copy(destination / f"{name}.log", target / f"{name}.log")
                if name.startswith("train-"):
                    shutil.move(str(run_root(root, name.removeprefix("train-"))), str(target))
                state.setdefault("retries", []).append({"stage": name, "archived": str(target)})
                continue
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
        lane: subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "lane", "--lane", lane,
             "--trace-root", str(trace_root)],
            cwd=root, stdin=subprocess.DEVNULL,
            stdout=(destination / f"lane-{lane}.log").open("a", encoding="utf-8"),
            stderr=subprocess.STDOUT,
        )
        for lane in LANES
    }
    state["lane_pids"] = {lane: process.pid for lane, process in lanes.items()}
    write_json(destination / "state.json", state)
    codes = {lane: process.wait() for lane, process in lanes.items()}
    failed = [lane for lane, code in codes.items() if code != 0]
    if failed:
        fail(f"lane-{failed[0]}", codes[failed[0]])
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


def finish(root: Path, destination: Path) -> None:
    """Wait until every lane reports success, then run the development analysis once."""

    watch = root / WATCH
    watch.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {"pid": os.getpid(), "running": True, "completed": [],
                             "started_unix": time.time()}
    write_json(watch / "state.json", state)
    while True:
        lanes = [destination / f"lane-{lane}.json" for lane in LANES]
        done = [json.loads(p.read_text(encoding="utf-8")) for p in lanes if p.exists()]
        if len(done) == len(LANES) and all(
            not d.get("running") and d.get("exit_code") == 0 for d in done
        ):
            break
        time.sleep(300)
    exit_code = run_stage(root, destination, "analyze", [*base_command(root), "analyze"])
    if exit_code != 0:
        state.update({"running": False, "failed": "analyze", "exit_code": exit_code})
        write_json(watch / "state.json", state)
        raise SystemExit(exit_code)
    state.update({"running": False, "completed": ["analyze"], "exit_code": 0,
                  "finished_unix": time.time()})
    write_json(watch / "state.json", state)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("launch", "supervise", "lane", "finish", "status"))
    parser.add_argument("--trace-root", type=Path)
    parser.add_argument("--lane", choices=tuple(LANES))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    destination = root / JOB_DIR
    if args.command == "status":
        state: dict[str, Any] = {}
        if (destination / "state.json").exists():
            state = json.loads((destination / "state.json").read_text(encoding="utf-8"))
        for lane in LANES:
            path = destination / f"lane-{lane}.json"
            if path.exists():
                state[f"lane-{lane}"] = json.loads(path.read_text(encoding="utf-8"))
        state["runs"] = status(root)
        print(json.dumps(state, indent=2, sort_keys=True), flush=True)
        return
    if args.command == "finish":
        finish(root, destination)
        return
    if args.trace_root is None:
        parser.error("launch/supervise/lane requires --trace-root")
    trace_root = args.trace_root.expanduser().resolve(strict=True)
    if args.command == "lane":
        if args.lane is None:
            parser.error("lane requires --lane")
        run_lane(root, trace_root, destination, args.lane)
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
