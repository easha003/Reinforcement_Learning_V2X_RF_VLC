#!/usr/bin/env python3
"""Run the frozen paper PPO seed pairs with hourly local status records."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from run_paper_three_arm_training import (
    ARMS,
    EVIDENCE,
    declaration,
    input_manifest,
    status,
)

JOB_DIR = Path("artifacts/logs/paper-three-arm-job")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def checked_smoke(root: Path, trace_root: Path) -> dict[str, Any]:
    path = root / EVIDENCE / "smoke.json"
    if not path.is_file():
        raise ValueError("both paper smoke checks must complete before campaign launch")
    smoke: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if smoke.get("inputs") != input_manifest(root, trace_root):
        raise ValueError("paper source, configuration or training traces changed since smoke")
    if set(smoke.get("smoke", {})) != set(ARMS):
        raise ValueError("both guided and unguided smoke checks are required")
    return smoke


def run_campaign(root: Path, trace_root: Path, destination: Path) -> None:
    checked_smoke(root, trace_root)
    settings = declaration(root)
    interval = settings["monitor_interval_s"]
    state: dict[str, Any] = {
        "supervisor_pid": os.getpid(),
        "started_unix": time.time(),
        "interval_seconds": interval,
        "running": True,
        "completed": [],
        "current": None,
    }
    write_json(destination / "state.json", state)
    for seed in settings["policy_seeds"]:
        for arm in ARMS:
            checked_smoke(root, trace_root)
            name = f"{arm}-seed{seed}"
            command = [
                sys.executable, str(root / "scripts/run_paper_three_arm_training.py"),
                "train", "--project-root", str(root),
                "--trace-root", str(trace_root), "--arm", arm, "--seed", str(seed),
            ]
            if sys.platform == "darwin" and Path("/usr/bin/caffeinate").exists():
                command = ["/usr/bin/caffeinate", "-i", *command]
            with (destination / f"{name}.log").open("x", encoding="utf-8") as log:
                process = subprocess.Popen(
                    command, cwd=root, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT,
                )
                state["current"] = name
                state["process_pid"] = process.pid
                state["command"] = command
                state["log"] = str(destination / f"{name}.log")
                write_json(destination / "state.json", state)
                while True:
                    try:
                        exit_code = process.wait(timeout=interval)
                        break
                    except subprocess.TimeoutExpired:
                        snapshot = {"checked_unix": time.time(), "runs": status(root)}
                        with (destination / "hourly-status.jsonl").open(
                            "a", encoding="utf-8"
                        ) as stream:
                            stream.write(json.dumps(snapshot, sort_keys=True) + "\n")
                        print(json.dumps(snapshot, sort_keys=True), flush=True)
            if exit_code != 0:
                state.update({
                    "running": False, "failed": name,
                    "exit_code": exit_code, "finished_unix": time.time(),
                })
                write_json(destination / "state.json", state)
                raise SystemExit(exit_code)
            state["completed"].append(name)
            state["current"] = None
            state["process_pid"] = None
            write_json(destination / "state.json", state)
    state.update({"running": False, "finished_unix": time.time(), "exit_code": 0})
    write_json(destination / "state.json", state)
    print(json.dumps(state, sort_keys=True), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("launch", "supervise", "status"))
    parser.add_argument("--trace-root", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    destination = root / JOB_DIR
    if args.command == "status":
        state_path = destination / "state.json"
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
        state["runs"] = status(root)
        print(json.dumps(state, indent=2, sort_keys=True), flush=True)
        return
    if args.trace_root is None:
        parser.error("launch/supervise requires --trace-root")
    trace_root = args.trace_root.expanduser().resolve(strict=True)
    checked_smoke(root, trace_root)
    if args.command == "launch":
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.mkdir(exist_ok=False)
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(root / "src") + os.pathsep + str(root / "scripts")
        environment["OMP_NUM_THREADS"] = "1"
        environment["OPENBLAS_NUM_THREADS"] = "1"
        environment["VECLIB_MAXIMUM_THREADS"] = "1"
        with (destination / "supervisor.log").open("x", encoding="utf-8") as log:
            child = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "supervise",
                 "--trace-root", str(trace_root)],
                cwd=root, env=environment, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
        print(json.dumps({"supervisor_pid": child.pid, "directory": str(destination)}), flush=True)
        return
    run_campaign(root, trace_root, destination)


if __name__ == "__main__":
    main()
