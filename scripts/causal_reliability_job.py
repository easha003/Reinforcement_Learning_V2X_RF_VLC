#!/usr/bin/env python3
"""Detached causal-study launcher; hourly status, no PPO launch capability."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def read_status(root: Path) -> dict:
    directory = root / "artifacts/logs/causal-reliability-job"
    path = root / "artifacts/evaluations/causal_reliability_gate/progress.json"
    state = json.loads((directory / "state.json").read_text()) if (directory / "state.json").exists() else {}
    state["progress"] = json.loads(path.read_text()) if path.exists() else {}
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("launch", "supervise", "status"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    directory = root / "artifacts/logs/causal-reliability-job"
    if args.command == "status":
        print(json.dumps(read_status(root), indent=2, sort_keys=True))
        return
    if args.command == "launch":
        directory.mkdir(parents=True, exist_ok=False)
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(root / "src")
        for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            environment[variable] = "1"
        with (directory / "supervisor.log").open("x") as log:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "supervise"],
                cwd=root, env=environment, stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True)
        print(json.dumps({"supervisor_pid": child.pid, "directory": str(directory)}))
        return
    command = [sys.executable, str(root / "scripts/run_causal_reliability_gate.py")]
    if sys.platform == "darwin" and Path("/usr/bin/caffeinate").exists():
        command = ["/usr/bin/caffeinate", "-i", *command]
    with (directory / "pipeline.log").open("x") as log:
        process = subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        state = {"supervisor_pid": os.getpid(), "process_pid": process.pid, "command": command,
                 "running": True, "started_unix": time.time(), "monitor_interval_s": 3600,
                 "automatic_ppo_authorized": False, "log": str(directory / "pipeline.log")}
        write_json(directory / "state.json", state)
        while True:
            try:
                code = process.wait(timeout=3600)
                break
            except subprocess.TimeoutExpired:
                snapshot = {"checked_unix": time.time(), **read_status(root)}
                with (directory / "hourly-status.jsonl").open("a") as stream:
                    stream.write(json.dumps(snapshot, sort_keys=True) + "\n")
                print(json.dumps(snapshot, sort_keys=True), flush=True)
        state.update(running=False, exit_code=code, finished_unix=time.time())
        write_json(directory / "state.json", state)
        print(json.dumps(read_status(root), sort_keys=True), flush=True)
        raise SystemExit(code)


if __name__ == "__main__":
    main()
