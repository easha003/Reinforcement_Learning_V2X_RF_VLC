#!/usr/bin/env python3
"""Start development-only evaluation after all paper PPO seeds finish."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from run_paper_three_arm_training import ARMS, declaration

JOB_DIR = Path("artifacts/logs/paper-three-arm-development-job")
TRAINING_STATE = Path("artifacts/logs/paper-three-arm-job/state.json")
INTERVAL_SECONDS = 3600


def write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def training_complete(root: Path) -> bool:
    path = root / TRAINING_STATE
    if not path.is_file():
        raise ValueError("paper PPO supervisor state is missing")
    state: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if state.get("running") is True:
        return False
    expected = {
        f"{arm}-seed{seed}"
        for seed in declaration(root)["policy_seeds"] for arm in ARMS
    }
    if state.get("exit_code") != 0 or set(state.get("completed", ())) != expected:
        raise ValueError("paper PPO campaign stopped before all arms completed")
    return True


def supervise(root: Path, destination: Path) -> None:
    state: dict[str, Any] = {
        "supervisor_pid": os.getpid(), "started_unix": time.time(),
        "interval_seconds": INTERVAL_SECONDS, "running": True,
        "phase": "waiting_for_training",
    }
    write_json(destination / "state.json", state)
    while not training_complete(root):
        time.sleep(INTERVAL_SECONDS)
    state["phase"] = "development_evaluation"
    command = [
        sys.executable, str(root / "scripts/run_paper_three_arm_development.py"),
        "--project-root", str(root),
    ]
    if sys.platform == "darwin" and Path("/usr/bin/caffeinate").exists():
        command = ["/usr/bin/caffeinate", "-i", *command]
    with (destination / "evaluation.log").open("x", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, cwd=root, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT,
        )
        state["process_pid"] = process.pid
        state["command"] = command
        write_json(destination / "state.json", state)
        while True:
            try:
                exit_code = process.wait(timeout=INTERVAL_SECONDS)
                break
            except subprocess.TimeoutExpired:
                progress_path = root / "artifacts/evaluations/paper_three_arm_development_v1/progress.json"
                progress = (
                    json.loads(progress_path.read_text(encoding="utf-8"))
                    if progress_path.is_file() else {}
                )
                snapshot = {"checked_unix": time.time(), "progress": progress}
                with (destination / "hourly-status.jsonl").open(
                    "a", encoding="utf-8"
                ) as stream:
                    stream.write(json.dumps(snapshot, sort_keys=True) + "\n")
    state.update({
        "running": False, "finished_unix": time.time(),
        "exit_code": exit_code,
        "phase": "completed" if exit_code == 0 else "failed",
    })
    write_json(destination / "state.json", state)
    raise SystemExit(exit_code)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("launch", "supervise", "status"))
    parser.add_argument("--job-dir", type=Path, default=JOB_DIR)
    args = parser.parse_args()
    if args.job_dir.is_absolute() or args.job_dir.parent != JOB_DIR.parent:
        raise ValueError("development job directory must be under artifacts/logs")
    root = Path(__file__).resolve().parents[1]
    destination = root / args.job_dir
    if args.command == "status":
        path = destination / "state.json"
        state = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        print(json.dumps(state, indent=2, sort_keys=True), flush=True)
        return
    if args.command == "launch":
        if not (root / TRAINING_STATE).is_file():
            raise ValueError("paper PPO campaign has not been launched")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.mkdir(exist_ok=False)
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(root / "src") + os.pathsep + str(root / "scripts")
        environment["OMP_NUM_THREADS"] = "1"
        environment["OPENBLAS_NUM_THREADS"] = "1"
        environment["VECLIB_MAXIMUM_THREADS"] = "1"
        with (destination / "supervisor.log").open("x", encoding="utf-8") as log:
            child = subprocess.Popen(
                [
                    sys.executable, str(Path(__file__).resolve()), "supervise",
                    "--job-dir", str(args.job_dir),
                ],
                cwd=root, env=environment, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
        print(json.dumps({"supervisor_pid": child.pid, "directory": str(destination)}), flush=True)
        return
    supervise(root, destination)


if __name__ == "__main__":
    main()
