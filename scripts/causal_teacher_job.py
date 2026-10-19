#!/usr/bin/env python3
"""Detached bounded-pilot runner with local hourly status records."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from run_causal_teacher_pilot import EVIDENCE, input_manifest, status


def write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def checked_smoke(root: Path, trace_root: Path) -> dict[str, Any]:
    path = root / EVIDENCE / "smoke.json"
    if not path.is_file():
        raise ValueError("the two smoke checks have not completed")
    smoke: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if smoke.get("inputs") != input_manifest(root, trace_root):
        raise ValueError("source, configuration or training-trace provenance changed since smoke")
    if set(smoke.get("smoke", {})) != {"guided", "unguided"}:
        raise ValueError("both guided and unguided smoke checks are required")
    return smoke


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("launch", "supervise", "status"))
    parser.add_argument("--trace-root", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    destination = root / "artifacts/logs/causal-teacher-pilot-job"
    if args.command == "status":
        state_path = destination / "state.json"
        state_data = json.loads(state_path.read_text()) if state_path.exists() else {}
        state_data["runs"] = status(root)
        print(json.dumps(state_data, indent=2, sort_keys=True), flush=True)
        return
    if args.trace_root is None:
        parser.error("launch/supervise requires --trace-root")
    trace_root = args.trace_root.expanduser().resolve(strict=True)
    checked_smoke(root, trace_root)
    if args.command == "launch":
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.mkdir(exist_ok=False)
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(root / "src")
        environment["OMP_NUM_THREADS"] = "1"
        environment["OPENBLAS_NUM_THREADS"] = "1"
        environment["VECLIB_MAXIMUM_THREADS"] = "1"
        with (destination / "supervisor.log").open("x", encoding="utf-8") as log:
            child = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "supervise", "--trace-root", str(trace_root)],
                cwd=root, env=environment, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
        print(json.dumps({"supervisor_pid": child.pid, "directory": str(destination)}), flush=True)
        return
    command = [
        sys.executable, str(root / "scripts/run_causal_teacher_pilot.py"), "pilot",
        "--project-root", str(root), "--trace-root", str(trace_root),
    ]
    if sys.platform == "darwin" and Path("/usr/bin/caffeinate").exists():
        command = ["/usr/bin/caffeinate", "-i", *command]
    with (destination / "pipeline.log").open("x", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, cwd=root, stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT,
        )
        state: dict[str, Any] = {
            "supervisor_pid": os.getpid(), "process_pid": process.pid,
            "started_unix": time.time(), "interval_seconds": 3600,
            "running": True, "command": command,
            "log": str(destination / "pipeline.log"),
        }
        write_json(destination / "state.json", state)
        while True:
            try:
                exit_code = process.wait(timeout=3600)
                break
            except subprocess.TimeoutExpired:
                snapshot = {"checked_unix": time.time(), "runs": status(root)}
                with (destination / "hourly-status.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(snapshot, sort_keys=True) + "\n")
                print(json.dumps(snapshot, sort_keys=True), flush=True)
        state.update({"running": False, "finished_unix": time.time(), "exit_code": exit_code})
        write_json(destination / "state.json", state)
        print(json.dumps(state, sort_keys=True), flush=True)
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
