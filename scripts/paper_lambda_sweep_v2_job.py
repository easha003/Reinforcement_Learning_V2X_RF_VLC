#!/usr/bin/env python3
"""Run lambda sweep v2 detached: smoke -> train -> development -> test -> analysis."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from run_paper_lambda_sweep_v2 import DEVELOPMENT, EVIDENCE, RUNS, TEST, status

JOB_DIR = Path("artifacts/logs/paper-lambda-sweep-v2-job")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def stages(root: Path, trace_root: Path) -> list[tuple[str, list[str], Path | None]]:
    base = [sys.executable, str(root / "scripts/run_paper_lambda_sweep_v2.py")]
    trace = ["--trace-root", str(trace_root)]
    plan: list[tuple[str, list[str], Path | None]] = [
        ("smoke", [*base, "smoke", *trace], root / EVIDENCE / "smoke.json"),
    ]
    plan += [(f"train-{run}", [*base, "train", *trace, "--run", run],
              root / EVIDENCE / f"train-{run}.json") for run in RUNS]
    plan += [(f"development-{run}", [*base, "evaluate-development", "--run", run],
              root / DEVELOPMENT / f"result-{run}.json") for run in RUNS]
    plan.append(("test", [*base, "evaluate-test"], root / TEST / "result.json"))
    plan.append(("analyze", [*base, "analyze"], None))
    return plan


def supervise(root: Path, trace_root: Path, destination: Path) -> None:
    state: dict[str, Any] = {"supervisor_pid": os.getpid(), "started_unix": time.time(),
                             "running": True, "completed": [], "current": None}
    write_json(destination / "state.json", state)
    for name, command, marker in stages(root, trace_root):
        if marker is not None and marker.exists():
            state["completed"].append(f"{name} (already complete)")
            continue
        if sys.platform == "darwin" and Path("/usr/bin/caffeinate").exists():
            command = ["/usr/bin/caffeinate", "-i", *command]
        with (destination / f"{name}.log").open("a", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT)
            state.update({"current": name, "process_pid": process.pid,
                          "stage_started_unix": time.time()})
            write_json(destination / "state.json", state)
            exit_code = process.wait()
        if exit_code != 0:
            state.update({"running": False, "failed": name, "exit_code": exit_code,
                          "finished_unix": time.time()})
            write_json(destination / "state.json", state)
            raise SystemExit(exit_code)
        state["completed"].append(name)
        state.update({"current": None, "process_pid": None})
        write_json(destination / "state.json", state)
    state.update({"running": False, "finished_unix": time.time(), "exit_code": 0})
    write_json(destination / "state.json", state)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("launch", "supervise", "status"))
    parser.add_argument("--trace-root", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    destination = root / JOB_DIR
    if args.command == "status":
        path = destination / "state.json"
        state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        state["runs"] = status(root)
        print(json.dumps(state, indent=2, sort_keys=True), flush=True)
        return
    if args.trace_root is None:
        parser.error("launch/supervise requires --trace-root")
    trace_root = args.trace_root.expanduser().resolve(strict=True)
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
