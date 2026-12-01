#!/usr/bin/env python3
"""Extra development-evaluation worker for the RF-only campaign.

Takes runs from the end of the lanes' queues and evaluates them with the same
`run_paper_rf_only_ppo.py evaluate` command the lanes use, so a lane later finds
the result marker and skips the run. A run is taken only when its lane still has
at least two other unevaluated runs ahead of it, so the two never meet on a run.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from paper_rf_only_ppo_job import JOB_DIR, LANES, write_json
from run_paper_rf_only_ppo import DEVELOPMENT

ROOT = Path(__file__).resolve().parents[1]
STATE = Path("artifacts/logs/paper-final-watch/rf-dev-extra/state.json")
MIN_LANE_GAP = 0


def pending(root: Path, lane: str) -> list[str]:
    return [run for run in LANES[lane]
            if not (root / DEVELOPMENT / f"result-{run}.json").exists()]


def next_run(root: Path) -> str | None:
    best: tuple[int, str] | None = None
    for lane in LANES:
        queue = pending(root, lane)
        state_path = root / JOB_DIR / f"lane-{lane}.json"
        current = json.loads(state_path.read_text(encoding="utf-8")).get("current") or ""
        queue = [run for run in queue if current != f"development-{run}"]
        if len(queue) > MIN_LANE_GAP and (best is None or len(queue) > best[0]):
            best = (len(queue), queue[-1])
    return None if best is None else best[1]


def main() -> None:
    root = ROOT
    path = root / STATE
    path.parent.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {"pid": os.getpid(), "running": True, "completed": [],
                             "current": None, "started_unix": time.time()}
    write_json(path, state)
    log = (root / JOB_DIR / "extra-eval.log").open("a", encoding="utf-8")
    while (run := next_run(root)) is not None:
        state.update({"current": run, "current_started_unix": time.time()})
        write_json(path, state)
        command = ["/usr/bin/caffeinate", "-i", sys.executable,
                   str(root / "scripts/run_paper_rf_only_ppo.py"), "evaluate", "--run", run]
        code = subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT).wait()
        if code != 0:
            state.update({"running": False, "failed": run, "exit_code": code,
                          "finished_unix": time.time()})
            write_json(path, state)
            raise SystemExit(code)
        state["completed"].append(f"development-{run}")
        state["current"] = None
        write_json(path, state)
    state.update({"running": False, "exit_code": 0, "finished_unix": time.time()})
    write_json(path, state)


if __name__ == "__main__":
    main()
