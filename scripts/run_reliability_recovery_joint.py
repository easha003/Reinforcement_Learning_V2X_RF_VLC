#!/usr/bin/env python3
"""Dry-run, execute, or resume the RR3 recovery joint frontier."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

from hybrid_v2x_rl.agents.reliability_recovery_frontier import (
    load_reliability_recovery_declaration,
)
from hybrid_v2x_rl.agents.reliability_recovery_joint import (
    execute_reliability_recovery_joint,
    load_reliability_recovery_joint_progress,
    structural_reliability_recovery_joint,
    write_reliability_recovery_joint,
    write_reliability_recovery_joint_progress,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DECLARATION = Path(
    "configs/evaluation/reliability_recovery_frontier.yaml"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--declaration", type=Path, default=DEFAULT_DECLARATION)
    parser.add_argument("--trace-root", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--restart", action="store_true")
    args = parser.parse_args()
    if (args.out is not None or args.restart) and not args.execute:
        raise SystemExit("--out and --restart require --execute")
    root = args.project_root.expanduser().resolve()
    declaration = load_reliability_recovery_declaration(
        args.declaration,
        project_root=root,
        verify_evidence=True,
    )
    trace_root = args.trace_root.expanduser().resolve() if args.trace_root else None
    dry = structural_reliability_recovery_joint(
        declaration,
        project_root=root,
        trace_root=trace_root,
    )
    if not args.execute:
        for key, value in dry.items():
            print(f"{key}: {value}")
        print("RR3 structural dry run: PASS")
        return 0
    if not dry["required_traces_available"]:
        raise SystemExit("required validation traces are absent; pass --trace-root")
    output = args.out or declaration.joint_output_path
    if not output.is_absolute():
        output = root / output
    progress_path = output.with_suffix(".progress.json")
    completed: tuple[dict[str, object], ...] = ()
    if progress_path.is_file() and not args.restart:
        completed = load_reliability_recovery_joint_progress(
            progress_path,
            declaration=declaration,
        )
        print(f"resuming {len(completed)} completed RR3 cells", flush=True)

    def cell_progress(index: int, total: int, cell_id: str) -> None:
        print(f"[rr3 {index:02d}/{total:02d} max] starting {cell_id}", flush=True)

    def window_progress(index: int, total: int, cell_id: str) -> None:
        print(f"[rr3 window {index:02d}/{total:02d}] {cell_id}", flush=True)

    def checkpoint(cells: tuple[dict[str, object], ...]) -> None:
        write_reliability_recovery_joint_progress(
            progress_path,
            declaration=declaration,
            cells=cells,
        )
        latest = cells[-1]
        rows = cast(list[dict[str, object]], latest["densities"])
        risks = ", ".join(
            f"d{float(cast(float, row['density_vehicles_per_lane_km'])):g}="
            f"{float(cast(float, row['mean_pair_local_candidate_conditional_miss_risk'])):.6e}"
            for row in rows
        )
        print(
            f"[rr3 complete {len(cells):02d}] {latest['cell_id']} "
            f"verdict={latest['verdict']}; {risks}",
            flush=True,
        )

    result = execute_reliability_recovery_joint(
        declaration,
        project_root=root,
        trace_root=trace_root,
        completed_cells=completed,
        progress=cell_progress,
        window_progress=window_progress,
        checkpoint=checkpoint,
    )
    written = write_reliability_recovery_joint(output, result)
    print("RR3 frontier complete", flush=True)
    for row in cast(list[dict[str, object]], result["thresholds"]):
        print(
            f"{row['rf_coordination_id']}: "
            f"{row['weakest_passing_optical_level_id']}",
            flush=True,
        )
    print("training authorized: False (counterfactual frontier only)", flush=True)
    print(f"wrote {written}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
