#!/usr/bin/env python3
"""Dry-run, execute, or resume the VD1 VLC baseline audit."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

from hybrid_v2x_rl.agents.vlc_diversity_baseline_audit import (
    execute_vlc_diversity_baseline_audit,
    load_vlc_diversity_baseline_audit_progress,
    structural_vlc_diversity_baseline_audit,
    write_vlc_diversity_baseline_audit,
    write_vlc_diversity_baseline_audit_progress,
)
from hybrid_v2x_rl.agents.vlc_diversity_frontier import (
    load_vlc_diversity_frontier_declaration,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DECLARATION = Path("configs/evaluation/vlc_diversity_frontier.yaml")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--declaration", type=Path, default=DEFAULT_DECLARATION)
    parser.add_argument(
        "--trace-root",
        type=Path,
        help=(
            "read-only trace store override; useful for a Git worktree that "
            "shares the main checkout's generated traces"
        ),
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="replay all nine fixed-action cells; default is structural dry-run",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="override the VD0-declared audit output; valid only with --execute",
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="discard matching cell progress; valid only with --execute",
    )
    return parser


def _resolve(root: Path, supplied: Path) -> Path:
    return supplied if supplied.is_absolute() else root / supplied


def main() -> int:
    args = _parser().parse_args()
    if args.out is not None and not args.execute:
        raise SystemExit("--out is valid only with --execute")
    if args.restart and not args.execute:
        raise SystemExit("--restart is valid only with --execute")
    root = args.project_root.expanduser().resolve()
    declaration = load_vlc_diversity_frontier_declaration(
        args.declaration,
        project_root=root,
        verify_evidence=True,
    )
    trace_root = args.trace_root.expanduser().resolve() if args.trace_root else None
    dry_run = structural_vlc_diversity_baseline_audit(
        declaration,
        project_root=root,
        trace_root=trace_root,
    )
    if not args.execute:
        print(f"declaration SHA-256: {declaration.sha256}")
        print(f"effective config: {dry_run['config_hash']}")
        print(f"validation windows: {dry_run['validation_windows']}")
        print(
            "declared frame evaluations: "
            f"{int(cast(int, dry_run['validation_frames_per_action'])) * int(cast(int, dry_run['expected_action_cells']))}"
        )
        print(f"trace root: {dry_run['trace_root']}")
        print(f"required traces available: {dry_run['required_traces_available']}")
        print("channel frames evaluated: 0")
        print("training performed: False")
        print("test split opened: False")
        print("structural dry run: PASS")
        return 0

    if not dry_run["required_traces_available"]:
        raise SystemExit(
            "required validation traces are absent; pass --trace-root pointing "
            "to the canonical generated trace store"
        )
    output = (
        _resolve(root, args.out)
        if args.out is not None
        else declaration.output_paths["baseline_audit"]
    )
    progress_path = output.with_suffix(".progress.json")
    completed: tuple[dict[str, object], ...] = ()
    if progress_path.is_file() and not args.restart:
        completed = load_vlc_diversity_baseline_audit_progress(
            progress_path,
            declaration=declaration,
        )
        print(
            f"resuming {len(completed)} / 9 completed cells from {progress_path}",
            flush=True,
        )

    def progress(index: int, total: int, action: str) -> None:
        print(f"[vd1 {index:02d}/{total:02d}] starting {action}", flush=True)

    def checkpoint(cells: tuple[dict[str, object], ...]) -> None:
        write_vlc_diversity_baseline_audit_progress(
            progress_path,
            declaration=declaration,
            cells=cells,
        )
        last = cells[-1]
        density_rows = cast(list[dict[str, object]], last["densities"])
        risks = ", ".join(
            f"d{float(cast(float, row['density_vehicles_per_lane_km'])):g}="
            f"{float(cast(float, row['usable_rows_mean_conditional_miss_risk'])):.6e}"
            for row in density_rows
        )
        print(
            f"[vd1 {len(cells):02d}/09] completed {last['action_name']}; {risks}",
            flush=True,
        )

    result = execute_vlc_diversity_baseline_audit(
        declaration,
        project_root=root,
        trace_root=trace_root,
        completed_cells=completed,
        progress=progress,
        checkpoint=checkpoint,
    )
    written = write_vlc_diversity_baseline_audit(output, result)
    print("10-ms A/B reconciliation: PASS")
    print("propagation-tail channel-stratum reconciliation: PASS")
    print("physical candidate evaluated: False")
    print("training performed: False")
    print("test split opened: False")
    print(f"wrote {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
