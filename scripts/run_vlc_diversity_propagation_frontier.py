#!/usr/bin/env python3
"""Dry-run, execute, or resume the staged VD4 propagation frontier."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

from hybrid_v2x_rl.agents.vlc_diversity_contract import (
    load_vlc_diversity_physical_contract,
)
from hybrid_v2x_rl.agents.vlc_diversity_frontier import (
    load_vlc_diversity_frontier_declaration,
)
from hybrid_v2x_rl.agents.vlc_diversity_propagation_frontier import (
    execute_vlc_diversity_propagation_frontier,
    load_vlc_diversity_propagation_progress,
    structural_vlc_diversity_propagation_frontier,
    write_vlc_diversity_propagation_frontier,
    write_vlc_diversity_propagation_progress,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DECLARATION = Path("configs/evaluation/vlc_diversity_frontier.yaml")
DEFAULT_CONTRACT = Path("configs/evaluation/vlc_diversity_contract_v1.yaml")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--declaration", type=Path, default=DEFAULT_DECLARATION)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--trace-root", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--restart", action="store_true")
    return parser


def _resolve(root: Path, supplied: Path) -> Path:
    return supplied if supplied.is_absolute() else root / supplied


def main() -> int:
    args = _parser().parse_args()
    if (args.out is not None or args.restart) and not args.execute:
        raise SystemExit("--out and --restart require --execute")
    root = args.project_root.expanduser().resolve()
    declaration = load_vlc_diversity_frontier_declaration(
        args.declaration,
        project_root=root,
        verify_evidence=True,
    )
    contract = load_vlc_diversity_physical_contract(
        args.contract,
        project_root=root,
        verify_evidence=True,
    )
    trace_root = args.trace_root.expanduser().resolve() if args.trace_root else None
    dry_run = structural_vlc_diversity_propagation_frontier(
        declaration,
        contract,
        project_root=root,
        trace_root=trace_root,
    )
    if not args.execute:
        for key, value in dry_run.items():
            print(f"{key}: {value}")
        print("VD4 structural dry run: PASS")
        return 0
    if not dry_run["required_traces_available"]:
        raise SystemExit("required validation traces are absent; pass --trace-root")

    output = (
        _resolve(root, args.out)
        if args.out is not None
        else declaration.output_paths["propagation_frontier"]
    )
    progress_path = output.with_suffix(".progress.json")
    completed: tuple[dict[str, object], ...] = ()
    if progress_path.is_file() and not args.restart:
        completed = load_vlc_diversity_propagation_progress(
            progress_path,
            declaration=declaration,
            contract=contract,
        )
        print(f"resuming {len(completed)} / 7 completed cells", flush=True)

    def progress(index: int, total: int, cell_id: str) -> None:
        print(f"[vd4 {index:02d}/{total:02d}] starting {cell_id}", flush=True)

    def checkpoint(cells: tuple[dict[str, object], ...]) -> None:
        write_vlc_diversity_propagation_progress(
            progress_path,
            declaration=declaration,
            contract=contract,
            cells=cells,
        )
        latest = cells[-1]
        rows = cast(list[dict[str, object]], latest["densities"])
        risks = ", ".join(
            f"d{float(cast(float, row['density_vehicles_per_lane_km'])):g}="
            f"{float(cast(float, row['mean_hybrid_propagation_only_lower_bound'])):.6e}"
            for row in rows
        )
        print(f"[vd4 {len(cells):02d}/07] completed {latest['cell_id']}; {risks}", flush=True)

    result = execute_vlc_diversity_propagation_frontier(
        declaration,
        contract,
        project_root=root,
        trace_root=trace_root,
        completed_cells=completed,
        progress=progress,
        checkpoint=checkpoint,
    )
    written = write_vlc_diversity_propagation_frontier(output, result)
    selection = cast(dict[str, object], result["selection"])
    print(f"realizable propagation survivors: {selection['realizable_propagation_gate_survivors']}")
    print(f"stop rule triggered: {selection['stop_rule_triggered']}")
    print("training performed: False")
    print("test split opened: False")
    print(f"wrote {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
