#!/usr/bin/env python3
"""Validate the frozen VD0 VLC-diversity declaration without simulation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hybrid_v2x_rl.agents.vlc_diversity_frontier import (
    load_vlc_diversity_frontier_declaration,
    structural_vlc_diversity_dry_run,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DECLARATION = Path("configs/evaluation/vlc_diversity_frontier.yaml")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--declaration", type=Path, default=DEFAULT_DECLARATION)
    parser.add_argument(
        "--skip-evidence-verification",
        action="store_true",
        help="validate structure without hashing the frozen source artifacts",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    root = args.project_root.expanduser().resolve()
    declaration = load_vlc_diversity_frontier_declaration(
        args.declaration,
        project_root=root,
        verify_evidence=not args.skip_evidence_verification,
    )
    report = structural_vlc_diversity_dry_run(
        declaration,
        project_root=root,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    print("structural dry run: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
