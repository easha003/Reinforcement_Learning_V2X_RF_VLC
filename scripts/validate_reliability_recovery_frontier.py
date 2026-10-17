#!/usr/bin/env python3
"""Validate the RR0 reliability-recovery declaration without simulation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hybrid_v2x_rl.agents.reliability_recovery_frontier import (
    load_reliability_recovery_declaration,
    structural_reliability_recovery_dry_run,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DECLARATION = Path(
    "configs/evaluation/reliability_recovery_frontier.yaml"
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--declaration", type=Path, default=DEFAULT_DECLARATION)
    parser.add_argument(
        "--skip-evidence-verification",
        action="store_true",
        help="validate structure without hashing frozen source artifacts",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    root = args.project_root.expanduser().resolve()
    declaration = load_reliability_recovery_declaration(
        args.declaration,
        project_root=root,
        verify_evidence=not args.skip_evidence_verification,
    )
    print(
        json.dumps(
            structural_reliability_recovery_dry_run(declaration),
            indent=2,
            sort_keys=True,
        )
    )
    print("RR0 structural dry run: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
