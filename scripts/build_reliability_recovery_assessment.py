#!/usr/bin/env python3
"""Build the RR4 final assessment from completed RR2/RR3 artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

from hybrid_v2x_rl.agents.reliability_recovery_assessment import (
    build_reliability_recovery_assessment,
    write_reliability_recovery_assessment,
)
from hybrid_v2x_rl.agents.reliability_recovery_frontier import (
    load_reliability_recovery_declaration,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DECLARATION = Path(
    "configs/evaluation/reliability_recovery_frontier.yaml"
)
DEFAULT_OUTPUT = Path(
    "artifacts/evaluations/reliability_recovery_final_assessment.json"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--declaration", type=Path, default=DEFAULT_DECLARATION)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    root = args.project_root.expanduser().resolve()
    declaration = load_reliability_recovery_declaration(
        args.declaration,
        project_root=root,
        verify_evidence=True,
    )
    assessment = build_reliability_recovery_assessment(declaration)
    output = args.out if args.out.is_absolute() else root / args.out
    written = write_reliability_recovery_assessment(output, assessment)
    decision = assessment["decision"]
    assert isinstance(decision, dict)
    print(
        "counterfactual feasibility demonstrated: "
        f"{decision['counterfactual_feasibility_demonstrated']}"
    )
    print(
        "current physical feasibility demonstrated: "
        f"{decision['current_physical_system_feasibility_demonstrated']}"
    )
    print("training authorized: False")
    print(f"wrote {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
