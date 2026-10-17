#!/usr/bin/env python3
"""Execute the frozen RR2 analytical optical-rescue propagation screen."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from hybrid_v2x_rl.agents.reliability_recovery_frontier import (
    load_reliability_recovery_declaration,
)
from hybrid_v2x_rl.agents.reliability_recovery_propagation import (
    execute_reliability_recovery_propagation,
    write_reliability_recovery_propagation,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DECLARATION = Path(
    "configs/evaluation/reliability_recovery_frontier.yaml"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--declaration", type=Path, default=DEFAULT_DECLARATION)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    root = args.project_root.expanduser().resolve()
    declaration = load_reliability_recovery_declaration(
        args.declaration,
        project_root=root,
        verify_evidence=True,
    )
    result = execute_reliability_recovery_propagation(declaration)
    output = args.out or declaration.propagation_output_path
    if not output.is_absolute():
        output = root / output
    written = write_reliability_recovery_propagation(output, result)
    selection = cast(Mapping[str, object], result["selection"])
    print(f"propagation survivors: {selection['propagation_survivor_level_ids']}")
    print(f"weakest survivor: {selection['weakest_survivor_level_id']}")
    print("channel frames evaluated: 0 (derived from frozen VD4 evidence)")
    print("training authorized: False")
    print(f"wrote {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
