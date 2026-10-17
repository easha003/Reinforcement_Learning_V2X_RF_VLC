#!/usr/bin/env python3
"""Capture frozen validation scenes, then evaluate AV1–AV8 offline."""

from __future__ import annotations

import argparse
from pathlib import Path

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import capture


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("capture", "evaluate"))
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--trace-root", type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()
    if args.stage == "capture":
        if args.trace_root is None:
            parser.error("capture requires --trace-root")
        capture(root, args.trace_root.resolve())
    else:
        from hybrid_v2x_rl.agents.auxiliary_vlc_study import evaluate_study
        evaluate_study(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
