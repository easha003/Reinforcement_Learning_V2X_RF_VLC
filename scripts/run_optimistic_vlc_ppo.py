#!/usr/bin/env python3
"""Prepare, smoke-test, or run the isolated optimistic causal VLC PPO profile."""

from __future__ import annotations

import argparse
from pathlib import Path

from hybrid_v2x_rl.agents.optimistic_vlc_ppo import prepare, run_full, run_smoke


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "smoke", "full", "pipeline"))
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--trace-root", type=Path)
    args = parser.parse_args()
    root = args.project_root.expanduser().resolve()
    if args.phase in ("prepare", "pipeline"):
        if args.trace_root is None:
            parser.error("prepare requires --trace-root")
        prepare(root, args.trace_root.expanduser().resolve())
        if args.phase == "pipeline":
            run_smoke(root)
            run_full(root)
    elif args.phase == "smoke":
        run_smoke(root)
    else:
        run_full(root)


if __name__ == "__main__":
    main()
