#!/usr/bin/env python3
"""Validate and summarize the zero-frame VD2 VLC diversity contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hybrid_v2x_rl.agents.vlc_diversity_contract import (
    load_vlc_diversity_physical_contract,
    structural_vlc_diversity_contract_report,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = Path("configs/evaluation/vlc_diversity_contract_v1.yaml")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    return parser


def main() -> int:
    args = _parser().parse_args()
    root = args.project_root.expanduser().resolve()
    contract = load_vlc_diversity_physical_contract(
        args.contract,
        project_root=root,
        verify_evidence=True,
    )
    report = structural_vlc_diversity_contract_report(contract)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    print(f"contract SHA-256: {report['contract_sha256']}")
    print(f"verified evidence files: {report['verified_evidence_files']}")
    print(f"receiver branches: {report['receiver_branches']}")
    print(f"candidate profiles: {report['candidate_profiles']}")
    print(f"blockage profiles: {report['blockage_profiles']}")
    print(f"canonical actions: {report['canonical_actions']}")
    print("receiver-only nine-action meaning preserved: True")
    print("auxiliary transmitter authorized: False")
    print("channel frames evaluated: 0")
    print("training performed: False")
    print("test split opened: False")
    print("VD2 structural validation: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
