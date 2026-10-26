#!/usr/bin/env python3
"""Verify the independent-test preregistration without opening test traces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from analyze_paper_three_arm_development import audit
from run_causal_teacher_t3 import sha256
from run_paper_three_arm_development import OUTPUT, ROOT

DECLARATION = Path("configs/evaluation/paper_three_arm_independent_v1.json")


def verify(root: Path = ROOT) -> dict[str, Any]:
    spec = json.loads((root / DECLARATION).read_text(encoding="utf-8"))
    output = root / OUTPUT
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    result = json.loads((output / "result.json").read_text(encoding="utf-8"))
    audited = audit(root)
    geometry_root = root / "artifacts/evaluations/paper_geometry_development_v1"
    geometry_manifest = json.loads((geometry_root / "manifest.json").read_text(encoding="utf-8"))
    geometry_result = json.loads((geometry_root / "result.json").read_text(encoding="utf-8"))
    geometry_analysis = json.loads((geometry_root / "analysis.json").read_text(encoding="utf-8"))
    if (
        spec["schema"] != "hybrid-rf-vlc-rl.paper-three-arm-independent-preregistration.v1"
        or spec["profile"] != "primary-serial-v1"
        or spec["densities"] != [10, 20, 30]
        or spec["split"] != "test"
        or spec["replicates_per_density"] != list(range(12))
        or spec["existing_replicates"] != [0, 1, 2]
        or spec["new_replicates"] != list(range(3, 12))
        or spec["window_starts"] != manifest["window_starts"]
        or spec["frames_per_window"] != manifest["frames_per_window"]
        or spec["evaluation_policy_seed"] != manifest["evaluation_policy_seed"]
        or spec["miss_budget_per_density"] != manifest["budget"]
        or spec["development_manifest_sha256"] != sha256(output / "manifest.json")
        or spec["development_result_sha256"] != sha256(output / "result.json")
        or spec["causal_estimator_sha256"]
        != sha256(root / "artifacts/evaluations/causal_reliability_gate/selected-controller.json")
        or spec["causal_policy"] != "causal-t4-DUP-2"
        or spec["heuristic_policy"] != "geometry-vlc-rf2"
        or spec["heuristic_role"]
        != "simple low-supervision baseline; infeasible on development and never sufficient alone for a matched-budget claim"
        or spec["heuristic_declaration_sha256"]
        != sha256(root / "configs/evaluation/paper_geometry_heuristic_v1.json")
        or spec["heuristic_implementation_sha256"]
        != sha256(root / "scripts/paper_geometry_heuristic.py")
        or spec["heuristic_development_manifest_sha256"]
        != sha256(geometry_root / "manifest.json")
        or spec["heuristic_development_result_sha256"]
        != sha256(geometry_root / "result.json")
        or spec["heuristic_development_analysis_sha256"]
        != sha256(geometry_root / "analysis.json")
        or geometry_result["manifest_sha256"] != spec["heuristic_development_manifest_sha256"]
        or geometry_manifest["policy"] != spec["heuristic_policy"]
        or geometry_result["policy"] != spec["heuristic_policy"]
        or geometry_result["development_only"] is not True
        or geometry_result["test_split_opened"] is not False
        or geometry_analysis["test_split_opened"] is not False
        or geometry_analysis["heuristic_feasible_all_densities"] is not False
        or geometry_analysis["by_policy"][spec["heuristic_policy"]]
        != geometry_result["by_density"]
        or spec["test_outcomes_opened"] is not False
        or spec["automatic_test_execution_authorized"] is not False
    ):
        raise ValueError("independent-test declaration differs from frozen development evidence")
    selected = spec["selected_checkpoints"]
    if set(selected) != set(result["selections"]) or len(selected) != 10:
        raise ValueError("selected checkpoint roster changed")
    for key, item in selected.items():
        policy = result["selections"][key]["selected"]
        if (
            item["policy"] != policy
            or item["sha256"] != manifest["checkpoint_sha256"][policy]
            or item["policy"] != audited["selections"][key]["selected"]
        ):
            raise ValueError(f"frozen checkpoint mismatch: {key}")
    return {
        "preregistration_sha256": sha256(root / DECLARATION),
        "selected_ppo_checkpoints": len(selected),
        "independent_traces_per_density": len(spec["replicates_per_density"]),
        "test_outcomes_opened": False,
        "test_execution_authorized": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(verify(args.project_root.expanduser().resolve(strict=True)), indent=2))


if __name__ == "__main__":
    main()
