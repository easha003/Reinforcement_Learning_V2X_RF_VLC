"""P1 paper-frontier selection must stay bounded and all-density aware."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location(
    "run_paper_causal_frontier", ROOT / "scripts/run_paper_causal_frontier.py"
)
assert SPEC is not None and SPEC.loader is not None
frontier_script = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = frontier_script
SPEC.loader.exec_module(frontier_script)


def test_declaration_is_bounded_and_uses_training_selection_only():
    settings, selected, _ = frontier_script.load_inputs(ROOT)
    specs = frontier_script.candidate_specs(settings)
    assert len(specs) == 49
    assert sum(spec["kind"] == "causal" for spec in specs) == 40
    assert sum(spec["kind"] == "fixed" for spec in specs) == 9
    assert selected["model"]["kind"] == "optical-history-mlp"
    assert settings["selection_split"] == "train"
    assert settings["selection_replicate"] == 2
    assert settings["primary_budget"] == 0.005
    assert not settings["test_split_authorized"]
    assert not settings["automatic_ppo_training_authorized"]


def test_frontier_requires_every_density_to_meet_budget():
    rows = [
        {"spec": {"name": "cheap-fails-d20"}, "metrics": {
            "worst_density_miss": 0.0051, "equal_density_rf": 0.9,
            "equal_density_cost": 1.0,
        }},
        {"spec": {"name": "feasible"}, "metrics": {
            "worst_density_miss": 0.0049, "equal_density_rf": 1.2,
            "equal_density_cost": 2.0,
        }},
        {"spec": {"name": "dominated"}, "metrics": {
            "worst_density_miss": 0.0049, "equal_density_rf": 1.3,
            "equal_density_cost": 2.1,
        }},
    ]
    selected = frontier_script.frontier(rows, [0.003, 0.005])
    assert selected["0.003"]["representative"] is None
    assert selected["0.005"]["representative"] == "feasible"
    assert selected["0.005"]["non_dominated"] == ["feasible"]
    assert selected["0.005"]["development_shortlist"] == ["feasible"]
    assert selected["0.005"]["feasible_count"] == 2
