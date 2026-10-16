"""Pure VD4 accounting, ordering, and fail-closed tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hybrid_v2x_rl.agents.vlc_diversity_contract import (
    load_vlc_diversity_physical_contract,
)
from hybrid_v2x_rl.agents.vlc_diversity_frontier import (
    load_vlc_diversity_frontier_declaration,
)
from hybrid_v2x_rl.agents.vlc_diversity_propagation_frontier import (
    VLC_DIVERSITY_PROPAGATION_PROGRESS_SCHEMA,
    VlcDiversityPropagationError,
    _DensityTally,
    _independent_density_bound,
    _physical_cell_ids,
    _selection,
    load_vlc_diversity_propagation_progress,
    structural_vlc_diversity_propagation_frontier,
    write_vlc_diversity_propagation_progress,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _inputs():
    declaration = load_vlc_diversity_frontier_declaration(
        "configs/evaluation/vlc_diversity_frontier.yaml",
        project_root=PROJECT_ROOT,
        verify_evidence=True,
    )
    contract = load_vlc_diversity_physical_contract(
        "configs/evaluation/vlc_diversity_contract_v1.yaml",
        project_root=PROJECT_ROOT,
        verify_evidence=True,
    )
    return declaration, contract


def test_structural_screen_opens_no_frames_or_test_split() -> None:
    declaration, contract = _inputs()
    report = structural_vlc_diversity_propagation_frontier(
        declaration,
        contract,
        project_root=PROJECT_ROOT,
    )
    assert report["validation_windows"] == 9
    assert report["frames_per_physical_cell"] == 144
    assert report["unique_physical_cells"] == 7
    assert report["channel_frames_evaluated"] == 0
    assert report["training_performed"] is False
    assert report["test_split_opened"] is False


def test_physical_grid_is_frozen_in_stage_order() -> None:
    assert _physical_cell_ids() == (
        "A0-direct-2p4ms-control__B0-single-wide-60deg-control",
        "A1-direct-4p8ms-coded__B0-single-wide-60deg-control",
        "A2-direct-7p2ms-coded__B0-single-wide-60deg-control",
        "A3-direct-9p6ms-coded__B0-single-wide-60deg-control",
        "A0-direct-2p4ms-control__B1-predeclared-narrow-FOV-receiver-bank",
        "A0-direct-2p4ms-control__C1-two-placement-shared-blockage",
        "A0-direct-2p4ms-control__C2-two-placement-partially-correlated-blockage",
    )


def test_density_tally_reports_per_action_risk_and_gate() -> None:
    tally = _DensityTally(
        frames=1,
        rows=2,
        usable_rows=1,
        fallback_rows=1,
        vlc_risk_sum=0.1,
        clear_rows=2,
        clear_risk_sum=0.1,
        oracle_risk_sum=0.0001,
        oracle_cost_sum=4.0,
    )
    for action in (
        "VLC",
        "RF-1",
        "RF-2",
        "RF-3",
        "RF-4",
        "DUP-1",
        "DUP-2",
        "DUP-3",
        "DUP-4",
    ):
        tally.fixed_action_risk_sums[action] = 0.2
    result = tally.as_dict(density=10.0, miss_budget=0.0001)
    assert result["mean_hybrid_propagation_only_lower_bound"] == pytest.approx(0.00005)
    assert result["propagation_gate_passed"] is True
    assert result["fixed_action_mean_propagation_risk"]["DUP-4"] == pytest.approx(0.1)


def test_independent_case_is_a_marginal_non_sampled_bound() -> None:
    result = _independent_density_bound(
        {
            "rows": [[True, "los", 0.1], [False, "nlosv", 0.2]],
            "branch_rows": {"rx-rear-wide": 2, "rx-upper-rear-wide": 2},
            "branch_occluded": {"rx-rear-wide": 1, "rx-upper-rear-wide": 1},
            "branch_unblocked_rows": {"rx-rear-wide": 1, "rx-upper-rear-wide": 1},
            "branch_unblocked_risk_sums": {
                "rx-rear-wide": 0.0,
                "rx-upper-rear-wide": 0.0,
            },
        },
        density=10.0,
        miss_budget=0.0001,
    )
    assert result["mean_standalone_vlc_conditional_miss_probability"] == pytest.approx(0.25)
    assert result["rows"] == 2


def test_nonrealizable_bound_cannot_be_selected_as_survivor() -> None:
    density_rows = [
        {"propagation_gate_passed": True},
        {"propagation_gate_passed": True},
        {"propagation_gate_passed": True},
    ]
    result = _selection(
        [
            {
                "cell_id": "physical",
                "realizability": "physical-synthetic-sensitivity",
                "densities": density_rows,
            },
            {
                "cell_id": "bound",
                "realizability": "analysis-only-nonrealizable-marginal-bound",
                "densities": density_rows,
            },
        ],
        densities=(10.0, 20.0, 30.0),
    )
    assert result["realizable_propagation_gate_survivors"] == ["physical"]
    assert result["selected_minimal_candidate"] == "physical"


def test_progress_round_trip_and_input_identity(tmp_path: Path) -> None:
    declaration, contract = _inputs()
    cells = ({"cell_id": _physical_cell_ids()[0]},)
    path = write_vlc_diversity_propagation_progress(
        tmp_path / "progress.json",
        declaration=declaration,
        contract=contract,
        cells=cells,
    )
    assert (
        load_vlc_diversity_propagation_progress(
            path,
            declaration=declaration,
            contract=contract,
        )
        == cells
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema"] == VLC_DIVERSITY_PROPAGATION_PROGRESS_SCHEMA
    payload["physical_contract_sha256"] = "0" * 64
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(VlcDiversityPropagationError, match="different inputs"):
        load_vlc_diversity_propagation_progress(
            path,
            declaration=declaration,
            contract=contract,
        )
