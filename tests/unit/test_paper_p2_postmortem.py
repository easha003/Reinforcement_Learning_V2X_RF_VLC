"""The density-20 postmortem cannot silently turn into training or test use."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from run_paper_p2_postmortem import _paired_summary, preflight  # noqa: E402


def test_postmortem_preflight_is_development_only_and_frozen():
    checked = preflight(ROOT)
    assert checked["manifest"]["policies"] == ["causal-t4-DUP-2", "unguided-009"]
    assert len(checked["sources"]) == 4
    assert all(source.density == 20 and source.split == "validation" for source in checked["sources"])
    assert checked["manifest"]["test_split_opened"] is False
    assert checked["manifest"]["ppo_training_started"] is False


def test_paired_action_transition_contributions_reconcile():
    causal = [{"frames": [{"trace_id": "t", "frame_index": 0, "rows": [
        {"pair_id": "a", "action": "DUP-2", "conditional_miss": 0.1,
         "reserved_rf_attempts": 2},
        {"pair_id": "b", "action": "VLC", "conditional_miss": 0.2,
         "reserved_rf_attempts": 0},
    ]}]}]
    ppo = [{"frames": [{"trace_id": "t", "frame_index": 0, "rows": [
        {"pair_id": "a", "action": "RF-2", "conditional_miss": 0.3,
         "reserved_rf_attempts": 2},
        {"pair_id": "b", "action": "VLC", "conditional_miss": 0.2,
         "reserved_rf_attempts": 0},
    ]}]}]
    result = _paired_summary(causal, ppo)
    assert result["matched_packets"] == 2
    assert abs(result["ppo_minus_causal_conditional_miss"] - 0.1) < 1e-12
    assert result["causal_minus_ppo_rf_reservations"] == 0
    assert abs(result["action_transitions"]["DUP-2 -> RF-2"][
        "ppo_minus_causal_risk_contribution_per_total_packet"] - 0.1) < 1e-12
