"""Guards for the steady-state analysis of the final test (Addendum 1)."""

from analyze_paper_final_steady_state import per_trace


def _window(trace: str, start: int) -> dict[str, object]:
    frames = [{"frame_index": start + i, "risk_sum": float(i + 1), "packets": 10,
               "rf_reservations": 40 if i == 0 else 4, "misses": 1 if i == 0 else 0,
               "action_counts": {"DUP-4": 10} if i == 0 else {"VLC": 8, "DUP-2": 2}}
              for i in range(8)]
    return {"trace_id": trace, "start": start, "frames": frames}


def test_steady_state_drops_only_each_windows_first_periods() -> None:
    windows = [_window("t", 0), _window("t", 4492)]
    full = per_trace(windows, 0)["t"]
    steady = per_trace(windows, 1)["t"]
    two = per_trace(windows, 2)["t"]
    assert full["packets"] == 160 and steady["packets"] == 140 and two["packets"] == 120
    assert full["rf"] == 2 * (40 + 7 * 4) and steady["rf"] == 2 * 7 * 4
    assert steady["risk"] == 2 * sum(range(2, 9))
    assert steady["misses"] == 0 and full["misses"] == 2
    assert steady["vlc_uses"] == 2 * 7 * 10
