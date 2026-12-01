#!/usr/bin/env python3
"""Fig. 1: (a) one real frame of a training trace, (b) the per-packet decision loop.

Uses only training mobility (no test trace, no outcome). The tagged pairs are the
first ones, at the chosen time, whose headlamp-to-photodiode segment is clear
and blocked by a building or vehicle, respectively.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402
from paper_final_figures import (  # noqa: E402,E501
    AQUA,
    COLUMN_IN,
    INK,
    LIGHT_GREY,
    MUTED,
    PPO_RAMP,
    RULE,
    save,
    style,
)

from hybrid_v2x_rl.agents.optimistic_vlc_ppo import load_profile  # noqa: E402
from hybrid_v2x_rl.core.geometry import (
    OrientedRectangle,
    Point,
    Segment,
    segment_intersects_rectangle,
)  # noqa: E402
from hybrid_v2x_rl.mean_field.local_rf_domain import LOCAL_RF_CONTENTION_RADIUS_M  # noqa: E402
from hybrid_v2x_rl.mean_field.local_rf_sensing import sensing_buildings_from_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLOCKER = "#4a3aa7"
TRACE = Path("/Users/eashraque/Documents/RL_Hybrid/Hybrid_RF_VLC_RL/artifacts/traces"
             "/synthetic-d20-train-000")


def corners(x: float, y: float, heading: float, length: float, width: float) -> list[tuple]:
    c, s = math.cos(heading), math.sin(heading)
    half = ((length / 2, width / 2), (length / 2, -width / 2), (-length / 2, -width / 2),
            (-length / 2, width / 2))
    return [(x + dx * c - dy * s, y + dx * s + dy * c) for dx, dy in half]


def frame(time_s: float) -> tuple[dict[str, dict[str, float]], list[dict[str, Any]]]:
    vehicles: dict[str, dict[str, float]] = {}
    for part in sorted((TRACE / "vehicles").glob("*.parquet")):
        table = pq.read_table(part, filters=[("time_s", "=", time_s)])
        for row in table.to_pylist():
            vehicles[row["vehicle_id"]] = row
    pairs = [p for p in pq.read_table(TRACE / "pairs.parquet").to_pylist()
             if p["start_s"] <= time_s <= p["end_s"] and p["tx_id"] in vehicles
             and p["rx_id"] in vehicles]
    return vehicles, pairs


def optical_segment(tx: dict[str, float], rx: dict[str, float]) -> Segment:
    front = Point(tx["x_m"] + 0.5 * tx["length_m"] * math.cos(tx["heading_rad"]),
                  tx["y_m"] + 0.5 * tx["length_m"] * math.sin(tx["heading_rad"]))
    rear = Point(rx["x_m"] - 0.5 * rx["length_m"] * math.cos(rx["heading_rad"]),
                 rx["y_m"] - 0.5 * rx["length_m"] * math.sin(rx["heading_rad"]))
    return Segment(front, rear)


def blockers(segment: Segment, pair: dict[str, Any], vehicles: dict[str, dict[str, float]],
             buildings: tuple) -> tuple[str | None, list[str]]:
    """What blocks the headlamp-to-photodiode segment in this frame, if anything."""

    if any(segment_intersects_rectangle(segment, b) for b in buildings):
        return "building", []
    hits = [vid for vid, v in vehicles.items() if vid not in (pair["tx_id"], pair["rx_id"])
            and segment_intersects_rectangle(segment, OrientedRectangle(
                Point(v["x_m"], v["y_m"]), v["heading_rad"], v["length_m"], v["width_m"]))]
    return ("vehicle", hits) if hits else (None, [])


def _draw(ax: Any, vehicles: dict[str, dict[str, float]], buildings: tuple,
          tagged: set[str], centre: tuple[float, float], paths: list[tuple],
          highlight: tuple[str, ...] = ()) -> None:
    for building in buildings:
        poly = corners(building.centre.x_m, building.centre.y_m, building.heading_rad,
                       building.length_m, building.width_m)
        ax.add_patch(Polygon(poly, closed=True, facecolor="#e4e3de", edgecolor="none", zorder=1))
    for vid, v in vehicles.items():
        inside = math.hypot(v["x_m"] - centre[0], v["y_m"] - centre[1]) <= (
            LOCAL_RF_CONTENTION_RADIUS_M)
        color = INK if vid in tagged else (MUTED if inside else LIGHT_GREY)
        if vid in highlight:
            color = BLOCKER
        ax.add_patch(Polygon(corners(v["x_m"], v["y_m"], v["heading_rad"], v["length_m"],
                                     v["width_m"]), closed=True, facecolor=color,
                             edgecolor="none", zorder=6 if vid in highlight else 4))
    for seg, color, style_, label in paths:
        ax.plot([seg.start.x_m, seg.end.x_m], [seg.start.y_m, seg.end.y_m], color=color,
                linestyle=style_, linewidth=1.8, zorder=5, label=label, solid_capstyle="round")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def panel_scene(ax: Any, time_s: float, zoom_m: float = 32.0, scale: float = 1.0) -> None:
    config = load_profile(ROOT, profile="primary-serial-v1")
    buildings = sensing_buildings_from_config(config)
    vehicles, pairs = frame(time_s)

    def gap(pair: dict[str, Any]) -> float:
        tx, rx = vehicles[pair["tx_id"]], vehicles[pair["rx_id"]]
        return math.hypot(tx["x_m"] - rx["x_m"], tx["y_m"] - rx["y_m"])

    def why(pair: dict[str, Any]) -> tuple[str | None, list[str]]:
        return blockers(optical_segment(vehicles[pair["tx_id"]], vehicles[pair["rx_id"]]), pair,
                        vehicles, buildings)

    def state(pair: dict[str, Any]) -> str | None:
        return why(pair)[0]

    clear = next(p for p in pairs if state(p) is None and gap(p) > 25)
    tx = vehicles[clear["tx_id"]]
    radius = LOCAL_RF_CONTENTION_RADIUS_M
    shadowed = min((p for p in pairs if p is not clear and state(p) is not None and gap(p) > 20),
                   key=lambda p: math.hypot(vehicles[p["tx_id"]]["x_m"] - tx["x_m"],
                                            vehicles[p["tx_id"]]["y_m"] - tx["y_m"]))
    paths = [(optical_segment(vehicles[clear["tx_id"]], vehicles[clear["rx_id"]]), AQUA, "-",
              "clear optical path (VLC usable)"),
             (optical_segment(vehicles[shadowed["tx_id"]], vehicles[shadowed["rx_id"]]), RULE,
              (0, (2, 1.2)), f"optical path blocked by a {state(shadowed)}")]
    tagged = {pid for p in (clear, shadowed) for pid in (p["tx_id"], p["rx_id"])}
    centre = (tx["x_m"], tx["y_m"])
    _draw(ax, vehicles, buildings, tagged, centre, paths)
    ax.add_patch(Circle(centre, radius, fill=False, edgecolor=PPO_RAMP[30],
                        linestyle=(0, (4, 3)), linewidth=0.9, zorder=3))
    if why(shadowed)[1]:
        ax.plot([], [], marker="s", color=BLOCKER, linestyle="", markersize=4,
                label="vehicle blocking the light path (inset)")
    ax.plot([], [], color=PPO_RAMP[30], linestyle=(0, (4, 3)), linewidth=0.9,
            label=f"{radius:.0f} m RF contention area of the clear-path transmitter")
    half = 1.06 * radius
    ax.set_xlim(centre[0] - half, centre[0] + half)
    ax.set_ylim(centre[1] - half, centre[1] + half)
    for spine in ax.spines.values():
        spine.set_visible(False)
    mid = paths[1][0]
    zx, zy = (mid.start.x_m + mid.end.x_m) / 2, (mid.start.y_m + mid.end.y_m) / 2
    ax.add_patch(plt.Rectangle((zx - zoom_m, zy - zoom_m), 2 * zoom_m, 2 * zoom_m, fill=False,
                               edgecolor=INK, linewidth=0.6, zorder=6))
    inset = ax.inset_axes([0.64, 0.02, 0.35, 0.35])
    _draw(inset, vehicles, buildings, tagged, centre, paths[1:],
          highlight=tuple(why(shadowed)[1]))
    inset.set_xlim(zx - zoom_m, zx + zoom_m)
    inset.set_ylim(zy - zoom_m, zy + zoom_m)
    for spine in inset.spines.values():
        spine.set_edgecolor(INK)
        spine.set_linewidth(0.6)
    ax.plot([centre[0] - half + 8, centre[0] - half + 108], [centre[1] - half + 8] * 2,
            color=INK, linewidth=1.2, zorder=6)
    ax.text(centre[0] - half + 58, centre[1] - half + 11, "100 m", ha="center", va="bottom",
            fontsize=6.5 * scale, zorder=6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), fontsize=6.5 * scale,
              handlelength=1.8, ncol=1, borderaxespad=0.2)
    ax.set_title("(a) One frame of an urban trace, 20 veh/lane-km", fontsize=7.5 * scale, pad=2)


def box(ax: Any, xy: tuple[float, float], w: float, h: float, text: str, *, face: str = "white",
        edge: str = MUTED, size: float = 6.5, linestyle: Any = "-") -> None:
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.01,rounding_size=0.02",
                                facecolor=face, edgecolor=edge, linewidth=0.7,
                                linestyle=linestyle))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=size,
            color=INK, linespacing=1.15)


def arrow(ax: Any, start: tuple[float, float], end: tuple[float, float], *,
          color: str = MUTED) -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7, color=color,
                                 linewidth=0.8))


def panel_loop(ax: Any) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box(ax, (0.09, 0.68), 0.38, 0.27, "Causal observation (37)\noptical-link history,\n"
        "estimated geometry,\nlocal RF load")
    box(ax, (0.57, 0.68), 0.41, 0.27, "Policy, per packet\ncalibrated rule or PPO\n"
        "actor (critic: 78 features,\ntraining only)", face="#f3f7fd", edge=PPO_RAMP[30])
    box(ax, (0.57, 0.36), 0.41, 0.22, "Action\nVLC only | RF-$k$ | DUP-$k$\n($k$ = 1..4)")
    box(ax, (0.09, 0.36), 0.38, 0.22, "Channels and service\nVLC: blockage, FOV, slots\n"
        "RF: 200 m pool, half-duplex")
    box(ax, (0.09, 0.03), 0.89, 0.21, "Outcome: delivered within 10 ms, or missed\n"
        "PPO reward $-$(RF reservations + 0.01 VLC uses) $-\\,\\lambda\\,$miss",
        face="#f6f6f3", size=6.4)
    arrow(ax, (0.47, 0.815), (0.57, 0.815))
    arrow(ax, (0.775, 0.68), (0.775, 0.58))
    arrow(ax, (0.57, 0.47), (0.47, 0.47))
    arrow(ax, (0.28, 0.36), (0.28, 0.24))
    ax.plot([0.09, 0.035, 0.035], [0.135, 0.135, 0.815], color=AQUA, linewidth=0.8)
    arrow(ax, (0.035, 0.815), (0.09, 0.815), color=AQUA)
    ax.text(0.022, 0.47, "feedback (VLC outcomes)", rotation=90, fontsize=6, color=AQUA,
            va="center", ha="center")
    ax.set_title("(b) Per-packet decision loop", fontsize=7.5, pad=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time-s", type=float, default=300.0)
    parser.add_argument("--separate", action="store_true",
                        help="also save panels (a) and (b) as separate files for slides")
    args = parser.parse_args()
    style()
    if args.separate:
        fig, ax = plt.subplots(figsize=(COLUMN_IN, 4.0))
        panel_scene(ax, args.time_s)
        print(save(fig, ROOT, "fig1a_scene"))
        fig, ax = plt.subplots(figsize=(3.0, 3.6))
        panel_scene(ax, args.time_s, scale=1.35)
        print(save(fig, ROOT, "fig1a_scene_slide"))
        fig, ax = plt.subplots(figsize=(COLUMN_IN, 2.3))
        panel_loop(ax)
        print(save(fig, ROOT, "fig1b_loop"))
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(COLUMN_IN, 6.0),
                                      gridspec_kw={"height_ratios": [1.0, 0.58], "hspace": 0.52})
    panel_scene(top, args.time_s)
    panel_loop(bottom)
    print(save(fig, ROOT, "fig1_scene_and_loop"))


if __name__ == "__main__":
    main()
