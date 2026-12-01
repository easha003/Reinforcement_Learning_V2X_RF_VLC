#!/usr/bin/env python3
"""Table II for the IV 2027 paper: steady-state results at one IEEE column width.

Columns are grouped by density; each group has the miss, the RF reservations per packet
and the RF change relative to the primary rule. Every value fits on one line, and the
paired 95% intervals are summarized once in the table note instead of per cell.
Inputs: the frozen steady-state analysis and paper/results/relative_rf.json
(scripts/paper_relative_rf.py). One formatter feeds three outputs, so the paper table and
both versions of the advisor deck always show the same numbers:

- paper/iv2027_draft/table2_results.tex  IEEE table float for the paper
- paper/results/table2_slide.tex         tabular for the Beamer deck
- paper/results/table2_cells.json        cells and note values for the PowerPoint deck
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "artifacts/evaluations/paper_final_test_v1/analysis_steady_state.json"
RELATIVE = ROOT / "paper/results/relative_rf.json"
PAPER_TABLE = ROOT / "paper/iv2027_draft/table2_results.tex"
SLIDE_TABLE = ROOT / "paper/results/table2_slide.tex"
CELLS = ROOT / "paper/results/table2_cells.json"
BUDGET = 5e-3
DENSITIES = (10, 20, 30)
ROWS = (("causal-t4-DUP-2", "Rule, DUP-2", "Rule, DUP-2"),
        ("causal-t3-DUP-4", "Rule, DUP-4", "Rule, DUP-4"),
        ("rf-lambda10", r"PPO, $\lambda{=}10$", "PPO, λ = 10"),
        ("rf-lambda30", r"PPO, $\lambda{=}30$", "PPO, λ = 30"),
        ("rf-lambda100", r"PPO, $\lambda{=}100$", "PPO, λ = 100"))
MINUS = "−"


def signed(value: float) -> str:
    text = f"{value:+.0f}"
    return "0" if text in ("+0", "-0") else text.replace("-", MINUS)


def tex(text: str) -> str:
    return text.replace(MINUS, "$-$").replace("–", "--")


def table_rows(groups: dict[str, Any], relative: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for name, label_tex, label_text in ROWS:
        cells = []
        for i in range(len(DENSITIES)):
            miss = groups[name]["miss"][i]
            cells.append({"text": f"{miss * 1e3:.1f}", "bold": miss > BUDGET})
            cells.append({"text": f"{groups[name]['rf'][i]:.2f}", "bold": False})
            change = signed(relative[name]["percent"][i]) if name in relative else "–"
            cells.append({"text": change, "bold": False})
        rows.append({"policy": name, "label_tex": label_tex, "label_text": label_text,
                     "cells": cells})
    return rows


def latex_rows(rows: list[dict[str, Any]]) -> str:
    lines = []
    for row in rows:
        cells = [rf"\textbf{{{tex(c['text'])}}}" if c["bold"] else tex(c["text"])
                 for c in row["cells"]]
        lines.append("    " + " & ".join([row["label_tex"], *cells]) + r"\\")
    return "\n".join(lines)


def tabular(rows: list[dict[str, Any]], gap: str) -> str:
    return (r"\begin{tabular}{@{}l rrr@{\hspace{" + gap + r"}}rrr@{\hspace{" + gap
            + r"}}rrr@{}}" + r"""
    \toprule
     & \multicolumn{3}{c}{10 veh/lane-km} & \multicolumn{3}{c}{20 veh/lane-km}
     & \multicolumn{3}{c}{30 veh/lane-km}\\
    \cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}
    Policy & Miss & RF & $\Delta$RF & Miss & RF & $\Delta$RF & Miss & RF & $\Delta$RF\\
    \midrule
""" + latex_rows(rows) + r"""
    \bottomrule
  \end{tabular}""")


def main() -> None:
    groups = json.loads(ANALYSIS.read_text(encoding="utf-8"))["steady_state"]
    relative = json.loads(RELATIVE.read_text(encoding="utf-8"))
    steady = relative["steady_state"]
    rows = table_rows(groups, steady)
    # one statement for all intervals: widest half-width, and which ones include zero
    half = max(max(hi - p, p - lo) for row in steady.values()
               for p, (lo, hi) in zip(row["percent"], row["percent_95"]))
    straddle = [(n, d) for n, row in steady.items() for d, (lo, hi) in
                zip(DENSITIES, row["percent_95"]) if lo <= 0 <= hi]
    if straddle != [("rf-lambda10", 20)]:
        raise ValueError(f"note text assumes one interval spans zero, found {straddle}")
    full_windows = [signed(p) for p in relative["full_windows"]["rf-lambda30"]["percent"]]

    PAPER_TABLE.write_text(r"""\begin{table}[t]
  \caption{Steady-State Miss Probability and RF Reservations per Packet on the Test Traces}
  \label{tab:results}
  \centering
  \footnotesize
  \setlength{\tabcolsep}{2.6pt}
  """ + tabular(rows, "8pt") + r"""

  \smallskip
  \parbox{\columnwidth}{\raggedright\scriptsize Steady state: periods 2--8 of each 0.8-s
  window; PPO: mean of five seeds. Miss in $10^{-3}$; bold: above the budget
  $d=5\times10^{-3}$. RF: reservations per packet. $\Delta$RF: change in RF relative to
  the DUP-2 rule, in \%; all paired 95\% bootstrap intervals lie within $\pm""" + f"{half:.1f}"
                           + r"""$
  percentage points and exclude zero, except PPO $\lambda=10$ at 20 veh/lane-km.}
\end{table}
""", encoding="utf-8")
    SLIDE_TABLE.write_text("% Generated by scripts/paper_table2.py; edit the script, not this file.\n"
                           + tabular(rows, "16pt").replace("\n  \\end{tabular}", "\n\\end{tabular}")
                           + "\n", encoding="utf-8")
    CELLS.write_text(json.dumps({"rows": rows, "interval_halfwidth": round(half, 1),
                                 "full_windows_lambda30": full_windows}, indent=2,
                                ensure_ascii=False) + "\n", encoding="utf-8")
    for path in (PAPER_TABLE, SLIDE_TABLE, CELLS):
        print(path)


if __name__ == "__main__":
    main()
