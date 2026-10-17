#!/usr/bin/env python3
"""Build the AV0–AV8 review report from saved results, without rerunning scenes."""

from __future__ import annotations

from pathlib import Path

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import read_json, sha256


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output = root / "artifacts/evaluations/auxiliary_vlc"
    study = read_json(output / "study.json")
    propagation = read_json(output / "propagation.json")["rows"]
    resource = read_json(output / "resources.json")["rows"]
    audit = read_json(output / "hard_states.json")["densities"]
    selected = study["selected_model_profile"]["id"]
    passes = study["all_density_mean_target_met_in_evaluated_model"]
    lines = [
        "# Auxiliary VLC offload: AV0–AV8 results", "",
        "The declared validation study is complete. " + (
            "An evaluated model configuration meets the all-density mean target."
            if passes else "No evaluated configuration meets the all-density mean target."
        ), "",
        "Measured auxiliary hardware and a deployable admission/coordination policy remain "
        "unvalidated. AV3 provides an explicit physical-model sensitivity, not new calibration. "
        "AV7 provides an ideal centralized reservation diagnostic, not a full MAC. "
        "PPO training is not authorized by this result; the test split remains closed.", "",
        "## Stage closure", "", "| Stage | Outcome |", "|---|---|",
    ]
    lines.extend(f"| {stage} | {status} |" for stage, status in study["stage_status"].items())
    lines.extend([
        "", "## AV1: baseline and difficult states", "",
        "All nine windows / 144 frames use the same validation scenes and RF channel draws. "
        "The matched DUP-4 baseline reproduces the frozen VD1 results.", "",
        "| Density | Pair-frame rows | Matched DUP-4 mean miss | Rows with RF-4 propagation risk ≥ 1e-4 | Building-blocked roof rays among those rows |",
        "|---:|---:|---:|---:|---:|",
    ])
    for a in audit:
        hard = a["hard_rows"]
        lines.append(f"| {a['density']} | {a['rows']} | {a['baseline_dup4']:.6e} | {len(hard)} | "
                     f"{sum(r['roof_blockage']['building'] for r in hard)} |")
    lines.extend([
        "", "Rows are repeated observations of the same mobility traces; counts are not "
        "independent rare-event samples. A building-blocked direct path cannot be recovered "
        "by merely rotating an emitter, widening a detector, or moving the equipment to the "
        "vehicle roof. The clear-roof ideal bound isolates that remaining obstruction.",
        "", "## AV2–AV4: optical architecture screen", "",
        "Four auxiliary designs reuse the same modeled intensity envelope and original "
        "per-emitter power. Bumper and roof designs use four explicitly costed receiver "
        "directions. Shared-scene blockers and buildings are retained. The diagnostic "
        "clear-roof bound is excluded from physical candidate selection.", "",
        "| Profile | d10 propagation miss | d20 propagation miss | d30 propagation miss | Worst standalone VLC miss |",
        "|---|---:|---:|---:|---:|",
    ])
    for profile in dict.fromkeys(r["profile"] for r in propagation):
        rows = [next(r for r in propagation if r["profile"] == profile and r["density"] == d)
                for d in (10, 20, 30)]
        values = " | ".join(f"{r['hybrid_lower_bound']:.6e}" for r in rows)
        worst_vlc = max(r["fixed_action_propagation_risks"]["VLC"] for r in rows)
        lines.append(f"| {profile} | {values} | {worst_vlc:.6e} |")
    lines.extend([
        "", f"Selected diagnostic candidate: `{selected}`. Rule: {study['selection_rule']}.",
        "", "Propagation is an optimistic lower bound with no RF access losses. A failure "
        "here cannot be repaired by collision coordination or adding carriers while keeping "
        "the same propagation paths and RF attempt limit. A passing propagation screen alone "
        "does not establish end-to-end feasibility.", "",
        "## AV5–AV8: selective offload and actual reservations", "",
        "Each row below uses one common threshold/attempt setting across all densities. "
        "The nominal RF attempt count applies to usable rows; unavailable observations "
        "retain DUP-4. Admission uses current channel truth and is an oracle bound.", "",
        "| Profile / access | Offload threshold | Nominal RF attempts | d10 | d20 | d30 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for name, best in study["best_common_profiles"].items():
        risks = " | ".join(f"{float(best['densities'][str(float(d))]):.6e}" for d in (10, 20, 30))
        lines.append(f"| {name} | {best['offload_threshold']} | {best['rf_attempts']} | {risks} |")
    best = study["best_common_profiles"][f"{selected}/scheduled"]
    rows = [r for r in resource if r["profile"] == selected
            and r["offload_threshold"] == best["offload_threshold"]
            and r["rf_attempts"] == best["rf_attempts"]]
    lines.extend([
        "", "For the selected candidate's best scheduled setting:", "",
        "| Density | VLC-only fraction | Requested RF attempts/packet | Served RF attempts/packet | Mean local utilization (100 ms) | Frames failing endpoint demand bound | Frames failing clique demand bound |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in rows:
        lines.append(f"| {r['density']:g} | {r['vlc_only_fraction']:.2%} | "
                     f"{r['mean_requested_rf_attempts']:.4f} | {r['mean_served_rf_attempts']:.4f} | "
                     f"{r['mean_local_utilization_100ms']:.4f} | "
                     f"{r['endpoint_bound_failed_frames']}/{r['frames']} | "
                     f"{r['clique_bound_failed_frames']}/{r['frames']} |")
    lines.extend([
        "", "Five 2-ms slots and four complete RF carriers are used inside the 10-ms deadline. "
        "Every reservation is checked against the 200-m conflict graph and shared endpoint "
        "constraints. Unserved RF attempts are counted in the miss calculation. Bounds "
        "certify that a requested reservation set cannot fit, not that every alternative "
        "packet-level policy must fail. Greedy allocation failure alone is inconclusive.",
        "", "The previous claim that neighborhood utilization above one necessarily prevents "
        "collision-free scheduling was too strong. The historical quantity averages over "
        "100 ms, and a neighborhood need not be a clique. Explicit conflicts, deadlines, "
        "endpoint constraints, and admission losses determine scheduling feasibility.",
        "", "## RF-3/RF-4 versus DUP-3/DUP-4", "",
        "These are fixed-action propagation risks for the selected auxiliary model. Access "
        "risk and scheduling are reported separately above; changing action frequency in PPO "
        "cannot defeat a failed propagation lower bound.", "",
        "| Density | RF-3 | RF-4 | DUP-3 | DUP-4 |", "|---:|---:|---:|---:|---:|",
    ])
    for r in propagation:
        if r["profile"] == selected:
            values = " | ".join(f"{r['fixed_action_propagation_risks'][a]:.6e}"
                                for a in ("RF-3", "RF-4", "DUP-3", "DUP-4"))
            lines.append(f"| {r['density']} | {values} |")
    lines.extend(["", "## Claim limits", ""])
    lines.extend(f"- {limit}" for limit in study["claim_limits"])
    lines.extend([
        "- Additional emitter cost is reported in normalized activation units; receiver "
        "hardware and electrical energy have not been calibrated.",
        "- The optical phase requires 4.8 ms per packet for an auxiliary design. Multiple "
        "packets sharing one emitter can create optical scheduling/interference constraints "
        "not included in this optimistic comparison.",
        "", "## Evidence and reproduction", "",
        "The full numerical artifacts and PNG/PDF figures remain local under "
        "`artifacts/evaluations/auxiliary_vlc/`; the readable report and implementation "
        "are version controlled. Reproduction uses `PYTHONPATH=src` and the project Python.",
        "", "```sh",
        "PYTHONPATH=src ../.venv/bin/python scripts/run_auxiliary_vlc_study.py capture --trace-root /path/to/artifacts/traces",
        "PYTHONPATH=src ../.venv/bin/python scripts/run_auxiliary_vlc_study.py evaluate",
        "PYTHONPATH=src ../.venv/bin/python scripts/plot_auxiliary_vlc_results.py",
        "PYTHONPATH=src ../.venv/bin/python scripts/report_auxiliary_vlc_study.py",
        "```", "",
        "Source/code drift is rejected for resumption; preserve any existing output "
        "directory before a fresh capture with changed source code.", "",
        "| Artifact | SHA-256 |", "|---|---|",
    ])
    for name in ("snapshot_manifest.json", "hard_states.json", "propagation.json", "resources.json", "study.json"):
        lines.append(f"| {name} | `{sha256(output / name)}` |")
    lines.extend(["", "Architecture rationale and full assumptions: "
                  "[model contract](AUXILIARY_VLC_MODEL_CONTRACT.md).", ""])
    destination = root / "docs/AUXILIARY_VLC_OFFLOAD_RESULTS.md"
    destination.write_text("\n".join(lines), encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
