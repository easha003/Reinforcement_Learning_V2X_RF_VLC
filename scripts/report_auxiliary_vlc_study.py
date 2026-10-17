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
        "per-emitter intensity. Bumper and roof designs use four declared receiver "
        "directions; added emitter activations are counted, but receiver hardware cost "
        "is not calibrated. Shared-scene blockers and buildings are retained. The diagnostic "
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
        "The very small density-10/30 propagation numbers reflect the numerical channel "
        "model on these sampled scenes; they are not measured rare-event probabilities. "
        "All four auxiliary designs and even the clear-roof ideal bound leave the "
        "density-20 floor at 1.182919e-4. Three observations of one pair account for this "
        "floor: the roof path is building-blocked in each observation. This is a limit "
        "of the evaluated direct-path designs and four-attempt RF model, not a universal "
        "impossibility result for hybrid RF/VLC.", "",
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
    lines.extend([
        "", "Here, best means minimum worst-density risk within the declared finite grid, "
        "not the globally optimal policy. The unscheduled rows retain the existing "
        "statistical RF access model. The scheduled rows impose explicit service inside "
        "a synchronized 10-ms window, including unserved attempts. This changes the access "
        "and timing model, not just the collision probability. Higher scheduled miss at "
        "densities 20/30 therefore does not establish that scheduling itself is harmful.",
        "", "### Separating offload gains from auxiliary hardware gains", "",
        "This matched comparison fixes the offload threshold at 1e-4 and the nominal RF "
        "attempt count at four. All columns use the existing statistical RF access model "
        "and the same scenes; only the admission rule and then the optical hardware model change.", "",
        "| Density | Fixed DUP-4, original VLC | Selective offload, original VLC | Selective offload, roof eight sectors | Auxiliary reduction relative to original-VLC offload |",
        "|---:|---:|---:|---:|---:|",
    ])
    for a in audit:
        matched = {p: next(r for r in resource if r["profile"] == p
                           and r["density"] == a["density"]
                           and r["offload_threshold"] == 1e-4 and r["rf_attempts"] == 4)
                   for p in ("control", selected)}
        control_risk = matched["control"]["unscheduled_mean_miss"]
        aux_risk = matched[selected]["unscheduled_mean_miss"]
        lines.append(f"| {a['density']} | {a['baseline_dup4']:.6e} | {control_risk:.6e} | "
                     f"{aux_risk:.6e} | {1 - aux_risk / control_risk:.2%} |")
    lines.extend([
        "", "Most of the improvement over fixed DUP-4 is already available in this "
        "oracle comparison with the original VLC hardware: admitting suitable packets "
        "to VLC-only removes RF load for other packets. The auxiliary model provides a "
        "further improvement, not the entire gain. The earlier RR joint-risk search "
        "returned heuristic candidates, not certified global optima; these better "
        "offload assignments show that its candidates were not an achievable-reliability "
        "floor. The separate propagation lower bound remains valid within its assumptions.",
        "", "The frozen fixed-DUP-4 density-30 baseline is 1.326707e-2. The earlier RR "
        "mixed-DUP-3/4 candidate was 1.303173e-2; these are different action assignments "
        "and must not be treated as the same baseline.",
    ])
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
    lines.extend([
        "", "At the selected model's 1e-4 offload threshold, increasing the nominal "
        "repetition count helps in the statistical RF access model:", "",
        "| Nominal RF attempts on non-offloaded usable rows | d10 | d20 | d30 |",
        "|---:|---:|---:|---:|",
    ])
    for n in (1, 2, 3, 4):
        values = " | ".join(f"{next(r['unscheduled_mean_miss'] for r in resource if r['profile'] == selected and r['offload_threshold'] == 1e-4 and r['rf_attempts'] == n and r['density'] == d):.6e}"
                            for d in (10, 20, 30))
        lines.append(f"| {n} | {values} |")
    lines.extend([
        "", "These evaluated residual actions are DUP-n, not a learned RF-only action "
        "mixture. RF-3/4 and DUP-3/4 can lower risk when repeated opportunities remain "
        "useful, but do not remove this building-blocked tail. Under explicit reservations, "
        "additional requested repetitions need not become additional served repetitions; "
        "at the selected threshold, the best scheduled mean is unchanged from nominal "
        "two through four attempts in these scenes.",
        "", "## Decision and next research question", "",
        "The AV0–AV8 numerical study is closed with a negative all-density feasibility "
        "verdict. AV3 hardware calibration remains open; no physical prototype, causal "
        "policy, or PPO result is claimed. The eight-sector design is a diagnostic "
        "coverage choice, not a demonstrated cost-optimal architecture.",
        "", "For the existing system, the most directly supported next question is how "
        "much of the original-VLC selective-offload gain a causal policy can retain. "
        "For the strict all-density 1e-4 objective, another direct lamp orientation is "
        "not supported by this screen. A next feasibility study would need a path around "
        "the building (for example, a relay or infrastructure path with both optical legs, "
        "latency, availability, and cost modeled), or a justified change to the RF "
        "propagation/attempt model. Neither option is validated here. Keep the Manhattan "
        "scene, collision effects, and half-duplex constraints; removing them would change "
        "the research question rather than demonstrate the required reliability.",
    ])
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
                  "[model contract](AUXILIARY_VLC_MODEL_CONTRACT.md). "
                  "Executed checks: [verification record](AUXILIARY_VLC_VERIFICATION.md).", ""])
    destination = root / "docs/AUXILIARY_VLC_OFFLOAD_RESULTS.md"
    destination.write_text("\n".join(lines), encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
