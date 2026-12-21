"""Verify raw MB assay recordings and calculate paired screening outcomes and plots."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from src.circuits import sha
from src.phase31.assay_plan import AUDIT, DURATION, END, PLAN, POPS, START, inventory, pulses_for
from src.phase31.assay_run import RAW, jobs_for, population_masks

ODORS = ("ethyl_propionate", "2_3_butanedione")
PATH = dict(zip(ODORS, ("DM1", "VA2")))
CORE = ("KC", "PAM", "PPL1", "APL", "DPM", "MBON")


def interval(values):
    n = len(values)
    center = float(np.mean(values)) if n else None
    if n < 2:
        return {"n": n, "mean": center, "lo95": None, "hi95": None}
    gap = float(student_t.ppf(0.975, df=n - 1) * np.std(values, ddof=1) / np.sqrt(n))
    return {"n": n, "mean": center, "lo95": center - gap, "hi95": center + gap}


def jaccard(a, b):
    union = a | b
    return len(a & b) / len(union) if union else None


def load_trials(plan, raw):
    trials, absent = {}, []
    protocol_hash = sha(PLAN)
    for split, case, seed in jobs_for(plan, ("reference", "calibration", "heldout")):
        name = case["name"]
        trial = raw / split / f"{name}__{seed}"
        if not (trial / "trial.json").exists():
            absent.append([split, name, seed])
            continue
        metadata = json.loads((trial / "trial.json").read_text())
        archive = trial / "record.npz"
        if (sha(archive) != metadata["archive_sha256"] or metadata["protocol_sha256"] != protocol_hash
                or (metadata["cells"], metadata["edges"], metadata["duration_ticks"]) != (127400, 14687178, DURATION)):
            raise ValueError(f"Invalid evidence file {trial}")
        with np.load(archive, allow_pickle=False) as data:
            ids, ticks = data["spike_ids"], data["spike_ticks"]
            cmds = list(zip(data["command_ticks"], data["command_ids"]))
            if cmds != pulses_for(plan, case, seed) or len(ticks) != metadata["spikes"]:
                raise ValueError(f"Invalid trace event counts {trial}")
            window = metadata["window_ticks"]
            in_window = (ticks >= window[0]) & (ticks < window[1])
            rows = {"meta": metadata, "record": archive, "ids": ids, "ticks": ticks,
                    "spike_counts": dict(zip(*np.unique(ids[in_window], return_counts=True)))}
            trials[(split, name, seed)] = rows
    return trials, absent


def responders(row, blank, roots):
    return {root for root, n in row["spike_counts"].items()
            if root in roots and n > blank["spike_counts"].get(root, 0)}


def summarize(plan, trials, absent, root_groups):
    endpoints = {}
    for case in plan["cases"]:
        name = case["name"]
        entry = endpoints[name] = {}
        for split in ("reference", "calibration", "heldout"):
            subset = [row for (s, n, _), row in trials.items() if (s, n) == (split, name)]
            if not subset:
                continue
            keys = [*POPS, *(k for k in root_groups if k.startswith(("PN_", "ORN_"))),
                    *[key for key in root_groups if key.startswith("reviewed-type/")]]
            stat = {}
            for pop in keys:
                population = [item["meta"]["population"][pop] for item in subset]
                pairs = [(row, trials[(split, "blank", row["meta"]["seed"])]) for row in subset
                         if (split, "blank", row["meta"]["seed"]) in trials]
                fractions = [len(responders(row, blank, root_groups[pop])) / len(root_groups[pop]) for row, blank in pairs]
                stat[pop] = {
                    "total_spikes": int(sum(m["spikes"] for m in population)),
                    "rate_hz_per_cell": interval([m["firing_hz_per_cell"] for m in population]),
                    "fraction_above_blank": interval(fractions),
                    "first_latency_ms": interval([m["latency_ms"] for m in population if m["latency_ms"] is not None]),
                }
            entry[split] = {"n": len(subset), "population": stat,
                            "min_max_total_spikes": [min(row["meta"]["spikes"] for row in subset), max(row["meta"]["spikes"] for row in subset)],
                            "max_global_active_fraction": max(row["meta"]["global_active_fraction"] for row in subset),
                            "direct_positives_passed": [row["meta"]["direct_control_passed"] for row in subset if case["kind"] == "direct"],
                            "frozen_parity": [row["meta"]["frozen_parity"] for row in subset if split == "reference"]}
            if case["kind"] in ("orn", "pn"):
                entry[split]["whole_brain_recovery_spikes"] = interval([int((row["ticks"] >= END).sum()) for row in subset])
                entry[split]["whole_brain_last_spike_tick"] = [int(row["ticks"][-1]) if len(row["ticks"]) else None for row in subset]
                entry[split]["cognate_PN_rate_divided_by_ORN_rate"] = {
                    f"{pathway}_{side}": interval([
                        row["meta"]["population"][f"PN_{pathway}_{side}"]["firing_hz_per_cell"] / orn_rate
                        for row in subset if (orn_rate := row["meta"]["population"][f"ORN_{pathway}_{side}"]["firing_hz_per_cell"]) > 0
                    ]) for pathway in case["rates_hz"] for side in case["sides"]
                }

    def compare_metrics(name, control, population, key):
        delta = []
        for seed in plan["splits"]["heldout"]:
            a = trials.get(("heldout", name, seed))
            b = trials.get(("heldout", control, seed))
            if a is not None and b is not None:
                delta.append(a["meta"]["population"][population][key] - b["meta"]["population"][population][key])
        return interval(delta)

    contrasts = {}
    for name in ODORS:
        comparisons = {"PN_vs_shuffle": {side: compare_metrics(name, name + "_identity_shuffle", f"PN_{PATH[name]}_{side}", "firing_hz_per_cell")
                                          for side in ("left", "right")},
                       "PN_vs_sham": {side: compare_metrics(name, "sham", f"PN_{PATH[name]}_{side}", "firing_hz_per_cell")
                                      for side in ("left", "right")}}
        for pop in ("KC", "MBON"):
            for control in ("sham", name + "_identity_shuffle", name + "_APL_off"):
                comparisons[f"{pop}_vs_{control}"] = compare_metrics(name, control, pop, "responsive_fraction")
            comparisons[f"{pop}_APL_off_minus_intact_Hz_per_cell"] = compare_metrics(name + "_APL_off", name, pop, "firing_hz_per_cell")
        contrasts[name] = comparisons
    for pathway in ("DM1", "VA2"):
        for condition in (f"{pathway}_bilateral_50", f"{pathway}_PN_bypass", f"{pathway}_left_50", f"{pathway}_right_50"):
            contrasts[condition] = {pop: compare_metrics(condition, "sham", pop, "firing_hz_per_cell")
                                   for pop in ("KC", "MBON", f"PN_{pathway}_left", f"PN_{pathway}_right")}
        for side in ("left", "right"):
            contrasts[f"{pathway}_bilateral_minus_{side}"] = {
                pop: compare_metrics(f"{pathway}_bilateral_50", f"{pathway}_{side}_50", pop, "responsive_fraction")
                for pop in ("KC/left", "KC/right", "MBON/left", "MBON/right")}
    for condition in ("DM1_PN_negative_input_off", "DM1_PN_KC_half_gain"):
        contrasts[condition] = {pop: compare_metrics(condition, "DM1_bilateral_50", pop, "firing_hz_per_cell")
                               for pop in ("KC", "MBON", "PN_DM1_left", "PN_DM1_right")}

    # Build templates using calibration seeds only, then evaluate held-out seed
    # pairs against the same fixed templates to avoid overlap among estimands.
    pattern = {}
    for pop in ("KC", "MBON"):
        templates = {odor: set().union(*(responders(trials[("calibration", odor, seed)],
                                                    trials[("calibration", "blank", seed)], root_groups[pop])
                                          for seed in plan["splits"]["calibration"]
                                          if ("calibration", odor, seed) in trials and ("calibration", "blank", seed) in trials))
                     for odor in ODORS}
        comparison = {"intact": [], "shuffle": [], "APL_off": []}
        selectivity = []
        stronger_than_shuffle = []
        overlap_change = []
        for seed in plan["splits"]["heldout"]:
            blank = trials.get(("heldout", "blank", seed))
            if blank is None:
                continue
            matched = {}
            overlaps = {}
            for mode, suffix in (("intact", ""), ("shuffle", "_identity_shuffle"), ("APL_off", "_APL_off")):
                if any(("heldout", odor + suffix, seed) not in trials for odor in ODORS):
                    continue
                sets = [responders(trials[("heldout", odor + suffix, seed)], blank, root_groups[pop]) for odor in ODORS]
                overlaps[mode] = jaccard(*sets)
                comparison[mode].append(overlaps[mode])
                same = [jaccard(templates[odor], cells) for odor, cells in zip(ODORS, sets)]
                other = [jaccard(templates[odor], cells) for odor, cells in zip(reversed(ODORS), sets)]
                if None not in [*same, *other]:
                    matched[mode] = float(np.mean(same) - np.mean(other))
            if "intact" in matched:
                selectivity.append(matched["intact"])
                if "shuffle" in matched:
                    stronger_than_shuffle.append(matched["intact"] - matched["shuffle"])
            if overlaps.get("intact") is not None and overlaps.get("APL_off") is not None:
                overlap_change.append(overlaps["APL_off"] - overlaps["intact"])
        pattern[pop] = {"odor_jaccard_by_seed": comparison, "same_minus_other_template_jaccard": interval(selectivity),
                        "selectivity_minus_shuffled": interval(stronger_than_shuffle),
                        "APL_off_minus_intact_cross_odor_jaccard": interval(overlap_change),
                        "template_sizes": {odor: len(pattern) for odor, pattern in templates.items()}}

    def positive(test):
        return test["n"] == 5 and test["lo95"] is not None and test["lo95"] > 0

    passes_odor = not absent and all(positive(row) for odor in ODORS for control in ("PN_vs_sham", "PN_vs_shuffle")
                                    for row in contrasts[odor][control].values())
    passes_odor &= all(positive(pattern[p]["same_minus_other_template_jaccard"]) and
                      positive(pattern[p]["selectivity_minus_shuffled"]) and
                      all(positive(contrasts[o][f"{p}_vs_sham"]) for o in ODORS) for p in ("KC", "MBON"))
    silent = {case: {split: [pop for pop in CORE if row["population"][pop]["total_spikes"] == 0]
                     for split, row in splits.items()} for case, splits in endpoints.items()}
    direct = [row for row in trials.values() if row["meta"]["kind"] == "direct"]
    blank_sham = [row for row in trials.values() if row["meta"]["kind"] in ("blank", "sham")]
    calibration_t = [row["record"].stat().st_mtime for (split, _, _), row in trials.items() if split == "calibration"]
    heldout_t = [row["record"].stat().st_mtime for (split, _, _), row in trials.items() if split == "heldout"]
    return {"protocol_sha256": sha(PLAN), "trial_count": len(trials), "absent": absent,
            "execution_checks": {"direct_pass_count": sum(row["meta"]["direct_control_passed"] is True for row in direct),
                                 "direct_total": len(direct), "blank_sham_silent_count": sum(not len(row["ticks"]) for row in blank_sham),
                                 "blank_sham_total": len(blank_sham),
                                 "calibration_recorded_before_heldout": max(calibration_t) <= min(heldout_t) if calibration_t and heldout_t else None},
            "odor_path_gate_passed": passes_odor, "condition_results": endpoints,
            "paired_heldout_effects": contrasts, "patterns": pattern, "silent_core_by_condition_and_split": silent,
            "reference_fixture_checks": {name: endpoints[name].get("reference", {}).get("frozen_parity", [])
                                         for name in ("frozen_sugar100", "frozen_water160")}}


def write_tables(trials, out):
    # Use reproducible gzip headers so identical evidence generates identical tables.
    fields = ["split", "condition", "seed", "population", "n", "spikes", "firing_hz_per_cell", "active_cells",
              "latency_ms", "pre_spikes", "recovery_spikes", "responsive_fraction"]
    with gzip.GzipFile(out / "assay_populations.csv.gz", mode="wb", mtime=0) as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for (split, name, seed), row in trials.items():
                for pop, metric in row["meta"]["population"].items():
                    writer.writerow({"split": split, "condition": name, "seed": seed, "population": pop, **metric})
    trace_fields = ["split", "condition", "seed", "root_id", "max_v_mV", "min_v_mV", "max_g_mV", "min_g_mV",
                    "excitatory_arrival_total_mV", "inhibitory_arrival_total_mV"]
    with gzip.GzipFile(out / "assay_traces.csv.gz", mode="wb", mtime=0) as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=trace_fields)
            writer.writeheader()
            for (split, name, seed), row in trials.items():
                for trace in row["meta"]["trace_summary"]:
                    writer.writerow({"split": split, "condition": name, "seed": seed, **trace})
    with (out / "assay_trials.csv").open("w", newline="") as handle:
        fields = ["split", "case", "seed", "variant", "variant_edges", "spikes", "active_cells", "global_active_fraction",
                  "planned_synthetic_pulses", "delivered_pulses", "suppressed_pulses", "target_spikes_at_next_tick",
                  "direct_control_passed", "pulse_hash", "delivered_hash", "spike_sha256", "archive_sha256", "simulation_wall_s"]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in trials.values():
            writer.writerow(row["meta"])


def figures(trials, out, roots, plan):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "#ffffff", "axes.titleweight": "semibold"})
    columns = (("reference", "frozen_water160", 11), ("heldout", "DM1_bilateral_50", plan["splits"]["heldout"][0]),
               ("heldout", "VA2_PN_bypass", plan["splits"]["heldout"][0]),
               ("heldout", "direct_KC_left", plan["splits"]["heldout"][0]))
    selected = [trials[key] for key in columns if key in trials]
    if not selected:
        return
    fig, axes = plt.subplots(2, len(selected), figsize=(3.75 * len(selected), 5.2), layout="constrained", squeeze=False)
    labels = ["MN9", "ALPN", "KC", "PAM", "PPL1", "APL", "DPM", "MBON"]
    colors = ["#cd6540", "#333063", "#005d79", "#107b69", "#207e78", "#ba7245", "#6e5396", "#a24e66"]
    for i, row in enumerate(selected):
        meta = row["meta"]
        x = axes[0, i]
        if meta["kind"] not in ("native_taste", "frozen_taste"):
            x.axvspan(200, 600, color="#ebf0f3", zorder=0)
        for j, (pop, color) in enumerate(zip(labels, colors)):
            active = sorted(set(map(int, row["ids"])) & roots[pop])
            index = {rid: k for k, rid in enumerate(active)}
            marks = [(tick / 10, j + 0.62 * (index[rid] + 1) / (len(active) + 1))
                     for tick, rid in zip(row["ticks"], row["ids"]) if rid in index]
            if marks:
                xx, yy = zip(*marks)
                x.scatter(xx, yy, marker="|", color=color, alpha=0.85, s=12, linewidths=0.7)
        x.set(ylim=(-0.1, len(labels)), yticks=np.arange(len(labels)) + 0.31, yticklabels=labels if i == 0 else [],
              xlim=(0, 1000), title=meta["case"].replace("_", " ") + f"\nseed {meta['seed']}")
        axis = axes[1, i]
        with np.load(row["record"], allow_pickle=False) as data:
            sample_ids = data["trace_ids"]
            voltages = data["voltage_mV"]
            peak = dict(zip(sample_ids, voltages.max(axis=1)))
            active_lookup = {int(rid): int(n) for rid, n in zip(*np.unique(row["ids"], return_counts=True))}
            picked = []
            for p in ("KC", "ALPN", "MN9"):
                available = sorted(roots[p] & set(sample_ids), key=lambda rid: (-active_lookup.get(rid, 0), -peak[rid], rid))
                if available:
                    picked.append((p, available[0]))
            if meta["kind"] not in ("native_taste", "frozen_taste"):
                axis.axvspan(200, 600, color="#ebf0f3", zorder=0)
            for (pop, rid), color in zip(picked, ("#005d79", "#333063", "#cd6540")):
                values = voltages[np.flatnonzero(sample_ids == rid)[0]]
                axis.plot(data["trace_ticks"] / 10, values, color=color, lw=0.9, label=f"{pop} · {str(rid)[-6:]}")
            axis.axhline(-45, ls=":", color="#798081", lw=0.85)
            axis.legend(loc="lower left", frameon=False, labelspacing=0.25, fontsize=8)
        axis.set(xlim=(0, 1000), xlabel="Simulation time (ms)", ylabel="Membrane voltage (mV)" if i == 0 else "")
    fig.suptitle("Full C0 assay recordings  |  spikes and measured membrane state", fontsize=14)
    fig.savefig(out / "assay_activity.png", dpi=150)
    plt.close(fig)

    seed = plan["splits"]["heldout"][0]
    k = ("heldout", "ethyl_propionate", seed)
    if k not in trials:
        return
    cases = ("ethyl_propionate", "ethyl_propionate_identity_shuffle", "ethyl_propionate_APL_off", "sham")
    fig, axes = plt.subplots(3, 1, figsize=(7.8, 6), layout="constrained", sharex=True)
    edges = np.arange(0, DURATION + 1, 100)
    names = ("Synthetic ethyl propionate", "Identity shuffle", "APL output silenced", "Sham")
    for pop, axis in zip(("ALPN", "KC", "MBON"), axes):
        axis.axvspan(200, 600, color="#ebf0f3", zorder=0)
        for case, name, color in zip(cases, names, ("#005d79", "#b84c30", "#7754a5", "#374754")):
            row = trials.get(("heldout", case, seed))
            if row is None:
                continue
            counts, _ = np.histogram(row["ticks"][np.isin(row["ids"], list(roots[pop]))], bins=edges)
            axis.stairs(counts / (len(roots[pop]) * 0.01), edges / 10, label=name, color=color, lw=1.2)
        axis.set(xlim=(0, 1000), ylabel=f"{pop}\nHz per cell")
    axes[-1].set_xlabel("Simulation time (ms)")
    axes[0].legend(frameon=False, loc="upper left", fontsize=8)
    fig.suptitle(f"Full C0 response and recovery  |  held-out seed {seed}", fontsize=14)
    fig.savefig(out / "assay_recovery.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=AUDIT)
    parser.add_argument("--allow-partial", action="store_true", help="Summarize completed trials and list missing trials")
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text())
    trials, absent = load_trials(plan, args.raw)
    if absent and not args.allow_partial:
        raise ValueError(f"Missing {len(absent)} trials, first: {absent[0]}")
    table = inventory()
    roots = {name: set(table.index[idx]) for name, idx in population_masks(table, plan).items()}
    result = summarize(plan, trials, absent, roots)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "assay_results.json").write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
    write_tables(trials, args.out)
    figures(trials, args.out, roots, plan)
    print(f"Verified {len(trials)} raw recordings. Missing {len(absent)}. Odor pathway gate: {result['odor_path_gate_passed']}")


if __name__ == "__main__":
    main()
