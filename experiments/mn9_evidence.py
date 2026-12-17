"""Verify portable benchmark evidence and regenerate publication figures offline."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
import numpy as np
import pandas as pd

from src.circuits import sha
from src.mn9_benchmark import summarize
from src.mn9_metrics import score_trial
from src.mn9_models import aggregate, predict
from src.mn9_protocol import (
    RESULTS, event_counts, load_config, official_ids, pulse_features, stimulus_hash, write_json,
)

COLORS = dict(C0="#18181b", M1="#0072B2", M2="#D55E00", M3="#009E73", M4="#AA4499")
MODELS = ["M1", "M2", "M3", "M4"]
CONDITIONS = ["sugar80", "water120", "sugar160"]
CONDITION_LABELS = ["Sugar 80 Hz", "Water 120 Hz", "Sugar 160 Hz*"]


def read_evidence():
    config = load_config()
    manifest = json.loads((RESULTS / "evaluation_manifest.json").read_text())
    if (sha(RESULTS / "fit_freeze.json") != manifest["fit_freeze_sha256"]
            or any(sha(RESULTS / name) != checksum for name, checksum in manifest["artifacts"].items())):
        raise ValueError("Portable evidence failed the evaluation-manifest checks")
    cases = pd.read_csv(RESULTS / "case_manifest.csv")
    cases["trial_key"] = cases.apply(lambda r: f"{r['split']}/{r.condition}/{r.seed}", axis=1)
    counts = pd.read_csv(RESULTS / "counts_5ms.csv.gz").merge(
        cases[["trial_key", "split", "condition", "seed"]], on="trial_key", validate="many_to_one"
    )
    return config, cases, counts, pd.read_csv(RESULTS / "trial_metrics.csv")


def verify(config, cases, counts, scores):
    fitted = json.loads((RESULTS / "fitted_models.json").read_text())
    freeze = json.loads((RESULTS / "fit_freeze.json").read_text())
    for name, digest in freeze["frozen_files"].items():
        if sha(RESULTS / name) != digest:
            raise ValueError(f"Freeze checksum failed: {name}")
    design = json.loads((RESULTS / "stimulus_design.json").read_text())
    upstream = ROOT / ".external/shiu/figures.ipynb"
    if upstream.exists():
        if sha(upstream) != freeze["inputs"][str(upstream.relative_to(ROOT))]:
            raise ValueError("Upstream stimulus definitions changed")
        for source, ids in design["root_ids"].items():
            np.testing.assert_array_equal(np.asarray(ids, dtype=np.int64), official_ids(source))
    pulse_rows = pd.read_csv(RESULTS / "stimulus_pulses.csv.gz").groupby("trial_key")
    events = pd.read_csv(RESULTS / "mn9_events.csv.gz").groupby(["split", "condition", "seed", "model"])
    count_groups = counts.groupby(["trial_key", "model"])
    scores = scores.set_index(["condition", "seed", "model"])
    steps = config["predict_step_ticks"]
    ticks = round(config["duration_s"] / config["simulation_tick_s"])
    factor = config["evaluation_bin_ticks"] // steps
    bin_s = config["evaluation_bin_ticks"] * config["simulation_tick_s"]
    for row in cases.itertuples():
        ids = np.asarray(design["root_ids"][row.source], dtype=np.int64)
        a = pulse_rows.get_group(row.trial_key)
        pulse = np.zeros((len(ids), ticks), dtype=np.uint8)
        indices = pd.Index(ids).get_indexer(a.root_id)
        if np.any(indices < 0):
            raise ValueError("Unknown stimulus ID")
        pulse[indices, a.tick] = 1
        if pulse.sum() != len(a) or stimulus_hash(ids, pulse) != row.pulse_sha256:
            raise ValueError("Stimulus mismatch")
        if row.m1_pulse_sha256 != row.pulse_sha256:
            raise ValueError("Mismatch in recorded C4 stimulus delivery")
        x = pulse_features(pulse, row.source, steps)
        for model in ["C0", *MODELS, "constant"]:
            saved = count_groups.get_group((row.trial_key, model)).sort_values("step")
            y = saved[["mn9_1", "mn9_2"]].to_numpy()
            if model in ("C0", "M1"):
                key = (row.split, row.condition, row.seed, model)
                if key in events.groups:
                    spikes = events.get_group(key)
                    expected = event_counts(spikes.root_id.to_numpy(), spikes.tick.to_numpy(), config)
                else:
                    expected = np.zeros((ticks // steps, 2))
            elif model == "constant":
                expected = np.broadcast_to(freeze["diagnostic_per_step_mean"][row.source], y.shape)
            else:
                expected, _ = predict(model, x, fitted[model]["specification"])
            np.testing.assert_allclose(y, expected, rtol=2e-12, atol=1e-14)
            if model == "C0":
                reference = aggregate(y, factor)
            elif row.split == "test":
                metrics = score_trial(reference, aggregate(y, factor), bin_s)
                metrics.pop("onset")
                for name, value in metrics.items():
                    np.testing.assert_allclose(scores.loc[(row.condition, row.seed, model), name], value)
    summary, paired = summarize(scores.reset_index().to_dict("records"), config)
    for name, rows in (("summary.csv", summary), ("paired_vs_m1.csv", paired)):
        pd.testing.assert_frame_equal(pd.read_csv(RESULTS / name), pd.DataFrame(rows),
                                      check_dtype=False, rtol=2e-12, atol=1e-14)
    write_json(RESULTS / "portable_verification.json", {
        "trials": len(cases), "exact_stimulus_files_reconstructed": len(cases),
        "count_series_checked": len(count_groups), "test_scores_checked": len(scores),
        "aggregate_and_paired_rows_checked": len(summary) + len(paired),
        "stimulus_design_sha256": sha(RESULTS / "stimulus_design.json"),
        "from_tracked_artifacts": True,
    })


def plot_evidence(config, cases, counts, scores):
    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#27272a", "axes.titleweight": "bold", "figure.dpi": 120,
        "savefig.dpi": 240, "svg.fonttype": "none",
    })
    folder = RESULTS / "figures"
    folder.mkdir(exist_ok=True)

    def save(figure, name):
        for extension in ("png", "svg"):
            figure.savefig(folder / f"{name}.{extension}", bbox_inches="tight")
        plt.close(figure)

    summary = pd.read_csv(RESULTS / "summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    fields = [("rate_rmse_hz", "Whole-trial rate RMSE (Hz)"),
              ("bin_rmse_count", "20 ms count RMSE"),
              ("onset_capped_mae_ms", "Onset MAE with misses (ms)")]
    for ax, (field, label) in zip(axes, fields):
        for i, model in enumerate(MODELS):
            row = summary[(summary.model == model) & (summary.condition == "all")
                          & (summary.metric == field)].iloc[0]
            y = scores.loc[scores.model == model, field].to_numpy()
            ax.scatter(np.linspace(i - .16, i + .16, len(y)), y, s=12,
                       color=COLORS[model], alpha=.32, linewidth=0)
            ax.errorbar(i, row["mean"], yerr=[[row["mean"] - row.ci95_low], [row.ci95_high - row["mean"]]],
                        color=COLORS[model], marker="o", capsize=4, markersize=6, zorder=5)
        ax.set(xticks=range(4), xticklabels=MODELS, ylabel=label)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=.18)
    fig.suptitle("MN9 prediction errors on 15 final test trials", x=.01, ha="left", fontsize=15, weight="bold")
    fig.supxlabel("Small points: seeded trials. Large points: mean and 95% trial bootstrap interval.", fontsize=9)
    save(fig, "test_fidelity")

    test = counts[(counts.split == "test") & (counts.model != "constant")].copy()
    test["bin"] = test.step // (config["evaluation_bin_ticks"] // config["predict_step_ticks"])
    mean = (test.groupby(["condition", "model", "seed", "bin"])[["mn9_1", "mn9_2"]].sum()
            .groupby(["condition", "model", "bin"]).mean())
    fig, axes = plt.subplots(3, 2, figsize=(11, 7.5), sharex=True, layout="constrained")
    for row, (condition, label) in enumerate(zip(CONDITIONS, CONDITION_LABELS)):
        for cell, ax in enumerate(axes[row], 1):
            for model in ["C0", *MODELS]:
                curve = mean.loc[(condition, model), f"mn9_{cell}"]
                ax.step((curve.index + .5) * 20, curve, where="mid", color=COLORS[model],
                        label=model, ls="--" if model == "C0" else "-",
                        lw=1.5 if model == "C0" else 1.05, alpha=.92)
            ax.set(title=f"{label} · MN9 {cell}",
                   ylabel="Spikes or expected\ncount per 20 ms" if cell == 1 else "")
            ax.set_ylim(bottom=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right", ncol=5, frameon=False, fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("Time from stimulus start (ms)")
    fig.suptitle("Final test responses against the C0 computational target", x=.01, ha="left",
                 fontsize=15, weight="bold")
    fig.supxlabel("Mean over five test seeds per condition. M2 expected counts remain near zero in every panel.\n"
                  "* Sugar 160 Hz is outside the training sugar frequency range.", fontsize=9)
    save(fig, "response_timecourses")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
    for i, model in enumerate(MODELS):
        subset = scores[scores.model == model]
        for ax, field in zip(axes, ("inference_total_s", "peak_rss_mib")):
            y = subset[field].to_numpy()
            ax.scatter(np.linspace(i - .16, i + .16, len(y)), y, color=COLORS[model], s=15, alpha=.4)
            ax.scatter(i, np.median(y), marker="_", color=COLORS[model], s=220, lw=2.8)
    for ax, ylabel, ticks in zip(axes, ("Worker total (s)", "Process peak RSS (MiB)"),
                                 ([0.4, 0.6, 1, 2, 3], [100, 200, 500, 1000])):
        ax.set_ylim(*((0.35, 3.5) if ticks[0] < 1 else (80, 1300)))
        ax.set(yscale="log", ylabel=ylabel, xticks=range(4), xticklabels=MODELS)
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis="y", which="major", alpha=.2)
    fig.supxlabel("Points: individual test workers (log scale). Bars: per-model median.", fontsize=9)
    fig.suptitle("Inference cost across 15 isolated test workers per model", x=.01, ha="left",
                 fontsize=15, weight="bold")
    save(fig, "inference_resources")


def scorecard(cases, counts, scores):
    sizes = json.loads((ROOT / "results/circuits/candidates.json").read_text())["C4"]
    fits = json.loads((RESULTS / "fitted_models.json").read_text())
    summary = pd.read_csv(RESULTS / "summary.csv")
    records = []
    for model in MODELS:
        subset = scores[scores.model == model]
        means = summary[(summary.model == model) & (summary.condition == "all")].set_index("metric")
        fit = fits.get(model)
        record = {"model": model, "fitted_coefficients": fit["specification"]["fitted_coefficients"] if fit else 0,
                  "fit_compute_s": fit["compute_s"] if fit else 0.0,
                  "fit_worker_total_s": fit["total_s"] if fit else 0.0,
                  "fit_peak_rss_mib": fit["peak_rss_bytes"] / 2**20 if fit else None}
        if model == "M1":
            record.update(states_or_neurons=sizes["nodes"], fixed_connectivity_entries=sizes["edges"])
        elif model == "M2":
            graph = fit["specification"]["graph"]
            record.update(states_or_neurons=len(graph["W"]),
                          fixed_connectivity_entries=np.count_nonzero(graph["W"]) + np.count_nonzero(graph["B"]))
        else:
            record.update(states_or_neurons=2 * len(fit["specification"]["tau_ms"]) if model == "M3" else 0,
                          fixed_connectivity_entries=0)
        for field in ("rate_rmse_hz", "rate_mae_hz", "bin_rmse_count", "bin_mae_count",
                      "trial_count_bias", "onset_capped_mae_ms", "inference_compute_s",
                      "inference_total_s", "peak_rss_mib"):
            for statistic in ("mean", "sd", "ci95_low", "ci95_high"):
                record[f"{field}_{statistic}"] = means.loc[field, statistic]
        matched = subset.onset_matched.sum()
        record.update(onset_matched=int(matched), onset_missing=int(subset.onset_missing.sum()),
                      onset_extra=int(subset.onset_extra.sum()),
                      onset_conditional_mae_ms=subset.onset_matched_sum_ms.sum()/matched if matched else None,
                      negative_5ms_predictions=int(subset.negative_5ms_predictions.sum()))
        records.append(record)
    pd.DataFrame(records).to_csv(RESULTS / "model_scorecard.csv", index=False)
    target = counts[counts.model == "C0"].groupby("trial_key")[["mn9_1", "mn9_2"]].sum()
    pulses = pd.read_csv(RESULTS / "stimulus_pulses.csv.gz").groupby("trial_key").size()
    eda = cases.join(target, on="trial_key").join(pulses.rename("pulses"), on="trial_key")
    eda.to_csv(RESULTS / "dataset_eda.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    evidence = read_evidence()
    verify(*evidence)
    if not args.verify_only:
        scorecard(*evidence[1:])
        plot_evidence(*evidence)
    print("Portable results verified")


if __name__ == "__main__":
    main()
