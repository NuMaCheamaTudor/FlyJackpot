"""Phase 2.1 orchestration with a persisted fit freeze and stimulus-only inference."""

import csv
import gzip
import io
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import scipy

from src.circuits import ROOT, sha
from src.mn9_metrics import bootstrap_indices, interval, score_trial
from src.mn9_models import aggregate, predict
from src.mn9_protocol import (
    PROTOCOL_SHA, RESULTS, THREAD_ENV, WORK, WORKER, event_arrays, event_counts,
    pulse_features, run_lif, stimulus_hash, stimulus_matrix, trial_key, trials, write_json,
)

MODELS = ("M1", "M2", "M3", "M4")
WORKER_SCRIPT = ROOT / "experiments/mn9_model_worker.py"
FREEZE = RESULTS / "fit_freeze.json"


def model_worker(stage, model, input_path, output_path, config):
    start = time.perf_counter()
    subprocess.run([sys.executable, str(WORKER_SCRIPT), stage, model,
                    str(input_path), str(output_path)], check=True,
                   cwd=ROOT, env=os.environ | THREAD_ENV,
                   timeout=config["worker_budget"]["timeout_s"])
    output = json.loads(output_path.read_text())
    output["subprocess_s"] = time.perf_counter() - start
    return output


def code_hashes():
    names = ["src/mn9_protocol.py", "src/mn9_models.py", "src/mn9_metrics.py",
             "src/mn9_benchmark.py", "experiments/mn9_model_worker.py",
             "experiments/mn9_benchmark.py", str(WORKER.relative_to(ROOT)), "src/circuits.py",
             "uv.lock", "configs/neural/uv.lock"]
    return {name: sha(ROOT / name) for name in names}


def checked_freeze(inputs):
    result = json.loads(FREEZE.read_text())
    if (result["protocol_sha256"] != PROTOCOL_SHA or result["inputs"] != inputs
            or result["source_sha256"] != code_hashes()
            or any(sha(RESULTS / name) != digest for name, digest in result["frozen_files"].items())):
        raise ValueError("Protocol, code, input provenance, or fitted model changed after freeze")
    return result


def fit(config, inputs):
    if FREEZE.exists():
        checked_freeze(inputs)
        print("Using verified, previously frozen fitted models", flush=True)
        return
    if (WORK / "test").exists():
        raise ValueError("Cannot create a fit freeze after test data generation")
    RESULTS.mkdir(parents=True, exist_ok=True)
    by_split = {}
    manifest = []
    for split in ("train", "validation"):
        features, targets = [], []
        for trial in trials(config, (split,)):
            path, metadata = run_lif(trial, config, "C0")
            ids, pulses = stimulus_matrix(path / "inputs.npz", trial, config)
            mn9_ids, mn9_ticks = event_arrays(path / "spikes.npz", config)
            features.append(pulse_features(pulses, trial["source"], config["predict_step_ticks"]))
            targets.append(event_counts(mn9_ids, mn9_ticks, config))
            manifest.append(dict(trial, pulse_sha256=stimulus_hash(ids, pulses),
                                 full_event_sha256=metadata["event_hash"]))
        by_split[f"{split}_x"] = np.asarray(features)
        by_split[f"{split}_y"] = np.asarray(targets)
    dataset = WORK / "calibration.npz"
    np.savez_compressed(dataset, **by_split)
    train = list(trials(config, ("train",)))
    baseline = {source: by_split["train_y"][[t["source"] == source for t in train]].mean(axis=(0, 1)).tolist()
                for source in ("neu_sugar", "neu_water")}
    fitted = {model: model_worker("fit", model, dataset, WORK / f"{model}_fit.json", config)
              for model in MODELS[1:]}
    write_json(RESULTS / "fitted_models.json", fitted)
    write_json(RESULTS / "calibration_manifest.json", manifest)
    write_json(FREEZE, {
        "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": PROTOCOL_SHA, "inputs": inputs, "source_sha256": code_hashes(),
        "frozen_files": {name: sha(RESULTS / name)
                         for name in ("fitted_models.json", "calibration_manifest.json")},
        "diagnostic_per_step_mean": baseline,
        "training_environment": {"platform": platform.platform(), "python": platform.python_version(),
                                 "numpy": np.__version__, "scipy": scipy.__version__, "threads": THREAD_ENV},
    })
    print("Fit freeze written. Test targets have not been generated.", flush=True)


def csv_output(name, records):
    path = RESULTS / name
    temporary = path.with_suffix(path.suffix + ".tmp")
    if name.endswith(".gz"):
        with temporary.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped:
            with io.TextIOWrapper(zipped, newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=records[0].keys())
                writer.writeheader()
                writer.writerows(records)
    else:
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    temporary.replace(path)


def summarize(rows, config):
    table = pd.DataFrame(rows)
    metrics = ["rate_rmse_hz", "rate_mae_hz", "bin_rmse_count", "bin_mae_count",
               "temporal_rmse_hz", "trial_count_mae", "trial_count_bias", "onset_capped_mae_ms",
               "inference_compute_s", "inference_total_s", "worker_elapsed_s", "peak_rss_mib",
               "setup_s", "compile_s"]
    summaries, paired = [], []
    for name in ["all", *config["split"]["test"]]:
        subset = table if name == "all" else table[table.condition == name]
        ref = subset[subset.model == "M1"].set_index(["condition", "seed"])
        for model in [*MODELS, "constant"]:
            s = subset[subset.model == model].set_index(["condition", "seed"])
            if not s.index.equals(ref.index):
                raise ValueError("Models must be compared on the same ordered trial keys")
            indices = bootstrap_indices(np.asarray(s.index.get_level_values("condition")),
                                        config["metrics"]["bootstrap_reps"],
                                        config["metrics"]["bootstrap_seed"])
            for field in metrics:
                if s[field].notna().all():
                    point = interval(s[field].to_numpy(dtype=float), indices)
                    summaries.append(dict(model=model, condition=name, metric=field,
                                          ci95_low=point["ci95"][0], ci95_high=point["ci95"][1],
                                          mean=point["mean"], sd=point["sd"], n_trials=point["n_trials"]))
            if model in MODELS[1:]:
                for field in ("rate_rmse_hz", "bin_rmse_count", "onset_capped_mae_ms"):
                    point = interval((s[field] - ref[field]).to_numpy(dtype=float), indices)
                    paired.append(dict(model=model, condition=name, metric=field, mean_delta=point["mean"],
                                       ci95_low=point["ci95"][0], ci95_high=point["ci95"][1],
                                       sd_delta=point["sd"], n_trials=point["n_trials"]))
    return summaries, paired


def evaluate(config, inputs):
    freeze = checked_freeze(inputs)
    fitted = json.loads((RESULTS / "fitted_models.json").read_text())
    factor = config["evaluation_bin_ticks"] // config["predict_step_ticks"]
    bin_s = config["evaluation_bin_ticks"] * config["simulation_tick_s"]
    scores, bins, events, pulse_rows, manifest, onset_rows, costs = [], [], [], [], [], [], []
    calibration = {trial_key(row): row for row in json.loads(
        (RESULTS / "calibration_manifest.json").read_text())}
    for trial in trials(config, ("train", "validation", "test")):
        key = trial_key(trial)
        base = WORK / key
        reference, ref_meta = run_lif(trial, config, "C0")
        ids, pulses = stimulus_matrix(reference / "inputs.npz", trial, config)
        digest = stimulus_hash(ids, pulses)
        if trial["split"] != "test":
            frozen = calibration[key]
            if frozen["pulse_sha256"] != digest or frozen["full_event_sha256"] != ref_meta["event_hash"]:
                raise ValueError(f"Calibration changed for {key}")
        (base / "stimulus").mkdir(exist_ok=True)
        shutil.copyfile(reference / "inputs.npz", base / "stimulus/inputs.npz")
        lif, lif_meta = run_lif(trial, config, "C4")
        lif_ids, lif_pulses = stimulus_matrix(lif / "inputs.npz", trial, config)
        if stimulus_hash(lif_ids, lif_pulses) != digest:
            raise ValueError(f"M1 exogenous delivery differs for {key}")

        features = pulse_features(pulses, trial["source"], config["predict_step_ticks"])
        predictions = {}
        timings = {"M1": {"inference_compute_s": lif_meta["simulation_s"],
                           "inference_total_s": lif_meta["total_s"],
                           "setup_s": lif_meta["initialization_s"], "compile_s": lif_meta["compile_s"],
                           "worker_elapsed_s": None,
                           "peak_rss_mib": lif_meta["peak_rss_bytes"] / 2**20}}
        costs.append(dict(trial, model="C0", simulation_s=ref_meta["simulation_s"],
                          initialization_s=ref_meta["initialization_s"], compile_s=ref_meta["compile_s"],
                          total_s=ref_meta["total_s"], peak_rss_mib=ref_meta["peak_rss_bytes"] / 2**20))
        negatives = {"M1": 0, "constant": 0}
        for model in MODELS[1:]:
            specification = fitted[model]["specification"]
            if trial["split"] == "test":
                predict_input = base / f"{model}_predict.npz"
                np.savez_compressed(predict_input, inputs=features,
                                    fitted_model_json=json.dumps(specification))
                measurement = model_worker("infer", model, predict_input, base / f"{model}_pred.json", config)
                predictions[model] = np.asarray(measurement["counts"])
                negatives[model] = measurement["negative_before_projection"]
                timings[model] = {"inference_compute_s": measurement["compute_s"],
                                  "inference_total_s": measurement["total_s"],
                                  "setup_s": measurement["total_s"] - measurement["compute_s"],
                                  "compile_s": 0.0, "worker_elapsed_s": measurement["subprocess_s"],
                                  "peak_rss_mib": measurement["peak_rss_bytes"] / 2**20}
            else:
                predictions[model], negatives[model] = predict(model, features, specification)
        predictions["constant"] = np.broadcast_to(freeze["diagnostic_per_step_mean"][trial["source"]],
                                                  (len(features), 2))
        # The evaluator opens reference labels after all candidates have made predictions.
        for model, path in (("M1", lif), ("C0", reference)):
            spike_ids, ticks = event_arrays(path / "spikes.npz", config)
            predictions[model] = event_counts(spike_ids, ticks, config)
            events.extend(dict(trial, model=model, root_id=int(root_id), tick=int(tick))
                          for root_id, tick in zip(spike_ids, ticks))
        manifest.append(dict(trial, pulse_sha256=digest, m1_pulse_sha256=lif_meta["input_hash"],
                             c0_full_event_sha256=ref_meta["event_hash"],
                             m1_full_event_sha256=lif_meta["event_hash"]))
        sources, ticks = np.nonzero(pulses)
        pulse_rows.extend(dict(trial_key=key, root_id=int(ids[source]), tick=int(tick))
                          for source, tick in zip(sources, ticks))
        binned = {model: aggregate(value, factor) for model, value in predictions.items()}
        for model in ("C0", *MODELS, "constant"):
            for i, counts in enumerate(predictions[model]):
                bins.append(dict(trial_key=key, model=model, step=i,
                                 mn9_1=float(counts[0]), mn9_2=float(counts[1])))
            if trial["split"] != "test" or model == "C0":
                continue
            scored = score_trial(binned["C0"], binned[model], bin_s)
            for cell, (reference_ms, prediction_ms) in enumerate(scored.pop("onset")):
                onset_rows.append(dict(trial, model=model, root_id=config["mn9_ids"][cell],
                                       reference_onset_ms=reference_ms, predicted_onset_ms=prediction_ms))
            timing = {field: None for field in timings["M1"]} | timings.get(model, {})
            scores.append(dict(trial, model=model, **scored, **timing,
                               negative_5ms_predictions=negatives[model]))
    summaries, paired = summarize(scores, config)
    for name, records in [
        ("case_manifest.csv", manifest), ("stimulus_pulses.csv.gz", pulse_rows),
        ("mn9_events.csv.gz", events), ("counts_5ms.csv.gz", bins), ("trial_metrics.csv", scores),
        ("onsets.csv", onset_rows), ("summary.csv", summaries), ("paired_vs_m1.csv", paired),
        ("reference_runtime.csv", costs),
    ]:
        csv_output(name, records)
    filenames = ["case_manifest.csv", "stimulus_pulses.csv.gz", "mn9_events.csv.gz",
                 "counts_5ms.csv.gz", "trial_metrics.csv", "onsets.csv", "summary.csv",
                 "paired_vs_m1.csv", "reference_runtime.csv"]
    write_json(RESULTS / "evaluation_manifest.json", {
        "fit_freeze_sha256": sha(FREEZE), "protocol_sha256": PROTOCOL_SHA,
        "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "counts": {"train": 30, "validation": 15, "test": 15},
        "artifacts": {name: sha(RESULTS / name) for name in filenames},
    })
