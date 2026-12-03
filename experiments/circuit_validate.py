"""Serial, resumable predeclared pilot/calibration/heldout experiments."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import psutil
from src.circuits import PROCESSED, RESULTS, populations, protocol, sha
from src.circuit_metrics import accuracy_pass, compare, interval, paired_stats, responses

LOCAL = ROOT / "results/local/circuits"
PYTHON = ROOT / "configs/neural/.venv/bin/python"


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def run_case(stage, candidate, condition, seed, duration, cfg, replay=None):
    name = f"{stage}_{candidate}_{condition}_{seed}"
    folder = LOCAL / name
    folder.mkdir(parents=True, exist_ok=True)
    case = dict(stage=stage, candidate=candidate, condition=condition, seed=seed, duration_s=duration,
                dataset_version=630, protocol_sha256=sha(ROOT / "configs/circuit_protocol.json"),
                **cfg["conditions"][condition])
    if replay:
        case["replay"] = str(replay.relative_to(ROOT))
    if candidate != "C0":
        source_stage = "calibration" if stage == "replay" else stage
        plan = LOCAL / f"{source_stage}_C0_{condition}_{seed}"
        case["stimulus_plan"] = str(plan.relative_to(ROOT))
    done = folder / "metadata.json"
    if done.exists():
        meta = json.loads(done.read_text())
        if all(meta.get(k) == v for k, v in case.items()) and all(sha(folder/f) == meta[f.split('.')[0]+"_sha256"] for f in ["spikes.npz", "inputs.npz"]):
            data_folder = PROCESSED/candidate
            from src.circuits import COMP, CON
            nodefile = COMP if candidate == "C0" else data_folder/"neurons.csv"
            edgefile = CON if candidate == "C0" else data_folder/"connections.parquet"
            if sha(nodefile) != meta["neuron_file_sha256"] or sha(edgefile) != meta["connectivity_file_sha256"]:
                raise ValueError(f"Candidate input files changed: {name}")
            return meta, folder
        raise ValueError(f"Stale or corrupt case: {name}; preserve and investigate")
    save(folder / "case.json", case)
    with (folder / "worker.log").open("w") as log:
        started = time.monotonic()
        p = subprocess.Popen([str(PYTHON), str(ROOT / "experiments/circuit_neural.py"), str(folder/"case.json")], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        while p.poll() is None:
            try:
                rss = psutil.Process(p.pid).memory_info().rss
                if rss > cfg["budget"]["maximum_worker_rss_bytes"] or time.monotonic() - started > cfg["budget"]["worker_timeout_s"]:
                    p.terminate()
                    p.wait(timeout=10)
                    raise RuntimeError(f"Resource limit: {name}")
            except psutil.NoSuchProcess:
                pass
            time.sleep(.5)
    if p.returncode:
        raise RuntimeError(f"Trial failed ({name}); inspect {folder/'worker.log'}")
    meta = json.loads(done.read_text())
    print(name, f"{meta['total_s']:.2f}s", meta["spike_events"], flush=True)
    return meta, folder


def trial_metrics(refmeta, reffolder, meta, folder, masks, ids, retained):
    r = np.load(reffolder / "spikes.npz")
    c = np.load(folder / "spikes.npz")
    rr = responses(r, ids, meta["duration_s"])
    cc = responses(c, ids, meta["duration_s"])
    out = {}
    present = np.isin(ids, retained)
    for label, mask in masks.items():
        out[label] = compare(tuple(v[mask] for v in rr), tuple(v[mask] for v in cc), meta["duration_s"], present[mask])
    m = masks["MN9"]
    out["mn9_max_reference_hz"] = float(rr[0][m].max())
    out["mn9_max_absolute_error_hz"] = float(abs(cc[0][m]-rr[0][m]).max())
    out["input_matched"] = refmeta["input_hash"] == meta["input_hash"]
    # Subset pulse equality also remains visible for candidates omitting inputs.
    ri, ci = np.load(reffolder/"inputs.npz"), np.load(folder/"inputs.npz")
    lookup = pd.Index(ri["ids"]).get_indexer(ci["ids"])
    out["retained_input_pulses_equal"] = bool((lookup >= 0).all() and np.array_equal(ri["pulses"][lookup], ci["pulses"]))
    if len(ci["ids"]) == len(ri["ids"]) and not out["input_matched"]:
        raise ValueError("Same seed did not preserve actual external inputs; stop paired evaluation")
    out["speedup"] = refmeta["total_s"] / meta["total_s"]
    out["memory_ratio"] = meta["peak_rss_bytes"] / refmeta["peak_rss_bytes"]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["pilot", "all"], default="all")
    args = parser.parse_args()
    cfg = protocol()
    prep = json.loads((RESULTS / "preparation.json").read_text())
    if prep["protocol_sha256"] != sha(ROOT / "configs/circuit_protocol.json"):
        raise ValueError("Reprepare candidates after protocol change")
    candidates = json.loads((RESULTS / "candidates.json").read_text())
    anatomy = pd.read_parquet(PROCESSED / "inventory_630.parquet")
    ids = anatomy.index.to_numpy(dtype=np.int64)
    pops = populations(anatomy, 630)
    masks = {k: pops[k] for k in cfg["evaluation_populations"]}
    masks["core"] = np.logical_or.reduce([pops[k] for k in ["KC", "ALPN", "PAM", "PPL1", "APL", "MBON"]])
    masks["evaluation"] = np.logical_or.reduce(list(masks.values()))
    retained = {k: pd.read_csv(PROCESSED/k/"neurons.csv", index_col=0).index.to_numpy(dtype=np.int64) for k in candidates}
    cases = []
    metrics = []
    started = time.monotonic()
    def run(*a, **kw):
        if time.monotonic()-started > cfg["budget"]["total_neural_wall_budget_s"] or len(cases) >= cfg["budget"]["maximum_cases"]:
            raise RuntimeError("Protocol experiment budget exhausted")
        item = run_case(*a, cfg=cfg, **kw)
        cases.append(item[0])
        return item
    p = cfg["pilot"]
    for seed in p["seeds"]:
        reference = run("pilot", "C0", p["condition"], seed, p["duration_s"])
        for candidate in cfg["candidates"][1:]:
            item = run("pilot", candidate, p["condition"], seed, p["duration_s"])
            trial_metrics(*reference, *item, masks, ids, retained[candidate])
    save(RESULTS / "pilot.json", cases)
    if args.stage == "pilot":
        return
    c = cfg["calibration"]
    for condition in c["conditions"]:
        for seed in c["seeds"]:
            reference = run("calibration", "C0", condition, seed, c["duration_s"])
            for candidate in cfg["candidates"][1:]:
                item = run("calibration", candidate, condition, seed, c["duration_s"])
                m = trial_metrics(*reference, *item, masks, ids, retained[candidate])
                m.update(stage="calibration", candidate=candidate, condition=condition, seed=seed)
                m["acceptance"] = accuracy_pass(m, cfg["acceptance"], candidates[candidate]["populations"])
                metrics.append(m)
                save(RESULTS/"trial_metrics.json", metrics)
    selection = {}
    for candidate in cfg["candidates"][1:]:
        ms = [m for m in metrics if m["candidate"] == candidate]
        pass_accuracy = all(m["acceptance"]["pass"] for m in ms)
        refs = [x for x in cases if x["stage"] == "calibration" and x["candidate"] == "C0"]
        cand = [x for x in cases if x["stage"] == "calibration" and x["candidate"] == candidate]
        speedup = np.mean([x["total_s"] for x in refs]) / np.mean([x["total_s"] for x in cand])
        memory = np.mean([x["peak_rss_bytes"] for x in cand]) / np.mean([x["peak_rss_bytes"] for x in refs])
        selection[candidate] = {"accuracy_pass": pass_accuracy, "mean_speedup": float(speedup), "mean_memory_ratio": float(memory),
                               "pass": bool(pass_accuracy and speedup >= cfg["acceptance"]["minimum_speedup"] and memory <= cfg["acceptance"]["maximum_memory_ratio"])}
    eligible = [k for k, v in selection.items() if v["pass"]]
    chosen = min(eligible, key=lambda k: (candidates[k]["nodes"], candidates[k]["edges"])) if eligible else None
    challenger = chosen or "C4"
    decision = {"calibration": selection, "calibration_selected": chosen, "heldout_challenger": challenger,
                "rule": cfg["selection_rule"], "frozen_before_heldout": True}
    save(RESULTS / "selection.json", decision)
    h = cfg["heldout"]
    for condition in h["conditions"]:
        for seed in h["seeds"]:
            reference = run("heldout", "C0", condition, seed, h["duration_s"])
            item = run("heldout", challenger, condition, seed, h["duration_s"])
            m = trial_metrics(*reference, *item, masks, ids, retained[challenger])
            m.update(stage="heldout", candidate=challenger, condition=condition, seed=seed)
            m["acceptance"] = accuracy_pass(m, cfg["acceptance"], candidates[challenger]["populations"])
            metrics.append(m)
            save(RESULTS/"trial_metrics.json", metrics)
    replay = cfg["boundary_replay"]
    reference = run_case("calibration", "C0", replay["condition"], replay["seed"], replay["duration_s"], cfg)
    item = run("replay", replay["candidate"], replay["condition"], replay["seed"], replay["duration_s"], replay=reference[1])
    m = trial_metrics(*reference, *item, masks, ids, retained[replay["candidate"]])
    m.update(stage="replay", candidate=replay["candidate"], condition=replay["condition"], seed=replay["seed"], autonomous=False)
    metrics.append(m)
    save(RESULTS / "trial_metrics.json", metrics)
    save(RESULTS / "cases.json", cases)
    decision["final_selected"] = chosen if chosen and all(m["acceptance"]["pass"] for m in metrics if m["stage"] == "heldout") else "C0"
    save(RESULTS / "selection.json", decision)
    summaries = []
    for stage, condition, candidate in sorted({(m["stage"], m["condition"], m["candidate"]) for m in metrics}):
        group = [m for m in metrics if (m["stage"], m["condition"], m["candidate"]) == (stage, condition, candidate)]
        entry = {"stage": stage, "condition": condition, "candidate": candidate,
                 "evaluation_rmse_hz": interval([m["evaluation"]["rate_rmse_hz"] for m in group]),
                 "mn9_max_error_hz": interval([m["mn9_max_absolute_error_hz"] for m in group]),
                 "paired_evaluation_count_delta": paired_stats([m["evaluation"]["reference_count"] for m in group], [m["evaluation"]["candidate_count"] for m in group], all(m["input_matched"] for m in group))}
        entry["population_metrics"] = {pop: {field: interval([m[pop][field] for m in group])
                                            for field in ["rate_rmse_hz", "rate_mae_hz", "mean_rate_delta_hz", "count_delta", "temporal_rmse_hz"]}
                                       for pop in masks if group[0][pop]["nodes"]}
        entry["mn9_paired_count_delta"] = paired_stats([m["MN9"]["reference_count"] for m in group], [m["MN9"]["candidate_count"] for m in group], all(m["input_matched"] for m in group))
        summaries.append(entry)
    save(RESULTS/"statistics.json", summaries)
    perf = pd.DataFrame(cases)
    perf[["stage", "candidate", "condition", "seed", "initialization_s", "compile_s", "simulation_s", "total_s", "peak_rss_bytes", "steps_per_s", "real_time_factor"]].to_csv(RESULTS/"performance.csv", index=False)
    perf_summary = []
    for (stage, condition, candidate), rows in perf.groupby(["stage", "condition", "candidate"]):
        perf_summary.append({"stage": stage, "condition": condition, "candidate": candidate,
                             **{col: interval(rows[col]) for col in ["initialization_s", "compile_s", "simulation_s", "total_s", "peak_rss_bytes", "steps_per_s", "real_time_factor"]}})
    save(RESULTS/"performance_statistics.json", perf_summary)
    pareto = []
    for candidate in cfg["candidates"]:
        rows = perf[(perf.stage == "calibration") & (perf.candidate == candidate)]
        mm = [m for m in metrics if m["stage"] == "calibration" and m["candidate"] == candidate]
        pareto.append({"candidate": candidate, "nodes": candidates[candidate]["nodes"],
                       "edges": candidates[candidate]["edges"], "core_input_retention": candidates[candidate]["core_input_retention"],
                       "rate_rmse_hz": float(np.mean([m["evaluation"]["rate_rmse_hz"] for m in mm])) if mm else 0.,
                       "total_s": float(rows.total_s.mean()), "peak_rss_bytes": float(rows.peak_rss_bytes.mean())})
    costs = np.array([[p["rate_rmse_hz"], 1-p["core_input_retention"], p["total_s"], p["peak_rss_bytes"], p["nodes"]] for p in pareto])
    for i, row in enumerate(pareto):
        row["nondominated"] = bool(not any(np.all(c <= costs[i]) and np.any(c < costs[i]) for j, c in enumerate(costs) if i != j))
    pd.DataFrame(pareto).to_csv(RESULTS/"pareto.csv", index=False)


if __name__ == "__main__":
    main()
