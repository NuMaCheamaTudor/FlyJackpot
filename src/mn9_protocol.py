"""Frozen Phase 2.1 split and stimulus-only interface to the pinned LIF worker."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import psutil

from src.circuits import COMP, CON, PROCESSED, ROOT, official_ids, sha

CONFIG = ROOT / "configs/mn9_benchmark.json"
PROTOCOL_SHA = "7acd7a0ac1c9a2624270106d9530d8dca9f254d21bf5932ba2653e238fbb8362"
RESULTS = ROOT / "results/mn9_benchmark"
WORK = ROOT / "results/local/mn9_benchmark"
NEURAL = ROOT / "configs/neural/.venv/bin/python"
WORKER = ROOT / "experiments/circuit_neural.py"
THREAD_ENV = dict.fromkeys(("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                            "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"), "1")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_config():
    if sha(CONFIG) != PROTOCOL_SHA:
        raise ValueError("Phase 2.1 protocol differs from its frozen SHA256")
    config = json.loads(CONFIG.read_text())
    seeds = [seed for cases in config["split"].values()
             for values in cases.values() for seed in values]
    if len(set(seeds)) != len(seeds) or set(seeds) & {0, 1, 2, 10, 11, 12, 13}:
        raise ValueError("Computational seeds must be unique and new")
    return config


def trials(config, splits):
    for split in splits:
        for condition, seeds in config["split"][split].items():
            for seed in seeds:
                yield {"split": split, "condition": condition, "seed": seed,
                       **config["conditions"][condition]}


def trial_key(trial):
    return f"{trial['split']}/{trial['condition']}/{trial['seed']}"


def stimulus_matrix(path, trial, config):
    """Return only exogenous pulse arrays. Any extra data fields are rejected."""
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"ids", "pulses"}:
            raise ValueError("Expected only stimulus IDs and pulses")
        ids, pulses = data["ids"], data["pulses"]
    ticks = round(config["duration_s"] / config["simulation_tick_s"])
    if (ids.dtype.kind not in "iu" or not np.array_equal(ids, official_ids(trial["source"]))
            or pulses.shape != (len(ids), ticks) or pulses.dtype != np.uint8
            or np.any(pulses > 1)):
        raise ValueError("Invalid stimulus array, IDs, or time window")
    return ids, pulses


def pulse_features(pulses, source, step_ticks):
    """Pool input per receptor at 5 ms resolution, with one column per modality."""
    index = {"neu_sugar": 0, "neu_water": 1}[source]
    blocks = pulses.reshape(len(pulses), -1, step_ticks)
    result = np.zeros((blocks.shape[1], 2))
    result[:, index] = blocks.sum(axis=(0, 2)) / len(pulses) / (step_ticks * .01)
    return result


def event_arrays(path, config):
    with np.load(path, allow_pickle=False) as data:
        ids, ticks = data["ids"], data["ticks"]
    if ids.dtype.kind not in "iu" or ticks.dtype.kind not in "iu":
        raise ValueError("Event identifiers and ticks must remain integers")
    targets = np.asarray(config["mn9_ids"], dtype=np.int64)
    keep = np.isin(ids, targets)
    return ids[keep], ticks[keep]


def event_counts(ids, ticks, config):
    total_ticks = round(config["duration_s"] / config["simulation_tick_s"])
    step = config["predict_step_ticks"]
    if np.any((ticks < 0) | (ticks >= total_ticks)):
        raise ValueError("Spike outside the evaluation window")
    return np.column_stack([
        np.bincount(ticks[ids == int(target)] // step, minlength=total_ticks // step)
        for target in config["mn9_ids"]
    ])


def verify_inputs():
    """Check acquisition and candidate identity before running a worker."""
    manifest = json.loads((ROOT / "configs/datasets.json").read_text())
    paths = {COMP, CON, ROOT / ".external/shiu/model.py", ROOT / ".external/shiu/figures.ipynb"}
    evidence = {entry["local_path"]: entry["sha256"] for entry in manifest["files"]
                if ROOT / entry["local_path"] in paths}
    candidate = json.loads((ROOT / "results/circuits/candidates.json").read_text())["C4"]
    for name in ("neurons.csv", "connections.parquet"):
        path = (PROCESSED / "C4" / name).relative_to(ROOT)
        evidence[str(path)] = candidate[name.split(".")[0] + "_sha256"]
    if len(evidence) != 6 or any(sha(ROOT / name) != digest for name, digest in evidence.items()):
        raise ValueError("Anatomical input differs from its pinned source")
    return evidence


def run_lif(trial, config, candidate):
    """Run the original Phase 2 worker for exactly one case in a new directory."""
    if candidate not in ("C0", "C4"):
        raise ValueError("Phase 2.1 uses only the C0 reference and existing C4 competitor")
    base = WORK / trial_key(trial)
    path = base / candidate
    path.mkdir(parents=True, exist_ok=True)
    case = dict(trial, candidate=candidate, duration_s=config["duration_s"],
                protocol_sha256=PROTOCOL_SHA, dataset_version=config["dataset_version"])
    if candidate == "C4":
        # The worker receives a directory containing only the exogenous input file.
        case["stimulus_plan"] = str((base / "stimulus").relative_to(ROOT))
    metadata_path = path / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if (any(metadata.get(key) != value for key, value in case.items())
                or any(sha(path / f"{stem}.npz") != metadata[f"{stem}_sha256"]
                       for stem in ("inputs", "spikes"))):
            raise ValueError(f"Stale or corrupt worker output at {path}")
        return path, metadata

    write_json(path / "case.json", case)
    budget = config["worker_budget"]
    start = time.perf_counter()
    with (path / "worker.log").open("w") as stream:
        worker = subprocess.Popen([str(NEURAL), str(WORKER), str(path / "case.json")],
                                  cwd=ROOT, env=os.environ | THREAD_ENV,
                                  stdout=stream, stderr=subprocess.STDOUT)
        try:
            while worker.poll() is None:
                if time.perf_counter() - start > budget["timeout_s"]:
                    raise TimeoutError(path)
                try:
                    if psutil.Process(worker.pid).memory_info().rss > budget["maximum_rss_bytes"]:
                        raise MemoryError(path)
                except psutil.NoSuchProcess:
                    pass
                time.sleep(.05)
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
    if worker.returncode:
        raise RuntimeError(f"LIF worker exited {worker.returncode}. See {path / 'worker.log'}")
    metadata = json.loads(metadata_path.read_text())
    print(f"{trial_key(trial)} {candidate} {metadata['total_s']:.2f} s", flush=True)
    return path, metadata


def stimulus_hash(ids, pulses):
    return hashlib.sha256(ids.tobytes() + pulses.tobytes()).hexdigest()
