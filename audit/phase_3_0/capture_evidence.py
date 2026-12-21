"""Read-only Phase 3.0 checks. Run .venv/bin/python -m audit.phase_3_0.capture_evidence."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse

from src.circuits import COMP, CON, official_ids, sha, threshold_graph

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
BASELINE = ROOT / "audit/midterm_2026-12-17/repository_inventory.csv"
PROTECTED_BASE = "0edb281a647748e45c293427eb489540fd567410"
CORE = ("KC", "ALPN", "PAM", "PPL1", "APL", "MBON")
MONITORED = (*CORE, "DPM", "MN9")
CANDIDATE_TYPE_LABELS = (
    "ORN_DM1", "ORN_VA2", "DM1_lPN", "VA2_adPN", "hDeltaC", "PFL3",
    "DNa01", "DNa02", "DNp09", "DNg13", "BPN",
)


def load(path):
    return json.loads(path.read_text())


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def preservation():
    tracked = set(git("ls-files", "-z").decode().split("\0"))
    baseline_diffs, worktree_diffs = [], []
    with BASELINE.open(newline="") as file:
        inventory = list(csv.DictReader(file))
    for row in inventory:
        name, digest = row["path"], row["sha256"]
        path = ROOT / name
        working_digest = sha(path) if path.is_file() else None
        if working_digest != digest:
            worktree_diffs.append(name)
            if name not in tracked or sha256(git("show", f"{PROTECTED_BASE}:{name}")).hexdigest() != digest:
                baseline_diffs.append(name)

    pinned, excluded = {}, []
    for entry in load(ROOT / "configs/datasets.json")["files"]:
        if entry.get("download") is False:
            excluded.append(entry["id"])
            continue
        path = ROOT / entry["local_path"]
        pinned[entry["id"]] = path.is_file() and sha(path) == entry["sha256"]

    return {
        "phase_2_0_inventory_files": len(inventory),
        "protected_baseline_or_ignored_mismatches": sorted(baseline_diffs),
        "present_worktree_differences_from_phase_2_0_inventory": sorted(worktree_diffs),
        "pinned_inputs_sha256": pinned,
        "manifest_excluded_downloads": excluded,
    }


def anatomy():
    ids = pd.read_csv(COMP, index_col=0).index
    inventory = pd.read_parquet(ROOT / "data/processed/circuits/inventory_630.parquet").reindex(ids)
    if not ids.is_unique or len(ids) != 127400 or not inventory.dataset_version.eq(630).all():
        raise ValueError("Invalid v630 model/annotation join")
    for group in ("sugar", "water"):
        if not np.array_equal(np.sort(official_ids(f"neu_{group}")), ids[inventory[f"pop_{group}"]].sort_values()):
            raise ValueError(f"{group} target set differs from pinned Shiu notebook")
    members = {col.removeprefix("pop_"): inventory[col].to_numpy()
               for col in inventory if col.startswith("pop_")}
    members["core"] = np.logical_or.reduce([members[group] for group in CORE])
    members["hygrosensory"] = inventory.cell_class.eq("hygrosensory").to_numpy()

    labels = inventory[["cell_type", "hemibrain_type"]]
    annotated = {}
    for label in CANDIDATE_TYPE_LABELS:
        matched = labels.eq(label).any(axis=1)
        members[label] = matched.to_numpy()
        annotated[label] = {str(rid): {"side": row.side, "cell_type": row.cell_type,
                                      "hemibrain_type": row.hemibrain_type}
                            for rid, row in inventory[matched].iterrows()}

    graph = sparse.load_npz(ROOT / "data/processed/circuits/graph630.npz")
    rows = pq.ParquetFile(CON).metadata.num_rows
    if graph.shape != (len(ids), len(ids)) or graph.nnz != rows or rows != 14687178:
        raise ValueError("C0 graph size differs from the original connection table")

    pairs = (
        ("sugar", "MN9"), ("water", "MN9"), ("sugar", "ALPN"), ("water", "ALPN"),
        ("sugar", "PAM"), ("water", "PAM"), ("gustatory", "KC"),
        ("ORN", "ALPN"), ("ORN_DM1", "DM1_lPN"), ("ORN_VA2", "VA2_adPN"),
        ("DM1_lPN", "KC"), ("VA2_adPN", "KC"), ("ALPN", "KC"),
        ("KC", "APL"), ("APL", "KC"), ("KC", "MBON"), ("DPM", "KC"),
        ("PAM", "KC"), ("PPL1", "KC"), ("PAM", "MBON"), ("PPL1", "MBON"),
        ("MBON", "DN"), ("hDeltaC", "PFL3"), ("PFL3", "DNa01"), ("PFL3", "DNa02"),
    )
    direct = {f"{source}->{target}": {} for source, target in pairs}
    for cutoff in (1, 5, 10):
        selected = graph if cutoff == 1 else threshold_graph(graph, cutoff)
        for source, target in pairs:
            subgraph = selected[members[source]][:, members[target]]
            direct[f"{source}->{target}"][str(cutoff)] = {
                "directed_pairs": subgraph.nnz, "synapse_count": int(subgraph.sum())}
    return ids, members, {
        "v630_model_neurons": len(ids),
        "v630_original_connection_rows": rows,
        "v630_synapse_count": int(graph.sum()),
        "v630_population_counts": {k: int(v.sum()) for k, v in members.items()},
        "v630_annotation_candidates": annotated,
        "v630_MN9_root_ids": ids[members["MN9"]].astype(str).tolist(),
        "direct_anatomical_edges_by_minimum_synapse_count": direct,
    }


def activity(ids, members):
    def cases():
        for row in load(RESULTS / "circuits/cases.json"):
            if row["candidate"] == "C0" and row["stage"] in ("calibration", "heldout"):
                stage, condition, seed = row["stage"], row["condition"], row["seed"]
                directory = RESULTS / "local/circuits" / f"{stage}_C0_{condition}_{seed}"
                yield f"2.0/{stage}/{condition}", directory, row["event_hash"], row["input_hash"]
        with (RESULTS / "mn9_benchmark/case_manifest.csv").open(newline="") as file:
            for row in csv.DictReader(file):
                split, condition, seed = row["split"], row["condition"], row["seed"]
                directory = RESULTS / "local/mn9_benchmark" / split / condition / seed / "C0"
                yield f"2.1/{split}/{condition}", directory, row["c0_full_event_sha256"], row["pulse_sha256"]

    counts = {}
    other_core = set()
    for condition, directory, event_hash, pulse_hash in cases():
        with np.load(directory / "spikes.npz", allow_pickle=False) as spikes:
            events, ticks = spikes["ids"], spikes["ticks"]
        with np.load(directory / "inputs.npz", allow_pickle=False) as stimulus:
            actual_pulse_hash = sha256(stimulus["ids"].tobytes() + stimulus["pulses"].tobytes()).hexdigest()
        if sha256(events.tobytes() + ticks.tobytes()).hexdigest() != event_hash or actual_pulse_hash != pulse_hash:
            raise ValueError(f"Original trial stream mismatch at {directory.relative_to(ROOT)}")
        idx = ids.get_indexer(events)
        if (idx < 0).any():
            raise ValueError("Invalid v630 spike ID")
        totals = counts.setdefault(condition, dict(trials=0, **dict.fromkeys((*MONITORED, "core"), 0)))
        totals["trials"] += 1
        for group in (*MONITORED, "core"):
            totals[group] += int(members[group][idx].sum())
        other_core.update(str(i) for i in events[members["ALPN"][idx]])

    return {"spike_events_by_phase_split_condition": counts,
            "unique_spiking_ALPN_root_ids_in_these_trials": sorted(other_core)}


def main():
    report = preservation()
    ids, members, graph = anatomy()
    runtimes = pd.read_csv(RESULTS / "mn9_benchmark/reference_runtime.csv").query("model == 'C0'")
    timings = runtimes[["simulation_s", "initialization_s", "compile_s", "total_s", "peak_rss_mib"]]
    print(json.dumps({
        "preservation": report,
        "anatomy": graph,
        "historical_C0_activity": activity(ids, members),
        "historical_phase_2_1_C0_cost": {
            "trials": len(runtimes),
            "min_median_max": {k: [v.min(), v.median(), v.max()] for k, v in timings.items()},
        },
    }, indent=2, allow_nan=False))
    return int(bool(report["protected_baseline_or_ignored_mismatches"])
               or not all(report["pinned_inputs_sha256"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
