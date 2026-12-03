"""Real acquired data and saved runs; small arithmetic examples test metric definitions."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src.circuits import (COMP, CON, MODEL_SHA, PROCESSED, RESULTS, ROOT, boundary,
                          consensus_annotations, graph630, populations, protocol,
                          select_candidates, sha, threshold_graph, validate_edges, validate_protocol)
from src.circuit_metrics import compare, interval, paired_stats, responses


@pytest.fixture(scope="module")
def real_data():
    if not (PROCESSED/"graph630.npz").exists():
        pytest.skip("Run circuit_prepare.py with pinned acquired data")
    comp = pd.read_csv(COMP, index_col=0)
    edges = pd.read_parquet(CON)
    inventory = pd.read_parquet(PROCESSED/"inventory_630.parquet")
    return comp, edges, inventory, sparse.load_npz(PROCESSED/"graph630.npz")


def test_reference_and_baseline_preserved():
    assert protocol()["reference_model_sha256"] == MODEL_SHA
    baseline = json.loads((RESULTS/"baseline.json").read_text())
    for path, digest in baseline["original_files"].items():
        assert sha(ROOT/path) == digest, path


def test_population_version_isolation(real_data):
    _, _, a, _ = real_data
    with pytest.raises(ValueError, match="version"):
        populations(a, 783)
    a783 = pd.read_parquet(PROCESSED/"inventory_783.parquet")
    p783 = populations(a783, 783)
    assert not p783["sugar"].any() and not p783["water"].any() and not p783["MN9"].any()
    p = populations(a, 630)
    assert p["KC"].sum() == 5177 and p["APL"].sum() == 2
    assert p["sugar"].sum() == 21 and p["water"].sum() == 18 and p["MN9"].sum() == 2


def test_duplicate_ids_and_invalid_edges_rejected(real_data):
    comp, edges, a, _ = real_data
    ids = comp.index.to_numpy()
    with pytest.raises(ValueError, match="Duplicate"):
        validate_edges(np.append(ids, ids[0]), edges.iloc[:1], 630)
    for col, value in [("Presynaptic_Index", len(ids)), ("Connectivity", -1), ("Presynaptic_ID", 1)]:
        bad = edges.iloc[:1].copy()
        bad.iloc[0, bad.columns.get_loc(col)] = value
        with pytest.raises(ValueError):
            validate_edges(ids, bad, 630)
    with pytest.raises(ValueError, match="integers"):
        validate_edges(ids.astype(float), edges.iloc[:1], 630)
    with pytest.raises(ValueError, match="630"):
        validate_edges(ids, edges.iloc[:1], 783)


def test_annotation_consensus_preserves_unknowns(real_data):
    comp, _, a, _ = real_data
    raw = pd.read_csv(ROOT/"data/raw/shiu630/annotations_v1.1.tsv", sep="\t", low_memory=False)
    assert raw.root_id.duplicated().sum() == 49
    assert a.index.is_unique and a.index.equals(comp.index)
    assert (a.annotation_rows == 0).sum() == 78
    row = raw.loc[raw.cell_type.notna()].iloc[[0]].copy()
    conflict = pd.concat([row, row.assign(cell_type="test-only conflicting annotation")])
    merged = consensus_annotations(conflict, row.root_id.to_numpy(), 630)
    assert pd.isna(merged.cell_type.iloc[0]) and "cell_type" in merged.conflicting_fields.iloc[0]


def test_deterministic_extraction_and_boundary_conservation(real_data):
    comp, edges, a, g = real_data
    cfg = protocol()
    chosen = select_candidates(threshold_graph(g, cfg["selection"]["threshold"]), populations(a, 630), cfg["selection"])
    saved = json.loads((RESULTS/"candidates.json").read_text())
    for name, mask in chosen.items():
        np.testing.assert_array_equal(np.flatnonzero(mask), np.load(PROCESSED/name/"full_indices.npy"))
        stats = boundary(g, mask)
        assert stats["nodes"] == saved[name]["nodes"]
        assert stats["internal_weight"] + stats["boundary_in_weight"] == g[:, mask].sum()
        assert stats["internal_weight"] + stats["boundary_out_weight"] == g[mask].sum()
        sub = pd.read_parquet(PROCESSED/name/"connections.parquet")
        ids = comp.index.to_numpy()[mask]
        validate_edges(ids, sub, 630)
        keep = mask[edges.Presynaptic_Index] & mask[edges.Postsynaptic_Index]
        np.testing.assert_array_equal(sub["Excitatory x Connectivity"], edges.loc[keep, "Excitatory x Connectivity"])
        assert sub.Connectivity.sum() == stats["internal_weight"]
        node_weights = pd.read_parquet(PROCESSED/name/"node_weights.parquet")
        assert node_weights.internal_in_weight.sum() == node_weights.internal_out_weight.sum() == stats["internal_weight"]
        assert node_weights.external_in_weight.sum() == stats["boundary_in_weight"]
        assert node_weights.external_out_weight.sum() == stats["boundary_out_weight"]


def test_metrics_silent_omitted_undefined_and_counts():
    ids = np.array([10, 20, 30], dtype=np.int64)
    events = {"ids": np.array([10, 10, 20]), "ticks": np.array([100, 200, 300])}
    reference = responses(events, ids, 1)
    silent = responses({"ids": np.array([], dtype=np.int64), "ticks": np.array([], dtype=int)}, ids, 1)
    m = compare(reference, silent, 1, np.array([True, False, True]))
    assert m["omitted_nodes"] == 1 and m["nodes"] == 3
    assert m["rate_rmse_hz"] == pytest.approx(np.sqrt(5/3))
    assert m["rate_mae_hz"] == 1 and m["count_delta"] == -3
    assert m["pearson"] is None and m["spearman"] is None and m["onset_mae_s"] is None
    assert m["missing_responses"] == 2
    same = compare(reference, reference, 1, np.ones(3, bool))
    assert same["rate_rmse_hz"] == same["temporal_rmse_hz"] == 0


def test_trial_statistics_no_pseudoreplication():
    s = interval([1, 2, 3])
    assert s["n_trials"] == 3 and s["mean"] == 2 and s["sd"] == 1
    assert s["ci95"][0] < 1 and s["ci95"][1] > 3
    assert not paired_stats([1, 2], [2, 3], False)["paired"]
    assert paired_stats([1, 2], [2, 3], True)["standardized_paired_effect"] is None


def test_saved_protocol_precedes_evaluation():
    p = protocol()
    assert not set(p["calibration"]["seeds"]) & set(p["heldout"]["seeds"])
    assert p["amendments"][0]["id"] == "A1"
    assert json.loads((RESULTS/"preparation.json").read_text())["protocol_sha256"] == sha(ROOT/"configs/circuit_protocol.json")
    for field in ["version", "seeds", "frequency"]:
        invalid = json.loads(json.dumps(p))
        if field == "version":
            invalid["dataset_version"] = 783
        elif field == "seeds":
            invalid["heldout"]["seeds"] = invalid["calibration"]["seeds"]
        else:
            invalid["conditions"]["water160"]["hz"] = -1
        with pytest.raises(ValueError):
            validate_protocol(invalid)


def test_actual_matched_inputs_and_reference_seed_replay():
    cases = json.loads((RESULTS/"cases.json").read_text())
    m = json.loads((RESULTS/"trial_metrics.json").read_text())
    assert all(v["input_matched"] for v in m if v["candidate"] != "C1")
    assert all(v["retained_input_pulses_equal"] for v in m)
    zero = next(c for c in cases if c["stage"] == "calibration" and c["candidate"] == "C0" and c["seed"] == 0)
    assert zero["baseline_trial0_exact"] is True
    for case in cases:
        folder = ROOT/"results/local/circuits"/f"{case['stage']}_{case['candidate']}_{case['condition']}_{case['seed']}"
        assert sha(folder/"spikes.npz") == case["spikes_sha256"]
        assert sha(folder/"inputs.npz") == case["inputs_sha256"]
    first = np.load(ROOT/"results/local/circuits/calibration_C4_sugar100_0/spikes.npz")
    repeat = np.load(ROOT/"results/local/circuits/repro_C4_sugar100_0/spikes.npz")
    np.testing.assert_array_equal(first["ids"], repeat["ids"])
    np.testing.assert_array_equal(first["ticks"], repeat["ticks"])


def test_selection_does_not_promote_failed_reduction():
    d = json.loads((RESULTS/"selection.json").read_text())
    assert d["frozen_before_heldout"]
    if not any(v["pass"] for v in d["calibration"].values()):
        assert d["calibration_selected"] is None and d["final_selected"] == "C0"
