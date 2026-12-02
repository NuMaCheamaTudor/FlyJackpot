"""Checks against acquired scientific data and actual experiment artifacts, not mock brains."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import pytest

from experiments.acquire import digest
from experiments.flygym_smoke import validate
from src.connectome import ROOT, NT_COLUMNS, validate_annotations, validate_edge_batch


def required(path):
    if not path.exists():
        pytest.skip(f"Acquire data or run experiment first: {path.relative_to(ROOT)}")
    return path


def test_manifest_checksums_and_versions():
    manifest = json.loads((ROOT/"configs/datasets.json").read_text())
    assert len({f["id"] for f in manifest["files"]}) == len(manifest["files"])
    for item in manifest["files"]:
        if not item.get("download",True):
            continue
        path = required(ROOT/item["local_path"])
        assert path.stat().st_size == item["bytes"]
        assert digest(path) == item["sha256"]
        if item["format"] in ["csv","parquet"]:
            assert ("630" in item["dataset_version"]) == ("shiu630" in item["local_path"])


def test_v783_annotation_identity_and_schema_rejects_bad_endpoints():
    roots=np.load(required(ROOT/"data/raw/fafb783/proofread_root_ids_783.npy"),allow_pickle=False)
    m=json.loads((ROOT/"configs/datasets.json").read_text())
    path=next(f["local_path"] for f in m["files"] if f["id"]=="annotations783")
    annotations=pd.read_csv(required(ROOT/path),sep="\t",dtype={"root_id":"uint64"},low_memory=False)
    validate_annotations(annotations,roots)
    path=required(ROOT/"data/raw/fafb783/proofread_connections_783.feather")
    with pa.memory_map(str(path),"r") as stream:
        batch=ipc.open_file(stream).get_batch(0).to_pandas()
    validate_edge_batch(batch,pd.Index(roots))
    assert batch[NT_COLUMNS].isna().any().any()  # real unavailable predictions are permitted
    corrupt=batch.iloc[:1].copy()
    corrupt.loc[0,"pre_pt_root_id"]=1
    with pytest.raises(ValueError,match="Unknown endpoint"):
        validate_edge_batch(corrupt,pd.Index(roots))
    corrupt=batch.iloc[:1].copy()
    corrupt["pre_pt_root_id"]=corrupt.pre_pt_root_id.astype(float)
    with pytest.raises(ValueError,match="integers"):
        validate_edge_batch(corrupt,pd.Index(roots))
    corrupt=batch.iloc[:1].copy()
    corrupt.loc[0,"syn_count"]=-1
    with pytest.raises(ValueError,match="positive integers"):
        validate_edge_batch(corrupt,pd.Index(roots))


def test_full_connectivity_and_extraction_conservation():
    result=json.loads(required(ROOT/"results/eda.json").read_text())
    nodes=pd.read_parquet(required(ROOT/"data/processed/fafb783/node_metrics.parquet"))
    core=nodes[nodes.population.ne("other")]
    edges=pd.read_parquet(required(ROOT/"data/processed/fafb783/mb_core_edges.parquet"))
    assert nodes.root_id.is_unique
    assert result["invalid_connections"] == result["duplicate_pair_neuropil_rows"] == 0
    assert nodes.in_degree.sum() == nodes.out_degree.sum() == result["unique_directed_neuron_pairs"]
    assert nodes.in_synapses.sum() == nodes.out_synapses.sum() == result["total_synapses"]
    assert edges.pre_pt_root_id.isin(core.root_id).all() and edges.post_pt_root_id.isin(core.root_id).all()
    internal=int(edges.syn_count.sum())
    assert internal+result["core_incoming_boundary_synapses"] == result["core_total_incoming_synapses"]
    assert internal+result["core_outgoing_boundary_synapses"] == result["core_total_outgoing_synapses"]
    assert edges[["pre_pt_root_id","post_pt_root_id","neuropil"]].duplicated().sum()==0


def test_shiu_original_index_mapping_and_weight_construction():
    root=ROOT/"data/raw/shiu630"
    neurons=pd.read_csv(required(root/"2023_03_23_completeness_630_final.csv"),index_col=0)
    edges=pd.read_parquet(required(root/"2023_03_23_connectivity_630_final.parquet"))
    assert neurons.index.is_unique and neurons.index.dtype.kind in "ui"
    ids=neurons.index.to_numpy()
    for endpoint in ["Presynaptic","Postsynaptic"]:
        indices=edges[endpoint+"_Index"].to_numpy()
        assert indices.min()>=0 and indices.max()<len(ids)
        np.testing.assert_array_equal(ids[indices],edges[endpoint+"_ID"].to_numpy())
    np.testing.assert_array_equal(edges["Excitatory x Connectivity"],edges.Connectivity*edges.Excitatory)
    assert set(edges.Excitatory.unique()) <= {-1,1}


@pytest.mark.parametrize("duration,timestep",[(0,1e-4),(1,0),(float("nan"),1e-4),(0.10005,1e-4)])
def test_reject_incomplete_or_invalid_simulation_intervals(duration,timestep):
    with pytest.raises(ValueError):
        validate(duration,timestep)


def test_recorded_biomechanics_and_sensors():
    result=json.loads(required(ROOT/"results/flygym/metadata.json").read_text())
    sensory=json.loads(required(ROOT/"results/sensory/metadata.json").read_text())
    assert result["same_seed_identical_trajectory"]
    assert all(r["steps"]==round(result["requested_seconds"]/result["timestep_seconds"]) for r in result["runs"])
    assert sensory["status"]=="PASS"
    assert sensory["sensory_probe"]["vision"]["shape"]==[2,721,2]
    assert sensory["sensory_probe"]["odor_intensity"]["shape"]==[1,4]
    assert required(ROOT/"results/flygym/locomotion.mp4").stat().st_size>0


def test_neural_seed_replay_on_actual_outputs():
    probe=pd.read_parquet(required(ROOT/"results/local/shiu_probe/sugarR.parquet"))
    complete=pd.read_parquet(required(ROOT/"results/shiu150/sugarR.parquet"))
    first=complete.loc[complete.trial.eq(0)]
    columns=["flywire_id","t"]
    pd.testing.assert_frame_equal(probe.sort_values(columns).reset_index(drop=True),first.sort_values(columns).reset_index(drop=True))


def test_published_neural_condition_completed_and_compared():
    directory=ROOT/"results/shiu100"
    result=json.loads(required(directory/"metadata.json").read_text())
    comparison=json.loads(required(directory/"comparison.json").read_text())
    assert result["trials"]==result["completed_trials"]==30
    assert result["duration_seconds_per_trial"]==1.0 and result["input_hz"]==100.0
    assert comparison["input_hz"]==100 and comparison["reference_trials"]==30
    assert np.isfinite(comparison["rate_rmse_hz"])
    assert comparison["actual_spike_events"]==result["spike_events"]
