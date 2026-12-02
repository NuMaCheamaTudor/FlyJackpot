"""Streaming v783 validation and a labelled anatomical MB core, not a functional brain."""
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ["KC", "ALPN", "PAM", "PPL1", "MBON", "APL", "other"]
EDGE_COLUMNS = ["pre_pt_root_id", "post_pt_root_id", "neuropil", "syn_count"]
NT_COLUMNS = ["gaba_avg", "ach_avg", "glut_avg", "oct_avg", "ser_avg", "da_avg"]


def populations(annotations):
    """Use explicit published class/type labels, never coordinates or NT alone."""
    labels = annotations["cell_type"].fillna("") + ";" + annotations["hemibrain_type"].fillna("")
    group = pd.Series("other", index=annotations.index)
    for cell_class, name in [("Kenyon_Cell","KC"), ("ALPN","ALPN"), ("MBON","MBON"), ("APL","APL")]:
        group.loc[annotations.cell_class.eq(cell_class)] = name
    for name in ["PAM", "PPL1", "APL"]:
        group.loc[labels.str.contains(r"(?:^|;)"+name+r"(?:\d|_|;|$)", regex=True)] = name
    return group


def validate_annotations(annotations, roots):
    if annotations.root_id.dtype.kind not in "ui" or roots.dtype.kind not in "ui":
        raise ValueError("Root IDs must remain integers, never float")
    if annotations.root_id.isna().any() or annotations.root_id.duplicated().any():
        raise ValueError("Missing or duplicate annotation IDs")
    if len(np.unique(roots)) != len(roots):
        raise ValueError("Duplicate official proofread IDs")
    if set(annotations.root_id) != set(map(int, roots)):
        raise ValueError("Annotation/proofread root sets differ; do not silently inner-join")


def validate_edge_batch(batch, roots):
    missing = set(EDGE_COLUMNS+NT_COLUMNS)-set(batch.columns)
    if missing:
        raise ValueError(f"Missing connectivity columns: {sorted(missing)}")
    if any(batch[c].dtype.kind not in "ui" for c in EDGE_COLUMNS[:2]):
        raise ValueError("Connectivity IDs must be integers")
    if not batch[EDGE_COLUMNS[:2]].isin(roots).all().all():
        raise ValueError("Unknown endpoint in v783 connectivity")
    if batch[EDGE_COLUMNS].isna().any().any():
        raise ValueError("Missing endpoint, neuropil or synaptic count")
    if batch.syn_count.dtype.kind not in "ui" or (batch.syn_count <= 0).any():
        raise ValueError("Synapse counts must be positive integers")
    nt = batch[NT_COLUMNS].to_numpy()
    # This release genuinely has rows with unavailable NT annotations. Keep NaNs;
    # reject infinity/out-of-range observed predictions, never impute a transmitter.
    present = nt[~np.isnan(nt)]
    if not np.isfinite(present).all() or (present < 0).any() or (present > 1).any():
        raise ValueError("Invalid predicted neurotransmitter probability")


def analyze():
    start = time.perf_counter()
    manifest = json.loads((ROOT/"configs/datasets.json").read_text())
    items = {f["id"]:f for f in manifest["files"]}
    roots = np.load(ROOT/items["proofread_root_ids_783"]["local_path"], allow_pickle=False)
    annotations = pd.read_csv(ROOT/items["annotations783"]["local_path"], sep="\t", low_memory=False,
                              dtype={"root_id":"uint64", "supervoxel_id":"uint64"})
    validate_annotations(annotations, roots)
    annotations = annotations.set_index("root_id",drop=False)
    annotations["population"] = populations(annotations)
    annotations = annotations.sort_index()
    ids = pd.Index(annotations.root_id)
    groups = pd.Categorical(annotations.population, categories=GROUPS).codes
    n = len(ids)
    in_weight = np.zeros(n, dtype=np.int64)
    out_weight = np.zeros(n, dtype=np.int64)
    in_boundary = np.zeros(n, dtype=np.int64)
    out_boundary = np.zeros(n, dtype=np.int64)
    population_weights = np.zeros((len(GROUPS),len(GROUPS)),dtype=np.int64)
    row_weights, neuropils, missing = Counter(), Counter(), Counter()
    triples, pair_keys = [], []
    rows = autapses = missing_nt_rows = 0
    core_writer = None
    processed = ROOT/"data/processed/fafb783"
    processed.mkdir(parents=True,exist_ok=True)
    edge_path = ROOT/items["proofread_connections_783"]["local_path"]
    with pa.memory_map(str(edge_path),"r") as source:
        reader = ipc.open_file(source)
        schema = {f.name:str(f.type) for f in reader.schema}
        # A global dictionary is necessary: neuropil codes must be stable across batches.
        np_codes = {}
        try:
            for number in range(reader.num_record_batches):
                batch = reader.get_batch(number)
                df = batch.to_pandas()
                missing.update({k:int(v) for k,v in df.isna().sum().items()})
                validate_edge_batch(df, ids)
                pre = ids.get_indexer(df.pre_pt_root_id)
                post = ids.get_indexer(df.post_pt_root_id)
                w = df.syn_count.to_numpy()
                gp, gq = groups[pre], groups[post]
                pcore, qcore = gp != len(GROUPS)-1, gq != len(GROUPS)-1
                rows += len(df)
                missing_nt_rows += int(df[NT_COLUMNS].isna().any(axis=1).sum())
                autapses += int((pre == post).sum())
                np.add.at(out_weight,pre,w)
                np.add.at(in_weight,post,w)
                np.add.at(population_weights,(gp,gq),w)
                np.add.at(out_boundary,pre[pcore & ~qcore],w[pcore & ~qcore])
                np.add.at(in_boundary,post[~pcore & qcore],w[~pcore & qcore])
                # Also rank external neurons by their connections to the labelled core.
                np.add.at(out_boundary,pre[~pcore & qcore],w[~pcore & qcore])
                np.add.at(in_boundary,post[pcore & ~qcore],w[pcore & ~qcore])
                row_weights.update(map(int,w))
                neuropils.update({str(k):int(v) for k,v in df.groupby("neuropil").syn_count.sum().items()})
                for label in df.neuropil.unique():
                    np_codes.setdefault(label,len(np_codes))
                codes = df.neuropil.map(np_codes).to_numpy(dtype=np.uint64)
                key = pre.astype(np.uint64)*n + post.astype(np.uint64)
                pair_keys.append(key)
                # Reserve 1024 codes after checking the actual label cardinality.
                if len(np_codes) >= 1024:
                    raise ValueError("Unexpected neuropil cardinality")
                triples.append(key*1024+codes)
                selected = df.loc[pcore & qcore, EDGE_COLUMNS+NT_COLUMNS]
                if len(selected):
                    table = pa.Table.from_pandas(selected,preserve_index=False)
                    if core_writer is None:
                        core_writer = pq.ParquetWriter(processed/"mb_core_edges.parquet",table.schema)
                    core_writer.write_table(table)
        finally:
            if core_writer is not None:
                core_writer.close()
    triple_array = np.concatenate(triples)
    duplicate_triples = len(triple_array)-len(np.unique(triple_array))
    del triple_array, triples
    unique_pairs = np.unique(np.concatenate(pair_keys))
    del pair_keys
    pre_indices = (unique_pairs//n).astype(np.int64)
    post_indices = (unique_pairs%n).astype(np.int64)
    annotations["out_degree"] = np.bincount(pre_indices,minlength=n)
    annotations["in_degree"] = np.bincount(post_indices,minlength=n)
    annotations["out_synapses"] = out_weight
    annotations["in_synapses"] = in_weight
    annotations["boundary_out_synapses"] = out_boundary
    annotations["boundary_in_synapses"] = in_boundary
    annotations.to_parquet(processed/"node_metrics.parquet",index=False)
    core = annotations.population.ne("other")
    population_matrix = pd.DataFrame(population_weights,index=GROUPS,columns=GROUPS)
    population_matrix.to_csv(processed/"population_synapses.csv")
    candidates = annotations.loc[~core].copy()
    candidates["boundary_total"] = candidates.boundary_in_synapses+candidates.boundary_out_synapses
    candidates = candidates.nlargest(50,"boundary_total")
    candidates[["root_id","cell_class","cell_type","hemibrain_type","boundary_in_synapses","boundary_out_synapses"]].to_csv(processed/"boundary_candidates.csv",index=False)
    result = dict(
        dataset_version="FAFB 783", annotation_release="2.1.0", biological_specimens=1,
        annotation_shape=[len(annotations),27], annotation_missing_values={k:int(v) for k,v in annotations.iloc[:,:27].isna().sum().items()},
        annotation_duplicate_ids=0, proofread_ids=len(roots), connectivity_rows=rows,
        unique_directed_neuron_pairs=len(unique_pairs), duplicate_pair_neuropil_rows=int(duplicate_triples),
        autapse_rows=autapses, invalid_connections=0, connectivity_missing_values=dict(missing),
        rows_with_unavailable_nt_predictions=missing_nt_rows,
        connectivity_schema=schema, total_synapses=int(out_weight.sum()),
        row_synapse_count_histogram={str(k):int(v) for k,v in sorted(row_weights.items())},
        cell_class_counts={str(k):int(v) for k,v in annotations.cell_class.fillna("unlabelled").value_counts().items()},
        predicted_nt_counts={str(k):int(v) for k,v in annotations.top_nt.fillna("unlabelled").value_counts().items()},
        labelled_core_populations={str(k):int(v) for k,v in annotations.population.value_counts().items()},
        core_neurons=int(core.sum()), core_incoming_boundary_synapses=int(in_boundary[core].sum()),
        core_outgoing_boundary_synapses=int(out_boundary[core].sum()),
        core_total_incoming_synapses=int(in_weight[core].sum()), core_total_outgoing_synapses=int(out_weight[core].sum()),
        population_synapses=population_matrix.to_dict(orient="index"),
        neuropil_synapses=dict(neuropils),
        degree_summary=annotations[["in_degree","out_degree","in_synapses","out_synapses"]].describe().to_dict(),
        definitions={"connection_row":"directed neuron pair in one neuropil; unthresholded public aggregate release",
                     "degree":"unique partner neurons, collapsing neuropils, including any anatomical autapses; not synaptic strength",
                     "synaptic_weight":"count of anatomically detected synapses, not physiological conductance",
                     "core":"labelled KCs + antennal-lobe PNs + PAM/PPL1 DANs + MBONs + APL; anatomical candidate set, not a validated functional reduction",
                     "boundary":"weighted connections between labelled core and every excluded neuron; external candidates are ranked, not automatically included",
                     "NT":"top_nt and *_avg are predictions from EM, not release measurements; known_nt is separate literature annotation",
                     "coordinates":"anchor and soma columns in 4x4x40 nm voxel space; no geometric crop performed"},
        input_sha256={k:items[k]["sha256"] for k in ["annotations783","proofread_root_ids_783","proofread_connections_783"]},
        wall_seconds=time.perf_counter()-start,
    )
    (ROOT/"results/eda.json").write_text(json.dumps(result,indent=2)+"\n")
    return result
