"""Prepare immutable, version-isolated circuit candidates and anatomical summaries."""
import gc
import json
import platform
import resource
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import pyarrow as pa
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from src.circuits import (COMP, CON, PROCESSED, RESULTS, boundary, consensus_annotations,
                          export_candidate, graph630, graph_summary, populations, protocol,
                          select_candidates, sha, threshold_graph)


def write(name, value):
    (RESULTS / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def inventory(a, pop, g, version):
    a["in_synaptic_weight"] = np.asarray(g.sum(axis=0)).ravel()
    a["out_synaptic_weight"] = np.asarray(g.sum(axis=1)).ravel()
    core = np.logical_or.reduce([pop[k] for k in ["KC", "ALPN", "PAM", "PPL1", "APL", "MBON"]])
    a["incoming_from_core"] = np.asarray(g[core].sum(axis=0)).ravel()
    a["outgoing_to_core"] = np.asarray(g[:, core].sum(axis=1)).ravel()
    a["incoming_from_outside_core"] = a.in_synaptic_weight - a.incoming_from_core
    a["outgoing_to_outside_core"] = a.out_synaptic_weight - a.outgoing_to_core
    for k, v in pop.items():
        a["pop_" + k] = v
    a["compartment_annotation"] = a.hemibrain_type.fillna(a.cell_type)
    a["compartment_uncertainty"] = "type label retained; not a separately validated compartment assignment"
    a["evidence"] = "Schlegel2024; Shiu2024 for v630 official stimuli/MN9; Lin2014 and Prisco2021 for APL"
    a.to_parquet(PROCESSED / f"inventory_{version}.parquet")
    rows = []
    for k, m in pop.items():
        if m.any():
            rows.append({"population": k, "dataset_version": version, **boundary(g, m),
                         "unknown_nt": int(a.loc[m, "top_nt"].isna().sum()),
                         "typed_neurons": int(a.loc[m, "cell_type"].notna().sum())})
    pd.DataFrame(rows).to_csv(RESULTS / f"populations_{version}.csv", index=False)
    labels = [k for k in ["ORN", "ALPN", "visual", "gustatory", "KC", "PAM", "PPL1", "APL", "MBON", "DN", "MN9"] if pop[k].any()]
    membership = sparse.csr_matrix(np.stack([pop[k] for k in labels], axis=1).astype(np.int64))
    matrix = (membership.T @ g @ membership).toarray()
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(RESULTS / f"population_matrix_{version}.csv")
    kc = a.loc[pop["KC"]].groupby(["cell_type", "hemibrain_type"], dropna=False).size().rename("nodes")
    kc.to_csv(RESULTS / f"kc_subtypes_{version}.csv")


def main():
    start = time.perf_counter()
    cfg = protocol()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    comp = pd.read_csv(COMP, index_col=0)
    ids = comp.index.to_numpy(dtype=np.int64)
    raw630 = pd.read_csv(ROOT / "data/raw/shiu630/annotations_v1.1.tsv", sep="\t", low_memory=False)
    a = consensus_annotations(raw630, ids, 630)
    pop = populations(a, 630)
    edges = pd.read_parquet(CON)
    g = graph630(ids, edges)
    sparse.save_npz(PROCESSED / "graph630.npz", g)
    inventory(a, pop, g, 630)
    selection_graph = threshold_graph(g, cfg["selection"]["threshold"])
    candidates = select_candidates(selection_graph, pop, cfg["selection"])
    summaries = {}
    for name, mask in candidates.items():
        info = boundary(g, mask)
        info.update(dataset_version=630, threshold_used_for_selection=cfg["selection"]["threshold"],
                    physiological_edges="all original internal signed rows; no threshold filtering",
                    **export_candidate(name, mask, comp, edges))
        info["selection_criteria"] = {
            "C0": "All original v630 model neurons and connections",
            "C1": "Annotated KC, ALPN, PAM, PPL1, APL, MBON",
            "C2_d1": "C1 plus one-hop upstream neighbors; annotated ORN, visual projection, gustatory and official sugar/water inputs",
            "C2_d2": "C1 plus two-hop upstream neighbors; same sensory populations",
            "C3": "C2_d1 plus cells on return paths within two outgoing and two incoming hops of C1; named DPM",
            "C4": "C3 plus official sugar/water-to-MN9 corridors up to six hops, both MN9 cells, and annotated DNs within two downstream hops of MBONs"
        }[name]
        info["populations"] = {k: {"retained": int((v & mask).sum()), "omitted": int((v & ~mask).sum())} for k, v in pop.items()}
        info["graph"] = graph_summary(g[mask][:, mask])
        inside = g[mask][:, mask]
        node_weights = pd.DataFrame({"root_id": ids[mask], "dataset_version": 630,
                                    "internal_in_weight": np.asarray(inside.sum(axis=0)).ravel(),
                                    "internal_out_weight": np.asarray(inside.sum(axis=1)).ravel(),
                                    "total_in_weight": np.asarray(g[:, mask].sum(axis=0)).ravel(),
                                    "total_out_weight": np.asarray(g[mask].sum(axis=1)).ravel()})
        node_weights["external_in_weight"] = node_weights.total_in_weight - node_weights.internal_in_weight
        node_weights["external_out_weight"] = node_weights.total_out_weight - node_weights.internal_out_weight
        node_weights.to_parquet(PROCESSED/name/"node_weights.parquet", index=False)
        info["boundary_population_weights"] = {k: {"incoming": int(g[v & ~mask][:, mask].sum()),
                                                    "outgoing": int(g[mask][:, v & ~mask].sum())} for k, v in pop.items()}
        info["unclassified_boundary_in_weight"] = int(g[(~np.logical_or.reduce(list(pop.values()))) & ~mask][:, mask].sum())
        info["core_input_retention"] = float(g[mask][:, candidates["C1"]].sum() / g[:, candidates["C1"]].sum())
        summaries[name] = info
        print(name, info["nodes"], info["edges"], flush=True)
    write("candidates.json", summaries)
    sensitivity = []
    for t in cfg["selection"]["sensitivity_thresholds"]:
        for name, mask in select_candidates(threshold_graph(g, t), pop, cfg["selection"]).items():
            sensitivity.append({"threshold": t, "candidate": name, **boundary(g, mask)})
    pd.DataFrame(sensitivity).to_csv(RESULTS / "threshold_sensitivity.csv", index=False)
    # Bounded source/target paths, no all-pairs dense matrix.
    dist, predecessors = dijkstra(selection_graph, indices=np.flatnonzero(pop["sugar"] | pop["water"]), unweighted=True, return_predecessors=True)
    targets = np.flatnonzero(pop["MN9"])
    paths = [{"source_id": str(ids[i]), "target_id": str(ids[j]), "hops": None if not np.isfinite(d) else int(d)}
             for row, i in enumerate(np.flatnonzero(pop["sugar"] | pop["water"])) for j, d in zip(targets, dist[row, targets])]
    write("directed_paths630.json", paths)
    participation = np.zeros(len(ids), dtype=np.int64)
    for row in range(len(dist)):
        for target in targets:
            if not np.isfinite(dist[row, target]):
                continue
            node = int(predecessors[row, target])
            while node >= 0:
                if predecessors[row, node] >= 0:  # exclude source and target endpoints
                    participation[node] += 1
                node = int(predecessors[row, node])
    # Corridor shortest-path participation is a structural candidate score, not causal evidence.
    ds = dijkstra(selection_graph, indices=np.flatnonzero(pop["sugar"] | pop["water"]), unweighted=True, min_only=True)
    dt = dijkstra(selection_graph.T.tocsr(), indices=targets, unweighted=True, min_only=True)
    finite = np.isfinite(ds + dt)
    bottlenecks = pd.DataFrame({"root_id": ids[finite], "selected_shortest_path_participation": participation[finite],
                                "cell_class": a.cell_class.to_numpy()[finite],
                                "min_input_hops": ds[finite], "min_output_hops": dt[finite],
                                "in_weight": np.asarray(g.sum(axis=0)).ravel()[finite]})
    bottlenecks["path_hops"] = bottlenecks.min_input_hops + bottlenecks.min_output_hops
    bottlenecks.sort_values(["selected_shortest_path_participation", "path_hops", "root_id"], ascending=[False, True, True]).head(20).to_csv(RESULTS / "path_candidates630.csv", index=False)
    write("graph630.json", graph_summary(g))
    write("annotation_quality630.json", {"raw_rows": len(raw630), "unique_raw_ids": int(raw630.root_id.nunique()),
          "duplicate_extra_rows": int(raw630.root_id.duplicated().sum()), "unannotated_model_nodes": int((a.annotation_rows == 0).sum()),
          "conflicting_model_nodes": int(a.conflicting_fields.ne("").sum()),
          "identity_policy": "One model node per original ID; distinct annotation anchors consolidated by non-null consensus, conflicting fields unknown"})
    # Shared supervoxel anchors diagnose correspondence only, never establish full identity.
    raw783 = pd.read_csv(ROOT / "data/raw/fafb783/annotations_v2.1.tsv", sep="\t", low_memory=False)
    anchor = raw630[["supervoxel_id", "root_id"]].merge(raw783[["supervoxel_id", "root_id"]], on="supervoxel_id", suffixes=("_630", "_783")).drop_duplicates()
    anchor.to_parquet(PROCESSED / "shared_anchors630_783.parquet", index=False)
    write("version_mapping.json", {"status": "No validated complete release mapping acquired; functional versions remain isolated",
          "official_mechanism": "CAVE chunkedgraph get_roots(timestamp) and lineage_graph; authentication and release timestamp validation required",
          "documentation": "https://www.caveconnecto.me/CAVEclient/api/chunkedgraph/",
          "shared_anchor_pairs": len(anchor), "source_ids_with_shared_anchor": int(anchor.root_id_630.nunique()),
          "model_630_coverage": float(len(set(anchor.root_id_630) & set(ids)) / len(ids)),
          "model_630_missing_anchors": len(set(ids) - set(anchor.root_id_630)),
          "validated_full_neuron_pairs_for_functional_use": 0,
          "anchor_one_to_many_sources": int((anchor.groupby("root_id_630").root_id_783.nunique() > 1).sum()),
          "anchor_many_to_one_targets": int((anchor.groupby("root_id_783").root_id_630.nunique() > 1).sum()),
          "warning": "Partial anchor correspondence is not a validated full-neuron mapping; zero cross-version functional joins"})
    del edges, g, selection_graph, dist, a, pop, candidates
    gc.collect()
    ids783 = np.load(ROOT / "data/raw/fafb783/proofread_root_ids_783.npy").astype(np.int64)
    a783 = consensus_annotations(raw783, ids783, 783)
    pop783 = populations(a783, 783)
    index = pd.Index(ids783)
    g783 = sparse.csr_matrix((len(ids783), len(ids783)), dtype=np.int64)
    with pa.memory_map(str(ROOT / "data/raw/fafb783/proofread_connections_783.feather"), "r") as source:
        reader = pa.ipc.open_file(source)
        for n in range(reader.num_record_batches):
            b = reader.get_batch(n)
            pre = index.get_indexer(b.column("pre_pt_root_id").to_numpy())
            post = index.get_indexer(b.column("post_pt_root_id").to_numpy())
            if (pre < 0).any() or (post < 0).any():
                raise ValueError("Invalid v783 endpoint")
            g783 += sparse.csr_matrix((b.column("syn_count").to_numpy(), (pre, post)), shape=g783.shape)
    inventory(a783, pop783, g783, 783)
    write("graph783.json", graph_summary(g783))
    write("preparation.json", {"protocol_sha256": sha(ROOT / "configs/circuit_protocol.json"),
          "wall_s": time.perf_counter() - start,
          "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if platform.system() == "Darwin" else 1024),
          "version_policy": "630 function, 783 anatomy; no cross-version identity inference"})


if __name__ == "__main__":
    main()
