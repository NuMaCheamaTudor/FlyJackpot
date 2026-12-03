"""Version-isolated anatomical selection; no changes to the reference simulator."""
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed/circuits"
RESULTS = ROOT / "results/circuits"
COMP = ROOT / "data/raw/shiu630/2023_03_23_completeness_630_final.csv"
CON = ROOT / "data/raw/shiu630/2023_03_23_connectivity_630_final.parquet"
MODEL_SHA = "fc45837d7122c6ce2a7f3f2f23c515992e4b232aadb919efabb72337fac88e4e"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def protocol():
    p = json.loads((ROOT / "configs/circuit_protocol.json").read_text())
    validate_protocol(p)
    if sha(ROOT / ".external/shiu/model.py") != MODEL_SHA:
        raise ValueError("Reference source changed")
    return p


def validate_protocol(p):
    if p["dataset_version"] != 630 or p["reference_model_sha256"] != MODEL_SHA:
        raise ValueError("Functional experiments require the pinned v630 reference")
    if set(p["calibration"]["seeds"]) & set(p["heldout"]["seeds"]):
        raise ValueError("Calibration and heldout seeds overlap")
    if p["budget"]["serial_processes"] != 1:
        raise ValueError("This hardware protocol requires serial workers")
    for stage in ["pilot", "calibration", "heldout"]:
        if p[stage]["duration_s"] <= 0 or not p[stage]["seeds"] or len(set(p[stage]["seeds"])) != len(p[stage]["seeds"]):
            raise ValueError("Invalid trial duration or seeds")
    if any(not 0 <= v["hz"] <= 1000 for v in p["conditions"].values()):
        raise ValueError("Invalid stimulus frequency")
    if p["selection"]["threshold"] <= 0:
        raise ValueError("Invalid anatomical threshold")
    return p


def official_ids(name):
    notebook = json.loads((ROOT / ".external/shiu/figures.ipynb").read_text())
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        try:
            tree = ast.parse("".join(cell["source"]))
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
                try:
                    value = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    continue
                if isinstance(value, list):
                    return np.asarray(value, dtype=np.int64)
    raise ValueError(f"No literal official list: {name}")


def consensus_annotations(raw, ids, version):
    """Keep every original node once; conflicting anchor labels become unknown."""
    if not np.issubdtype(np.asarray(ids).dtype, np.integer) or not np.issubdtype(raw.root_id.dtype, np.integer):
        raise ValueError("Root IDs must remain integers")
    ids = np.asarray(ids, dtype=np.int64)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate model node IDs")
    if version not in (630, 783):
        raise ValueError("Unsupported connectome version")
    unique = raw.drop_duplicates("root_id", keep=False).set_index("root_id")
    duplicates = raw[raw.root_id.duplicated(False)]
    consolidated = []
    conflicts = {}
    for rid, group in duplicates.groupby("root_id", sort=True):
        row = {}
        bad = []
        for col in raw.columns.drop("root_id"):
            values = group[col].dropna().unique()
            row[col] = values[0] if len(values) == 1 else np.nan
            if len(values) > 1:
                bad.append(col)
        row["root_id"] = rid
        consolidated.append(row)
        conflicts[int(rid)] = ";".join(bad)
    if consolidated:
        unique = pd.concat([unique, pd.DataFrame(consolidated).set_index("root_id")])
    table = unique.reindex(ids).copy()
    table.index.name = "root_id"
    table["dataset_version"] = version
    counts = raw.groupby("root_id").size()
    table["annotation_rows"] = counts.reindex(ids, fill_value=0).values
    table["conflicting_fields"] = [conflicts.get(int(i), "") for i in ids]
    table["annotation_confidence"] = "not supplied; NT confidence is separate"
    return table


def populations(a, version):
    if set(a.dataset_version.unique()) != {version}:
        raise ValueError("Annotation version mismatch")
    cls = a.cell_class.fillna("")
    sup = a.super_class.fillna("")
    labels = a.cell_type.fillna("") + ";" + a.hemibrain_type.fillna("")
    pop = {
        "KC": cls.isin(["Kenyon_Cell", "KenyonCell"]),
        "ALPN": cls.eq("ALPN"), "ORN": cls.eq("olfactory") & sup.eq("sensory"),
        "visual": sup.eq("visual_projection"), "gustatory": cls.eq("gustatory"),
        "sensory": sup.eq("sensory"), "PAM": labels.str.contains(r"(?:^|;)PAM", regex=True),
        "PPL1": labels.str.contains(r"(?:^|;)PPL1", regex=True),
        "APL": labels.str.contains(r"(?:^|;)APL(?:;|$)", regex=True),
        "DPM": labels.str.contains(r"(?:^|;)DPM(?:;|$)", regex=True),
        "MBON": cls.eq("MBON"), "DN": sup.eq("descending"),
        "octopamine_predicted": a.top_nt.fillna("").str.lower().isin(["oct", "octopamine"]),
    }
    # Release-specific functional identities only. No v783 sugar/water/MN9 guess.
    for name, ids in {"sugar": official_ids("neu_sugar"), "water": official_ids("neu_water"),
                      "MN9": np.array([720575940660219265, 720575940645521262], dtype=np.int64)}.items():
        pop[name] = pd.Series(a.index.isin(ids) if version == 630 else np.zeros(len(a), bool), index=a.index)
    return {k: np.asarray(v, dtype=bool) for k, v in pop.items()}


def validate_edges(ids, edges, version):
    if version != 630:
        raise ValueError("Shiu edge schema is v630 only")
    if not np.issubdtype(np.asarray(ids).dtype, np.integer):
        raise ValueError("Root IDs must remain integers")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate model node IDs")
    for direction in ("Pre", "Post"):
        if not np.issubdtype(edges[direction + "synaptic_ID"].dtype, np.integer):
            raise ValueError("Root IDs must remain integers")
        idx = edges[direction + "synaptic_Index"].to_numpy()
        if not np.issubdtype(idx.dtype, np.integer) or (idx < 0).any() or (idx >= len(ids)).any():
            raise ValueError("Invalid edge index")
        if not np.array_equal(ids[idx], edges[direction + "synaptic_ID"].to_numpy()):
            raise ValueError("Root ID/index mismatch")
    if (edges.Connectivity <= 0).any() or not edges.Excitatory.isin([-1, 1]).all():
        raise ValueError("Invalid edge weight/sign")
    if not np.array_equal(edges["Excitatory x Connectivity"], edges.Excitatory * edges.Connectivity):
        raise ValueError("Signed weight mismatch")


def graph630(ids, edges):
    validate_edges(ids, edges, 630)
    return sparse.csr_matrix((edges.Connectivity.to_numpy(),
                              (edges.Presynaptic_Index.to_numpy(), edges.Postsynaptic_Index.to_numpy())),
                             shape=(len(ids), len(ids)), dtype=np.int64)


def threshold_graph(graph, threshold):
    g = graph.copy()
    g.data[g.data < threshold] = 0
    g.eliminate_zeros()
    return g


def expand(g, selected, depth, upstream=True):
    out = selected.copy()
    for _ in range(depth):
        adjacent = np.asarray(g[:, out].sum(axis=1)).ravel() if upstream else np.asarray(g[out].sum(axis=0)).ravel()
        out |= adjacent > 0
    return out


def select_candidates(g, pop, cfg):
    core = np.logical_or.reduce([pop[k] for k in ["KC", "ALPN", "PAM", "PPL1", "APL", "MBON"]])
    inputs = pop["sugar"] | pop["water"] | pop["gustatory"] | pop["ORN"] | pop["visual"]
    out = {"C0": np.ones(g.shape[0], bool), "C1": core}
    for depth in cfg["upstream_depths"]:
        out[f"C2_d{depth}"] = expand(g, core, depth) | inputs
    # Return paths with at most two hops each way, plus explicitly named DPM.
    returns = expand(g, core, 2, False) & expand(g, core, 2, True)
    out["C3"] = out["C2_d1"] | returns | pop["DPM"]
    # Directed corridors with at most configured hops from official inputs to MN9;
    # include anatomically downstream descending candidates, without asserting function.
    sources = pop["sugar"] | pop["water"]
    targets = pop["MN9"]
    from scipy.sparse.csgraph import dijkstra
    ds = dijkstra(g, directed=True, indices=np.flatnonzero(sources), unweighted=True, min_only=True)
    dt = dijkstra(g.T.tocsr(), directed=True, indices=np.flatnonzero(targets), unweighted=True, min_only=True)
    corridors = (ds + dt) <= cfg["output_max_hops"]
    downstream_dn = pop["DN"] & expand(g, pop["MBON"], 2, False)
    out["C4"] = out["C3"] | corridors | targets | downstream_dn
    return out


def boundary(g, mask):
    inside = g[mask][:, mask]
    incoming = int(g[:, mask].sum()) - int(inside.sum())
    outgoing = int(g[mask].sum()) - int(inside.sum())
    return {"nodes": int(mask.sum()), "edges": int(inside.nnz), "internal_weight": int(inside.sum()),
            "boundary_in_weight": incoming, "boundary_out_weight": outgoing,
            "incoming_weight_retention": float(inside.sum() / max(1, inside.sum() + incoming)),
            "outgoing_weight_retention": float(inside.sum() / max(1, inside.sum() + outgoing)),
            "removed_edge_rows": int(g.nnz - inside.nnz), "node_retention": float(mask.mean()),
            "edge_retention": float(inside.nnz / g.nnz)}


def graph_summary(g):
    weak, wl = connected_components(g, directed=True, connection="weak")
    strong, sl = connected_components(g, directed=True, connection="strong")
    quantiles = lambda x: np.quantile(np.asarray(x).ravel(), [0, .25, .5, .75, .95, 1]).tolist()
    return {"nodes": g.shape[0], "edges": g.nnz, "weight": int(g.sum()), "weak_components": weak,
            "strong_components": strong, "largest_scc": int(np.bincount(sl).max()),
            "largest_wcc": int(np.bincount(wl).max()), "reciprocal_directed_edges": int(g.multiply(g.T.sign()).nnz),
            "quantiles_levels": [0, .25, .5, .75, .95, 1], "edge_weight_quantiles": quantiles(g.data),
            "in_degree_quantiles": quantiles(g.getnnz(axis=0)), "out_degree_quantiles": quantiles(g.getnnz(axis=1)),
            "weighted_in_quantiles": quantiles(g.sum(axis=0)), "weighted_out_quantiles": quantiles(g.sum(axis=1))}


def export_candidate(name, mask, comp, edges, version=630):
    if version != 630:
        raise ValueError("Functional candidates must use v630")
    folder = PROCESSED / name
    folder.mkdir(parents=True, exist_ok=True)
    selected = comp.loc[mask]
    selected.to_csv(folder / "neurons.csv")
    remap = np.full(len(comp), -1, dtype=np.int64)
    remap[mask] = np.arange(mask.sum())
    keep = mask[edges.Presynaptic_Index.to_numpy()] & mask[edges.Postsynaptic_Index.to_numpy()]
    sub = edges.loc[keep].copy()
    for col in ["Presynaptic_Index", "Postsynaptic_Index"]:
        sub[col] = remap[sub[col].to_numpy()]
    validate_edges(selected.index.to_numpy(), sub, version)
    sub.to_parquet(folder / "connections.parquet", index=False)
    np.save(folder / "full_indices.npy", np.flatnonzero(mask))
    return {"ids_sha256": hashlib.sha256(selected.index.to_numpy(dtype=np.int64).tobytes()).hexdigest(),
            "neurons_sha256": sha(folder / "neurons.csv"), "connections_sha256": sha(folder / "connections.parquet")}
