"""Freeze v630 assay conditions and construct reproducible 0.1-ms pulse streams."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from src.circuits import COMP, PROCESSED, ROOT, official_ids, sha

AUDIT = ROOT / "audit/phase_3_1"
PLAN = AUDIT / "assay_protocol.json"
START, END, DURATION = 2000, 6000, 10000
SIDES = ("left", "right")
PATHWAYS = {"DM1": ("ORN_DM1", "DM1_lPN"), "VA2": ("ORN_VA2", "VA2_adPN")}
POPS = ("MN9", "ORN", "ALPN", "KC", "PAM", "PPL1", "APL", "DPM", "MBON")
COMPARTMENTS = {"PAM01": "gamma5", "PAM11": "alpha1", "PPL101": "gamma1pedc",
                "MBON01": "gamma5/beta-prime2a", "MBON07": "alpha1", "MBON11": "gamma1pedc"}
SOURCES = {
    "reference_model": "https://www.nature.com/articles/s41586-024-07763-9",
    "receptor_glomerulus": "https://www.nature.com/articles/nature07983",
    "odor_ligands": "https://doi.org/10.1111/ejn.70036",
    "odor_selectivity": "https://www.nature.com/articles/srep21841",
    "pn_phys": "https://wilson.hms.harvard.edu/sites/g/files/omnuum8421/files/wilson-lab/files/olsenwilson2010_som.pdf",
    "mb_types": "https://doi.org/10.7554/eLife.62576",
    "apl_phys": "https://pmc.ncbi.nlm.nih.gov/articles/PMC4000970/",
    "kc_phys": "https://doi.org/10.1152/jn.01048.2007",
}


def inventory():
    ids = pd.read_csv(COMP, index_col=0).index
    table = pd.read_parquet(PROCESSED / "inventory_630.parquet").reindex(ids)
    if not ids.is_unique or len(ids) != 127400 or not table.dataset_version.eq(630).all():
        raise ValueError("Invalid C0 / annotation join")
    return table


def type_is(table, label):
    return table[["cell_type", "hemibrain_type"]].eq(label).any(axis=1)


def build_plan():
    table = inventory()
    graph = sparse.load_npz(PROCESSED / "graph630.npz")
    if graph.nnz != 14687178:
        raise ValueError("Unexpected v630 topology")
    groups = {}
    pathway_checks = {}
    pn_ids = set()
    trace = set()
    for pathway, (orn, pn) in PATHWAYS.items():
        for side in SIDES:
            side_mask = table.side.eq(side)
            masks = [(table[f"pop_{pop}"] & type_is(table, label) & side_mask).to_numpy()
                     for pop, label in (("ORN", orn), ("ALPN", pn))]
            on, pn_on = [np.flatnonzero(mask) for mask in masks]
            if not len(on) or len(pn_on) != 1:
                raise ValueError(f"Ambiguous {pathway} {side} coverage")
            same_side_edges = graph[on][:, pn_on].nnz
            if not same_side_edges:
                raise ValueError(f"Missing {pathway} {side} ORN to PN edge")
            key = f"{pathway}_{side}"
            groups[f"ORN_{key}"] = sorted(map(int, table.index[on]))
            groups[f"PN_{key}"] = list(map(int, table.index[pn_on]))
            pn_ids.update(groups[f"PN_{key}"])
            trace.update(groups[f"PN_{key}"])
            trace.update(groups[f"ORN_{key}"][:1])
            ipsi_kc = (table.pop_KC & side_mask).to_numpy()
            row = graph.getrow(pn_on[0])
            kc = [(int(weight), int(table.index[idx])) for idx, weight in zip(row.indices, row.data) if ipsi_kc[idx]]
            if not kc:
                raise ValueError(f"Missing {pathway} {side} PN to KC edge")
            trace.update(root for _, root in sorted(kc, key=lambda x: (-x[0], x[1]))[:2])
            pathway_checks[key] = {"ORN_PN_pairs_ipsilateral": same_side_edges, "PN_KC_pairs_ipsilateral": len(kc),
                                   "max_PN_KC_synapse_count": max(w for w, _ in kc)}

    for side in SIDES:
        side_table = table[table.side.eq(side)]
        for pop, label in (("ALPN", None), ("KC", None), ("PAM", "PAM01"), ("PPL1", "PPL101"),
                           ("APL", "APL"), ("DPM", "DPM"), ("MBON", "MBON01"), ("visual", None)):
            mask = side_table[f"pop_{pop}"]
            if label:
                mask = mask & type_is(side_table, label)
            select = side_table[mask].sort_index().index[:1]
            if len(select) != 1:
                raise ValueError(f"Missing direct target {pop} {side}")
            groups[f"direct_{pop}_{side}"] = list(map(int, select))
            trace.update(select)
        for label in COMPARTMENTS:
            trace.update(side_table[type_is(side_table, label)].sort_index().index[:1])
        kc_groups = side_table[side_table.pop_KC].groupby("compartment_annotation", dropna=False)
        trace.update(int(part.index.min()) for _, part in kc_groups)

    trace.update(table.index[table.pop_MN9])
    trace.update(sorted(map(int, official_ids("neu_sugar")))[:1])
    trace.update(sorted(map(int, official_ids("neu_water")))[:1])
    rng = np.random.default_rng(311919)
    decoys = {}
    known_orns = set().union(*(set(ids) for name, ids in groups.items() if name.startswith("ORN_")))
    for side in SIDES:
        src = groups[f"ORN_DM1_{side}"] + groups[f"ORN_VA2_{side}"]
        candidates = sorted(set(map(int, table.index[table.pop_ORN & table.side.eq(side)])) - known_orns)
        decoys.update(zip(src, map(int, rng.choice(candidates, len(src), replace=False))))

    conditions = []

    def add(name, kind, split, **parameters):
        conditions.append({"name": name, "kind": kind, "split": split, **parameters})

    frozen = {"sugar100": "calibration_C0_sugar100_0", "water160": "heldout_C0_water160_11"}
    for source, folder in frozen.items():
        add(f"frozen_{source}", "frozen_taste", "reference", mode=source, fixture=folder)
        add(f"taste_{source}", "native_taste", "both", mode=source)
    add("blank", "blank", "both")
    add("sham", "sham", "both", targets=groups["direct_KC_left"])
    for pop in ("ALPN", "KC", "APL", "PAM", "PPL1", "DPM", "MBON", "visual"):
        for side in SIDES:
            name = f"direct_{pop}_{side}"
            add(name, "direct", "both", targets=groups[name])

    for pathway in PATHWAYS:
        for hz in (20, 50, 100):
            add(f"{pathway}_bilateral_{hz}", "orn", "both" if hz == 50 else "calibration",
                rates_hz={pathway: hz}, sides=list(SIDES))
        for side in SIDES:
            add(f"{pathway}_{side}_50", "orn", "heldout", rates_hz={pathway: 50}, sides=[side])
        add(f"{pathway}_PN_bypass", "pn", "both", rates_hz={pathway: 50}, sides=list(SIDES))
    for name, rates in (("ethyl_propionate", {"DM1": 50, "VA2": 10}),
                        ("2_3_butanedione", {"DM1": 10, "VA2": 50})):
        add(name, "orn", "both", rates_hz=rates, sides=list(SIDES))
        add(name + "_identity_shuffle", "orn", "heldout", rates_hz=rates, sides=list(SIDES), shuffle=True)
        add(name + "_APL_off", "orn", "heldout", rates_hz=rates, sides=list(SIDES), variant="APL_off")
    add("DM1_PN_negative_input_off", "orn", "heldout", rates_hz={"DM1": 50}, sides=list(SIDES), variant="DM1_PN_negative_input_off")
    add("DM1_PN_KC_half_gain", "orn", "heldout", rates_hz={"DM1": 50}, sides=list(SIDES), variant="DM1_PN_KC_half_gain")

    target_ids = trace | set(decoys.values()) | known_orns | pn_ids
    catalogue = {}
    for root, row in table.loc[sorted(target_ids)].iterrows():
        catalogue[str(root)] = {"side": row.side, "v630_type": row.compartment_annotation or "unassigned",
                                "origin": "v630 Phase 3.0 inventory", "organ": "antenna" if int(root) in known_orns else None}
    return {
        "version": 1, "dataset": 630, "neurons": 127400, "connections": 14687178,
        "anatomy_sha256": sha(PROCESSED / "inventory_630.parquet"), "pathway_sources": SOURCES,
        "stimulus": {"timebase_s": 0.0001, "duration_ticks": DURATION, "window_ticks": [START, END],
                     "kick_mV": 68.75, "direct_interval_ticks": 200, "direct_random_offset_ticks": 100,
                     "drive_model": "Independent Bernoulli voltage kicks (Hz per selected v630 cell); synthetic. Two odor names designate partial two-receptor hypotheses informed by ligand rank, with assumed cross-drive and no concentration mapping. No other receptor drives or ambient activity.",
                     "synthetic_refractory": "original 2.2 ms C0 refractory; skip refractory kicks",
                     "native_taste_refractory": "upstream Shiu Poisson protocol, target refractory zero"},
        "splits": {"calibration": [31101, 31102], "heldout": [31201, 31202, 31203, 31204, 31205]},
        "outcomes": {"responder": "at least one extra spike in the stimulus window versus same-seed blank",
                     "paired_interval": "two-sided Student t 95% for initial held-out screen; seeds as units; zero-variance interval is degenerate; no multiplicity correction; no independent biological validation",
                     "odor_path_gate": "both cognate PN response and separation of KC and MBON odor patterns against paired sham/identity shuffle; require lower 95% bound > 0 on KC and MBON within-minus-between Jaccard, nonzero response versus sham, and higher cognate PN rates than identity shuffle",
                     "sample_size": "five held-out seeds per condition as initial screen, release requires independent empirical calibration and justified power/margins",
                     "latency": "first stimulus-window spike relative to tick 2000. Native taste uses a separate full-episode window",
                     "overlap": "Jaccard index of responder ID sets; empty/empty undefined"},
        "variants": {"APL_off": "zero only outgoing APL synaptic weights, retain edges and delay",
                     "DM1_PN_negative_input_off": "zero only negative-weight incoming edges to reviewed DM1_lPNs",
                     "DM1_PN_KC_half_gain": "multiply only reviewed DM1_lPN to KC weights by 0.5"},
        "compartment_labels": COMPARTMENTS,
        "compartment_scope": "exact type names are cross-dataset anatomical hypotheses, not functional identity validation or compartmental C0 simulation",
        "pathway_checks": pathway_checks, "target_catalogue": catalogue, "groups": groups,
        "trace_ids": sorted(map(int, trace)), "shuffle_id_map": {str(k): v for k, v in decoys.items()},
        "cases": conditions,
    }


def pulses_for(plan, case, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    kind = case["kind"]
    if kind in ("blank", "native_taste", "frozen_taste"):
        return []
    if kind in ("sham", "direct"):
        offset = int(rng.integers(0, plan["stimulus"]["direct_random_offset_ticks"]))
        return [(tick, root) for tick in range(START + offset, END, 200) for root in case["targets"]]
    result = []
    for pathway in PATHWAYS:
        for side in SIDES:
            # Use independent stable per-pathway/side streams so unilateral trials
            # replay the same corresponding component of the bilateral stream.
            branch = list(PATHWAYS).index(pathway) * 2 + SIDES.index(side)
            sub_rng = np.random.default_rng(np.random.SeedSequence([seed, branch]))
            rate = case["rates_hz"].get(pathway, 0)
            if not rate or side not in case["sides"]:
                continue
            prefix = "PN" if kind == "pn" else "ORN"
            targets = np.asarray(plan["groups"][f"{prefix}_{pathway}_{side}"], dtype=np.int64)
            i, t = np.nonzero(sub_rng.random((len(targets), END - START)) < rate * 0.0001)
            for tick, root in zip(t, targets[i]):
                rid = int(root)
                if case.get("shuffle"):
                    rid = plan["shuffle_id_map"][str(rid)]
                result.append((START + int(tick), rid))
    return sorted(result)


def event_hash(rows):
    rows = list(rows)
    ticks = np.asarray([t for t, _ in rows], dtype="<i4")
    ids = np.asarray([rid for _, rid in rows], dtype="<i8")
    return sha256(ids.tobytes() + ticks.tobytes()).hexdigest()


def freeze():
    if PLAN.exists():
        raise FileExistsError(f"Frozen protocol exists: {PLAN}")
    plan = build_plan()
    PLAN.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    # One held-out synthetic odor sequence for a separately implemented one-shot
    # versus multi-window parity check. Root IDs remain strings on the wire.
    seed = plan["splits"]["heldout"][0]
    case = next(row for row in plan["cases"] if row["name"] == "ethyl_propionate")
    pulses = pulses_for(plan, case, seed)
    (AUDIT / "odor_replay.json").write_text(json.dumps({
        "protocol_sha256": sha(PLAN), "case": case["name"], "seed": seed, "duration_ticks": DURATION,
        "pulse_hash": event_hash(pulses), "pulses": [[t, str(rid)] for t, rid in pulses],
    }, separators=(",", ":")) + "\n")
    print(f"Frozen {len(plan['cases'])} conditions at {sha(PLAN)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    freeze()
