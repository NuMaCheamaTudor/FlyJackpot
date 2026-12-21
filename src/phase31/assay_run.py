"""Run the frozen Mushroom Body assays on the full C0 graph."""

import argparse
import gc
import json
from pathlib import Path
import time

import brian2 as b2
import numpy as np

from src.circuits import ROOT, official_ids, sha
from src.phase31.assay_plan import (DURATION, END, PLAN, POPS, START, event_hash, inventory,
                                   pulses_for, type_is)

RAW = ROOT / "results/local/phase31_assays"


def population_masks(table, plan):
    groups = {pop: table[f"pop_{pop}"].to_numpy() for pop in POPS}
    for key, ids in plan["groups"].items():
        groups[key] = table.index.isin(ids)
    for pop in ("KC", "ALPN", "PAM", "PPL1", "APL", "DPM", "MBON"):
        for side in ("left", "right"):
            groups[f"{pop}/{side}"] = groups[pop] & table.side.eq(side).to_numpy()
            if pop in ("KC", "MBON", "PAM", "PPL1"):
                rows = table[groups[f"{pop}/{side}"]]
                for label in sorted(rows.compartment_annotation.dropna().unique()):
                    name = f"{pop}/{side}/{label or 'unassigned'}"
                    groups[name] = groups[f"{pop}/{side}"] & table.compartment_annotation.eq(label).to_numpy()
    for label, place in plan["compartment_labels"].items():
        groups[f"reviewed-type/{label}/{place}"] = type_is(table, label).to_numpy()
    return {name: np.flatnonzero(mask) for name, mask in groups.items() if mask.any()}


def synapse_selection(brain, table, plan):
    pre = np.asarray(brain.synapses.i)
    post = np.asarray(brain.synapses.j)
    pn_ids = plan["groups"]["PN_DM1_left"] + plan["groups"]["PN_DM1_right"]
    dm1 = table.index.isin(pn_ids)
    neg_input = np.flatnonzero(dm1[post])
    negative = np.asarray(brain.synapses.w[neg_input]) < 0
    return {
        "APL_off": (np.flatnonzero(table.pop_APL.to_numpy()[pre]), 0.0),
        "DM1_PN_negative_input_off": (neg_input[negative], 0.0),
        "DM1_PN_KC_half_gain": (np.flatnonzero(dm1[pre] & table.pop_KC.to_numpy()[post]), 0.5),
    }


class SignedArrivals:
    """Reconstruct scheduled presynaptic weight arrivals independently from g.

    These sums include arrivals during refractory periods. Voltage and effective g
    are taken directly from Brian monitors and include refractory/reset effects.
    """

    def __init__(self, synapses, trace_indices, neurons):
        self.synapses = synapses
        lookup = np.full(neurons, -1, dtype=np.int16)
        lookup[trace_indices] = np.arange(len(trace_indices))
        post_slot = lookup[np.asarray(synapses.j)]
        edges = np.flatnonzero(post_slot >= 0)
        pre = np.asarray(synapses.i[edges])
        order = np.argsort(pre, kind="stable")
        self.edges = edges[order]
        self.post_slot = post_slot[self.edges]
        self.bounds = np.r_[0, np.cumsum(np.bincount(pre, minlength=neurons))]
        self.cells = len(trace_indices)

    def record(self, indices, ticks):
        excitation = np.zeros((self.cells, DURATION))
        inhibition = np.zeros_like(excitation)
        weights = np.asarray(self.synapses.w[self.edges] / b2.mV)
        delay_ticks = 18
        order = np.argsort(indices, kind="stable")
        neurons, starts = np.unique(indices[order], return_index=True)
        for i, events in zip(neurons, np.split(order, starts[1:])):
            left, right = self.bounds[i:i + 2]
            if right == left:
                continue
            when = ticks[events] + delay_ticks
            when = when[when < DURATION]
            for slot, weight in zip(self.post_slot[left:right], weights[left:right]):
                values = excitation if weight >= 0 else inhibition
                values[slot, when] += weight
        return excitation, inhibition


def count_populations(indices, ticks, groups, cells, analysis_window):
    start, end = analysis_window
    inside = (ticks >= start) & (ticks < end)
    window_idx = indices[inside]
    window_ticks = ticks[inside]
    counts = np.bincount(window_idx, minlength=cells)
    first = np.full(cells, DURATION, dtype="int32")
    np.minimum.at(first, window_idx, window_ticks)
    elapsed = (end - start) * 0.0001
    baseline = np.bincount(indices[ticks < start], minlength=cells)
    recovery = np.bincount(indices[ticks >= end], minlength=cells)
    return {name: {
        "n": len(group), "spikes": int(counts[group].sum()), "firing_hz_per_cell": counts[group].mean() / elapsed,
        "active_cells": int((counts[group] > 0).sum()), "responsive_fraction": (counts[group] > 0).mean(),
        "latency_ms": (int(first[group].min()) - start) / 10 if first[group].min() < DURATION else None,
        "pre_spikes": int(baseline[group].sum()), "recovery_spikes": int(recovery[group].sum()),
    } for name, group in groups.items()}


def native_deliveries(brain, case, result):
    if case["kind"] in ("frozen_taste", "native_taste"):
        native_ids, matrix = brain.native_inputs()
        i, ticks = np.nonzero(matrix)
        return sorted(zip(map(int, ticks), map(int, native_ids[i])))
    return [tuple(map(int, row)) for row in result["delivered"]]


def verify_frozen(case, ids, ticks, delivered):
    folder = ROOT / "results/local/circuits" / case["fixture"]
    source = "neu_" + ("sugar" if case["mode"] == "sugar100" else "water")
    wanted = official_ids(source)
    reference = json.loads((folder / "metadata.json").read_text())
    actual = np.zeros((len(wanted), DURATION), dtype=np.uint8)
    index = {rid: i for i, rid in enumerate(wanted)}
    for tick, rid in delivered:
        actual[index[rid], tick] = 1
    import hashlib
    ihash = hashlib.sha256(wanted.tobytes() + actual.tobytes()).hexdigest()
    eh = event_hash(zip(ticks, ids))
    expected = (reference["input_hash"], reference["event_hash"])
    if (ihash, eh) != expected:
        raise ValueError(f"Frozen parity mismatch {case['name']}: got {(ihash, eh)}, expected {expected}")
    return {"input_sha256": ihash, "spike_sha256": eh, "fixture": case["fixture"]}


def run_trial(brain, table, plan, groups, recorder, variants, case, seed, split, out):
    brain.reset(seed=seed)
    pulses = pulses_for(plan, case, seed)
    variant = case.get("variant")
    if variant:
        edges, gain = variants[variant]
        original = np.asarray(brain.synapses.w[edges]).copy()
        brain.synapses.w[edges] = original * gain * b2.volt
    try:
        active = [] if case["kind"] == "sham" else pulses
        result = brain.advance(DURATION, active)
        trace = brain.trace()
        tick, ids = result["ticks"], result["ids"]
        indices = table.index.get_indexer(ids)
        if (indices < 0).any() or not result["finite"]:
            raise ValueError("Invalid C0 trial state")
        delivered = native_deliveries(brain, case, result)
        exc, inh = recorder.record(indices, tick)
    finally:
        if variant:
            brain.synapses.w[edges] = original * b2.volt

    full_window = case["kind"] in ("frozen_taste", "native_taste")
    window = (0, DURATION) if full_window else (START, END)
    pop = count_populations(indices, tick, groups, len(table), window)
    trace_indices = table.index.get_indexer(trace["ids"])
    slot, tr_ticks = np.unique(trace_indices), np.asarray(trace["ticks"])
    if len(slot) != len(plan["trace_ids"]) or not np.array_equal(tr_ticks, np.arange(DURATION)):
        raise ValueError("Incomplete membrane or synaptic trace")
    v = np.asarray(trace["v_mv"])
    g = np.asarray(trace["g_mv"])
    if v.shape != (len(trace_indices), DURATION) or not np.isfinite(v).all() or not np.isfinite(g).all():
        raise ValueError("Incomplete or nonfinite membrane samples")
    start, end = window
    per_trace = [{"root_id": str(root), "max_v_mV": float(v[i, start:end].max()),
                  "min_v_mV": float(v[i, start:end].min()), "max_g_mV": float(g[i, start:end].max()),
                  "min_g_mV": float(g[i, start:end].min()), "excitatory_arrival_total_mV": float(exc[i, start:end].sum()),
                  "inhibitory_arrival_total_mV": float(inh[i, start:end].sum())}
                 for i, root in enumerate(trace["ids"])]
    parity = verify_frozen(case, ids, tick, delivered) if split == "reference" else None
    target_events = set(zip(map(int, tick), map(int, ids)))
    evoked_at_next_tick = sum((t + 1, rid) in target_events for t, rid in delivered)
    if case["kind"] == "direct" and (delivered != active or evoked_at_next_tick != len(active)):
        # Preserve evidence of a failed direct positive control instead of raising.
        positive_control = False
    else:
        positive_control = True if case["kind"] == "direct" else None
    if case["kind"] == "sham" and delivered:
        raise ValueError("Sham incorrectly delivered stimulation")

    out.mkdir(parents=True, exist_ok=True)
    archive = out / "record.npz"
    np.savez_compressed(archive, spike_ids=ids, spike_ticks=tick,
                        command_ticks=np.asarray([t for t, _ in pulses], dtype=np.int32),
                        command_ids=np.asarray([rid for _, rid in pulses], dtype=np.int64),
                        delivered_ticks=np.asarray([t for t, _ in delivered], dtype=np.int32),
                        delivered_ids=np.asarray([rid for _, rid in delivered], dtype=np.int64),
                        trace_ids=trace["ids"], trace_ticks=tr_ticks, voltage_mV=v, synaptic_g_mV=g,
                        scheduled_excitatory_mV=exc, scheduled_inhibitory_mV=inh)
    metadata = {
        "protocol_sha256": sha(PLAN), "case": case["name"], "kind": case["kind"], "split": split,
        "seed": seed, "duration_ticks": DURATION, "window_ticks": list(window), "variant": variant,
        "variant_edges": len(edges) if variant else 0, "cells": len(table), "edges": len(brain.synapses),
        "pulse_hash": event_hash(pulses), "delivered_hash": event_hash(delivered),
        "planned_synthetic_pulses": len(pulses), "delivered_pulses": len(delivered),
        "suppressed_pulses": len(active) - len(delivered) if not full_window else None,
        "target_spikes_at_next_tick": evoked_at_next_tick, "direct_control_passed": positive_control,
        "spike_sha256": event_hash(zip(tick, ids)),
        "spikes": len(tick), "active_cells": len(np.unique(ids)),
        "global_active_fraction": len(np.unique(ids)) / len(table),
        "frozen_parity": parity, "population": pop, "trace_summary": per_trace,
        "archive_sha256": sha(archive), "simulation_wall_s": result["brain_s"],
    }
    temporary = out / "trial.tmp"
    temporary.write_text(json.dumps(metadata, allow_nan=False, separators=(",", ":")) + "\n")
    temporary.replace(out / "trial.json")
    print(f"{split:11} {case['name']:31} {seed} {len(tick):6} spikes | "
          f"PN {pop['ALPN']['spikes']:5} KC {pop['KC']['spikes']:4} MBON {pop['MBON']['spikes']:4} "
          f"DAN {pop['PAM']['spikes'] + pop['PPL1']['spikes']:4}", flush=True)


def jobs_for(plan, splits):
    for split in splits:
        for case in plan["cases"]:
            if case["split"] not in (split, "both") or split == "reference" and case["split"] != "reference":
                continue
            if split == "reference":
                seeds = [0 if case["mode"] == "sugar100" else 11]
            else:
                seeds = plan["splits"][split]
            for seed in seeds:
                yield split, case, seed


def main():
    from src.phase31.brain import Brain

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("reference", "calibration", "heldout", "all"), default="all")
    parser.add_argument("--out", type=Path, default=RAW)
    parser.add_argument("--case", action="append", help="Run only the named case (repeatable)")
    parser.add_argument("--heldout-shard", type=int, choices=(0, 1), help="Run one of two disjoint held-out case batches")
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text())
    shard_cases = None
    if args.heldout_shard is not None:
        if args.split != "heldout":
            parser.error("--heldout-shard requires --split heldout")
        names = [case["name"] for case in plan["cases"] if case["split"] in ("both", "heldout")]
        shard_cases = set(names[args.heldout_shard::2])
    if args.split == "heldout":
        calibration = list(jobs_for(plan, ("calibration",)))
        if any(not (args.out / split / f"{case['name']}__{seed}" / "trial.json").exists()
               for split, case, seed in calibration):
            parser.error("Complete all calibration trials before running held-out trials")
    table = inventory()
    groups = population_masks(table, plan)
    splits = ("reference", "calibration", "heldout") if args.split == "all" else (args.split,)
    mode = None
    brain = None
    started = time.perf_counter()
    for split, case, seed in jobs_for(plan, splits):
        if args.case and case["name"] not in args.case:
            continue
        if shard_cases is not None and case["name"] not in shard_cases:
            continue
        out = args.out / split / f"{case['name']}__{seed}"
        done = out / "trial.json"
        if done.exists():
            existing = json.loads(done.read_text())
            if existing["protocol_sha256"] != sha(PLAN) or sha(out / "record.npz") != existing["archive_sha256"]:
                raise ValueError(f"Existing assay evidence changed: {out}")
            continue
        next_mode = case.get("mode", "pulses")
        if mode != next_mode:
            # Release the serial worker's previous topology before loading another.
            brain = variants = recorder = None
            gc.collect()
            mode = next_mode
            brain = Brain(seed=seed, mode=mode, trace_ids=plan["trace_ids"],
                          measure_native_inputs=mode != "pulses")
            trace_indices = table.index.get_indexer(brain.trace()["ids"])
            if (trace_indices < 0).any():
                raise ValueError("Invalid monitored root ID")
            recorder = SignedArrivals(brain.synapses, trace_indices, len(table))
            variants = synapse_selection(brain, table, plan) if mode == "pulses" else {}
        run_trial(brain, table, plan, groups, recorder, variants, case, seed, split, out)
    print(f"Assays finished in {time.perf_counter() - started:.1f} wall seconds", flush=True)


if __name__ == "__main__":
    main()
