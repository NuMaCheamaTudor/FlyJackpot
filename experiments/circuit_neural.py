"""One serial, isolated trial using unchanged upstream Brian2 model functions."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".external/shiu"))


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    args = parser.parse_args()
    case = json.loads(args.case.read_text())
    import brian2 as b2
    import numpy as np
    import pandas as pd
    import model
    from src.circuits import COMP, CON, PROCESSED, official_ids, protocol, sha

    protocol()
    out = args.case.parent
    params = model.default_params.copy()
    params["r_poi"] = case["hz"] * b2.Hz
    params["t_run"] = case["duration_s"] * b2.second
    b2.defaultclock.dt = .1 * b2.ms
    b2.prefs.codegen.target = "cython"
    b2.prefs.codegen.runtime.cython.cache_dir = str(ROOT / ".cache/brian2")
    b2.seed(case["seed"])
    np.random.seed(case["seed"])
    folder = PROCESSED / case["candidate"]
    comp_path = COMP if case["candidate"] == "C0" else folder / "neurons.csv"
    con_path = CON if case["candidate"] == "C0" else folder / "connections.parquet"
    ids = pd.read_csv(comp_path, index_col=0).index.to_numpy(dtype=np.int64)
    neu, syn, monitor = model.create_model(comp_path, con_path, params)
    requested = official_ids(case["source"])
    present = requested[np.isin(requested, ids)]
    indices = pd.Index(ids).get_indexer(present)
    objects = [neu, syn, monitor]
    if case["candidate"] == "C0":
        pois, neu = model.poi(neu, indices, [], params)
        objects.extend(pois)
    elif len(indices):
        # A prescribed exogenous stimulus, not reference-brain spike activity.
        plan = np.load(ROOT / case["stimulus_plan"] / "inputs.npz")
        lookup = pd.Index(plan["ids"]).get_indexer(present)
        if (lookup < 0).any():
            raise ValueError("Missing prescribed stimulus target")
        source, tick = np.nonzero(plan["pulses"][lookup])
        order = np.lexsort((source, tick))
        stimulus = b2.SpikeGeneratorGroup(len(present), source[order], tick[order] * b2.defaultclock.dt, name="exogenous_stimulus")
        delivery = b2.Synapses(stimulus, neu, on_pre="v_post += stimulus_weight", namespace={"stimulus_weight": params["w_syn"] * params["f_poi"]}, name="stimulus_delivery")
        delivery.connect(i=np.arange(len(indices)), j=indices)
        neu.rfc[indices] = 0 * b2.ms
        objects.extend([stimulus, delivery])
    before = after = None
    if len(indices):
        before = b2.StateMonitor(neu, "v", record=indices, when="before_synapses", name="input_before")
        after = b2.StateMonitor(neu, "v", record=indices, when="after_synapses", name="input_after")
        objects.extend([before, after])
    replay_edges = 0
    if case.get("replay"):
        ref = np.load(ROOT / case["replay"] / "spikes.npz")
        full = pd.read_parquet(CON, columns=["Presynaptic_ID", "Postsynaptic_ID", "Excitatory x Connectivity"])
        cross = full[~full.Presynaptic_ID.isin(ids) & full.Postsynaptic_ID.isin(ids)]
        external = np.sort(cross.Presynaptic_ID.unique())
        ext_index = pd.Index(external)
        evt = ext_index.get_indexer(ref["ids"])
        keep = evt >= 0
        ticks = ref["ticks"][keep]
        order = np.lexsort((evt[keep], ticks))
        generator = b2.SpikeGeneratorGroup(len(external), evt[keep][order], ticks[order] * b2.defaultclock.dt, name="recorded_boundary")
        boundary = b2.Synapses(generator, neu, "w : volt", on_pre="g_post += w", delay=params["t_dly"], name="boundary_synapses")
        boundary.connect(i=ext_index.get_indexer(cross.Presynaptic_ID), j=pd.Index(ids).get_indexer(cross.Postsynaptic_ID))
        boundary.w = cross["Excitatory x Connectivity"].to_numpy() * params["w_syn"]
        replay_edges = len(cross)
        objects.extend([generator, boundary])
        del full, cross, ref
    network = b2.Network(*objects)
    initialization = time.perf_counter() - started
    compile_start = time.perf_counter()
    network.run(0 * b2.second)
    compilation = time.perf_counter() - compile_start
    run_start = time.perf_counter()
    network.run(params["t_run"])
    simulation = time.perf_counter() - run_start
    ticks = np.rint(np.asarray(monitor.t / b2.defaultclock.dt)).astype(np.int32)
    spike_ids = ids[np.asarray(monitor.i)]
    np.savez_compressed(out / "spikes.npz", ids=spike_ids, ticks=ticks)
    pulses = np.zeros((0, int(round(case["duration_s"] / .0001))), dtype=np.uint8)
    if before is not None:
        delta = np.asarray((after.v - before.v) / (params["w_syn"] * params["f_poi"]))
        rounded = np.rint(delta)
        if not np.allclose(delta, rounded, atol=1e-10) or (rounded < 0).any() or (rounded > 1).any():
            raise ValueError("External input pulse measurement was not Bernoulli")
        pulses = rounded.astype(np.uint8)
    np.savez_compressed(out / "inputs.npz", ids=present, pulses=pulses)
    ihash = hashlib.sha256(present.tobytes() + pulses.tobytes()).hexdigest()
    eventhash = hashlib.sha256(spike_ids.tobytes() + ticks.tobytes()).hexdigest()
    baseline_exact = None
    if case["candidate"] == "C0" and case["condition"] == "sugar100" and case["seed"] == 0 and case["duration_s"] == 1:
        old = pd.read_parquet(ROOT / "results/shiu100/sugarR.parquet")
        old = old[old.trial == 0]
        lhs = np.rec.fromarrays([spike_ids, ticks], names="id,tick")
        rhs = np.rec.fromarrays([old.flywire_id.to_numpy(dtype=np.int64), np.rint(old.t.to_numpy()/.0001).astype(np.int32)], names="id,tick")
        baseline_exact = np.array_equal(np.sort(lhs), np.sort(rhs))
        if not baseline_exact:
            raise ValueError("Monitored C0 does not reproduce the saved original seed0 trial")
    metadata = {**case, "status": "complete", "input_hash": ihash, "event_hash": eventhash,
                "spike_events": len(ticks), "active_neurons": len(np.unique(spike_ids)),
                "stimulated_ids": [str(i) for i in present], "omitted_input_ids": [str(i) for i in requested if i not in present],
                "initialization_s": initialization, "compile_s": compilation, "simulation_s": simulation,
                "total_s": time.perf_counter() - started, "steps_per_s": case["duration_s"] / .0001 / simulation,
                "real_time_factor": case["duration_s"] / simulation,
                "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if platform.system() == "Darwin" else 1024),
                "replay_edges": replay_edges, "baseline_trial0_exact": baseline_exact,
                "neuron_file_sha256": sha(comp_path), "connectivity_file_sha256": sha(con_path),
                "spikes_sha256": sha(out / "spikes.npz"), "inputs_sha256": sha(out / "inputs.npz"),
                "python": platform.python_version(), "brian2": b2.__version__, "numpy": np.__version__}
    temp = out / "metadata.json.tmp"
    temp.write_text(json.dumps(metadata, indent=2) + "\n")
    temp.replace(out / "metadata.json")
    print(json.dumps({k: metadata[k] for k in ["candidate", "condition", "seed", "spike_events", "total_s", "peak_rss_bytes", "baseline_trial0_exact"]}), flush=True)


if __name__ == "__main__":
    main()
