"""Measure repeated Brian2 run() calls on full C0 using the native sugar stimulus."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import brian2 as b2
import numpy as np
import pandas as pd

from src.circuits import COMP, CON, ROOT, official_ids, protocol


def sample(window_ms, cache_dir):
    sys.path.insert(0, str(ROOT / ".external/shiu"))
    import model

    protocol()
    b2.prefs.codegen.target = "cython"
    b2.prefs.codegen.runtime.cython.cache_dir = str(cache_dir)
    b2.defaultclock.dt = 0.1 * b2.ms
    b2.seed(0)
    np.random.seed(0)

    start = time.perf_counter()
    params = model.default_params | {"r_poi": 100 * b2.Hz}
    ids = pd.read_csv(COMP, index_col=0).index
    neurons, synapses, monitor = model.create_model(COMP, CON, params)
    groups, _ = model.poi(neurons, ids.get_indexer(official_ids("neu_sugar")), [], params)
    network = b2.Network(neurons, synapses, monitor, *groups)
    init_s = time.perf_counter() - start
    start = time.perf_counter()
    network.run(0 * b2.ms, namespace={})
    preparation_s = time.perf_counter() - start
    times = []
    for _ in range(1000 // window_ms):
        start = time.perf_counter()
        network.run(window_ms * b2.ms, namespace={})
        times.append(time.perf_counter() - start)
    ticks = np.rint(np.asarray(monitor.t / b2.defaultclock.dt)).astype(np.int32)
    event_ids = ids.to_numpy()[np.asarray(monitor.i)]
    terminal_state = np.stack((np.asarray(neurons.v), np.asarray(neurons.g),
                               np.asarray(neurons.lastspike)))
    rss_multiplier = 1 if platform.system() == "Darwin" else 1024
    return {
        "window_ms": window_ms,
        "duration_s": float(network.t / b2.second),
        "neurons": len(neurons),
        "connections": len(synapses),
        "spike_events": len(ticks),
        "event_sha256": hashlib.sha256(event_ids.tobytes() + ticks.tobytes()).hexdigest(),
        "terminal_v_g_lastspike_sha256": hashlib.sha256(terminal_state.tobytes()).hexdigest(),
        "init_s": init_s,
        "zero_duration_preparation_s": preparation_s,
        "run_wall_total_s": sum(times),
        "run_wall_p50_s": float(np.median(times)),
        "run_wall_p95_s": float(np.quantile(times, 0.95)),
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * rss_multiplier,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--window-ms", type=int, choices=(20, 100, 1000))
    args = parser.parse_args()
    if args.window_ms is not None:
        print(json.dumps(sample(args.window_ms, args.cache_dir)))
        return 0
    runs = [json.loads(subprocess.check_output(
        [sys.executable, "-m", "audit.phase_3_0.probe_runtime", "--cache-dir",
         str(args.cache_dir), "--window-ms", str(window)], cwd=ROOT, text=True))
        for window in (1000, 100, 20)]
    identity = ("neurons", "connections", "spike_events", "event_sha256",
                "terminal_v_g_lastspike_sha256")
    equal = len({tuple(run[key] for key in identity) for run in runs}) == 1
    phase2_cases = json.loads((ROOT / "results/circuits/cases.json").read_text())
    reference = next(row for row in phase2_cases
                     if (row["stage"], row["candidate"], row["condition"], row["seed"])
                     == ("calibration", "C0", "sugar100", 0))
    historical_match = all(run["event_sha256"] == reference["event_hash"] for run in runs)
    graph_and_duration_match = all(run["neurons"] == 127400 and run["connections"] == 14687178
                                   and abs(run["duration_s"] - 1) < 0.00005 for run in runs)
    print(json.dumps({"python": platform.python_version(), "brian2": b2.__version__,
                      "platform": platform.platform(), "source": "neu_sugar", "hz": 100, "seed": 0,
                      "all_spike_streams_and_terminal_state_equal": equal,
                      "all_spike_streams_match_phase_2_0": historical_match,
                      "graph_and_duration_match": graph_and_duration_match, "runs": runs}, indent=2))
    return int(not (equal and historical_match and graph_and_duration_match))


if __name__ == "__main__":
    raise SystemExit(main())
