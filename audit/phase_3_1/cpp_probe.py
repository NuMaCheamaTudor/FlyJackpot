"""Probe one-thread Brian standalone on full C0 with exact prescribed sugar inputs."""

import argparse
import importlib.util
import json
from pathlib import Path
import platform
import resource
import time

import brian2 as b2
import numpy as np
import pandas as pd

from audit.phase_3_1.brain_validation import event_hash, read_reference
from src.circuits import COMP, CON, ROOT, protocol, sha
from src.phase31.brain import DT, GRAPH_SHA, SHAPE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("cpp_probe.json"))
    args = parser.parse_args()
    if args.build_dir.exists():
        parser.error("--build-dir must be a fresh path")
    protocol()
    assert (sha(COMP), sha(CON)) == GRAPH_SHA
    uid, pulses, expected_ids, expected_ticks = read_reference("sugar100", 0)
    started = time.perf_counter()
    # Disable FMA contraction and fast-math so this tests the kernels without
    # intentionally changing accumulation or arithmetic policy.
    flags = ["-O3", "-std=c++11", "-fno-fast-math", "-ffp-contract=off"]
    b2.prefs.codegen.cpp.extra_compile_args = flags
    b2.prefs.devices.cpp_standalone.openmp_threads = 0
    b2.prefs.devices.cpp_standalone.extra_make_args_unix = ["-j2"]
    b2.set_device("cpp_standalone", build_on_run=False)
    b2.defaultclock.dt = DT * b2.second
    spec = importlib.util.spec_from_file_location("shiu630_model", ROOT / ".external/shiu/model.py")
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    p = model.default_params
    idx = pd.read_csv(COMP, index_col=0).index
    n, s, m = model.create_model(COMP, CON, p)
    target = idx.get_indexer(uid)
    assert not (target < 0).any()
    n.rfc[target] = 0 * b2.ms
    cell, tick = np.nonzero(pulses)
    order = np.lexsort((cell, tick))
    generator = b2.SpikeGeneratorGroup(len(uid), cell[order], tick[order] * b2.defaultclock.dt,
                                       sorted=True, name="frozen_taste")
    delivery = b2.Synapses(generator, n, on_pre="v_post += kick",
                           namespace={"kick": p["w_syn"] * p["f_poi"]}, name="frozen_taste_delivery")
    delivery.connect(i=np.arange(len(uid)), j=target)
    net = b2.Network(n, s, m, generator, delivery)
    net.run(1 * b2.second, namespace={})
    setup = time.perf_counter() - started
    directory = str(args.build_dir.absolute())
    started = time.perf_counter()
    b2.device.build(directory=directory, compile=True, run=False, debug=False)
    build = time.perf_counter() - started
    started = time.perf_counter()
    b2.device.run(directory=directory, with_output=False, run_args=[])
    wall = time.perf_counter() - started
    shape = (len(n), len(s))
    assert shape == SHAPE
    ids = idx.to_numpy(dtype=np.int64)[np.asarray(m.i)]
    ticks = np.rint(np.asarray(m.t_) / DT).astype(np.int32)
    values = np.stack((np.asarray(n.v_), np.asarray(n.g_), np.asarray(n.lastspike_)))
    ref_state = json.loads((ROOT / "audit/phase_3_0/runtime.json").read_text())["runs"][0]["terminal_v_g_lastspike_sha256"]
    state_hash = event_hash(values, np.empty(0))
    mult = 1 if platform.system() == "Darwin" else 1024
    result = {"platform": platform.platform(), "brian2": b2.__version__, "graph": list(shape),
              "threads": 1, "flags": flags, "sim_seconds": 1.0, "setup_s": setup,
              "codegen_compilation_s": build, "executable_wall_s": wall,
              "engine_reported_s": b2.device._last_run_time,
              "largest_child_peak_rss_bytes": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * mult,
              "exact_frozen_spikes": bool(np.array_equal(ids, expected_ids) and np.array_equal(ticks, expected_ticks)),
              "spike_sha256": event_hash(ids, ticks), "spikes": len(ids),
              "exact_terminal_state": state_hash == ref_state, "terminal_state_sha256": state_hash,
              "prescribed_pulse_sha256": event_hash(uid, pulses),
              "interactive_io": False, "deterministic_checkpoint_validated": False}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
