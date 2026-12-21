"""Execute full-C0 reference parity, scheduler benchmarks and restart validation."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import tempfile
import time

import brian2 as b2
import numpy as np
import psutil

from src.circuits import ROOT, sha
from src.phase31.brain import Brain, DT, SHAPE

HERE = Path(__file__).parent
CASES = {("sugar100", 0): "calibration_C0_sugar100_0",
         ("water160", 11): "heldout_C0_water160_11"}
TOTAL = 10000
# This boundary is in the middle of native Bernoulli buffers and delayed events.
SPLIT = 4987


def event_hash(ids, ticks):
    return hashlib.sha256(ids.tobytes() + ticks.tobytes()).hexdigest()


def combine(records):
    return tuple(np.concatenate([row[key] for row in records]) for key in ("ids", "ticks"))


def read_reference(mode, seed):
    case = CASES[(mode, seed)]
    folder = ROOT / "results/local/circuits" / case
    with np.load(folder / "inputs.npz") as data:
        uid, pulses = data["ids"], data["pulses"]
    with np.load(folder / "spikes.npz") as data:
        ids, ticks = data["ids"], data["ticks"]
    manifest = next(row for row in json.loads((ROOT / "results/circuits/cases.json").read_text())
                    if (mode, seed, "C0") == (row["condition"], row["seed"], row["candidate"])
                    and row["stage"] in ("heldout", "calibration"))
    assert manifest["inputs_sha256"] == sha(folder / "inputs.npz")
    assert manifest["spikes_sha256"] == sha(folder / "spikes.npz")
    assert manifest["event_hash"] == event_hash(ids, ticks)
    assert manifest["input_hash"] == event_hash(uid, pulses)
    return uid, pulses, ids, ticks


def windows(schedule, start=0, stop=TOTAL):
    pattern = (1, 50, 100, 200, 17, 1, 193) if schedule == "irregular" else (int(schedule),)
    i = 0
    while start < stop:
        end = min(start + pattern[i % len(pattern)], stop)
        yield start, end
        start = end
        i += 1


def run(case, schedule):
    odor = case == "odor"
    prescribed = odor or case.endswith("-replay")
    stock = case == "stock"
    mode, seed = ("water160", 11) if case.startswith("water") else ("sugar100", 0)
    if odor:
        fixture = json.loads((HERE / "odor_replay.json").read_text())
        seed = fixture["seed"]
        pulses = [(int(tick), int(root)) for tick, root in fixture["pulses"]]
        free = ()
    else:
        uid, frozen_pulses, ids_expected, ticks_expected = read_reference(mode, seed)
        cell, tick = np.nonzero(frozen_pulses)
        pulses = sorted(zip(tick.tolist(), uid[cell].tolist())) if prescribed else []
        free = uid if prescribed else ()
    brain = Brain(seed=seed, mode="pulses" if prescribed else mode, refractory_free=free,
                  measure_native_inputs=not prescribed and not stock,
                  reuse_preparation=not stock and not (odor and schedule == "10000"))
    times, prepare, history, delivered, suppressed = [], [], [], [], []
    process = psutil.Process()
    rss = [process.memory_info().rss]
    started = time.perf_counter()
    for a, b in windows(schedule):
        rows = brain.advance(b, [p for p in pulses if a <= p[0] < b])
        times.append(rows["brain_s"])
        prepare.append(rows["prepare_s"])
        history.append(rows)
        delivered.extend(rows["delivered"])
        suppressed.extend(rows["suppressed"])
        rss.append(process.memory_info().rss)
    wall = time.perf_counter() - started
    ids, ticks = combine(history)
    if not odor:
        assert np.array_equal(ids, ids_expected) and np.array_equal(ticks, ticks_expected), (case, schedule)
    if not prescribed and not stock:
        actual_ids, actual_pulses = brain.native_inputs()
        assert np.array_equal(actual_ids, uid) and np.array_equal(actual_pulses, frozen_pulses)
    if prescribed:
        assert len(delivered) + len(suppressed) == len(pulses)
        assert sorted(delivered + suppressed) == sorted(pulses)
        if not odor:
            assert not suppressed
    return {"case": case, "seed": seed, "schedule_ticks": schedule, "sim_seconds": TOTAL * DT,
            "brain_graph": list(SHAPE), "spikes": len(ids), "spike_sha256": event_hash(ids, ticks),
            "input_sha256": fixture["pulse_hash"] if odor else event_hash(uid, frozen_pulses),
            "state_sha256": brain.state_fingerprint(), "exact_frozen_input": None if odor or stock else True,
            "exact_frozen_spikes": None if odor else True, "prescribed_count": len(pulses),
            "delivered_count": len(delivered), "suppressed_count": len(suppressed),
            "init_s": brain.init_s, "initial_prepare_s": brain.first_prepare_s,
            "wall_s": wall, "brain_s": sum(times), "reprepare_s": sum(prepare),
            "speed_sim_s_per_wall_s": TOTAL * DT / wall,
            "p50_step_ms": 1000 * float(np.quantile(times, 0.50)),
            "p95_step_ms": 1000 * float(np.quantile(times, 0.95)),
            "rss_start_bytes": rss[0], "rss_end_bytes": rss[-1], "rss_max_bytes": max(rss),
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if platform.system() == "Darwin" else 1024)}


def restart(phase, path):
    """Use separate OS processes so stale Cython pointers cannot mask bugs."""
    b = Brain(seed=0, mode="sugar100")
    if phase == "store":
        prefix = b.advance(SPLIT)
        _, slots = b.queue._full_state()
        pending = sum(map(len, slots))
        rng_cursor = int(b2.get_device().rand_buffer_index[0])
        assert pending > 0 and rng_cursor > 0
        b.store(path, context={"episode": "restart-parity", "next_seq": 1})
    else:
        assert b.restore(path, expected_context={"episode": "restart-parity"})["next_seq"] == 1
        _, slots = b.queue._full_state()
        pending = sum(map(len, slots))
        rng_cursor = int(b2.get_device().rand_buffer_index[0])
    boundary = b.state_fingerprint()
    _, _, ref_ids, ref_ticks = read_reference("sugar100", 0)
    if phase == "store":
        assert np.array_equal(prefix["ids"], ref_ids[ref_ticks < SPLIT])
        assert np.array_equal(prefix["ticks"], ref_ticks[ref_ticks < SPLIT])
    result = combine([b.advance(end) for _, end in windows("irregular", SPLIT)])
    assert np.array_equal(result[0], ref_ids[ref_ticks >= SPLIT])
    assert np.array_equal(result[1], ref_ticks[ref_ticks >= SPLIT])
    return {"split_tick": SPLIT, "pending_delayed_synaptic_events": pending,
            "random_buffer_cursor": rng_cursor, "boundary_state_sha256": boundary,
            "suffix_spike_sha256": event_hash(*result), "suffix_spike_count": len(result[0]),
            "terminal_state_sha256": b.state_fingerprint(), "checkpoint_bytes": path.stat().st_size}


def invoke(*args):
    return json.loads(subprocess.check_output([sys.executable, "-m", __spec__.name, *args], cwd=ROOT, text=True))


def stress(seconds):
    """Run sustained native activity and inspect RSS after a two-second warmup."""
    brain = Brain(seed=0, mode="sugar100")
    process = psutil.Process()
    warm_tick = 20_000
    stop = int(round(seconds / DT))
    if seconds <= warm_tick * DT or stop % 200:
        raise ValueError("Stress must last more than 2 s and use integral 20 ms windows")
    samples, times = [], []
    events = 0
    began = time.perf_counter()
    for _, end in windows("200", stop=stop):
        row = brain.advance(end)
        assert len(set(zip(row["ticks"], row["ids"]))) == len(row["ids"])
        events += len(row["ids"])
        times.append(row["brain_s"])
        if end >= warm_tick:
            samples.append(process.memory_info().rss)
    elapsed = time.perf_counter() - began
    growth = (max(samples) - samples[0]) / samples[0]
    return {"seconds": seconds, "window_ticks": 200, "warmup_seconds": warm_tick * DT,
            "final_tick": brain.tick, "spike_events": events, "duplicate_events": 0,
            "finite_at_each_boundary": True, "elapsed_s": elapsed,
            "sim_seconds_per_wall_second": seconds / elapsed,
            "p50_step_ms": 1000 * float(np.quantile(times, 0.50)),
            "p95_step_ms": 1000 * float(np.quantile(times, 0.95)),
            "warm_rss_bytes": samples[0], "max_postwarm_rss_bytes": max(samples),
            "last_rss_bytes": samples[-1], "max_postwarm_rss_growth_fraction": growth,
            "max_postwarm_rss_growth_under_10_percent": growth <= 0.10}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "brain_validation.json")
    parser.add_argument("--case")
    parser.add_argument("--schedule")
    parser.add_argument("--restart", choices=("store", "restore"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--stress", type=float, metavar="SECONDS")
    args = parser.parse_args()
    if args.stress:
        summary = stress(args.stress)
        args.output.write_text(json.dumps(summary, indent=2) + "\n")
        return int(not summary["max_postwarm_rss_growth_under_10_percent"])
    if args.restart:
        print(json.dumps(restart(args.restart, args.checkpoint)))
        return
    if args.case:
        print(json.dumps(run(args.case, args.schedule)))
        return
    jobs = [("sugar100", schedule) for schedule in ("10000", "50", "100", "200", "irregular")]
    jobs += [("water160", "10000"), ("water160", "irregular"),
             ("sugar100-replay", "irregular"), ("water160-replay", "irregular"),
             ("odor", "10000"), ("odor", "irregular"), ("stock", "200")]
    runs = [invoke("--case", case, "--schedule", schedule) for case, schedule in jobs]
    for category in ("sugar100", "water160", "odor"):
        relevant = [row for row in runs if row["case"].startswith(category)
                    or (category == "sugar100" and row["case"] == "stock")]
        assert len({(row["state_sha256"], row["spike_sha256"]) for row in relevant}) == 1, category
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "brain.npz")
        original = invoke("--restart", "store", "--checkpoint", path)
        resumed = invoke("--restart", "restore", "--checkpoint", path)
    assert original == resumed and original["terminal_state_sha256"] == runs[0]["state_sha256"]
    args.output.write_text(json.dumps({"python": platform.python_version(), "platform": platform.platform(),
                                      "brian2": b2.__version__, "dt_s": DT,
                                      "reference_runs": runs, "restart": original,
                                      "fresh_process_restoration_exact": True}, indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
