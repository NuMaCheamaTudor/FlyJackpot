"""Compare the full recorded spike ledger to an independent monolithic C0 run."""
import argparse
import gzip
import json
from pathlib import Path
import time

import numpy as np

from src.phase31.brain import Brain, DT
from src.circuits import sha


def prefix_check(source, extended):
    """Match the first ten seconds of an independently initialized longer run."""
    long_manifest = json.loads(extended.with_suffix(".json").read_text())
    with np.load(source, allow_pickle=False) as first, np.load(extended, allow_pickle=False) as second:
        end = int(first["ticks"][-1])
        assert end < second["ticks"][-1]
        assert int(first["seed"]) == int(second["seed"])
        frames = int(np.searchsorted(second["ticks"], end, side="right"))
        spikes = int(np.searchsorted(second["spike_ticks"], end, side="left"))
        for key in ("ticks", "positions", "states"):
            np.testing.assert_array_equal(first[key], second[key][:frames])
        for key in ("spike_ticks", "spike_ids"):
            np.testing.assert_array_equal(first[key], second[key][:spikes])
    assert all(value["fraction"] <= .10 for value in long_manifest["postwarm_rss_growth"].values())
    assert all(long_manifest[name] == 0 for name in (
        "lost_or_suppressed_pulses", "duplicate_spikes", "tick_drift", "invalid_motors",
        "nonfinite_states"))
    return {"exact_fresh_seed_prefix": True, "prefix_ticks": end,
            "extended_run": long_manifest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--prefix-of", type=Path,
                        help="Verify a longer same-seed run against the full recording")
    args = parser.parse_args()
    source = args.recording
    if args.prefix_of:
        print(json.dumps(prefix_check(source, args.prefix_of), indent=2, allow_nan=False))
        return
    metadata = json.loads(source.with_suffix(".json").read_text())
    with np.load(source, allow_pickle=False) as data:
        seed, end = int(data["seed"]), int(data["ticks"][-1])
        pulses = list(zip(map(int, data["pulse_ticks"]), map(int, data["pulse_ids"])))
        spike_ids, spike_ticks, state_ticks = data["spike_ids"], data["spike_ticks"], data["ticks"]
        np.testing.assert_allclose(data["states"][:, 0], state_ticks * DT, atol=1e-8, rtol=0)
        assert np.isfinite(data["states"]).all()
    started = time.perf_counter()
    brain = Brain(seed=seed, refractory_free=sorted({rid for _, rid in pulses}))
    result = brain.advance(end, pulses)
    np.testing.assert_array_equal(result["ids"], spike_ids)
    np.testing.assert_array_equal(result["ticks"], spike_ticks)
    assert sorted(result["delivered"]) == pulses and not result["suppressed"]
    state_hash = brain.state_fingerprint()
    assert state_hash == metadata["terminal_c0_state_sha256"]
    contact_events = set()
    max_contact_lag = 0
    with gzip.open(source.with_suffix(".windows.jsonl.gz"), "rt") as ledger:
        rows = [json.loads(line) for line in ledger]
    assert len(rows) == len(state_ticks) - 1
    for i, row in enumerate(rows):
        assert (row["seq"], row["start"], row["end"]) == (i, state_ticks[i], state_ticks[i + 1])
        assert all(0 <= value <= 1 for value in row["motor"] + row["next_motor"])
        if i:
            assert row["motor"] == rows[i - 1]["next_motor"]
        for edge in row["sensory"].get("contact_edges", []):
            edge_id = (edge["tick"], edge["source"], edge["leg"], edge["edge"])
            assert edge_id not in contact_events and row["start"] < edge["tick"] <= row["end"]
            contact_events.add(edge_id)
            max_contact_lag = max(max_contact_lag, row["end"] - edge["tick"])
    print(json.dumps({"ticks": end, "spike_count": len(spike_ticks), "pulse_count": len(pulses),
                      "exact_monolithic_spike_and_pulse_ledgers": True,
                      "terminal_c0_state_sha256": state_hash,
                      "monolithic_wall_s_with_init": time.perf_counter() - started,
                      "unique_tarsal_contact_edges": len(contact_events),
                      "max_contact_sampling_lag_ticks": max_contact_lag,
                      "duplicate_tarsal_contact_edges": 0,
                      "recording_sha256": sha(source),
                      "window_ledger_sha256": sha(source.with_suffix(".windows.jsonl.gz"))},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
