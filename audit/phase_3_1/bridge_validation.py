"""Reproduce the cross-window recording comparison and real-engine fault injections."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.phase31.bridge import BridgeFault, LocalBrain, Lockstep
from src.phase31.simulate import load_ids


def compare(paths):
    arrays = []
    summaries = []
    for path in paths:
        with np.load(path, allow_pickle=False) as reader:
            arrays.append({key: reader[key] for key in ("ticks", "states", "spike_ticks", "spike_ids")})
        summary = json.loads(path.with_suffix(".json").read_text())
        summaries.append(summary)
    first, *others = arrays
    for other in others:
        common, left, right = np.intersect1d(first["ticks"], other["ticks"], return_indices=True)
        for field in ("spike_ticks", "spike_ids"):
            np.testing.assert_array_equal(first[field], other[field])
        assert first["ticks"][-1] == other["ticks"][-1] and common[-1] == first["ticks"][-1]
        np.testing.assert_array_equal(first["states"][left], other["states"][right])
    if len({summary["terminal_c0_state_sha256"] for summary in summaries}) != 1:
        raise AssertionError("Terminal C0 state differs across window/seed replays")
    return {"recordings": [path.name for path in paths],
            "common_tick_count": len(set.intersection(*(set(data["ticks"]) for data in arrays))),
            "exact_all_spike_ids_and_ticks": True, "exact_mujoco_state_at_common_ticks": True,
            "exact_terminal_c0_state": True,
            "profiles": [{k: row[k] for k in ("window_ms", "ticks", "wall_s",
                                              "latency", "recording_latency",
                                              "simulation_seconds_per_wall_second",
                                              "postwarm_rss_growth")} for row in summaries]}


def fault_injection():
    from src.phase31.arena import Body

    with LocalBrain() as brain:
        brain.send("step", seq=0, start=0, end=50, sensory={"tick": 0},
                   pulses=[[0, "720575940000000000"]])
        try:
            brain.receive()
        except BridgeFault as exc:
            assert "Unknown v630 root ID" in str(exc)
        else:
            raise AssertionError("Real worker accepted an unknown C0 root ID")

    ids = load_ids()
    body = Body()
    try:
        with LocalBrain() as brain:
            bridge = Lockstep(brain, body, ids)
            saturated = bridge.step(50, [], (1.25, .75))
            followup = bridge.step(100, [], (1., 1.))
            assert saturated["saturated"] and followup["motor"] == (1., .75)
            original = body.sim.step

            def terminate(action):
                observation, reward, _, truncated, info = original(action)
                return observation, reward, True, truncated, info

            # Inject the actual Gym termination signal after a real physics tick.
            body.sim.step = terminate
            try:
                bridge.step(150, [], (1., 1.))
            except BridgeFault as exc:
                assert "FlyGym terminated/truncated" in str(exc)
                assert brain.process.poll() is not None
                assert bridge.tick == 100 and body.tick == 101 and bridge.motor == (0., 0.)
                assert bridge.seq == 2
            else:
                raise AssertionError("The bridge committed after a physics termination")
    finally:
        body.close()
    return {"invalid_id_rejected_by_real_worker": True,
            "saturated_motor_clamped_at_commit_and_held_next_window": True,
            "injected_gym_termination_stopped_both_engines_at_last_commit": True,
            "transport_timeout_injected_by": "pytest tests/test_phase31_bridge.py"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, nargs="+")
    parser.add_argument("--faults", action="store_true")
    args = parser.parse_args()
    evidence = {}
    if args.windows:
        evidence["replay"] = compare(args.windows)
    if args.faults:
        evidence["faults"] = fault_injection()
    print(json.dumps(evidence, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
