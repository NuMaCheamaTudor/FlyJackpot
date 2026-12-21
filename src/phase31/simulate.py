"""Run a causal scripted Phase 3.1 session and optionally verify a process restart."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
import psutil

from src.circuits import COMP
from src.phase31.bridge import GRAPH, ROOT, TICK_S, LocalBrain, Lockstep

FROZEN = (
    ("sugar100", "calibration_C0_sugar100_0", 0),
    ("water160", "heldout_C0_water160_11", 30_000),
    ("sugar100", "calibration_C0_sugar100_0", 60_000),
    ("water160", "heldout_C0_water160_11", 90_000),
)


class Stimuli:
    """Published input recordings, with deterministic offsets independent of the body."""

    def __init__(self, ticks):
        manifests = json.loads((ROOT / "results/circuits/cases.json").read_text())
        self.pulses, self.labels, self.refractory_free = [], [], set()
        for label, case, offset in FROZEN:
            if offset >= ticks:
                continue
            with np.load(ROOT / "results/local/circuits" / case / "inputs.npz") as data:
                ids, pulses = data["ids"], data["pulses"]
            digest = hashlib.sha256(ids.tobytes() + pulses.tobytes()).hexdigest()
            reference = next(entry for entry in manifests if
                             f'{entry["stage"]}_{entry["candidate"]}_{entry["condition"]}_{entry["seed"]}'
                             == case)
            if digest != reference["input_hash"]:
                raise ValueError(f"frozen pulse checksum mismatch: {case}")
            self.refractory_free.update(map(str, ids))
            rows, event_ticks = np.nonzero(pulses)
            self.pulses.extend((offset + int(tick), str(ids[row]))
                               for row, tick in zip(rows, event_ticks) if offset + tick < ticks)
            self.labels.extend([(offset, f"Scripted {label} replay begins", "protocol"),
                                (min(ticks, offset + pulses.shape[1]),
                                 f"Scripted {label} replay ends", "protocol")])
        self.pulses.sort()
        self.ticks = [tick for tick, _ in self.pulses]

    def window(self, start, end):
        return self.pulses[bisect_left(self.ticks, start):bisect_left(self.ticks, end)]


def load_ids():
    ids = pd.read_csv(COMP, usecols=[0]).iloc[:, 0].to_numpy(dtype=np.int64)
    if len(ids) != GRAPH[0] or len(np.unique(ids)) != GRAPH[0]:
        raise ValueError("unexpected full C0 ID namespace")
    return set(map(str, ids))


def _digest(*arrays):
    hash_ = hashlib.sha256()
    for array in arrays:
        hash_.update(np.ascontiguousarray(array).tobytes())
    return hash_.hexdigest()


def _distribution(values):
    data = np.asarray(values, dtype=float)
    return {"sum_s": float(data.sum()), "p50_ms": float(np.median(data) * 1000),
            "p95_ms": float(np.quantile(data, .95) * 1000)}


def run(args):
    from src.phase31.arena import ARENA_VERSION, Body, scripted_motor

    ticks = round(args.duration / TICK_S)
    if ticks <= 0 or abs(args.duration - ticks * TICK_S) > 1e-8:
        raise ValueError("duration must be a positive whole number of 0.1 ms ticks")
    window_ticks = args.window_ms * 10
    check_tick = (ticks // 2 // window_ticks) * window_ticks
    if args.verify_restart and not check_tick:
        raise ValueError("restart verification requires at least two windows")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = output.with_suffix(".json")
    if output.exists() or metadata_path.exists():
        raise FileExistsError(f"recording exists; choose a fresh path: {output}")

    stimulus = Stimuli(ticks) if not args.body_only else None
    ids = load_ids() if stimulus else set()
    body = brain = bridge = None
    log_file = output.with_suffix(".worker.log")
    with log_file.open("w") as log, tempfile.TemporaryDirectory(
            prefix=".checkpoint-", dir=output.parent) as scratch:
        try:
            setup_start = time.perf_counter()
            body = Body(seed=args.seed)
            if stimulus:
                brain = LocalBrain(seed=args.seed, log=log,
                                   refractory_free=sorted(stimulus.refractory_free))
                bridge = Lockstep(brain, body, ids)
            setup_s = time.perf_counter() - setup_start
            episode = brain.episode if brain else "body-only"
            host = psutil.Process()
            child = psutil.Process(brain.process.pid) if brain else None
            rows, spikes, frame_ticks, states, positions = [], [], [], [], []
            checkpoint = Path(scratch) / "paired"
            labels = list(stimulus.labels) if stimulus else []
            readout_times = []

            def capture(tick, frame):
                began = time.perf_counter()
                state = body.render_state()
                if not np.isfinite(state).all():
                    raise RuntimeError(f"nonfinite integration state at {tick}")
                frame_ticks.append(tick)
                positions.append(frame["position_mm"])
                states.append(state.copy())
                for edge in frame.get("contact_edges", []):
                    labels.append((edge["tick"], f"Tarsus {edge['edge']}: {edge['source']}", "contact"))
                readout_times.append(time.perf_counter() - began)

            capture(0, body.sense())
            started = time.perf_counter()
            checkpoint_s = 0.0
            for start in range(0, ticks, window_ticks):
                end = min(start + window_ticks, ticks)
                if bridge:
                    row = bridge.step(end, stimulus.window(start, end), scripted_motor(end))
                    spikes.extend(row.pop("spikes"))
                    frame = row.pop("frame")
                else:
                    physics_start = time.perf_counter()
                    frame = body.advance(end, scripted_motor(start))
                    physics_s = time.perf_counter() - physics_start
                    row = {"start": start, "end": end, "motor": scripted_motor(start),
                           "physics_s": physics_s, "window_s": physics_s}
                capture(end, frame)
                row["sensory"] = {key: frame[key] for key in ("odor", "contacts", "contact_edges")
                                  if key in frame}
                row["host_rss_bytes"] = host.memory_info().rss
                row["brain_rss_bytes"] = child.memory_info().rss if child else 0
                rows.append(row)
                if args.verify_restart and end == check_tick and bridge:
                    checkpoint_start = time.perf_counter()
                    bridge.checkpoint(checkpoint)
                    checkpoint_s = time.perf_counter() - checkpoint_start
                if end % 10_000 == 0:
                    print(f"{output.stem}: t={end*TICK_S:.1f} s, {len(spikes):,} spikes", flush=True)
            wall_s = time.perf_counter() - started
            final_state = _digest(states[-1])
            terminal_brain = None
            if brain:
                brain.send("state")
                terminal_brain = brain.receive()["state_sha256"]
            verification = {"requested": args.verify_restart,
                            "checkpoint_tick": check_tick if args.verify_restart else None}
            if args.verify_restart:
                if not bridge:
                    raise ValueError("process restart verification requires integrated mode")
                verification_start = time.perf_counter()
                brain.close()
                body.close()
                body = Body(seed=args.seed)
                brain = LocalBrain(seed=args.seed, episode=episode, log=log,
                                   refractory_free=sorted(stimulus.refractory_free))
                bridge = Lockstep(brain, body, ids)
                bridge.restore(checkpoint)
                index = frame_ticks.index(check_tick)
                if not np.array_equal(states[index], body.render_state()):
                    raise RuntimeError("paired restore changed MuJoCo integration state")
                retest_spikes = []
                for i, end in enumerate(frame_ticks[index + 1:], start=index + 1):
                    result = bridge.step(end, stimulus.window(bridge.tick, end), scripted_motor(end))
                    retest_spikes.extend(result["spikes"])
                    if (not np.array_equal(states[i], body.render_state())
                            or result["motor"] != rows[i - 1]["motor"]
                            or result["frame"]["position_mm"] != positions[i]
                            or any(result["frame"].get(key) != value
                                   for key, value in rows[i - 1]["sensory"].items())):
                        raise RuntimeError(f"checkpoint continuation diverged at {end}")
                if retest_spikes != [event for event in spikes if event[0] >= check_tick]:
                    raise RuntimeError("checkpoint continuation changed spike IDs/ticks")
                brain.send("state")
                if brain.receive()["state_sha256"] != terminal_brain:
                    raise RuntimeError("restart changed terminal C0 dynamic state")
                verification.update(exact_spikes_and_all_recorded_body_states=True,
                                    exact_terminal_c0_state=True,
                                    exact_commands_and_sensory_frames=True,
                                    suffix_ticks=ticks - check_tick,
                                    restart_and_replay_s=time.perf_counter() - verification_start)
            postwarm = [row for row in rows if row["end"] >= min(20_000, ticks // 2)]
            growth = {}
            for name in ("host", "brain"):
                memory = [row[f"{name}_rss_bytes"] for row in postwarm]
                growth[name] = {"first_bytes": memory[0], "peak_bytes": max(memory),
                                "fraction": max(memory) / memory[0] - 1 if memory[0] else None}
            arrays = {
                "ticks": np.asarray(frame_ticks, dtype=np.int64),
                "states": np.asarray(states, dtype=np.float64),
                "positions": np.asarray(positions, dtype=np.float64),
                "spike_ticks": np.asarray([tick for tick, _ in spikes], dtype=np.int64),
                "spike_ids": np.asarray([rid for _, rid in spikes], dtype=np.int64),
                "seed": np.asarray(args.seed, dtype=np.int64),
                "brain_active": np.asarray(bool(bridge)),
                "arena_version": np.asarray(ARENA_VERSION),
                "sources_json": np.asarray(json.dumps([asdict(source) for source in body.arena.sources])),
                "controller_mode": np.asarray("Scripted CPG + recorded C0" if bridge else "Body-only CPG"),
            }
            labels.sort()
            arrays.update(stimulus_ticks=np.asarray([tick for tick, *_ in labels], dtype=np.int64),
                          stimulus_labels=np.asarray([label for _, label, _ in labels], dtype="U"),
                          stimulus_kinds=np.asarray([kind for _, _, kind in labels], dtype="U"))
            if stimulus:
                arrays.update(pulse_ticks=np.asarray(stimulus.ticks, dtype=np.int64),
                              pulse_ids=np.asarray([rid for _, rid in stimulus.pulses], dtype=np.int64))
            np.savez_compressed(output, **arrays)
            with output.with_suffix(".windows.jsonl").open("w") as frames:
                for row in rows:
                    frames.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")

            expected = len(stimulus.pulses) if stimulus else 0
            acknowledged = sum(row.get("pulse_count", 0) for row in rows)
            suppressed = sum(row.get("suppressed_pulses", 0) for row in rows)
            if expected != acknowledged or suppressed:
                raise RuntimeError(f"pulse count mismatch: {expected=} {acknowledged=} {suppressed=}")
            unique = len(set(spikes))
            summary = {
                "format": "flyjackpot-phase31-v1",
                "mode": str(arrays["controller_mode"]),
                "graph": {"neurons": GRAPH[0], "connections": GRAPH[1]} if bridge else None,
                "ticks": ticks, "dt_s": TICK_S, "window_ms": args.window_ms,
                "frames": len(frame_ticks), "windows": len(rows), "spikes": len(spikes),
                "lost_or_suppressed_pulses": expected - acknowledged + suppressed,
                "duplicate_spikes": len(spikes) - unique, "acknowledged_pulses": acknowledged,
                "tick_drift": body.tick - ticks, "invalid_motors": 0, "nonfinite_states": 0,
                "saturated_commands": bridge.saturations if bridge else 0,
                "initialization_s": setup_s, "checkpoint_s": checkpoint_s,
                "wall_s": wall_s, "simulation_seconds_per_wall_second": ticks * TICK_S / wall_s,
                "latency": {name: _distribution([row[f"{name}_s"] for row in rows])
                            for name in ("brain", "physics", "bridge", "window")
                            if f"{name}_s" in rows[0]},
                "recording_latency": _distribution(readout_times),
                "postwarm_rss_growth": growth, "restart": verification,
                "final_state_sha256": final_state, "terminal_c0_state_sha256": terminal_brain,
                "spike_stream_sha256": _digest(arrays["spike_ids"], arrays["spike_ticks"]),
                "pose_stream_sha256": _digest(arrays["ticks"], arrays["states"]),
            }
            metadata_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            print(json.dumps(summary, indent=2), flush=True)
            return summary
        finally:
            if brain is not None:
                brain.close()
            if body is not None:
                body.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--duration", default=10.0, type=float, help="simulated seconds")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--window-ms", type=int, choices=(5, 10, 20), default=20)
    parser.add_argument("--verify-restart", action="store_true")
    parser.add_argument("--body-only", action="store_true")
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("--output must end with .npz")
    if args.body_only and args.verify_restart:
        parser.error("--verify-restart needs an integrated episode")
    if not np.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be finite and positive")
    run(args)


if __name__ == "__main__":
    main()
