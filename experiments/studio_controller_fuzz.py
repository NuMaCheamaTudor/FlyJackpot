"""Fast fuzz of the scripted controller's state machine (no physics engine).

A crude kinematic body with stride jitter follows the drive command and is stopped by
obstacles. It is NOT the fly model and yields no locomotion results: it only
searches many layouts for controller loops, which studio_stress.py then checks in
the real physics.

    PYTHONPATH=. .venv/bin/python experiments/studio_controller_fuzz.py --count 400
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import math

import numpy as np

from src.studio.controller import CONTROL_TICKS, Pose, ScriptedController, wrap
from src.studio.motor import DRIVE_SLEW_PER_S
from src.studio.scenario import RandomLayout, ScenarioError, list_scenarios

KINDS = {"dense": (14.0, 12, 1.5), "tight": (9.0, 5, 1.5), "packed": (8.0, 7, 1.0)}
BODY_MM = 0.8
WEDGE_MM = 1.6


def build(kind, seed, duration, wander=False):
    half, obstacles, gap = KINDS[kind]
    base = next(s for s in list_scenarios() if s.id == "randomized-layout")
    base = base.with_overrides(seed=seed, duration_s=duration)
    controller = replace(base.controller, mode="scripted-wander", targets=()) if wander \
        else base.controller
    return replace(base, arena=replace(base.arena, half_size_mm=(half, half)),
                   controller=controller,
                   random_layout=RandomLayout(keep_clear_mm=3.0, obstacles=obstacles, targets=3,
                                              min_gap_mm=gap)).resolve()


def simulate(scenario, jitter=1.0):
    """Return the controller after a kinematic episode."""
    c = ScriptedController(scenario)
    rng = np.random.default_rng(scenario.seed)
    x, y = scenario.start.x, scenario.start.y
    heading = math.radians(scenario.start.heading_deg)
    drive, dt = np.zeros(2), CONTROL_TICKS * 1e-4
    hx, hy = scenario.arena.half_size_mm
    noise, speed = np.zeros(3), 0.0
    c.held_s, anchor = 0.0, (0, x, y, heading)      # longest time without leaving a 1 mm circle
    for tick in range(0, round(scenario.duration_s * 1e4), CONTROL_TICKS):
        touching = {o.id for o in scenario.objects if o.collides
                    and math.hypot(x - o.x, y - o.y) < o.footprint + BODY_MM + 0.2}
        noise += -0.05 * noise + rng.normal(0, [0.02, 0.02, 0.008]) * jitter
        pose = Pose(x + noise[0], y + noise[1], wrap(heading + noise[2]), speed)
        command, _ = c.update(tick, pose, touching, ())
        limit = DRIVE_SLEW_PER_S * dt
        drive += np.clip(np.asarray(command) - drive, -limit, limit)
        left, right = drive
        gain = 36.0 if left * right < 0 else 175.0     # deg/s, from turn_sweep.json
        near = sum(math.hypot(x - o.x, y - o.y) < o.footprint + WEDGE_MM
                   for o in scenario.objects if o.collides)
        if near >= 2 and abs(left + right) < 0.3:
            gain = 0.0                 # legs wedged between two objects: cannot turn on the spot
        heading = wrap(heading + math.radians(gain * (right - left)) * dt)
        speed = 10.0 * (left + right) / 2
        nx, ny = x + speed * math.cos(heading) * dt, y + speed * math.sin(heading) * dt
        free = abs(nx) < hx - BODY_MM and abs(ny) < hy - BODY_MM and not any(
            math.hypot(nx - o.x, ny - o.y) < min(o.footprint + BODY_MM,
                                                 math.hypot(x - o.x, y - o.y))
            for o in scenario.objects if o.collides)
        if free:
            x, y = nx, ny
        if (c.mode in ("stop", "probe", "done") or math.hypot(x - anchor[1], y - anchor[2]) > 1.0
                or abs(wrap(heading - anchor[3])) > math.radians(45)):
            anchor = (tick, x, y, heading)
        c.held_s = max(c.held_s, (tick - anchor[0]) * 1e-4)
    return c


def measure(args):
    kind, seed, duration, wander = args
    try:
        scenario = build(kind, seed, duration, wander)
    except ScenarioError:        # the generator refuses layouts that do not fit
        return None
    c = simulate(scenario)
    peak = {}
    for kind_ in ("mode", "recovery"):
        t = np.asarray([e["tick"] for e in c.events if e["type"] == kind_])
        peak[kind_] = int((np.searchsorted(t, t + 10_000) - np.arange(len(t))).max()) \
            if len(t) else 0
    return (f"{kind}-s{seed}{'-wander' if wander else ''}", peak["mode"], peak["recovery"],
            Counter(e["label"] for e in c.events if e["type"] == "recovery"), round(c.held_s, 2),
            len(c.visited), wander)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=400)
    parser.add_argument("--first-seed", type=int, default=10_000)
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    jobs = [(list(KINDS)[i % 3], args.first_seed + i, args.duration, i % 4 == 3)
            for i in range(args.count)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for r in pool.map(measure, jobs, chunksize=4) if r]
    modes, recoveries = (np.asarray([r[k] for r in rows]) for k in (1, 2))
    print(f"{len(rows)} layouts; mode changes/s: median {np.median(modes):.0f}, "
          f"p99 {np.percentile(modes, 99):.0f}, max {modes.max()}; "
          f">8/s: {(modes > 8).sum()}, >12/s: {(modes > 12).sum()}; "
          f"recoveries/s max {recoveries.max()}")
    held = np.asarray([r[4] for r in rows])
    print(f"longest time held in place: p99 {np.percentile(held, 99):.2f} s, max {held.max():.2f} s; "
          f">2 s: {(held > 2).sum()}, >4 s: {(held > 4).sum()}")
    print(f"targets probed per forage layout: "
          f"{np.mean([r[5] for r in rows if not r[6]]):.2f} of 3")
    for row in sorted(rows, key=lambda r: -r[4])[:6]:
        print("  held", row[0], row[4], dict(row[3]))
    for row in sorted(rows, key=lambda r: -r[1])[:12]:
        print(" ", row[0], row[1], row[2], dict(row[3]))


if __name__ == "__main__":
    main()
