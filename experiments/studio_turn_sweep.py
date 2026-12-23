"""Measure turning gaits of the studio motor layer (software tuning evidence).

Runs the unchanged FlyGym body in an empty studio arena with constant
left/right drive pairs and reports yaw rate, body bounce (thorax height),
tilt and translation. Used to choose the scripted controller's turn
commands; it changes no simulation parameter.

    PYTHONPATH=. .venv/bin/python experiments/studio_turn_sweep.py
"""
from __future__ import annotations

import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import multiprocessing as mp
from pathlib import Path

import numpy as np

PAIRS = [(-1.0, 1.0), (-0.8, 0.8), (-0.6, 0.6), (-0.4, 0.4), (-0.4, 0.8),
         (-0.2, 1.0), (0.0, 1.0), (0.2, 1.0), (0.4, 1.0)]
# Turn-on-the-spot candidates, each measured after three different preceding gaits,
# because a turn command must work whatever the CPG state is when it starts.
SPOT_PAIRS = [(-0.6, 0.6), (-0.8, 0.8), (-1.0, 1.0), (-0.8, 0.4), (-0.6, 0.3), (-0.4, 0.8)]
WARMUPS = [(0.8, 0.8), (-0.6, -0.6), (0.0, 0.0)]
WARMUP_TICKS, MEASURE_TICKS = 3000, 15000


def measure(pair, warm=(0.8, 0.8), measure_ticks=MEASURE_TICKS):
    from src.studio.engine import StudioEngine
    from src.studio.scenario import list_scenarios
    base = next(s for s in list_scenarios() if s.id == "free-exploration")
    scenario = replace(base, objects=(), controller=replace(base.controller,
                                                             mode="scripted-wander"))
    engine = StudioEngine(scenario)
    seq = {"drive": tuple(warm)}
    engine.controller.update = lambda tick, pose, touching, *a, **k: (seq["drive"], False)
    engine.advance(WARMUP_TICKS)
    seq["drive"] = pair
    heads, z, tilt, xy = [], [], [], []
    for _ in range(measure_ticks // 100):
        engine.advance(engine.tick + 100)
        pose = engine.pose()
        heads.append(pose.heading)
        z.append(float(engine.data.xpos[engine.thorax, 2]))
        tilt.append(math.degrees(math.acos(min(1.0, float(engine.data.xmat[engine.thorax, 8])))))
        xy.append((pose.x, pose.y))
    heads = np.unwrap(heads)
    xy = np.asarray(xy)
    seconds = measure_ticks * 1e-4
    return {"pair": pair, "after": list(warm),
            "yaw_rate_deg_s": round(math.degrees(heads[-1] - heads[0]) / (seconds - 0.01), 1),
            "z_median_mm": round(float(np.median(z)), 3),
            "z_max_rise_mm": round(float(np.max(z) - np.median(z)), 3),
            "tilt_p95_deg": round(float(np.percentile(tilt, 95)), 1),
            "drift_mm_s": round(float(np.linalg.norm(xy[-1] - xy[0]) / seconds), 2)}


def main():
    spot = [(p, w) for p in SPOT_PAIRS for w in WARMUPS]
    with ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("spawn")) as pool:
        rows = list(pool.map(measure, PAIRS))
        spot_rows = list(pool.map(measure, [p for p, _ in spot], [w for _, w in spot],
                                  [10000] * len(spot)))
    for row in rows + spot_rows:
        print(json.dumps(row))
    out = Path("results/studio/turn_sweep.json")
    out.write_text(json.dumps({"warmup_s": WARMUP_TICKS * 1e-4,
                               "measure_s": MEASURE_TICKS * 1e-4, "rows": rows,
                               "spot_turns_1s_after_each_gait": spot_rows}, indent=2))


if __name__ == "__main__":
    main()
