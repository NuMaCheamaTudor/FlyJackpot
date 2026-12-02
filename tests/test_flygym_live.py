"""Real physics regression checks against the already validated seeded trajectory."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np

from experiments.flygym_live import ROOT, TIMESTEP, advance, make_simulation, reset_simulation
from experiments.flygym_smoke import trial


def reference():
    return json.loads((ROOT / "results/flygym/metadata.json").read_text())["runs"][0]


def test_live_steps_and_reset_match_validated_trajectory():
    expected = reference()
    sim, cpg, steps = make_simulation()
    try:
        positions = np.empty((expected["steps"], 3), dtype=np.float32)
        for i in range(len(positions)):
            positions[i] = advance(sim, cpg, steps)["fly"][0]
        assert hashlib.sha256(positions.tobytes()).hexdigest() == expected["trajectory_sha256"]
        assert abs(sim.curr_time - expected["simulation_seconds"]) < TIMESTEP / 2
        reset_simulation(sim, cpg)
        assert sim.curr_time == sim.physics.data.time == 0
        for i in range(200):
            np.testing.assert_array_equal(advance(sim, cpg, steps)["fly"][0], positions[i])
    finally:
        sim.close()


def test_existing_official_smoke_example_retains_trajectory(tmp_path):
    args = SimpleNamespace(seed=0, timestep=TIMESTEP, duration=1.0, output=tmp_path)
    actual = trial(args, render=False)
    assert actual["trajectory_sha256"] == reference()["trajectory_sha256"]
