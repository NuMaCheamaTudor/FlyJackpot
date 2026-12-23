"""Research Studio: motor layer, scripted controller state machine, physics
engine determinism, contact recording and checkpoint restoration.

Physics runs are kept to a few hundred/thousand 0.1 ms ticks and shared at
module scope."""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from src.studio.controller import (AVOID_MIN_TICKS, BACK_DRIVE, MODES, PIVOT_LEFT, PIVOT_RIGHT,
                                   PROBE_BACKUP_TICKS, TURN_LEFT, TURN_RIGHT, Pose,
                                   ScriptedController)
from src.studio.engine import CHECKPOINT_EVERY_TICKS, StudioEngine, run_episode
from src.studio.motor import Gait
from src.studio.scenario import SCENARIO_DIR, Scenario, load_scenario


def scenario(**changes):
    data = {
        "id": "engine-unit", "name": "Engine unit", "description": "", "expected_behavior": "",
        "seed": 3, "duration_s": 0.1,
        "arena": {"half_size_mm": [12, 12], "walls": True},
        "start": {"x": 0, "y": 0, "heading_deg": 0},
        "objects": [{"id": "bead", "kind": "bead", "x": 4, "y": 0, "size": 0.45}],
        "controller": {"mode": "scripted-forage", "targets": ["bead"], "probe_s": 0.3},
    }
    for key, value in changes.items():
        data[key] = value
    return Scenario.from_dict(data)


def mode_sequence(controller):
    return [e["to"] for e in controller.events if e["type"] == "mode"]


# ===================================================================== motor
def test_gait_snapshot_restore_reproduces_actions():
    gait = Gait(seed=5)
    gait.set_drive(0.8, 1.0)
    for _ in range(137):
        gait.action()
    gait.set_probe(True)
    for _ in range(50):
        gait.action()
    snap = copy.deepcopy(gait.snapshot())
    reference = [gait.action() for _ in range(200)]
    other = Gait(seed=5)
    other.restore(snap)
    replay = [other.action() for _ in range(200)]
    for a, b in zip(reference, replay):
        assert np.array_equal(a["joints"], b["joints"])
        assert np.array_equal(a["adhesion"], b["adhesion"])


def test_gait_drive_clipping_and_probe_blend():
    gait = Gait(seed=0)
    gait.set_drive(5.0, -5.0)
    assert tuple(gait.drive_target) == (1.2, -1.0)      # clipped command
    assert tuple(gait.drive) == (0.0, 0.0)              # reached by a ramp, not a jump
    action = gait.action()
    assert action["joints"].shape == (42,) and action["adhesion"].shape == (6,)
    assert np.isfinite(action["joints"]).all()
    gait.set_probe(True)
    for _ in range(1500):       # 150 ms blend
        gait.action()
    assert gait.probe_level == pytest.approx(1.0)
    gait.set_probe(False)
    gait.action()
    assert 0.0 < gait.probe_level < 1.0


def test_gait_same_seed_same_actions():
    a, b = Gait(seed=9), Gait(seed=9)
    for gait in (a, b):
        gait.set_drive(1.0, 1.0)
    for _ in range(100):
        assert np.array_equal(a.action()["joints"], b.action()["joints"])


# ================================================================ controller
def test_forage_approach_stop_probe_resume_sequence():
    c = ScriptedController(scenario())
    drive, probe = c.update(0, Pose(0, 0, 0, 0), set())
    assert c.mode == "approach" and drive[0] > 0 and drive[1] > 0 and probe is False
    assert [e["type"] for e in c.events][:2] == ["target", "mode"]
    assert c.events[0]["target"] == "bead"
    # Within stop distance (1.0 mm from the bead surface) and facing it.
    drive, probe = c.update(20, Pose(2.6, 0, 0, 0), set())
    assert c.mode == "stop" and drive == (0.0, 0.0) and probe is False
    start = [e for e in c.events if e["type"] == "interaction_start"]
    assert len(start) == 1 and start[0]["target"] == "bead" and "Stopped at" in start[0]["label"]
    # Settle (0.12 s) then the scripted probe.
    drive, probe = c.update(620, Pose(2.6, 0, 0, 0), set())
    assert c.mode == "stop"
    drive, probe = c.update(1220, Pose(2.6, 0, 0, 0), set())
    assert c.mode == "probe" and probe is True and drive == (0.0, 0.0)
    c.update(1240, Pose(2.6, 0, 0, 0), {"bead"})          # foreleg touches the bead
    c.update(4220, Pose(2.6, 0, 0, 0), set())  # probe_s = 0.3 s elapsed
    assert c.mode == "resume"
    end = [e for e in c.events if e["type"] == "interaction_end"]
    assert len(end) == 1 and end[0]["touched"] is True and end[0]["target"] == "bead"
    assert c.target is None and c.visited == ["bead"]
    assert mode_sequence(c)[:4] == ["approach", "stop", "probe", "resume"]
    # Resuming means first backing away from the probed object ...
    drive, _ = c.update(4240, Pose(2.6, 0, 0, 0), set())
    assert c.mode == "resume" and drive == BACK_DRIVE
    # ... then turning away from it (arc, three-point back-up or turn on the spot) ...
    t = 4220 + PROBE_BACKUP_TICKS + 20
    drive, _ = c.update(t, Pose(1.0, 0, 0, 0), set())
    assert c.mode in ("turn", "avoid")
    assert drive in (TURN_LEFT, TURN_RIGHT, PIVOT_LEFT, PIVOT_RIGHT, BACK_DRIVE)
    # ... and walking off once it faces away.
    drive, _ = c.update(t + 20, Pose(1.0, 0, math.pi, 0), set())
    assert c.mode == "resume" and drive[0] > 0 and drive[1] > 0
    for event in c.events:
        assert isinstance(event["label"], str) and event["label"]
        assert event["tick"] >= 0
    if c.events and "to" in c.events[0]:
        assert all(e["to"] in MODES for e in c.events if e["type"] == "mode")


def test_forage_probe_without_contact_reports_untouched():
    c = ScriptedController(scenario())
    c.update(0, Pose(2.6, 0, 0, 0), set())
    c.update(1200, Pose(2.6, 0, 0, 0), set())
    c.update(4200, Pose(2.6, 0, 0, 0), set())
    end = [e for e in c.events if e["type"] == "interaction_end"]
    assert end and end[0]["touched"] is False


def test_forage_stops_on_contact_even_beyond_stop_distance():
    c = ScriptedController(scenario())
    c.update(0, Pose(0, 0, 0, 0), set())
    c.update(20, Pose(1.0, 0, 0.3, 0), {"bead"})
    assert c.mode == "stop"


def test_forage_pivots_toward_target_behind():
    c = ScriptedController(scenario(objects=[{"id": "bead", "kind": "bead", "x": -4, "y": 0.5,
                                              "size": 0.45}]))
    drive, _ = c.update(0, Pose(0, 0, 0, 0), set())
    assert c.mode == "turn"
    assert drive in (TURN_LEFT, TURN_RIGHT)      # open space: the measured low-bounce arc


def test_waypoint_stop_and_resume():
    s = scenario(objects=[], controller={"mode": "scripted-waypoints",
                                         "waypoints": [[0.5, 0], [6, 0]]})
    c = ScriptedController(s)
    drive, _ = c.update(0, Pose(0, 0, 0, 0), set())
    assert c.mode == "stop" and drive == (0.0, 0.0)
    assert [e["type"] for e in c.events][0] == "waypoint"
    drive, _ = c.update(1000, Pose(0, 0, 0, 0), set())      # 0.1 s < 0.2 s stop
    assert c.mode == "stop" and drive == (0.0, 0.0)
    drive, _ = c.update(2000, Pose(0, 0, 0, 0), set())
    assert c.mode == "resume" and drive[0] > 0 and drive[1] > 0
    c.update(2020, Pose(5.5, 0, 0, 0), set())               # final waypoint reached
    assert sum(e["type"] == "waypoint" for e in c.events) == 2
    drive, _ = c.update(2040, Pose(5.5, 0, 0, 0), set())
    assert c.mode == "done" and drive == (0.0, 0.0)
    assert mode_sequence(c) == ["stop", "resume", "done"]


def test_avoid_when_obstacle_near_and_walk_when_clear():
    s = scenario(start={"x": -8, "y": -8, "heading_deg": 0},
                 objects=[{"id": "pillar", "kind": "pillar", "x": 1.5, "y": 1.2, "size": 0.5}],
                 controller={"mode": "scripted-waypoints", "waypoints": [[9, 0]]})
    c = ScriptedController(s)
    # The pillar is ahead-left, inside the avoidance radius and blocking the goal.
    drive, _ = c.update(0, Pose(0, 0, 0, 0), set())
    assert c.mode == "avoid"
    assert drive[0] > drive[1]   # veer right, away from the pillar on the left
    assert any(e.get("to") == "avoid" for e in c.events)
    clear = Pose(5, -5, 0.6, 0)                             # far from everything
    c.update(20, clear, set())
    assert c.mode == "avoid"                                # the label is held briefly ...
    c.update(AVOID_MIN_TICKS, clear, set())
    assert c.mode == "walk"                                 # ... so it cannot flicker
    assert mode_sequence(c) == ["avoid", "walk"]


def test_wall_repulsion_triggers_avoidance():
    s = scenario(objects=[], controller={"mode": "scripted-waypoints", "waypoints": [[0, 11]]})
    c = ScriptedController(s)
    c.update(0, Pose(0, 9.5, math.pi / 2, 0), set())
    assert c.mode in ("avoid", "turn")


def test_wander_is_seed_deterministic():
    def run(seed):
        c = ScriptedController(scenario(seed=seed, objects=[],
                                        controller={"mode": "scripted-wander",
                                                    "wander_turn_every_s": 0.1}))
        out = [c.update(t, Pose(0, 0, 0.001 * t, 0), set()) for t in range(0, 20000, 20)]
        return out, [e for e in c.events]
    a, b, other = run(4), run(4), run(5)
    assert a == b
    assert [e["label"] for e in a[1] if e["type"] == "plan"] != [
        e["label"] for e in other[1] if e["type"] == "plan"]


def test_controller_snapshot_restore():
    s = scenario(objects=[{"id": "bead", "kind": "bead", "x": 4, "y": 0, "size": 0.45},
                          {"id": "post", "kind": "post", "x": -4, "y": 3, "size": 0.4}],
                 controller={"mode": "scripted-forage", "targets": ["bead", "post"],
                             "probe_s": 0.3})
    poses = [Pose(0.002 * t, 0.0005 * t, 0.0001 * t, 5.0) for t in range(0, 30000, 20)]
    reference = ScriptedController(s)
    split = 700
    outputs = [reference.update(i * 20, poses[i], set()) for i in range(split)]
    snap = copy.deepcopy(reference.snapshot())
    n_before = len(reference.events)
    tail = [reference.update(i * 20, poses[i], set()) for i in range(split, len(poses))]
    restored = ScriptedController(s)
    restored.restore(snap)
    replay = [restored.update(i * 20, poses[i], set()) for i in range(split, len(poses))]
    assert outputs and tail == replay
    assert restored.events == reference.events[n_before:]
    assert restored.mode == reference.mode and restored.visited == reference.visited


# =================================================================== engine
@pytest.fixture(scope="module")
def approach():
    return load_scenario(SCENARIO_DIR / "03-approach-object.json").with_overrides(
        duration_s=0.08)


def test_fast_stepping_bit_identical_to_flygym_step(approach):
    fast, slow = StudioEngine(approach, fast=True), StudioEngine(approach, fast=False)
    try:
        assert np.array_equal(fast.integration_state(), slow.integration_state())
        for end in range(20, 321, 20):
            fast.advance(end)
            slow.advance(end)
            assert np.array_equal(fast.integration_state(), slow.integration_state()), end
        assert fast.controller.events == slow.controller.events
        assert fast.sim.curr_time == pytest.approx(slow.sim.curr_time, abs=0)
    finally:
        fast.close()
        slow.close()


def test_advance_rejects_non_increasing_tick(approach):
    engine = StudioEngine(approach)
    try:
        engine.advance(40)
        with pytest.raises(ValueError):
            engine.advance(40)
        with pytest.raises(ValueError):
            engine.advance(10)
    finally:
        engine.close()


@pytest.fixture(scope="module")
def approach_runs(approach):
    first = run_episode(approach, checkpoint_every=200)
    second = run_episode(approach, checkpoint_every=200)
    return first, second


def test_same_seed_reproduces_states_and_events(approach_runs):
    (f1, e1, c1, s1), (f2, e2, c2, s2) = approach_runs
    assert [f["tick"] for f in f1] == [f["tick"] for f in f2] == list(range(0, 801, 100))
    for a, b in zip(f1, f2):
        assert np.array_equal(a["state"], b["state"])
        assert a["pos"] == b["pos"] and a["mode"] == b["mode"] and a["drive"] == b["drive"]
    assert e1 == e2
    assert s1["ticks"] == 800 and s1["stopped_early"] is False and s1["fast_stepping"] is True
    assert s1["state_size"] == f1[0]["state"].shape[0]


def test_reset_engine_matches_first_frames(approach, approach_runs):
    """A freshly constructed engine is a deterministic reset of the episode."""
    (frames, *_), _ = approach_runs
    engine = StudioEngine(approach)
    try:
        assert np.array_equal(engine.integration_state(), frames[0]["state"])
        engine.advance(300)
        assert np.array_equal(engine.integration_state(), frames[3]["state"])
    finally:
        engine.close()


def test_different_seed_changes_episode(approach, approach_runs):
    (frames, *_), _ = approach_runs
    other, *_ = run_episode(approach.with_overrides(seed=approach.seed + 1))
    assert not np.array_equal(frames[-1]["state"], other[-1]["state"])


def test_frame_telemetry_fields(approach_runs):
    (frames, events, _, _), _ = approach_runs
    for frame in frames:
        assert len(frame["pos"]) == 3 and all(math.isfinite(v) for v in frame["pos"])
        assert 0 <= frame["mode"] < len(MODES)
        assert len(frame["drive"]) == 2 and 0 <= frame["stance"] <= 6
        assert isinstance(frame["touching"], list)
    assert frames[-1]["speed"] > 0
    assert frames[-1]["target"] == "bead"
    assert [e["tick"] for e in events] == sorted(e["tick"] for e in events)


def test_checkpoints_restore_bit_identical(approach, approach_runs):
    (frames, events, checkpoints, _), _ = approach_runs
    assert [c["tick"] for c in checkpoints] == [0, 200, 400, 600]
    by_tick = {f["tick"]: f for f in frames}
    checkpoint = copy.deepcopy(checkpoints[2])
    resumed, resumed_events, _, stats = run_episode(approach, start_from=checkpoint,
                                                    checkpoint_every=200)
    assert stats["ticks"] == 400
    assert [f["tick"] for f in resumed] == [500, 600, 700, 800]
    for frame in resumed:
        reference = by_tick[frame["tick"]]
        assert np.array_equal(frame["state"], reference["state"]), frame["tick"]
        assert frame["mode"] == reference["mode"] and frame["pos"] == reference["pos"]
    contact_after = [e for e in events if e["tick"] > 400 and e["type"] == "contact"]
    assert [e for e in resumed_events if e["type"] == "contact"] == contact_after


def test_checkpoint_restore_into_engine(approach, approach_runs):
    (frames, _, checkpoints, _), _ = approach_runs
    engine = StudioEngine(approach)
    try:
        engine.restore(copy.deepcopy(checkpoints[1]))
        assert engine.tick == 200
        assert np.array_equal(engine.integration_state(), frames[2]["state"])
        engine.advance(700)
        assert np.array_equal(engine.integration_state(), frames[7]["state"])
        # Rewinding the same engine to an earlier checkpoint also works.
        engine.restore(copy.deepcopy(checkpoints[1]))
        engine.advance(300)
        assert np.array_equal(engine.integration_state(), frames[3]["state"])
    finally:
        engine.close()


def test_mismatched_checkpoint_rejected(approach, approach_runs):
    (_, _, checkpoints, _), _ = approach_runs
    bad = copy.deepcopy(checkpoints[1])
    bad["state"] = bad["state"][:-3]
    engine = StudioEngine(approach)
    try:
        with pytest.raises(ValueError, match="checkpoint"):
            engine.restore(bad)
    finally:
        engine.close()


def test_restored_engine_drains_all_new_events():
    data = load_scenario(SCENARIO_DIR / "01-free-exploration.json").to_dict()
    data["controller"]["wander_turn_every_s"] = 0.1   # a new wander plan every 0.07-0.14 s
    data["duration_s"] = 0.2
    s = Scenario.from_dict(data)
    reference = StudioEngine(s)
    restored = StudioEngine(s)
    try:
        reference.advance(200)
        reference.drain_events()
        snap = copy.deepcopy(reference.snapshot())
        assert snap["sent_events"] > 0
        reference.advance(1600)
        expected = [e for e in reference.drain_events() if e["type"] != "contact"]
        assert any(e["type"] == "plan" for e in expected)
        restored.restore(snap)
        restored.advance(1600)
        got = [e for e in restored.drain_events() if e["type"] != "contact"]
        assert got == expected
    finally:
        reference.close()
        restored.close()


def test_should_stop_and_callbacks(approach):
    seen_frames, seen_events, calls = [], [], []

    def should_stop():
        calls.append(1)
        return len(calls) > 3

    frames, events, checkpoints, stats = run_episode(
        approach, on_frame=seen_frames.append, on_events=seen_events.extend,
        should_stop=should_stop)
    assert stats["stopped_early"] is True
    assert [f["tick"] for f in frames] == [0, 100, 200, 300]
    assert seen_frames == frames
    assert seen_events == events
    assert [c["tick"] for c in checkpoints] == [0]
    assert CHECKPOINT_EVERY_TICKS > 300


# ================================================================= contacts
@pytest.fixture(scope="module")
def contact_run():
    """A post placed directly in front of the fly; the forage controller walks
    into it, so the head/forelegs contact it."""
    s = scenario(duration_s=0.3,
                 objects=[{"id": "front-post", "kind": "post", "x": 2.3, "y": 0, "size": 0.3,
                           "height": 0.4}],
                 controller={"mode": "scripted-forage", "targets": ["front-post"],
                             "stop_distance_mm": 0.2})
    return s, run_episode(s)


def test_obstacle_contact_pairs_include_body(contact_run):
    s, _ = contact_run
    engine = StudioEngine(s)
    try:
        keys = set(engine.fly._floor_contacts)
        assert "obj_front-post_Head" in keys and "obj_front-post_Thorax" in keys
        assert any(k.startswith("obj_front-post_") and "Tarsus" in k for k in keys)
        assert "wall_n_Head" in keys
        # Ground contacts are for legs only.
        assert not any(k.startswith("ground") and k.endswith("_Head") for k in keys)
        assert engine.index.target  # objects, walls and ground are classified
        assert "front-post" in engine.index.target.values()
    finally:
        engine.close()


def test_contact_events_recorded(contact_run):
    _, (frames, events, _, _) = contact_run
    contacts = [e for e in events if e["type"] == "contact"]
    enters = [e for e in contacts if e["edge"] == "enter" and e["target"] == "front-post"]
    assert enters, f"no contact with the front post: {contacts}"
    first = enters[0]
    assert first["part"] and first["label"] == f"{first['part']} touches front-post"
    # Every exit has a preceding enter for the same (target, part).
    open_pairs = set()
    for e in contacts:
        key = (e["target"], e["part"])
        if e["edge"] == "enter":
            assert key not in open_pairs
            open_pairs.add(key)
        else:
            assert key in open_pairs
            open_pairs.remove(key)
    touching = [f for f in frames if "front-post" in f["touching"]]
    assert touching and touching[0]["tick"] >= first["tick"]
    starts = [e for e in events if e["type"] == "interaction_start"]
    assert starts and starts[0]["target"] == "front-post"


def test_stance_contacts_reported(contact_run):
    _, (frames, *_rest) = contact_run
    assert max(f["stance"] for f in frames[1:]) >= 3   # tarsi on the ground
    s, _ = contact_run
    engine = StudioEngine(s)
    try:
        engine.advance(200)
        pairs, stance = engine.read_contacts()
        assert isinstance(pairs, set) and 3 <= stance <= 6
        assert not pairs   # nothing but the ground is touched at the start
    finally:
        engine.close()
