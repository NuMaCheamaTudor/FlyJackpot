"""Regression tests for the stability failures found in manual studio testing.

Observed failures (reproduced in results/studio/STABILITY.md):
  * pivot direction reversing every control step when the goal lay behind the
    body (heading error flipping between +180 and -180 deg);
  * turn mode exiting and re-entering within one control step (mode chatter);
  * endless pivoting next to a just-probed bead, with the body climbing it;
  * no detection of lack of progress, no bound on pursuing a goal;
  * step changes of the drive command (abrupt gait transitions).
The scripted controller is a labelled diagnostic fixture; these tests check
software behaviour only.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.studio_controller_fuzz import build, simulate
from src.studio.controller import (BACK_DRIVE, CREEP_DRIVE, MODE_CODE, MODES, PIVOT_LEFT, PIVOT_RIGHT,
                                   STUCK_WINDOW_TICKS,
                                   TURN_LEFT, TURN_RIGHT, Pose, ScriptedController)
from src.studio.engine import run_episode
from src.studio.episode import Episode
from src.studio.motor import DRIVE_SLEW_PER_S, TICK_SECONDS, Gait
from src.studio.robustness import analyze
from src.studio.scenario import Scenario

FIXTURE = Path(__file__).parent / "fixtures" / "studio_user_layout_s4751.json"


def scenario(**changes):
    data = {
        "id": "stability-unit", "name": "Stability unit", "description": "",
        "expected_behavior": "", "seed": 3, "duration_s": 0.1,
        "arena": {"half_size_mm": [12, 12], "walls": True},
        "start": {"x": 0, "y": 0, "heading_deg": 0},
        "objects": [{"id": "bead", "kind": "bead", "x": -4, "y": 0, "size": 0.45}],
        "controller": {"mode": "scripted-forage", "targets": ["bead"], "probe_s": 0.3},
    }
    data.update(changes)
    return Scenario.from_dict(data)


# ------------------------------------------------------------ turning
def test_turn_direction_is_committed_when_goal_is_behind():
    """Regression: the error flipped sign each step and the pivot reversed with it."""
    c = ScriptedController(scenario())
    drives = []
    for i in range(25):
        heading = 0.02 if i % 2 else -0.02          # goal bearing 180 deg: error +-179 deg
        drive, _ = c.update(i * 20, Pose(0, 0, heading, 0), set())
        drives.append(drive)
        assert c.mode == "turn"
    assert len(set(drives)) == 1 and drives[0] in (TURN_LEFT, TURN_RIGHT)


def test_turn_does_not_chatter_after_ending():
    """Regression: turn -> approach -> turn within one 2 ms control step."""
    c = ScriptedController(scenario(objects=[{"id": "bead", "kind": "bead", "x": 0, "y": 6,
                                              "size": 0.45}]))
    c.update(0, Pose(0, 0, 0, 0), set())
    assert c.mode == "turn"
    c.update(20, Pose(0, 0, math.radians(85), 0), set())    # aligned: the turn ends
    assert c.mode == "approach"
    # A 90 deg error shortly after would have restarted the turn immediately.
    c.update(40, Pose(0, 0, 0.0, 0), set())
    assert c.mode != "turn"
    transitions = [e for e in c.events if e["type"] == "mode"]
    assert len(transitions) <= 3


def test_new_target_replaces_the_goal_of_a_turn_in_progress():
    """Regression (manual-test layout): the next target lay straight ahead, but the fly
    first completed the turn away from the probed object, a full circle."""
    c = ScriptedController(scenario(objects=[
        {"id": "a", "kind": "bead", "x": 5, "y": 8, "size": 0.45},
        {"id": "b", "kind": "bead", "x": 8, "y": 0, "size": 0.45}],
        controller={"mode": "scripted-forage", "targets": ["a", "b"]}))
    c.queue, c.resume_heading, c.resume_until = ["b"], math.pi, 1000
    for tick in range(0, 1000, 20):                # turning away from the probed object
        c.update(tick, Pose(0, 0, 0, 0), set())
    assert c.mode == "turn"
    drive, _ = c.update(1000, Pose(0, 0, 0, 0), set())
    assert c.target == "b" and c.mode == "approach"
    assert drive[0] == pytest.approx(drive[1])     # straight ahead


def test_goal_flipping_sides_during_a_turn_keeps_the_committed_direction(monkeypatch):
    """Regression (stress episode dense-s131): 46 turn <-> resume changes in one second.

    The clear heading alternated between both sides of the body. Each flip counted as
    an overshoot, ended the turn and restarted it in the opposite direction.
    """
    c = ScriptedController(scenario())
    choices = [math.radians(a) for a in (-114, 156) * 50]
    monkeypatch.setattr(c, "_blocked", lambda x, y, thetas, *a, **k: np.ones(len(thetas), bool))
    monkeypatch.setattr(c, "_choose_heading", lambda *a, **k: choices.pop(0))
    monkeypatch.setattr(c, "_arc_clear", lambda *a, **k: True)
    drives = set()
    for i in range(100):
        c._navigate(i * 20, Pose(0, 0, 0, 0), 0.0)
        drives.add(c.drive)
    assert [e["to"] for e in c.events if e["type"] == "mode"] == ["turn"]
    assert drives == {TURN_RIGHT}


def test_turn_into_obstacle_uses_back_up_or_spot_turn_not_the_arc():
    c = ScriptedController(scenario(start={"x": -8, "y": 8, "heading_deg": 0}, objects=[
        {"id": "bead", "kind": "bead", "x": 0, "y": -6, "size": 0.45},
        {"id": "wallish", "kind": "block", "x": 1.6, "y": -1.6, "size": 0.8}]))
    drive, _ = c.update(0, Pose(0, 0, 0, 0), set())
    # A right arc from here would sweep into the block: back up or turn on the spot.
    assert drive != TURN_RIGHT
    assert c.mode in ("turn", "avoid")


# ----------------------------------------------------------- watchdog
def test_no_progress_starts_a_labelled_recovery():
    c = ScriptedController(scenario(objects=[{"id": "bead", "kind": "bead", "x": 6, "y": 0,
                                              "size": 0.45}]))
    tick = 0
    while tick <= STUCK_WINDOW_TICKS + 200 and c.mode != "recover":
        c.update(tick, Pose(0, 0, 0, 0), set())              # the body never moves
        tick += 20
    assert c.mode == "recover"
    rec = [e for e in c.events if e["type"] == "recovery"]
    assert rec and rec[0]["label"] == "Recovery: No progress"
    drive, _ = c.update(tick, Pose(0, 0, 0, 0), set())
    assert drive == BACK_DRIVE
    assert MODES[MODE_CODE["recover"]] == "recover" and MODE_CODE["recover"] == 8


def test_persistent_body_contact_starts_recovery():
    c = ScriptedController(scenario(objects=[
        {"id": "bead", "kind": "bead", "x": 8, "y": 0, "size": 0.45},
        {"id": "pillar", "kind": "pillar", "x": 0, "y": 3, "size": 0.5}]))
    for i in range(150):                     # 0.3 s of contact at 2 ms control steps
        c.update(i * 20, Pose(0.01 * i, 0, 0, 0), {"pillar"}, {"pillar"})
    assert any(e["type"] == "recovery" and "pillar" in e["label"] for e in c.events)


def test_recovery_completes_into_a_detour():
    c = ScriptedController(scenario(objects=[{"id": "bead", "kind": "bead", "x": 6, "y": 0,
                                              "size": 0.45}]))
    tick = 0
    while c.mode != "recover":
        c.update(tick, Pose(0, 0, 0, 0), set())
        tick += 20
    for _ in range(400):                                    # 0.8 s later the back-up is over
        c.update(tick, Pose(0, 0, 0, 0), set())
        tick += 20
        if c.mode != "recover":
            break
    assert c.mode != "recover"
    assert any(e.get("label") == "Detour after recovery" for e in c.events)


def _peak_per_second(controller, kind):
    ticks = np.asarray([e["tick"] for e in controller.events if e["type"] == kind])
    return int((np.searchsorted(ticks, ticks + 10_000) - np.arange(len(ticks))).max()) \
        if len(ticks) else 0


def test_turn_after_a_turn_timeout_gets_a_fresh_timer(monkeypatch):
    """Regression (stress episode tight-s244): 150 recoveries, one every 6 ms.

    With no room to back up, the turn after a "did not align" recovery started at once
    and kept the expired timer of the previous one.
    """
    c = ScriptedController(scenario())
    monkeypatch.setattr(c, "_can_back_up", lambda *a, **k: False)
    tick = 0
    while not any(e["type"] == "recovery" for e in c.events):
        # Drifts more than the no-progress threshold but never aligns with the goal.
        c.update(tick, Pose(1e-4 * tick, 0, 0, 0), set())
        tick += 20
    assert [e["label"] for e in c.events if e["type"] == "recovery"] == [
        "Recovery: Turn did not align"]
    first = tick
    while tick < first + 10_000:
        c.update(tick, Pose(1e-4 * tick, 0, 0, 0), set())
        tick += 20
    assert sum(e["type"] == "recovery" for e in c.events) == 1


def test_recovery_without_room_to_back_up_acts_instead_of_retrying(monkeypatch):
    """Regression (stress episode tight-s226): zero-length recoveries every 4 ms."""
    c = ScriptedController(scenario())
    monkeypatch.setattr(c, "_blocked", lambda x, y, thetas, *a, **k: np.ones(len(thetas), bool))
    for tick in range(0, 10_000, 20):
        drive, _ = c.update(tick, Pose(0, 0, 0, 0), set())
        if c.mode == "recover":
            assert drive in (PIVOT_LEFT, PIVOT_RIGHT, BACK_DRIVE, CREEP_DRIVE)  # never idle
    assert _peak_per_second(c, "recovery") <= 3
    assert _peak_per_second(c, "mode") <= 8


def test_repeated_recovery_in_one_place_tries_another_manoeuvre():
    """Regression (stress episode tight-s264): wedged between a post behind and a block
    beside the body, every recovery repeated the same blocked turn and never got free."""
    c = ScriptedController(scenario(start={"x": 6, "y": -6, "heading_deg": 0}, objects=[
        {"id": "bead", "kind": "bead", "x": -8, "y": 8, "size": 0.45},
        {"id": "behind", "kind": "post", "x": -2.0, "y": 0, "size": 0.4},
        {"id": "beside", "kind": "block", "x": 0, "y": 2.0, "size": 0.7}]))
    drives, tick = [], 0
    while len(drives) < 3 and tick < 60_000:
        before = c.mode
        c.update(tick, Pose(0, 0, 0, 0), set())
        if c.mode == "recover" and before != "recover":
            drives.append(c.drive)
        tick += 20
    assert len(drives) == 3 and drives[0] != drives[1]
    assert CREEP_DRIVE in drives                             # the open way out is tried


@pytest.mark.parametrize("kind, seed", [
    ("tight", 10838), ("packed", 10266), ("packed", 10002), ("tight", 10226)])
def test_wedged_fuzz_layouts_get_free(kind, seed):
    """Fuzz layouts that stayed wedged for over 6 s with seven identical recoveries."""
    assert simulate(build(kind, seed, 8.0)).held_s < 3.0


@pytest.mark.parametrize("kind, seed, wander", [
    ("tight", 10061, False), ("packed", 10395, True), ("packed", 10176, False),
    ("packed", 10083, True), ("tight", 10103, True)])
def test_fuzzed_layouts_do_not_loop(kind, seed, wander):
    """Kinematic fuzz layouts with 27-750 mode changes per second before the fix."""
    c = simulate(build(kind, seed, 8.0, wander))
    assert _peak_per_second(c, "recovery") <= 3
    assert _peak_per_second(c, "mode") <= 12


# ---------------------------------------------------- goal deadlines
def test_unreachable_target_is_abandoned_and_the_next_one_pursued():
    c = ScriptedController(scenario(
        objects=[{"id": "a", "kind": "bead", "x": 6, "y": 0, "size": 0.45},
                 {"id": "b", "kind": "post", "x": -6, "y": 0, "size": 0.4}],
        controller={"mode": "scripted-forage", "targets": ["a", "b"]}))
    c.update(0, Pose(0, 0, 0, 0), set())
    assert c.target == "a" and c.goal_deadline is not None
    c.update(c.goal_deadline + 20, Pose(0.5, 0, 0, 0), set())
    abandoned = [e for e in c.events if e["type"] == "target_abandoned"]
    assert abandoned and abandoned[0]["target"] == "a" and "deadline" in abandoned[0]["label"]
    assert c.target == "b"


def test_unreachable_waypoint_is_skipped():
    c = ScriptedController(scenario(objects=[], controller={
        "mode": "scripted-waypoints", "waypoints": [[6, 0], [0, 6]]}))
    c.update(0, Pose(0, 0, 0, 0), set())
    c.update(c.goal_deadline + 20, Pose(0.5, 0, 0, 0), set())
    assert any(e["type"] == "waypoint_skipped" for e in c.events)
    assert c.waypoints == [(0, 6)]


# ------------------------------------------------- clearance geometry
def test_clearance_blocks_approach_but_allows_moving_away_or_along():
    c = ScriptedController(scenario(objects=[
        {"id": "bead", "kind": "bead", "x": -8, "y": 0, "size": 0.45},
        {"id": "pillar", "kind": "pillar", "x": 3, "y": 0, "size": 0.5}]))
    blocked = c._blocked(0, 0, [0.0, math.pi, math.pi / 2], 2.2)
    assert blocked.tolist() == [True, False, False]
    # Already inside the margin: moving tangentially or away stays allowed.
    assert not c._blocked(3, 1.4, [0.0], 2.2)[0]
    assert not c._blocked(3, 1.4, [math.pi / 2], 2.2)[0]
    assert c._blocked(3, 1.4, [-math.pi / 2], 2.2)[0]
    # Walls.
    assert c._blocked(11, 0, [0.0], 2.2)[0] and not c._blocked(11, 0, [math.pi], 2.2)[0]


def test_arc_turn_path_check_is_side_specific():
    c = ScriptedController(scenario(objects=[
        {"id": "bead", "kind": "bead", "x": -8, "y": 0, "size": 0.45},
        {"id": "pillar", "kind": "pillar", "x": 1.5, "y": 2.2, "size": 0.6}]))
    pose = Pose(0, 0, 0, 0)
    assert not c._arc_clear(pose, +1)     # left arc sweeps into the pillar
    assert c._arc_clear(pose, -1)


def test_chosen_heading_goes_straight_when_clear():
    c = ScriptedController(scenario())
    c.prev_choice = math.radians(-40)
    assert c._choose_heading(Pose(0, 0, 0, 0), 0.0) == pytest.approx(0.0)


# ------------------------------------------------------- drive ramps
def test_drive_command_is_ramped_not_stepped():
    gait = Gait(seed=1)
    gait.set_drive(1.0, -1.0)
    limit = DRIVE_SLEW_PER_S * TICK_SECONDS
    previous = gait.drive.copy()
    for _ in range(400):
        gait.action()
        assert np.all(np.abs(gait.drive - previous) <= limit + 1e-12)
        previous = gait.drive.copy()
    for _ in range(1000):
        gait.action()
    assert tuple(gait.drive) == (1.0, -1.0)


def test_gait_snapshot_keeps_ramp_target_and_accepts_old_snapshots():
    gait = Gait(seed=2)
    gait.set_drive(1.0, 1.0)
    for _ in range(10):
        gait.action()
    snap = gait.snapshot()
    other = Gait(seed=2)
    other.restore(snap)
    assert np.array_equal(other.drive, gait.drive)
    assert np.array_equal(other.drive_target, gait.drive_target)
    old = dict(snap)
    old.pop("drive_target")
    other.restore(old)
    assert np.array_equal(other.drive_target, other.drive)


def test_controller_restores_checkpoints_without_new_fields():
    c = ScriptedController(scenario())
    for i in range(10):
        c.update(i * 20, Pose(0, 0, 0, 0), set())
    snap = c.snapshot()
    for key in ("turn_goal", "recoveries", "history", "detour_until", "turn_pending"):
        snap.pop(key, None)
    restored = ScriptedController(scenario())
    restored.restore(snap)
    assert restored.mode == c.mode and restored.recoveries == 0


# ----------------------------------------------------------- analyser
def _fake_episode(pos, heading, modes, drive, events=(), touching=None, target=None):
    n = len(pos)
    frames = {"tick": [i * 100 for i in range(n)], "pos": pos, "heading": heading,
              "mode": [MODE_CODE[m] for m in modes], "drive": drive,
              "touching": touching or [[] for _ in range(n)],
              "target": target or [None] * n, "speed": [0.0] * n}
    return SimpleNamespace(frames=frames, events=list(events), scenario=scenario())


def test_analyser_flags_stuck_and_pivot_oscillation():
    n = 300
    stuck = analyze(_fake_episode([[0, 0, 1.0]] * n, [0.0] * n, ["walk"] * n,
                                  [[1.0, 1.0]] * n))
    assert "stuck" in stuck["reasons"]
    flip = analyze(_fake_episode([[0.01 * i, 0, 1.0] for i in range(n)], [0.0] * n,
                                 ["turn"] * n,
                                 [[-1.0, 1.0] if i % 2 else [1.0, -1.0] for i in range(n)]))
    assert "pivot oscillation" in flip["reasons"] and "endless pivot" in flip["reasons"]
    assert flip["max_drive_jump"] == pytest.approx(2.0)
    clean = analyze(_fake_episode([[0.03 * i, 0, 1.0] for i in range(n)], [0.0] * n,
                                  ["walk"] * n, [[1.0, 1.0]] * n))
    assert clean["failed"] is False


def test_analyser_reproduces_the_recorded_manual_test_failure():
    """The saved episode from manual testing (local only) shows the original bug."""
    path = Path("results/local/studio/episodes/multi-object-s4751-20261221-133114-2c8e")
    if not (path / "episode.json").exists():
        pytest.skip("manual-test recording not present in this checkout")
    from src.studio.episode import load_studio_episode
    result = analyze(load_studio_episode(path))
    assert result["failed"] and result["longest_turn_s"] > 6.0
    assert {"stuck", "endless pivot", "mode chatter"} <= set(result["reasons"])


# ------------------------------------------------------ physics runs
def _run(scenario_obj):
    frames, events, _, _ = run_episode(scenario_obj, checkpoint_every=10**9)
    episode = Episode("stability", "studio", {}, scenario_obj)
    for frame in frames:
        episode.add_frame(frame)
    episode.events = events
    return episode, analyze(episode)


def test_manual_test_layout_no_longer_gets_stuck_after_probing():
    """Physics regression on the layout and seed from the failing manual test."""
    data = json.loads(FIXTURE.read_text())
    scenario_obj = Scenario.from_dict(data).with_overrides(duration_s=3.0)
    episode, result = _run(scenario_obj)
    assert result["stuck_s"] == 0
    assert result["longest_turn_s"] <= 2.0
    assert result["max_pivot_reversals_2s"] < 3
    assert result["max_mode_changes_per_s"] <= 8
    assert result["longest_body_contact_s"] <= 0.5
    assert result["max_drive_jump"] <= 0.1
    assert result["probes_completed"] >= 1
    # It walks away from the probed bead-1 (it previously spun beside it for 6 s).
    end = [e for e in episode.events if e["type"] == "interaction_end"][0]
    i = int(np.searchsorted(episode.ticks, end["tick"]))
    moved = np.linalg.norm(np.subtract(episode.frames["pos"][-1][:2],
                                       episode.frames["pos"][i][:2]))
    assert moved > 2.0


def test_target_next_to_a_wall_is_handled_without_stuck_or_wall_pressing():
    scenario_obj = scenario(
        duration_s=3.0, arena={"half_size_mm": [10, 10], "walls": True},
        objects=[{"id": "bead", "kind": "bead", "x": 8.0, "y": 0.0, "size": 0.45}],
        controller={"mode": "scripted-forage", "targets": ["bead"], "probe_s": 0.3})
    episode, result = _run(scenario_obj)
    assert result["stuck_s"] == 0
    assert result["longest_body_contact_s"] <= 0.5
    assert result["max_pivot_reversals_2s"] < 3
    assert result["faults"] == 0
    done = {e["type"] for e in episode.events}
    assert "interaction_end" in done or "target_abandoned" in done
