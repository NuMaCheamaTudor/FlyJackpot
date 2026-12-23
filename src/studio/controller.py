"""Scripted navigation and interaction state machine (diagnostic software).

The controller reads the *ground-truth* body pose from the physics engine and
the scenario's object list. It is a software fixture that exercises turning,
stopping, approaching, probing and resuming. It has no sensory model, no
neural substrate and makes no biological claim.

Robustness design (measured with experiments/studio_stress.py):

* Heading selection checks a short swept path against every obstacle and
  wall and picks the clear direction nearest the goal, with hysteresis toward
  the previous choice (no left/right detour flip-flopping).
* Turns use a committed direction and a measured low-bounce arc command
  (experiments/studio_turn_sweep.py); the committed direction never reverses
  while the goal lies near the wrap-around point behind the body.
* A watchdog detects lack of progress, overlong turning and persistent body
  contact, and starts a labelled ``recover`` manoeuvre (back up, turn or walk
  out, then detour); repeated recoveries in one place alternate manoeuvres.
* Targets and waypoints have deadlines and a recovery budget; an unreachable
  goal is abandoned with an event instead of being pursued indefinitely.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from src.studio.scenario import Scenario

# "recover" is appended so the integer codes of earlier saved episodes keep their meaning.
MODES = ("walk", "turn", "approach", "avoid", "stop", "probe", "resume", "done", "recover")
MODE_CODE = {name: i for i, name in enumerate(MODES)}
CONTROL_TICKS = 20  # the controller updates every 2 ms of simulated time
LOCOMOTION = ("walk", "turn", "approach", "avoid", "resume")

# Scripted motor commands (left, right drive); see results/studio/turn_sweep.json.
TURN_LEFT = (0.2, 1.0)       # ~140 deg/s arc (radius ~3 mm), low body bounce; open space
TURN_RIGHT = (1.0, 0.2)
PIVOT_LEFT = (-0.7, 0.7)     # turn on the spot; last resort in confined space only
PIVOT_RIGHT = (0.7, -0.7)
ARC_RADIUS_MM = 2.5          # path of the arc turn, checked before it is used
ARC_MARGIN_MM = 1.0
BACK_DRIVE = (-0.6, -0.6)    # straight backward walking, ~5 mm/s
CREEP_DRIVE = (0.7, 0.7)     # straight ahead, out of a gap that allows neither backing nor turning

# Geometry and timing of the scripted behaviour (software parameters).
LOOKAHEAD_MM = 2.2           # length of the swept path checked for clearance
BODY_MARGIN_MM = 1.5         # clearance kept from obstacle footprints (legs/abdomen ~1.5 mm)
WALL_MARGIN_MM = 1.8         # clearance kept from walls (legs climbed walls at 1.2-1.5 mm)
CANDIDATE_STEP_DEG = 10
SQUEEZE_MARGIN_MM = 0.8      # hard clearance floor; also the fallback when every forward path is blocked
GRAZE_TOLERANCE_MM = 0.25    # inside the normal margin, a path may close in by this much (passing by)
WALL_ZONE_PENALTY = 0.6      # rad of extra cost for paths ending inside the wall margin
TURN_ENTER = math.radians(70)
TURN_EXIT = math.radians(20)
TURN_REENTER = math.radians(110)   # stricter re-entry for 0.3 s after a turn ends
TURN_REENTER_TICKS = 3000
TURN_GAP_TICKS = 1500         # no new turn within 0.15 s of the last one; steer meanwhile
AVOID_ENTER = math.radians(20)
AVOID_EXIT = math.radians(8)
AVOID_MIN_TICKS = 1500        # the "avoid" label is held 0.15 s (label only; steering is unaffected)
STUCK_WINDOW_TICKS = 6000     # 0.6 s without progress -> recover
STUCK_DISP_MM = 0.4
STUCK_TURN = math.radians(20)
TURN_TIMEOUT_TICKS = 18000    # turning longer than 1.8 s -> recover
TURN_BACKUP_TICKS = 6000      # three-point turn: back up (at most 0.6 s) when the arc is blocked
TURN_MAX_BACKUPS = 2
TURN_BACKUP_MM = 1.5          # ... ending once the body has moved this far back
PROBE_BACKUP_TICKS = 4500     # back away from a probed object before turning
BODY_CONTACT_TICKS = 2500     # 0.25 s of body (non-leg) contact with an obstacle -> recover
BACKUP_TICKS = 4500           # 0.45 s backing up (includes the drive ramp)
BACKUP_LENGTH_MM = 1.6
RECOVER_TURN_TICKS = 3000     # 0.3 s turning on the spot when there is no room to back up
RECOVER_SAME_PLACE_MM = 1.0   # a recovery this close to the last one tries the next manoeuvre
DETOUR_TICKS = 6000           # then 0.6 s toward the most open direction
MAX_GOAL_RECOVERIES = 2       # a third recovery for the same goal abandons it
GOAL_BASE_S, GOAL_SPEED_MM_S = 3.0, 4.0   # deadline = base + distance / speed


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


@dataclass
class Pose:
    x: float
    y: float
    heading: float   # rad, world frame
    speed: float     # mm/s, horizontal


class ScriptedController:
    """Deterministic given the scenario seed; transitions are logged as events."""

    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.spec = scenario.controller
        self.rng = np.random.default_rng(scenario.seed + 104729)
        self.objects = {o.id: o for o in scenario.objects}
        self.obstacles = [o for o in scenario.objects if o.collides]
        self._obs_xyr = np.asarray([(o.x, o.y, o.footprint) for o in self.obstacles],
                                   dtype=float).reshape(-1, 3)
        self._obs_ids = np.asarray([o.id for o in self.obstacles], dtype=object)
        offsets = np.arange(-180 + CANDIDATE_STEP_DEG, 181, CANDIDATE_STEP_DEG)
        self._offsets = np.radians(offsets[np.argsort(np.abs(offsets), kind="stable")])
        self.queue = list(self.spec.targets) if self.spec.mode == "scripted-forage" else []
        self.waypoints = [tuple(p) for p in self.spec.waypoints]
        self.events = []
        self.visited = []
        self.history = deque()
        for key, value in self._DEFAULTS.items():
            setattr(self, key, value)

    _DEFAULTS = {"mode": "walk", "mode_since": 0, "target": None, "goal_heading": None,
                 "next_wander": 0, "drive": (0.0, 0.0), "probe": False,
                 "touched_target": False, "resume_heading": None, "resume_until": -1,
                 "backup_until": -1, "prev_choice": None, "turn_sign": 0, "turn_since": 0,
                 "locomotion_since": 0, "body_contact_since": None, "recover_until": -1,
                 "escape_heading": None, "detour_heading": None, "detour_until": -1,
                 "turn_goal": None, "turn_backed": 0, "turn_backup_until": -1,
                 "turn_backup_from": None, "turn_style": "arc",
                 "turn_exit_tick": -10**9, "turn_pending": False,
                 "recoveries": 0, "goal_recoveries": 0, "goal_deadline": None,
                 "recover_drive": BACK_DRIVE, "recover_attempt": 0, "recover_from": None,
                 "turn_purpose": None}

    # ----------------------------------------------------------- helpers
    def _set(self, mode, tick, reason, **extra):
        if mode == self.mode:
            return
        self.events.append({"tick": tick, "type": "mode", "from": self.mode, "to": mode,
                            "label": reason, **extra})
        if mode in LOCOMOTION and self.mode not in LOCOMOTION:
            self.locomotion_since = tick
            self.history.clear()
        if mode == "turn" and tick - self.turn_exit_tick >= TURN_REENTER_TICKS:
            self.turn_since = tick       # a turn resumed right after ending keeps its timer
        if self.mode == "turn":
            self.turn_exit_tick = tick
        self.mode, self.mode_since = mode, tick

    def _elapsed(self, tick):
        return (tick - self.mode_since) * 1e-4

    def _new_goal(self, tick, pose, gx, gy):
        self.prev_choice = None
        self.goal_recoveries = 0
        distance = math.hypot(gx - pose.x, gy - pose.y)
        self.goal_deadline = tick + round((GOAL_BASE_S + distance / GOAL_SPEED_MM_S) * 1e4)

    def _blocked(self, x, y, thetas, length, exclude=None, margin=BODY_MARGIN_MM):
        """Boolean per candidate heading: does the swept path approach an obstacle or wall?"""
        thetas = np.asarray(thetas, dtype=float)
        ux, uy = np.cos(thetas), np.sin(thetas)
        blocked = np.zeros(len(thetas), dtype=bool)
        obs = self._obs_xyr[self._obs_ids != exclude] if exclude else self._obs_xyr
        if len(obs):
            dx = obs[:, 0][None, :] - x
            dy = obs[:, 1][None, :] - y
            along = dx * ux[:, None] + dy * uy[:, None]
            t = np.clip(along, 0.0, length)
            closest = np.hypot(x + t * ux[:, None] - obs[:, 0][None, :],
                               y + t * uy[:, None] - obs[:, 1][None, :])
            now = np.hypot(dx, dy)
            # Only paths that get closer than now are blocked: moving away is always
            # allowed. Inside the normal margin a grazing pass (closing in by less than
            # GRAZE_TOLERANCE_MM) is allowed too, down to the hard squeeze floor.
            radius = obs[:, 2][None, :]
            approach = (along > 0) & (closest < now - 1e-6)
            hit = approach & ((closest < radius + min(margin, SQUEEZE_MARGIN_MM))
                              | ((closest < radius + margin)
                                 & (closest < now - GRAZE_TOLERANCE_MM)))
            blocked |= hit.any(axis=1)
        if self.scenario.arena.walls:
            hx, hy = self.scenario.arena.half_size_mm
            ex, ey = x + length * ux, y + length * uy
            lx, ly = hx - WALL_MARGIN_MM, hy - WALL_MARGIN_MM
            blocked |= ((ux > 0) & (ex > lx)) | ((ux < 0) & (ex < -lx))
            blocked |= ((uy > 0) & (ey > ly)) | ((uy < 0) & (ey < -ly))
        return blocked

    def _choose_heading(self, pose, desired, exclude=None, length=LOOKAHEAD_MM):
        """The clear heading nearest ``desired`` (None if every direction is blocked)."""
        thetas = desired + self._offsets
        blocked = self._blocked(pose.x, pose.y, thetas, length, exclude)
        forward = np.abs(self._offsets) <= math.pi / 2
        if blocked[forward].all():
            # Narrow gap: every path toward the goal side violates the normal clearance.
            # Re-check with the narrower squeeze margin before backing up or detouring
            # (otherwise the fly loops on three-point turns in front of the gap).
            squeeze = self._blocked(pose.x, pose.y, thetas, length, exclude,
                                    margin=SQUEEZE_MARGIN_MM)
            if not squeeze[forward].all():
                blocked = squeeze
        if blocked.all():
            return None
        cost = np.abs(self._offsets)
        if self.prev_choice is not None:
            # Weight 1: the previous detour side is kept until it is blocked, and the
            # direct goal direction wins ties as soon as it is clear (no flip-flopping).
            cost = cost + np.abs((thetas - self.prev_choice + math.pi)
                                 % (2 * math.pi) - math.pi)
        if self.scenario.arena.walls:
            # Prefer paths that lead out of the wall clearance zone (no wall-hugging).
            hx, hy = self.scenario.arena.half_size_mm
            ex = pose.x + length * np.cos(thetas)
            ey = pose.y + length * np.sin(thetas)
            inside = (np.abs(ex) > hx - WALL_MARGIN_MM) | (np.abs(ey) > hy - WALL_MARGIN_MM)
            cost = cost + WALL_ZONE_PENALTY * inside
        # Round away float noise so exact ties go to the candidate nearest the goal
        # (candidates are ordered by |offset|; argmin returns the first minimum).
        cost = np.where(blocked, np.inf, np.round(cost, 9))
        choice = wrap(float(thetas[int(np.argmin(cost))]))
        self.prev_choice = choice
        return choice

    def _escape_direction(self, pose):
        """Outward direction from the closest obstacle surface or wall (rad)."""
        best = None
        for (ox, oy, r), oid in zip(self._obs_xyr, self._obs_ids):
            if oid == self.target:
                continue
            gap = math.hypot(pose.x - ox, pose.y - oy) - r
            if best is None or gap < best[0]:
                best = (gap, math.atan2(pose.y - oy, pose.x - ox))
        if self.scenario.arena.walls:
            hx, hy = self.scenario.arena.half_size_mm
            for gap, normal in ((hx - pose.x, math.pi), (hx + pose.x, 0.0),
                                (hy - pose.y, -math.pi / 2), (hy + pose.y, math.pi / 2)):
                if best is None or gap < best[0]:
                    best = (gap, normal)
        return best[1] if best else wrap(pose.heading + math.pi)

    def _steer(self, bearing_error, speed=1.0):
        cruise = self.spec.cruise_drive * speed
        turn = float(np.clip(self.spec.turn_gain * bearing_error, -1.6, 1.6))
        # A weaker left side turns the fly to the left (positive bearing error).
        return (float(np.clip(cruise - 0.5 * turn, 0.1, 1.2)),
                float(np.clip(cruise + 0.5 * turn, 0.1, 1.2)))

    def _arc_clear(self, pose, sign, remaining=math.radians(100)):
        """Is the path of the rest of an arc turn (radius ARC_RADIUS_MM) clear?"""
        phi = np.linspace(math.radians(15), min(math.radians(100), remaining + math.radians(15)), 4)
        h = pose.heading
        fx, fy = math.cos(h), math.sin(h)
        nx, ny = -fy * sign, fx * sign                    # toward the turn centre
        px = pose.x + ARC_RADIUS_MM * (np.sin(phi) * fx + (1 - np.cos(phi)) * nx)
        py = pose.y + ARC_RADIUS_MM * (np.sin(phi) * fy + (1 - np.cos(phi)) * ny)
        keep = self._obs_ids != self.target if self.target else slice(None)
        obs = self._obs_xyr[keep]
        if len(obs):
            now = np.hypot(obs[:, 0] - pose.x, obs[:, 1] - pose.y)
            d = np.hypot(px[:, None] - obs[:, 0][None, :], py[:, None] - obs[:, 1][None, :])
            if ((d < obs[:, 2][None, :] + ARC_MARGIN_MM) & (d < now[None, :])).any():
                return False
        if self.scenario.arena.walls:
            hx, hy = self.scenario.arena.half_size_mm
            lx, ly = hx - WALL_MARGIN_MM, hy - WALL_MARGIN_MM
            out_x = (np.abs(px) > lx) & (np.abs(px) > abs(pose.x))
            out_y = (np.abs(py) > ly) & (np.abs(py) > abs(pose.y))
            if (out_x | out_y).any():
                return False
        return True

    def _backing(self, tick, pose):
        """True during a three-point-turn back-up; it ends by distance or by time."""
        if tick >= self.turn_backup_until:
            return False
        origin = self.turn_backup_from
        if origin is not None and math.hypot(pose.x - origin[0],
                                              pose.y - origin[1]) >= TURN_BACKUP_MM:
            self.turn_backup_until = tick
            return False
        return True

    def _turn_command(self, tick, pose):
        """Arc when its path is clear; else back up (twice at most); turn on the spot as a last resort."""
        if self._backing(tick, pose):
            return BACK_DRIVE
        if self.turn_style == "arc":
            remaining = abs(wrap(self.turn_goal - pose.heading)) if self.turn_goal is not None \
                else math.radians(100)
            if self._arc_clear(pose, self.turn_sign, remaining):
                return TURN_LEFT if self.turn_sign > 0 else TURN_RIGHT
            if self.turn_backed < TURN_MAX_BACKUPS and self._can_back_up(pose, 2.5):
                self.turn_backed += 1
                self.turn_backup_until = tick + TURN_BACKUP_TICKS
                self.turn_backup_from = (pose.x, pose.y)
                self.turn_pending = True
                self._set("avoid", tick, "Backing up to make room for the turn")
                self._planned_manoeuvre(self.turn_backup_until)
                return BACK_DRIVE
            self.turn_style = "pivot"     # decided once per turn: no command flip-flopping
        return PIVOT_LEFT if self.turn_sign > 0 else PIVOT_RIGHT

    def _planned_manoeuvre(self, until):
        """A deliberate back-up is not 'lack of progress': restart the watchdog after it."""
        self.history.clear()
        self.locomotion_since = until

    def _can_back_up(self, pose, length=BACKUP_LENGTH_MM):
        back = wrap(pose.heading + math.pi)
        return not self._blocked(pose.x, pose.y, [back], length)[0]

    # ---------------------------------------------------------- watchdog
    def _watchdog(self, tick, pose, body):
        """Start a recovery when locomotion makes no progress (returns True if started)."""
        if (self.mode not in LOCOMOTION or tick < self.backup_until
                or tick < self.turn_backup_until):
            self.history.clear()
            self.body_contact_since = None
            return False
        self.history.append((tick, pose.x, pose.y, pose.heading))
        while self.history and tick - self.history[0][0] > STUCK_WINDOW_TICKS:
            self.history.popleft()
        blocking = sorted(t for t in body if t != self.target and t not in ("ground", "terrain"))
        if blocking:
            if self.body_contact_since is None:
                self.body_contact_since = tick
            elif tick - self.body_contact_since >= BODY_CONTACT_TICKS:
                return self._start_recovery(tick, pose, f"Body contact with {blocking[0]}")
        else:
            self.body_contact_since = None
        if self.mode == "turn" and tick - self.turn_since >= TURN_TIMEOUT_TICKS:
            return self._start_recovery(tick, pose, "Turn did not align")
        if (tick - self.locomotion_since >= STUCK_WINDOW_TICKS
                and tick - self.history[0][0] >= STUCK_WINDOW_TICKS - CONTROL_TICKS):
            _, x0, y0, h0 = self.history[0]
            if (math.hypot(pose.x - x0, pose.y - y0) < STUCK_DISP_MM
                    and abs(wrap(pose.heading - h0)) < STUCK_TURN):
                return self._start_recovery(tick, pose, "No progress")
        return False

    def _start_recovery(self, tick, pose, reason):
        self.recoveries += 1
        self.goal_recoveries += 1
        self.events.append({"tick": tick, "type": "recovery", "label": f"Recovery: {reason}",
                            "target": self.target})
        self.escape_heading = self._escape_direction(pose)
        # Repeating a manoeuvre that did not move the body cannot free it: try the next one.
        same_place = self.recover_from is not None and math.hypot(
            pose.x - self.recover_from[0], pose.y - self.recover_from[1]) < RECOVER_SAME_PLACE_MM
        self.recover_attempt = self.recover_attempt + 1 if same_place else 0
        self.recover_from = (pose.x, pose.y)
        options = self._recovery_options(pose)
        verb, self.recover_drive, duration = options[self.recover_attempt % len(options)]
        # A recovery always acts for a while: a zero-length one retried every control step.
        # Repeated attempts last longer, up to three times.
        self.recover_until = tick + round(duration * min(1 + 0.5 * self.recover_attempt, 3))
        self._set("recover", tick, f"{verb} away ({reason[0].lower() + reason[1:]})")
        self.drive = self.recover_drive
        self.turn_exit_tick = -10**9     # the next turn gets a fresh timer
        self.history.clear()
        self.body_contact_since = None
        self.turn_sign = 0
        self.turn_pending, self.turn_backup_until = False, -1
        return True

    def _recovery_options(self, pose):
        """The three recovery manoeuvres, preferred first: (verb, drive, ticks).

        Manoeuvres without clearance come last and are short; they are only reached
        when the others left the body in the same place.
        """
        left = wrap(self.escape_heading - pose.heading) > 0
        turn = ("Turning", PIVOT_LEFT if left else PIVOT_RIGHT, RECOVER_TURN_TICKS)
        back_clear = self._can_back_up(pose)
        ahead_clear = not self._blocked(pose.x, pose.y, [pose.heading], BACKUP_LENGTH_MM,
                                        margin=SQUEEZE_MARGIN_MM)[0]
        back = ("Backing", BACK_DRIVE, BACKUP_TICKS if back_clear else RECOVER_TURN_TICKS)
        ahead = ("Walking", CREEP_DRIVE, BACKUP_TICKS if ahead_clear else RECOVER_TURN_TICKS)
        return ([back] if back_clear else []) + [turn] + ([ahead] if ahead_clear else []) \
            + ([] if back_clear else [back]) + ([] if ahead_clear else [ahead])

    def _recover(self, tick, pose):
        """Back up (or turn if there is no room); afterwards head for the escape direction for a while (False when done)."""
        if tick < self.recover_until:
            self.drive = tuple(self.recover_drive)
            return True
        self.prev_choice = None
        walked_out = tuple(self.recover_drive) == CREEP_DRIVE     # keep going that way
        self.detour_heading = pose.heading if walked_out else self.escape_heading
        self.detour_until = tick + DETOUR_TICKS
        self._set("resume", tick, "Detour after recovery")
        self.locomotion_since = tick
        return False

    # -------------------------------------------------------------- step
    def update(self, tick, pose: Pose, touching: set, body=()):
        """Return (left_drive, right_drive, probe) for the next control period.

        ``touching`` are objects in contact with any fly part; ``body`` those in
        contact with a non-leg body part.
        """
        spec = self.spec
        busy = self.mode == "recover" and self._recover(tick, pose)
        if not busy and not self._watchdog(tick, pose, set(body)):
            if spec.mode == "scripted-wander":
                self._wander(tick, pose)
            elif spec.mode == "scripted-waypoints":
                self._waypoints(tick, pose)
            else:
                self._forage(tick, pose, touching)
        if self.mode in ("stop", "probe", "done"):
            self.drive = (0.0, 0.0)
        self.probe = self.mode == "probe"
        return self.drive, self.probe

    trace = None   # optional callable(dict) for debugging decisions (not used in production)

    def _navigate(self, tick, pose, desired, speed=1.0, label="walk", exclude=None,
                  length=LOOKAHEAD_MM):
        """Head for ``desired`` along a clear direction; turn in a committed sense."""
        if self.trace:
            self.trace({"tick": tick, "mode": self.mode, "desired": desired,
                        "heading": pose.heading, "turn_goal": self.turn_goal,
                        "turn_sign": self.turn_sign, "prev": self.prev_choice,
                        "detour": tick < self.detour_until})
        if self._backing(tick, pose):
            self.drive = BACK_DRIVE          # three-point turn: backing phase
            return
        if self.turn_pending:                # ... then the same turn continues
            self.turn_pending = False
            self._set("turn", tick, "Turning after backing up")
        detour = tick < self.detour_until
        if detour:
            desired, label, exclude = self.detour_heading, "resume", None
        purpose = [exclude, detour]
        if purpose != self.turn_purpose:
            # A new target (or the end of a detour) replaces the goal of a turn in progress;
            # otherwise the body first completes a turn it no longer needs.
            self.turn_purpose = purpose
            if self.mode == "turn":
                self.turn_goal, self.turn_sign, self.prev_choice = None, 0, None
        if self.mode == "turn" and self.turn_goal is not None and not self._blocked(
                pose.x, pose.y, [self.turn_goal], length, exclude)[0]:
            choice = self.turn_goal          # a turn keeps its goal while it stays clear
        else:
            if self.mode == "turn" and self.turn_goal is not None:
                self.prev_choice = self.turn_goal
            choice = self._choose_heading(pose, desired, exclude, length)
        if choice is None and detour:
            choice = desired             # hemmed in: leave along the escape direction
        if choice is None:
            self._start_recovery(tick, pose, "No clear direction")
            return
        error = wrap(choice - pose.heading)
        if self.mode == "turn":
            self.turn_goal = choice
            if self.turn_sign == 0:
                self.turn_sign = 1 if error > 0 else -1
            # Passing the goal ends the turn only when nearly aligned. A goal re-chosen on
            # the other side (large error of opposite sign) keeps the committed direction;
            # ending the turn there restarted it the other way on the next control step.
            overshot = (self.turn_sign != 0 and math.copysign(1, error) != self.turn_sign
                        and abs(error) < TURN_ENTER)
            if (abs(error) > TURN_EXIT and not overshot) or tick < self.turn_backup_until:
                self.drive = self._turn_command(tick, pose)
                return
        elif tick - self.turn_exit_tick >= TURN_GAP_TICKS and abs(error) > (
                TURN_REENTER if tick - self.turn_exit_tick < TURN_REENTER_TICKS else TURN_ENTER):
            if not (abs(error) > math.radians(160) and self.turn_sign):
                self.turn_sign = 1 if error > 0 else -1
            self.turn_goal, self.turn_backed, self.turn_backup_until = choice, 0, -1
            self.turn_style = "arc"
            self._set("turn", tick, "Turning toward new heading")
            self.drive = self._turn_command(tick, pose)
            return
        if self.turn_goal is not None:
            self.prev_choice = self.turn_goal   # continue in the direction just turned to
        self.turn_goal = None
        self.turn_sign = 0
        deviation = abs(wrap(choice - desired))
        threshold = AVOID_EXIT if self.mode == "avoid" else AVOID_ENTER
        held = self.mode == "avoid" and tick - self.mode_since < AVOID_MIN_TICKS
        if (deviation > threshold or held) and not detour:
            self._set("avoid", tick, "Steering around an obstacle")
        else:
            reason = {"walk": "Walking", "approach": f"Approaching {self.target}",
                      "resume": "Resuming locomotion"}[label]
            self._set(label, tick, reason if self.mode != "avoid" else "Path clear")
        self.drive = self._steer(error, speed * max(0.4, math.cos(error)))

    def _wander(self, tick, pose, label="walk"):
        if self.goal_heading is None or tick >= self.next_wander:
            delta = float(self.rng.choice([-1, 1]) * self.rng.uniform(math.radians(40),
                                                                       math.radians(120)))
            if self.rng.random() < 0.2:
                delta = 0.0
            self.goal_heading = wrap(pose.heading + delta)
            self.next_wander = tick + round(self.spec.wander_turn_every_s * 1e4
                                            * self.rng.uniform(0.7, 1.4))
            self.events.append({"tick": tick, "type": "plan", "label":
                                f"New wander heading {math.degrees(self.goal_heading):.0f}°"})
        self._navigate(tick, pose, self.goal_heading, label=label)

    def _waypoints(self, tick, pose):
        if self.mode == "done":
            return
        if not self.waypoints:
            self._set("done", tick, "All waypoints reached")
            return
        x, y = self.waypoints[0]
        if self.goal_deadline is None:
            self._new_goal(tick, pose, x, y)
        if math.hypot(x - pose.x, y - pose.y) < 1.0:
            self.events.append({"tick": tick, "type": "waypoint",
                                "label": f"Waypoint ({x:.1f}, {y:.1f}) reached"})
            self.waypoints.pop(0)
            self.goal_deadline = None
            if self.waypoints and self.mode != "stop":
                self._set("stop", tick, "Brief stop at waypoint")
            return
        if tick > self.goal_deadline or self.goal_recoveries > MAX_GOAL_RECOVERIES:
            self.events.append({"tick": tick, "type": "waypoint_skipped",
                                "label": f"Waypoint ({x:.1f}, {y:.1f}) skipped (unreachable)"})
            self.waypoints.pop(0)
            self.goal_deadline = None
            return
        if self.mode == "stop":
            if self._elapsed(tick) < 0.2:
                return
            self._set("resume", tick, "Resuming toward next waypoint")
        resume = self._elapsed(tick) < 0.3 and self.mode == "resume"
        self._navigate(tick, pose, math.atan2(y - pose.y, x - pose.x),
                       label="resume" if resume else "walk")

    def _abandon(self, tick, why):
        self.events.append({"tick": tick, "type": "target_abandoned", "target": self.target,
                            "label": f"Target {self.target} abandoned ({why})"})
        self.target = None
        self.goal_deadline = None

    def _forage(self, tick, pose, touching):
        spec = self.spec
        if self.mode == "done":
            return
        if self.mode == "stop":
            if self._elapsed(tick) >= spec.settle_s:
                self._set("probe", tick, f"Diagnostic foreleg probe of {self.target}",
                          target=self.target)
            return
        if self.mode == "probe":
            if self._elapsed(tick) >= spec.probe_s:
                self.visited.append(self.target)
                self.events.append({"tick": tick, "type": "interaction_end",
                                    "target": self.target,
                                    "label": f"Probe of {self.target} complete",
                                    "touched": bool(self.touched_target)})
                probed, self.target = self.target, None
                self.goal_deadline, self.prev_choice = None, None
                self.resume_heading = wrap(pose.heading + math.pi)
                can_back = self._can_back_up(pose)
                self.backup_until = tick + (PROBE_BACKUP_TICKS if can_back else 0)
                self.resume_until = self.backup_until + 4000
                self._planned_manoeuvre(self.backup_until)
                self._set("resume", tick, f"Backing away from {probed}")
                self.drive = BACK_DRIVE if can_back else (0.0, 0.0)
            elif self.target in touching:
                self.touched_target = True
            return
        if tick < self.backup_until:
            self.drive = BACK_DRIVE
            return
        if tick < self.resume_until:
            # Turn away from the probed object and walk off before the next target.
            self._navigate(tick, pose, self.resume_heading, label="resume")
            return
        if self.target is not None and self.goal_deadline is not None and (
                tick > self.goal_deadline or self.goal_recoveries > MAX_GOAL_RECOVERIES):
            self._abandon(tick, "deadline" if tick > self.goal_deadline
                          else "repeated recoveries")
        if self.target is None:
            if self.queue:
                self.target = self.queue.pop(0)
                self.touched_target = False
                obj = self.objects[self.target]
                self._new_goal(tick, pose, obj.x, obj.y)
                self.events.append({"tick": tick, "type": "target", "target": self.target,
                                    "label": f"Approach {obj.kind} {self.target}"})
            else:
                self._wander(tick, pose)
                return
        obj = self.objects[self.target]
        dx, dy = obj.x - pose.x, obj.y - pose.y
        distance = math.hypot(dx, dy) - obj.footprint
        bearing = math.atan2(dy, dx)
        facing = abs(wrap(bearing - pose.heading))
        # The motor layer ramps the drive down, so the stop is anticipated slightly.
        stop_at = spec.stop_distance_mm + 0.01 * max(pose.speed, 0.0)
        if ((distance <= stop_at and facing < math.radians(45))
                or (self.target in touching and facing < math.radians(60))):
            self.events.append({"tick": tick, "type": "interaction_start", "target": self.target,
                                "label": f"Stopped at {obj.kind} {self.target} "
                                         f"({distance:.2f} mm)"})
            self._set("stop", tick, f"Stopping at {self.target}", target=self.target)
            return
        # Slow down on the final approach so the stop is visible and precise.
        self._navigate(tick, pose, bearing,
                       speed=float(np.clip((distance - 0.4) / 2.5, 0.5, 1.0)),
                       label="approach", exclude=self.target,
                       length=min(LOOKAHEAD_MM, max(distance, 0.3) + 0.3))

    # --------------------------------------------------------- snapshots
    def snapshot(self):
        snap = {key: getattr(self, key) for key in self._DEFAULTS}
        snap.update(rng=self.rng.bit_generator.state, queue=list(self.queue),
                    waypoints=[list(p) for p in self.waypoints], events=len(self.events),
                    visited=list(self.visited), drive=list(self.drive),
                    history=[list(h) for h in self.history])
        return snap

    def restore(self, snap):
        self.rng.bit_generator.state = snap["rng"]
        self.queue = list(snap["queue"])
        self.waypoints = [tuple(p) for p in snap["waypoints"]]
        for key, default in self._DEFAULTS.items():
            setattr(self, key, snap.get(key, default))
        self.visited = list(snap["visited"])
        self.drive = tuple(snap["drive"])
        self.history = deque(tuple(h) for h in snap.get("history", []))
        del self.events[snap["events"]:]
