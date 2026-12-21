"""Scripted navigation and interaction state machine (diagnostic software).

The controller reads the *ground-truth* body pose from the physics engine and
the scenario's object list. It is a software fixture that exercises turning,
stopping, approaching, probing and resuming. It has no sensory model, no
neural substrate and makes no biological claim.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from src.studio.scenario import Scenario

MODES = ("walk", "turn", "approach", "avoid", "stop", "probe", "resume", "done")
MODE_CODE = {name: i for i, name in enumerate(MODES)}
CONTROL_TICKS = 20  # the controller updates every 2 ms of simulated time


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
        self.queue = list(self.spec.targets) if self.spec.mode == "scripted-forage" else []
        self.waypoints = [tuple(p) for p in self.spec.waypoints]
        self.mode = "walk"
        self.mode_since = 0
        self.target = None
        self.goal_heading = None
        self.next_wander = 0
        self.events = []
        self.visited = []
        self.drive = (0.0, 0.0)
        self.probe = False
        self.avoid_side = None

    # ----------------------------------------------------------- helpers
    def _set(self, mode, tick, reason, **extra):
        if mode == self.mode:
            return
        self.events.append({"tick": tick, "type": "mode", "from": self.mode, "to": mode,
                            "label": reason, **extra})
        self.mode, self.mode_since = mode, tick

    def _elapsed(self, tick):
        return (tick - self.mode_since) * 1e-4

    def _nearby(self, pose):
        """(gap_mm, outward_normal_angle) for obstacles and walls within reach."""
        reach = self.spec.avoid_distance_mm
        found = []
        for obj in self.obstacles:
            if obj.id == self.target:
                continue
            dx, dy = pose.x - obj.x, pose.y - obj.y
            gap = math.hypot(dx, dy) - obj.footprint
            if gap < reach:
                found.append((gap, math.atan2(dy, dx)))
        if self.scenario.arena.walls:
            hx, hy = self.scenario.arena.half_size_mm
            for gap, normal in ((hx - pose.x, math.pi), (hx + pose.x, 0.0),
                                (hy - pose.y, -math.pi / 2), (hy + pose.y, math.pi / 2)):
                if gap - 0.5 < reach:
                    found.append((gap - 0.5, normal))
        return found

    def _steer(self, pose, bearing_error, speed=1.0):
        cruise = self.spec.cruise_drive * speed
        turn = float(np.clip(self.spec.turn_gain * bearing_error, -1.6, 1.6))
        # A weaker left side turns the fly to the left (positive bearing error).
        return (float(np.clip(cruise - 0.5 * turn, -0.6, 1.2)),
                float(np.clip(cruise + 0.5 * turn, -0.6, 1.2)))

    # -------------------------------------------------------------- step
    def update(self, tick, pose: Pose, touching: set):
        """Return (left_drive, right_drive, probe) for the next control period."""
        spec = self.spec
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

    def _heading_drive(self, tick, pose, desired, speed=1.0, label="walk"):
        """Steer toward ``desired``; obstacles that block it are circumnavigated.

        A blocking obstacle (within reach and within 80 deg of the goal
        direction, seen from the fly) is followed tangentially on a committed
        side (the side nearer the goal) until the goal direction is clear.
        Large heading errors are handled by an in-place pivot ("turn").
        """
        reach = self.spec.avoid_distance_mm
        blockers = [(gap, normal) for gap, normal in self._nearby(pose)
                    if abs(wrap(normal + math.pi - desired)) < math.radians(80)]
        heading_goal = desired
        if blockers:
            gap, normal = min(blockers)
            if self.avoid_side is None:
                left = wrap(normal + math.pi / 2)
                self.avoid_side = 1 if abs(wrap(left - desired)) <= math.pi / 2 else -1
            # 55 deg from the outward normal when touching, ~100 deg when far.
            offset = math.radians(55 + 45 * float(np.clip(gap / reach, 0, 1)))
            heading_goal = wrap(normal + self.avoid_side * offset)
        else:
            self.avoid_side = None
        error = wrap(heading_goal - pose.heading)
        if abs(error) > math.radians(75) or (self.mode == "turn"
                                             and abs(error) > math.radians(25)):
            self._set("turn", tick, "Pivoting toward new heading")
            self.drive = (-1.0, 1.0) if error > 0 else (1.0, -1.0)
            return
        if blockers:
            self._set("avoid", tick, "Circumnavigating an obstacle")
        else:
            reason = {"walk": "Walking", "approach": f"Approaching {self.target}",
                      "resume": "Resuming locomotion"}[label]
            self._set(label, tick, reason if self.mode != "avoid" else "Path clear")
        self.drive = self._steer(pose, error, speed)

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
        self._heading_drive(tick, pose, self.goal_heading, label=label)

    def _waypoints(self, tick, pose):
        if self.mode == "done":
            return
        if not self.waypoints:
            self._set("done", tick, "All waypoints reached")
            return
        x, y = self.waypoints[0]
        if math.hypot(x - pose.x, y - pose.y) < 1.0:
            self.events.append({"tick": tick, "type": "waypoint",
                                "label": f"Waypoint ({x:.1f}, {y:.1f}) reached"})
            self.waypoints.pop(0)
            if self.waypoints and self.mode != "stop":
                self._set("stop", tick, "Brief stop at waypoint")
            return
        if self.mode == "stop":
            if self._elapsed(tick) < 0.2:
                return
            self._set("resume", tick, "Resuming toward next waypoint")
        resume = self._elapsed(tick) < 0.3 and self.mode == "resume"
        self._heading_drive(tick, pose, math.atan2(y - pose.y, x - pose.x),
                            label="resume" if resume else "walk")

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
                self.target = None
                self._set("resume", tick, "Resuming exploration")
                self.resume_heading = wrap(pose.heading + math.radians(180))
                self.resume_until = tick + 4000
            elif self.target in touching:
                self.touched_target = True
            return
        if tick < getattr(self, "resume_until", -1):
            # Turn away from the probed object and walk off before the next target.
            self._heading_drive(tick, pose, self.resume_heading, label="resume")
            return
        if self.target is None:
            if self.queue:
                self.target = self.queue.pop(0)
                self.touched_target = False
                obj = self.objects[self.target]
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
        if ((distance <= spec.stop_distance_mm and facing < math.radians(45))
                or (self.target in touching and facing < math.radians(60))):
            self.events.append({"tick": tick, "type": "interaction_start", "target": self.target,
                                "label": f"Stopped at {obj.kind} {self.target} "
                                         f"({distance:.2f} mm)"})
            self._set("stop", tick, f"Stopping at {self.target}", target=self.target)
            return
        # Slow down on the final approach so the stop is visible and precise.
        self._heading_drive(tick, pose, bearing,
                            speed=float(np.clip((distance - 0.4) / 2.5, 0.5, 1.0)),
                            label="approach")

    # --------------------------------------------------------- snapshots
    def snapshot(self):
        return {"rng": self.rng.bit_generator.state, "queue": list(self.queue),
                "waypoints": [list(p) for p in self.waypoints], "mode": self.mode,
                "mode_since": self.mode_since, "target": self.target,
                "goal_heading": self.goal_heading, "next_wander": self.next_wander,
                "events": len(self.events), "visited": list(self.visited),
                "drive": list(self.drive), "probe": self.probe,
                "touched_target": getattr(self, "touched_target", False),
                "resume_heading": getattr(self, "resume_heading", None),
                "resume_until": getattr(self, "resume_until", -1),
                "avoid_side": self.avoid_side}

    def restore(self, snap):
        self.rng.bit_generator.state = snap["rng"]
        self.queue = list(snap["queue"])
        self.waypoints = [tuple(p) for p in snap["waypoints"]]
        for key in ("mode", "mode_since", "target", "goal_heading", "next_wander",
                    "probe", "touched_target", "resume_heading", "resume_until", "avoid_side"):
            setattr(self, key, snap[key])
        self.visited = list(snap["visited"])
        self.drive = tuple(snap["drive"])
        del self.events[snap["events"]:]
