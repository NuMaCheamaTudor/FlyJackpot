"""Reusable, validated and reproducible scenario configurations.

A scenario file is plain JSON. Loading it validates every field and resolves
any seeded random layout into explicit object coordinates, so the resolved
layout (and its hash) is what an episode records.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np

SCHEMA = "flyjackpot-studio-scenario-v1"
ROOT = Path(__file__).resolve().parents[2]
SCENARIO_DIR = ROOT / "configs/studio/scenarios"

OBJECT_KINDS = {
    # kind: (collides with the fly, can be an interaction target)
    "pillar": (True, False),   # vertical cylinder obstacle
    "block": (True, False),    # box obstacle
    "bead": (True, True),      # small sphere resting on the floor
    "post": (True, True),      # short cylinder the fly can probe
    "patch": (False, True),    # flat, visual-only floor marker
}
TERRAINS = ("flat", "ridges", "pebbles")
CONTROLLER_MODES = {
    "scripted-wander": "Scripted wander (diagnostic, not neural)",
    "scripted-waypoints": "Scripted waypoint navigation (diagnostic, not neural)",
    "scripted-forage": "Scripted approach-and-probe state machine (diagnostic, not neural)",
    "recorded-c0": "Recorded Phase 3.1 playback: scripted CPG + full C0 (recorded)",
}
LIMITS = {"half_size_mm": (6.0, 60.0), "duration_s": (0.05, 30.0), "seed": (0, 2**31 - 1),
          "objects": 40}


class ScenarioError(ValueError):
    """A scenario configuration is invalid; the message names the field."""


def _finite(value, name, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ScenarioError(f"{name} must be a finite number")
    if (low is not None and value < low) or (high is not None and value > high):
        raise ScenarioError(f"{name} must lie in [{low}, {high}], got {value}")
    return float(value)


@dataclass(frozen=True)
class ObjectSpec:
    id: str
    kind: str
    x: float
    y: float
    size: float = 0.5          # radius (pillar/bead/post/patch) or half-width (block)
    height: float = 1.0        # half-height for pillar/block/post; ignored for bead/patch
    yaw_deg: float = 0.0
    label: str = ""

    @property
    def collides(self):
        return OBJECT_KINDS[self.kind][0]

    @property
    def interactive(self):
        return OBJECT_KINDS[self.kind][1]

    @property
    def footprint(self):
        """Radius of a circle containing the object's footprint (mm)."""
        return self.size * (math.sqrt(2) if self.kind == "block" else 1.0)

    def validate(self, half):
        if not self.id or not all(c.isalnum() or c in "-_" for c in self.id):
            raise ScenarioError(f"object id {self.id!r} must be alphanumeric/-/_")
        if self.kind not in OBJECT_KINDS:
            raise ScenarioError(f"object {self.id}: unknown kind {self.kind!r}; "
                                f"use one of {sorted(OBJECT_KINDS)}")
        _finite(self.size, f"object {self.id}.size", 0.05, 8.0)
        _finite(self.height, f"object {self.id}.height", 0.05, 8.0)
        _finite(self.yaw_deg, f"object {self.id}.yaw_deg", -360, 360)
        for axis, value, limit in (("x", self.x, half[0]), ("y", self.y, half[1])):
            _finite(value, f"object {self.id}.{axis}")
            if abs(value) + self.footprint > limit:
                raise ScenarioError(f"object {self.id} lies outside the arena on {axis}")


@dataclass(frozen=True)
class ArenaSpec:
    half_size_mm: tuple = (20.0, 20.0)
    walls: bool = True
    wall_height_mm: float = 1.2
    terrain: str = "flat"
    floor_rgb: tuple = (0.30, 0.34, 0.35)
    floor_rgb2: tuple = (0.37, 0.41, 0.41)

    def validate(self):
        if len(self.half_size_mm) != 2:
            raise ScenarioError("arena.half_size_mm needs two values")
        for v in self.half_size_mm:
            _finite(v, "arena.half_size_mm", *LIMITS["half_size_mm"])
        _finite(self.wall_height_mm, "arena.wall_height_mm", 0.2, 5)
        if self.terrain not in TERRAINS:
            raise ScenarioError(f"arena.terrain must be one of {TERRAINS}")
        for name in ("floor_rgb", "floor_rgb2"):
            rgb = getattr(self, name)
            if len(rgb) != 3:
                raise ScenarioError(f"arena.{name} needs three values")
            for v in rgb:
                _finite(v, f"arena.{name}", 0, 1)


@dataclass(frozen=True)
class StartSpec:
    x: float = 0.0
    y: float = 0.0
    heading_deg: float = 0.0

    def validate(self, half):
        _finite(self.x, "start.x", -half[0] + 2.5, half[0] - 2.5)
        _finite(self.y, "start.y", -half[1] + 2.5, half[1] - 2.5)
        _finite(self.heading_deg, "start.heading_deg", -360, 360)


@dataclass(frozen=True)
class RandomLayout:
    """Seeded generator for randomized arena layouts."""
    obstacles: int = 0
    targets: int = 0
    min_gap_mm: float = 1.5
    keep_clear_mm: float = 4.0     # around the start position

    def validate(self):
        if not (0 <= self.obstacles <= 20 and 0 <= self.targets <= 10):
            raise ScenarioError("random_layout supports up to 20 obstacles and 10 targets")
        _finite(self.min_gap_mm, "random_layout.min_gap_mm", 0, 10)
        _finite(self.keep_clear_mm, "random_layout.keep_clear_mm", 0, 20)


@dataclass(frozen=True)
class ControllerSpec:
    mode: str = "scripted-wander"
    cruise_drive: float = 1.0
    turn_gain: float = 1.4
    stop_distance_mm: float = 1.0
    probe_s: float = 0.6
    settle_s: float = 0.12
    wander_turn_every_s: float = 0.6
    avoid_distance_mm: float = 2.6
    targets: tuple = ()          # object ids, visited in order (forage / waypoints)
    waypoints: tuple = ()        # ((x, y), ...) for scripted-waypoints

    def validate(self, object_ids):
        if self.mode not in CONTROLLER_MODES:
            raise ScenarioError(f"controller.mode must be one of {sorted(CONTROLLER_MODES)}")
        _finite(self.cruise_drive, "controller.cruise_drive", 0.2, 1.2)
        _finite(self.turn_gain, "controller.turn_gain", 0, 5)
        _finite(self.stop_distance_mm, "controller.stop_distance_mm", 0.2, 6)
        _finite(self.probe_s, "controller.probe_s", 0.05, 5)
        _finite(self.settle_s, "controller.settle_s", 0.0, 2)
        _finite(self.wander_turn_every_s, "controller.wander_turn_every_s", 0.1, 10)
        _finite(self.avoid_distance_mm, "controller.avoid_distance_mm", 0.5, 10)
        for target in self.targets:
            if target not in object_ids:
                raise ScenarioError(f"controller target {target!r} is not an object id")
        for i, point in enumerate(self.waypoints):
            if len(point) != 2:
                raise ScenarioError(f"controller.waypoints[{i}] needs (x, y)")
            for v in point:
                _finite(v, f"controller.waypoints[{i}]")

    @property
    def label(self):
        return CONTROLLER_MODES[self.mode]


@dataclass(frozen=True)
class Scenario:
    id: str
    name: str
    description: str
    expected_behavior: str
    seed: int = 0
    duration_s: float = 3.0
    arena: ArenaSpec = field(default_factory=ArenaSpec)
    start: StartSpec = field(default_factory=StartSpec)
    objects: tuple = ()
    controller: ControllerSpec = field(default_factory=ControllerSpec)
    random_layout: RandomLayout | None = None
    validation: tuple = ()       # automated checks, see src.studio.validate
    recording: str | None = None  # recorded-c0 only: repository-relative .npz
    frame_ticks: int = 100        # recorded frame interval (0.1 ms ticks)
    accent: str = "#6ddcbd"       # interface colour so scenarios look distinct

    # ------------------------------------------------------------------ io
    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ScenarioError("scenario must be a JSON object")
        if data.get("schema", SCHEMA) != SCHEMA:
            raise ScenarioError(f"unsupported scenario schema {data.get('schema')!r}")
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - known - {"schema"}
        if unknown:
            raise ScenarioError(f"unknown scenario fields: {sorted(unknown)}")
        for section in ("arena", "start", "controller", "random_layout"):
            if data.get(section) is not None and not isinstance(data[section], dict):
                raise ScenarioError(f"scenario field {section!r} must be an object")
        if not isinstance(data.get("objects", []), list) or not all(
                isinstance(o, dict) for o in data.get("objects", [])):
            raise ScenarioError("scenario field 'objects' must be a list of objects")
        try:
            values = {k: v for k, v in data.items() if k in known}
            arena = data.get("arena", {})
            values["arena"] = ArenaSpec(**{k: tuple(v) if isinstance(v, list) else v
                                           for k, v in arena.items()})
            values["start"] = StartSpec(**data.get("start", {}))
            values["objects"] = tuple(ObjectSpec(**o) for o in data.get("objects", []))
            ctrl = dict(data.get("controller", {}))
            ctrl["targets"] = tuple(ctrl.get("targets", ()))
            ctrl["waypoints"] = tuple(tuple(p) for p in ctrl.get("waypoints", ()))
            values["controller"] = ControllerSpec(**ctrl)
            if data.get("random_layout") is not None:
                values["random_layout"] = RandomLayout(**data["random_layout"])
            values["validation"] = tuple(data.get("validation", ()))
            scenario = cls(**values)
            scenario.validate()
        except ScenarioError:
            raise
        except (TypeError, ValueError, AttributeError) as exc:
            raise ScenarioError(f"malformed scenario: {exc}") from None
        return scenario

    def to_dict(self):
        data = asdict(self)
        data["schema"] = SCHEMA
        return json.loads(json.dumps(data))  # tuples -> lists, deep copy

    # ---------------------------------------------------------- validation
    def validate(self):
        if not self.id or not all(c.isalnum() or c in "-_" for c in self.id):
            raise ScenarioError("id must be alphanumeric with - or _")
        if not self.name.strip():
            raise ScenarioError("name must not be empty")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not (
                LIMITS["seed"][0] <= self.seed <= LIMITS["seed"][1]):
            raise ScenarioError("seed must be an integer in [0, 2^31-1]")
        _finite(self.duration_s, "duration_s", *LIMITS["duration_s"])
        if abs(round(self.duration_s * 1e4) - self.duration_s * 1e4) > 1e-6:
            raise ScenarioError("duration_s must be a whole number of 0.1 ms ticks")
        if not isinstance(self.frame_ticks, int) or not 20 <= self.frame_ticks <= 1000:
            raise ScenarioError("frame_ticks must be an integer in [20, 1000]")
        self.arena.validate()
        half = self.arena.half_size_mm
        self.start.validate(half)
        if len(self.objects) > LIMITS["objects"]:
            raise ScenarioError(f"at most {LIMITS['objects']} objects are supported")
        ids = [o.id for o in self.objects]
        if len(set(ids)) != len(ids):
            raise ScenarioError("object ids must be unique")
        for obj in self.objects:
            obj.validate(half)
            if obj.collides and math.hypot(obj.x - self.start.x, obj.y - self.start.y) < (
                    obj.footprint + 2.0):
                raise ScenarioError(f"object {obj.id} overlaps the fly's start position")
        if self.random_layout:
            self.random_layout.validate()
        self.controller.validate(set(ids) | self._random_ids())
        if self.controller.mode == "recorded-c0":
            if not self.recording:
                raise ScenarioError("recorded-c0 scenarios need a recording path")
        elif self.recording:
            raise ScenarioError("only recorded-c0 scenarios take a recording")
        from src.studio.validate import CHECKS
        for check in self.validation:
            if not isinstance(check, dict) or check.get("check") not in CHECKS:
                raise ScenarioError(f"unknown validation check {check!r}")
        return self

    def _random_ids(self):
        if not self.random_layout:
            return set()
        return {f"target{i}" for i in range(self.random_layout.targets)}

    # ------------------------------------------------------------ layouts
    @property
    def ticks(self):
        return round(self.duration_s * 1e4)

    def with_overrides(self, seed=None, duration_s=None, objects=None, start=None, targets=None):
        """A new validated scenario with interface edits applied."""
        try:
            changes = {}
            if seed is not None:
                changes["seed"] = seed
            if duration_s is not None:
                changes["duration_s"] = duration_s
            if objects is not None:
                changes["objects"] = tuple(o if isinstance(o, ObjectSpec) else ObjectSpec(**o)
                                           for o in objects)
                kept = {o.id for o in changes["objects"]}
                ctrl = self.controller
                wanted = ctrl.targets if targets is None else tuple(targets)
                changes["controller"] = replace(ctrl, targets=tuple(t for t in wanted if t in kept))
                changes["random_layout"] = None
            elif targets is not None:
                changes["controller"] = replace(self.controller, targets=tuple(targets))
            if start is not None:
                changes["start"] = start if isinstance(start, StartSpec) else StartSpec(**start)
            return replace(self, **changes).validate()
        except ScenarioError:
            raise
        except (TypeError, ValueError, AttributeError) as exc:
            raise ScenarioError(f"malformed override: {exc}") from None

    def resolve(self):
        """Expand a seeded random layout into explicit objects (deterministic)."""
        if not self.random_layout:
            return self
        spec = self.random_layout
        rng = np.random.default_rng(self.seed)
        hx, hy = self.arena.half_size_mm
        placed = list(self.objects)
        new = []

        def free(x, y, r):
            if math.hypot(x - self.start.x, y - self.start.y) < r + spec.keep_clear_mm:
                return False
            return all(math.hypot(x - o.x, y - o.y) >= r + o.footprint + spec.min_gap_mm
                       for o in placed)

        def draw(kind, idx, size, height):
            for _ in range(500):
                x = float(rng.uniform(-hx + size + 1.5, hx - size - 1.5))
                y = float(rng.uniform(-hy + size + 1.5, hy - size - 1.5))
                if free(x, y, size * (math.sqrt(2) if kind == "block" else 1)):
                    obj = ObjectSpec(id=idx, kind=kind, x=round(x, 3), y=round(y, 3),
                                     size=size, height=height,
                                     yaw_deg=round(float(rng.uniform(0, 90)), 1))
                    placed.append(obj)
                    new.append(obj)
                    return
            raise ScenarioError("random layout could not place all objects; reduce counts")

        for i in range(spec.obstacles):
            kind = "pillar" if rng.random() < 0.5 else "block"
            size = round(float(rng.uniform(0.5, 1.1)), 3)
            draw(kind, f"obstacle{i}", size, round(float(rng.uniform(0.5, 1.2)), 3))
        for i in range(spec.targets):
            kind = ("bead", "post")[i % 2]
            draw(kind, f"target{i}", 0.45 if kind == "bead" else 0.4, 0.25)
        ctrl = self.controller
        targets = ctrl.targets or tuple(o.id for o in new if o.interactive)
        return replace(self, objects=tuple(placed), random_layout=None,
                       controller=replace(ctrl, targets=targets)).validate()

    def layout_hash(self):
        resolved = self.resolve().to_dict()
        payload = json.dumps({k: resolved[k] for k in ("arena", "start", "objects", "seed",
                                                        "controller", "duration_s")},
                             sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()


def load_scenario(path):
    path = Path(path)
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ScenarioError(f"{path.name}: invalid JSON ({exc})") from None
    return Scenario.from_dict(data)


def list_scenarios(directory=SCENARIO_DIR):
    scenarios = [load_scenario(path) for path in sorted(Path(directory).glob("*.json"))]
    ids = [s.id for s in scenarios]
    if len(set(ids)) != len(ids):
        raise ScenarioError("duplicate scenario ids in the scenario directory")
    return scenarios
