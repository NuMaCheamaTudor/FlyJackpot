"""Configurable studio arena: floor, walls, terrain variations and objects.

Object geometry is static MuJoCo geometry. Collidable objects receive explicit
contact pairs with the fly's legs *and* body segments (so collisions with
obstacles are physical and visible); terrain receives pairs with legs only.
Interaction zones and floor patches are visual sites and never collide.
"""
from __future__ import annotations

import math

import numpy as np
from flygym import Fly
from flygym import preprogrammed
from flygym.arena import FlatTerrain

from src.studio.scenario import Scenario

KIND_RGBA = {
    "pillar": (0.55, 0.58, 0.66, 1.0),
    "block": (0.62, 0.52, 0.44, 1.0),
    "bead": (0.95, 0.62, 0.20, 1.0),
    "post": (0.36, 0.72, 0.88, 1.0),
    "patch": (0.93, 0.80, 0.25, 0.85),
}
WALL_RGBA = (0.20, 0.25, 0.27, 1.0)
ZONE_RGBA = (0.43, 0.86, 0.74, 0.22)
BODY_SEGMENTS = ["Thorax", "Head", "A1A2", "A3", "A4", "A5", "A6"]


def object_prefix(obj_id):
    return f"obj_{obj_id}"


class StudioArena(FlatTerrain):
    """A FlatTerrain extended with walls, terrain and scenario objects."""

    def __init__(self, scenario: Scenario):
        hx, hy = scenario.arena.half_size_mm
        super().__init__(size=(hx + 4, hy + 4))
        self.scenario = scenario
        texture = self.root_element.asset.find_all("texture")[0]
        texture.rgb1 = scenario.arena.floor_rgb
        texture.rgb2 = scenario.arena.floor_rgb2
        grid = self.root_element.asset.find("material", "grid")
        grid.texrepeat = (max(4, round(hx)), max(4, round(hy)))
        grid.reflectance = 0.0
        # Gradient sky: purely visual, no effect on physics.
        self.root_element.asset.add("texture", type="skybox", builtin="gradient",
                                    rgb1=(0.20, 0.25, 0.29), rgb2=(0.04, 0.05, 0.06),
                                    width=256, height=256)
        world = self.root_element.worldbody
        self.object_geoms = {}   # geom name -> object id
        self.obstacle_geoms = []  # names of geoms that should collide with the body
        if scenario.arena.walls:
            # Collision uses inward-facing planes (cheap, exact); the visible
            # wall is a separate non-colliding box.
            t, h = 0.25, scenario.arena.wall_height_mm
            for name, pos, euler, vis_pos, vis_size in (
                    ("wall_n", (0, hy, 0), (math.pi / 2, 0, 0), (0, hy + t, h), (hx + 2 * t, t, h)),
                    ("wall_s", (0, -hy, 0), (-math.pi / 2, 0, 0), (0, -hy - t, h), (hx + 2 * t, t, h)),
                    ("wall_e", (hx, 0, 0), (0, -math.pi / 2, 0), (hx + t, 0, h), (t, hy, h)),
                    ("wall_w", (-hx, 0, 0), (0, math.pi / 2, 0), (-hx - t, 0, h), (t, hy, h))):
                world.add("geom", name=name, type="plane", pos=pos, euler=euler,
                          size=(1, 1, 0.1), rgba=(0, 0, 0, 0))
                world.add("geom", name=f"wallvis_{name}", type="box", pos=vis_pos,
                          size=vis_size, rgba=WALL_RGBA, contype=0, conaffinity=0)
                self.obstacle_geoms.append(name)
        self._add_terrain(scenario)
        for obj in scenario.objects:
            self._add_object(world, obj)

    def _add_terrain(self, scenario):
        world = self.root_element.worldbody
        hx, hy = scenario.arena.half_size_mm
        rng = np.random.default_rng(scenario.seed + 7919)
        sx, sy = scenario.start.x, scenario.start.y
        if scenario.arena.terrain == "ridges":
            # Low transverse ridges (0.06 mm high) the gait can step over.
            for i, x in enumerate(np.arange(-hx + 3, hx - 2, 3.2)):
                if abs(x - sx) < 2.0:
                    continue
                world.add("geom", name=f"terrain_ridge{i}", type="box",
                          pos=(float(x), 0, 0.0), size=(0.18, hy - 0.5, 0.06),
                          rgba=(0.42, 0.46, 0.45, 1))
        elif scenario.arena.terrain == "pebbles":
            for i in range(28):
                x = float(rng.uniform(-hx + 1, hx - 1))
                y = float(rng.uniform(-hy + 1, hy - 1))
                if math.hypot(x - sx, y - sy) < 3.0:
                    continue
                r = float(rng.uniform(0.12, 0.22))
                world.add("geom", name=f"terrain_pebble{i}", type="sphere",
                          pos=(x, y, -r * 0.45), size=(r,), rgba=(0.47, 0.44, 0.40, 1))

    def _add_object(self, world, obj):
        name = object_prefix(obj.id)
        rgba = KIND_RGBA[obj.kind]
        yaw = math.radians(obj.yaw_deg)
        if obj.kind == "pillar":
            geom = dict(type="cylinder", pos=(obj.x, obj.y, obj.height),
                        size=(obj.size, obj.height))
        elif obj.kind == "block":
            geom = dict(type="box", pos=(obj.x, obj.y, obj.height),
                        size=(obj.size, obj.size, obj.height), euler=(0, 0, yaw))
        elif obj.kind == "bead":
            geom = dict(type="sphere", pos=(obj.x, obj.y, obj.size), size=(obj.size,))
        elif obj.kind == "post":
            geom = dict(type="cylinder", pos=(obj.x, obj.y, obj.height),
                        size=(obj.size, obj.height))
        else:  # patch: visual-only disc
            world.add("site", name=name, type="cylinder", pos=(obj.x, obj.y, 0.012),
                      size=(obj.size, 0.008), rgba=rgba)
            geom = None
        if geom is not None:
            world.add("geom", name=name, rgba=rgba, **geom)
            self.object_geoms[name] = obj.id
            self.obstacle_geoms.append(name)
        if obj.interactive:
            world.add("site", name=f"zone_{obj.id}", type="cylinder",
                      pos=(obj.x, obj.y, 0.006), size=(obj.footprint + 0.9, 0.004),
                      rgba=ZONE_RGBA)

    @property
    def odor_dimensions(self):
        return 1

    def get_olfaction(self, sensor_pos):
        return np.zeros((1, len(sensor_pos)))


class StudioFly(Fly):
    """FlyGym fly whose body (not only legs) collides with obstacles."""

    def init_floor_contacts(self, arena):
        legs = preprogrammed.get_collision_geometries("legs")
        body = legs + [g for g in BODY_SEGMENTS
                       if self.model.find("geom", g) is not None]
        obstacles = set(getattr(arena, "obstacle_geoms", ()))
        friction = np.repeat(np.mean([self.friction, arena.friction], axis=0), (2, 1, 2))
        self._floor_contacts = {}
        ground_id = 0
        for geom in arena.root_element.find_all("geom"):
            # Same exclusions as Fly.init_floor_contacts: skip the fly itself.
            if geom.dclass is not None and geom.dclass.dclass == "nmf":
                continue
            if geom.name is not None and ("cam" in geom.name or "sensor" in geom.name
                                          or geom.name.startswith("wallvis_")):
                continue
            if geom.name is None:
                geom.name = f"groundblock_{ground_id}"
                ground_id += 1
            parts = body if geom.name in obstacles else legs
            for part in parts:
                pair = arena.root_element.contact.add(
                    "pair", name=f"{geom.name}_{self.name}_{part}",
                    geom1=f"{self.name}/{part}", geom2=geom.name,
                    solref=self.contact_solref, solimp=self.contact_solimp, margin=0.0,
                    friction=friction)
                self._floor_contacts[f"{geom.name}_{part}"] = pair


def make_fly(scenario: Scenario):
    return StudioFly(enable_adhesion=True, init_pose="stretch", control="position",
                     spawn_pos=(scenario.start.x, scenario.start.y, 0.5),
                     spawn_orientation=(0, 0, math.radians(scenario.start.heading_deg)))
