"""Research Studio: scenario loading, configuration validation, overrides and
seeded random layouts. Pure Python (no physics) except the arena-geometry
checks, which only build the MJCF model."""
from __future__ import annotations

import copy
import json
import math

import pytest

from src.studio.scenario import (CONTROLLER_MODES, LIMITS, OBJECT_KINDS, SCENARIO_DIR,
                                 ObjectSpec, Scenario, ScenarioError, StartSpec,
                                 list_scenarios, load_scenario)
from src.studio.validate import CHECKS

SHIPPED = sorted(SCENARIO_DIR.glob("*.json"))


def base_dict(**changes):
    """A small, valid forage scenario used as the starting point for edits."""
    data = {
        "schema": "flyjackpot-studio-scenario-v1",
        "id": "unit-base", "name": "Unit base", "description": "test",
        "expected_behavior": "test", "seed": 7, "duration_s": 0.1,
        "arena": {"half_size_mm": [10, 10], "walls": True, "terrain": "flat"},
        "start": {"x": 0, "y": 0, "heading_deg": 0},
        "objects": [
            {"id": "bead", "kind": "bead", "x": 4, "y": 0, "size": 0.45},
            {"id": "pillar", "kind": "pillar", "x": -5, "y": 5, "size": 0.8, "height": 1.0},
            {"id": "patch", "kind": "patch", "x": 5, "y": -5, "size": 1.0},
        ],
        "controller": {"mode": "scripted-forage", "targets": ["bead"]},
        "validation": [{"check": "no_flip"}],
    }
    data.update(changes)
    return data


def edited(path, value):
    """base_dict() with one nested key ("a.b.c" or "objects.0.x") replaced."""
    data = base_dict()
    node = data
    keys = path.split(".")
    for key in keys[:-1]:
        node = node[int(key)] if isinstance(node, list) else node[key]
    last = keys[-1]
    if isinstance(node, list):
        node[int(last)] = value
    else:
        node[last] = value
    return data


# ----------------------------------------------------------------- loading
def test_shipped_scenarios_exist():
    assert len(SHIPPED) >= 7


@pytest.mark.parametrize("path", SHIPPED, ids=lambda p: p.stem)
def test_shipped_scenario_loads_validates_and_resolves(path):
    scenario = load_scenario(path)
    assert scenario.validate() is scenario
    resolved = scenario.resolve()
    assert resolved.random_layout is None
    assert resolved.controller.mode in CONTROLLER_MODES
    assert resolved.ticks == round(scenario.duration_s * 1e4)
    for check in scenario.validation:
        assert check["check"] in CHECKS
    ids = {o.id for o in resolved.objects}
    assert set(resolved.controller.targets) <= ids
    # The resolved layout is itself a valid, stable scenario.
    assert resolved.resolve() == resolved
    assert len(scenario.layout_hash()) == 64
    assert scenario.layout_hash() == resolved.layout_hash()


def test_list_scenarios_unique_ids_and_roundtrip():
    scenarios = list_scenarios()
    ids = [s.id for s in scenarios]
    assert len(ids) == len(set(ids)) == len(SHIPPED)
    for scenario in scenarios:
        again = Scenario.from_dict(scenario.to_dict())
        assert again == scenario
        assert again.layout_hash() == scenario.layout_hash()
        # to_dict is JSON-serializable.
        json.dumps(scenario.to_dict(), allow_nan=False)


def test_list_scenarios_rejects_duplicate_ids(tmp_path):
    for name in ("a.json", "b.json"):
        (tmp_path / name).write_text(json.dumps(base_dict()))
    with pytest.raises(ScenarioError, match="duplicate"):
        list_scenarios(tmp_path)


def test_load_scenario_invalid_json(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{not json")
    with pytest.raises(ScenarioError, match="invalid JSON"):
        load_scenario(path)


def test_recorded_scenario_needs_recording():
    data = json.loads((SCENARIO_DIR / "07-recorded-c0.json").read_text())
    assert Scenario.from_dict(data).recording
    data.pop("recording")
    with pytest.raises(ScenarioError, match="recording"):
        Scenario.from_dict(data)
    with pytest.raises(ScenarioError, match="only recorded-c0"):
        Scenario.from_dict(base_dict(recording="results/phase31/integrated20.npz"))


# -------------------------------------------------------------- validation
INVALID = [
    # (description, scenario dict, expected message fragment)
    ("not a dict", [1, 2], "JSON object"),
    ("schema", base_dict(schema="other-v9"), "schema"),
    ("unknown field", base_dict(colour="red"), "unknown scenario fields"),
    ("unknown object field", edited("objects.0", {"id": "b", "kind": "bead", "x": 4, "y": 0,
                                                  "mass": 3}), "malformed"),
    ("unknown kind", edited("objects.0.kind", "cube"), "unknown kind"),
    ("bad object id", edited("objects.0.id", "has space"), "alphanumeric"),
    ("empty object id", edited("objects.0.id", ""), "alphanumeric"),
    ("duplicate ids", edited("objects.1.id", "bead"), "unique"),
    ("object outside x", edited("objects.0.x", 9.8), "outside the arena on x"),
    ("object outside y", edited("objects.2.y", -9.5), "outside the arena on y"),
    ("object size too big", edited("objects.0.size", 9.0), "size"),
    ("object size too small", edited("objects.0.size", 0.0), "size"),
    ("object nan", edited("objects.0.x", float("nan")), "finite"),
    ("object x string", edited("objects.0.x", "4"), "finite"),
    ("yaw out of range", edited("objects.1.yaw_deg", 400), "yaw_deg"),
    ("overlapping start", edited("objects.1", {"id": "p", "kind": "pillar", "x": 1.5, "y": 0,
                                               "size": 0.5}), "overlaps the fly's start"),
    ("bad target", edited("controller.targets", ["ghost"]), "not an object id"),
    ("bad mode", edited("controller.mode", "neural"), "controller.mode"),
    ("cruise out of range", edited("controller.cruise_drive", 3.0), "cruise_drive"),
    ("probe_s out of range", edited("controller.probe_s", 0.0), "probe_s"),
    ("bad waypoint", edited("controller.waypoints", [[1, 2, 3]]), "waypoints"),
    ("unknown controller field", edited("controller.speed", 1), "malformed"),
    ("duration not whole ticks", base_dict(duration_s=0.12345), "whole number"),
    ("duration too short", base_dict(duration_s=0.01), "duration_s"),
    ("duration too long", base_dict(duration_s=31.0), "duration_s"),
    ("duration bool", base_dict(duration_s=True), "duration_s"),
    ("duration inf", base_dict(duration_s=float("inf")), "duration_s"),
    ("seed bool", base_dict(seed=True), "seed"),
    ("seed float", base_dict(seed=1.0), "seed"),
    ("seed string", base_dict(seed="3"), "seed"),
    ("seed negative", base_dict(seed=-1), "seed"),
    ("seed too large", base_dict(seed=2**31), "seed"),
    ("frame_ticks", base_dict(frame_ticks=5), "frame_ticks"),
    ("frame_ticks float", base_dict(frame_ticks=100.0), "frame_ticks"),
    ("bad id", base_dict(id="has/slash"), "id must be"),
    ("empty name", base_dict(name="   "), "name"),
    ("arena too small", edited("arena.half_size_mm", [3, 10]), "half_size_mm"),
    ("arena one value", edited("arena.half_size_mm", [10]), "two values"),
    ("bad terrain", edited("arena.terrain", "lava"), "terrain"),
    ("floor rgb range", edited("arena.floor_rgb", [0.2, 0.2, 2.0]), "floor_rgb"),
    ("floor rgb len", edited("arena.floor_rgb", [0.2, 0.2]), "three values"),
    ("start near wall", edited("start.x", 9.0), "start.x"),
    ("start heading", edited("start.heading_deg", 720), "heading_deg"),
    ("unknown check", base_dict(validation=[{"check": "telepathy"}]), "validation check"),
    ("check not dict", base_dict(validation=["no_flip"]), "validation check"),
    ("too many objects", base_dict(objects=[
        {"id": f"p{i}", "kind": "patch", "x": -8 + (i % 8) * 2.2, "y": -8 + (i // 8) * 2.0,
         "size": 0.2} for i in range(LIMITS["objects"] + 1)],
        controller={"mode": "scripted-wander"}), "at most"),
    ("random layout too many", base_dict(random_layout={"obstacles": 25}), "random_layout"),
    ("random layout unknown field", base_dict(random_layout={"rocks": 2}), "malformed"),
]


@pytest.mark.parametrize("label,data,fragment", INVALID, ids=[c[0] for c in INVALID])
def test_invalid_configuration_rejected(label, data, fragment):
    with pytest.raises(ScenarioError) as info:
        Scenario.from_dict(copy.deepcopy(data))
    assert fragment.lower() in str(info.value).lower(), str(info.value)


@pytest.mark.parametrize("path", ["arena", "controller", "name", "id"])
def test_wrongly_typed_sections_raise_scenario_error(path):
    value = {"arena": [10, 10], "controller": "scripted-wander", "name": 5, "id": 5}[path]
    with pytest.raises(ScenarioError):
        Scenario.from_dict(base_dict(**{path: value}))


def test_valid_edge_values_accepted():
    data = base_dict(seed=LIMITS["seed"][1], duration_s=LIMITS["duration_s"][0],
                     frame_ticks=20)
    scenario = Scenario.from_dict(data)
    assert scenario.ticks == 500
    # Non-colliding patches may sit under the start position.
    data = edited("objects.2", {"id": "patch", "kind": "patch", "x": 0, "y": 0, "size": 1.0})
    Scenario.from_dict(data)


def test_object_kinds_properties():
    assert ObjectSpec("a", "patch", 0, 0).collides is False
    assert ObjectSpec("a", "pillar", 0, 0).interactive is False
    for kind, (collides, interactive) in OBJECT_KINDS.items():
        spec = ObjectSpec("a", kind, 0, 0, size=1.0)
        assert (spec.collides, spec.interactive) == (collides, interactive)
    assert ObjectSpec("a", "block", 0, 0, size=1.0).footprint == pytest.approx(math.sqrt(2))


# --------------------------------------------------------------- overrides
@pytest.fixture(scope="module")
def forage():
    return Scenario.from_dict(base_dict())


def test_with_overrides_seed_duration_start(forage):
    edited_scenario = forage.with_overrides(seed=99, duration_s=0.2,
                                            start={"x": 1, "y": 1, "heading_deg": 45})
    assert edited_scenario.seed == 99 and edited_scenario.ticks == 2000
    assert edited_scenario.start == StartSpec(1, 1, 45)
    assert forage.seed == 7  # original unchanged (frozen dataclass)
    assert edited_scenario.layout_hash() != forage.layout_hash()
    # None means "keep".
    assert forage.with_overrides() == forage


@pytest.mark.parametrize("kwargs,fragment", [
    ({"seed": True}, "seed"), ({"seed": -4}, "seed"), ({"seed": "1"}, "seed"),
    ({"duration_s": 0.00015}, "duration_s"), ({"duration_s": "1"}, "duration_s"),
    ({"start": {"x": 99}}, "start.x"),
    ({"objects": [{"id": "x", "kind": "warp", "x": 2, "y": 2}]}, "unknown kind"),
    ({"objects": [{"id": "x", "kind": "pillar", "x": 0.5, "y": 0}]}, "overlaps"),
    ({"objects": [{"id": "x", "kind": "pillar", "x": 50, "y": 0}]}, "outside"),
])
def test_with_overrides_rejects_bad_values(forage, kwargs, fragment):
    with pytest.raises(ScenarioError, match=fragment):
        forage.with_overrides(**kwargs)


@pytest.mark.parametrize("kwargs", [{"start": {"x": 1, "z": 3}}, {"objects": [{"id": "x"}]},
                                    {"objects": [5]}])
def test_with_overrides_malformed_raises_scenario_error(forage, kwargs):
    with pytest.raises(ScenarioError, match="malformed"):
        forage.with_overrides(**kwargs)


def test_with_overrides_malformed_never_accepted(forage):
    # Whatever the exception class, malformed overrides must be rejected (ValueError
    # or TypeError are both mapped to HTTP 400 by the server's guard()).
    for kwargs in ({"start": {"x": 1, "z": 3}}, {"objects": [{"id": "x"}]}):
        with pytest.raises((ScenarioError, TypeError)):
            forage.with_overrides(**kwargs)


def test_with_overrides_targets(forage):
    if "targets" not in forage.with_overrides.__code__.co_varnames:
        pytest.skip("with_overrides has no targets parameter")
    assert forage.with_overrides(targets=[]).controller.targets == ()
    with pytest.raises(ScenarioError, match="not an object id"):
        forage.with_overrides(targets=["ghost"])
    # With an object edit, targets referring to removed objects are dropped.
    kept = [o for o in forage.objects if o.id != "bead"]
    assert forage.with_overrides(objects=kept, targets=["bead"]).controller.targets == ()


def test_object_removal_drops_controller_target(forage):
    kept = [o for o in forage.objects if o.id != "bead"]
    edited_scenario = forage.with_overrides(objects=kept)
    assert "bead" not in {o.id for o in edited_scenario.objects}
    assert edited_scenario.controller.targets == ()
    # Removing a non-target leaves the target list untouched.
    kept = [o for o in forage.objects if o.id != "pillar"]
    assert forage.with_overrides(objects=kept).controller.targets == ("bead",)


def test_object_placement_via_dicts(forage):
    objects = [o.__dict__ for o in forage.objects] + [
        {"id": "new-block", "kind": "block", "x": -4, "y": -4, "size": 0.6, "height": 0.5,
         "yaw_deg": 30}]
    edited_scenario = forage.with_overrides(objects=objects)
    new = {o.id: o for o in edited_scenario.objects}["new-block"]
    assert isinstance(new, ObjectSpec) and new.kind == "block" and new.yaw_deg == 30
    assert edited_scenario.layout_hash() != forage.layout_hash()


# ------------------------------------------------------------ random layouts
@pytest.fixture(scope="module")
def randomized():
    return load_scenario(SCENARIO_DIR / "06-randomized-layout.json")


def _layout(scenario):
    return [(o.id, o.kind, o.x, o.y, o.size) for o in scenario.resolve().objects]


def test_random_layout_deterministic_per_seed(randomized):
    first, second = randomized.resolve(), randomized.resolve()
    assert first == second
    assert randomized.layout_hash() == randomized.layout_hash()
    spec = randomized.random_layout
    assert len(first.objects) == spec.obstacles + spec.targets
    # Generated targets become controller targets when none are listed.
    assert set(first.controller.targets) == {f"target{i}" for i in range(spec.targets)}


def test_random_layout_differs_across_seeds(randomized):
    layouts = {tuple(_layout(randomized.with_overrides(seed=s))) for s in range(6)}
    hashes = {randomized.with_overrides(seed=s).layout_hash() for s in range(6)}
    assert len(layouts) == 6 and len(hashes) == 6


def test_random_layout_respects_constraints(randomized):
    for seed in range(5):
        scenario = randomized.with_overrides(seed=seed).resolve()
        spec = randomized.random_layout
        hx, hy = scenario.arena.half_size_mm
        objects = scenario.objects
        for i, a in enumerate(objects):
            assert abs(a.x) + a.footprint <= hx and abs(a.y) + a.footprint <= hy
            assert math.hypot(a.x - scenario.start.x, a.y - scenario.start.y) >= (
                a.footprint + spec.keep_clear_mm - 1e-6)
            for b in objects[i + 1:]:
                assert math.hypot(a.x - b.x, a.y - b.y) >= (
                    a.footprint + b.footprint + spec.min_gap_mm - 1e-3)


def test_random_layout_impossible_raises():
    data = base_dict(objects=[], controller={"mode": "scripted-forage"},
                     random_layout={"obstacles": 20, "targets": 10, "min_gap_mm": 10,
                                    "keep_clear_mm": 20},
                     arena={"half_size_mm": [10, 10]})
    scenario = Scenario.from_dict(data)
    with pytest.raises(ScenarioError, match="could not place"):
        scenario.resolve()


def test_object_override_replaces_random_layout(randomized):
    edited_scenario = randomized.with_overrides(
        objects=[{"id": "only", "kind": "bead", "x": 5, "y": 5, "size": 0.45}])
    assert edited_scenario.random_layout is None
    assert [o.id for o in edited_scenario.resolve().objects] == ["only"]


# --------------------------------------------------------- arena geometry
def _arena(scenario):
    from src.studio.world import StudioArena
    return StudioArena(scenario.resolve())


def _geom_names(arena):
    return {g.name for g in arena.root_element.find_all("geom") if g.name}


def _site_names(arena):
    return {s.name for s in arena.root_element.find_all("site") if s.name}


def test_arena_geoms_reflect_objects(forage):
    arena = _arena(forage)
    geoms, sites = _geom_names(arena), _site_names(arena)
    for wall in ("wall_n", "wall_s", "wall_e", "wall_w"):
        assert wall in geoms and f"wallvis_{wall}" in geoms
        assert wall in arena.obstacle_geoms
    assert {"obj_bead", "obj_pillar"} <= geoms
    assert "obj_patch" in sites and "obj_patch" not in geoms   # visual-only marker
    assert "zone_bead" in sites and "zone_patch" in sites      # interactive zones
    assert "zone_pillar" not in sites                          # obstacles have no zone
    assert arena.object_geoms == {"obj_bead": "bead", "obj_pillar": "pillar"}


def test_arena_geoms_follow_removal_and_no_walls(forage):
    removed = forage.with_overrides(objects=[o for o in forage.objects if o.id != "pillar"])
    arena = _arena(removed)
    assert "obj_pillar" not in _geom_names(arena)
    assert "obj_bead" in _geom_names(arena)
    data = base_dict(arena={"half_size_mm": [10, 10], "walls": False})
    names = _geom_names(_arena(Scenario.from_dict(data)))
    assert not any(n.startswith(("wall_", "wallvis_")) for n in names)


@pytest.mark.parametrize("terrain,prefix", [("ridges", "terrain_ridge"),
                                            ("pebbles", "terrain_pebble")])
def test_terrain_variants(forage, terrain, prefix):
    data = base_dict(arena={"half_size_mm": [10, 10], "terrain": terrain})
    names = _geom_names(_arena(Scenario.from_dict(data)))
    assert any(n.startswith(prefix) for n in names)
