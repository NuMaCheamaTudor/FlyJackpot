"""Reproducible performance profile of the Research Studio layer.

Measures, with repeated samples (median and spread) and the machine load
average at measurement time:

  1. raw MuJoCo stepping (mj_step, mj_step2/mj_step1, mj_forward) on a studio
     scenario model and on the Phase 3.1 Body model;
  2. FlyGym ``sim.step`` vs studio ``fast`` stepping (StudioEngine) and the
     bit-identity of the resulting integration states;
  3. Python orchestration (Gait.action, controller, per-tick overhead);
  4. FlyGym observation construction;
  5. contact queries and the cost of contact pairs (plane walls vs no walls vs
     reconstructed box walls);
  6. offscreen rendering; 7. camera presets; 8. serialization;
  9. inter-process frame transport; 10. frame capture; 11. replay decoding;
  and end-to-end throughput (simulated seconds per wall second).

Candidate optimizations are applied *in this script only* (subclasses and
local functions); nothing in ``src/`` is modified. Every candidate is checked
for bit-identity of the MuJoCo integration state against the reference path.

Usage:  PYTHONPATH=. .venv/bin/python experiments/studio_profile.py [--quick]
Writes: results/studio/performance.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/studio/performance.json"
SCENARIO_ID = "obstacle-navigation"     # walls + 5 collidable objects
EPISODE_ID = "demo-obstacle-navigation"  # saved by src.studio.cli
PHASE31_NPZ = ROOT / "results/phase31/integrated20.npz"

clock = time.perf_counter


# ------------------------------------------------------------------ helpers
def load():
    return [round(x, 2) for x in os.getloadavg()]


def summarize(samples, unit, per, repeats_note=None):
    a = np.asarray(samples, dtype=float)
    out = {"unit": unit, "median": float(np.median(a)), "min": float(a.min()),
           "max": float(a.max()), "p25": float(np.percentile(a, 25)),
           "p75": float(np.percentile(a, 75)), "repeats": len(a), "per_repeat": per}
    if repeats_note:
        out["note"] = repeats_note
    return out


def bench(fn, inner, repeats, unit="us", setup=None, scale=1e6):
    """Run ``fn`` ``inner`` times per repeat; returns per-call cost stats."""
    samples = []
    before = load()
    for _ in range(repeats):
        if setup:
            setup()
        t0 = clock()
        for _ in range(inner):
            fn()
        samples.append((clock() - t0) / inner * scale)
    result = summarize(samples, unit, inner)
    result["loadavg_before"], result["loadavg_after"] = before, load()
    return result


def log(*args):
    print(f"[{time.strftime('%H:%M:%S')}] load={load()[0]:.2f}", *args, flush=True)


# --------------------------------------------------------- model builders
def studio_scenario(walls=True, duration_s=None):
    from src.studio.scenario import list_scenarios
    scenario = {s.id: s for s in list_scenarios()}[SCENARIO_ID]
    if duration_s is not None:
        scenario = scenario.with_overrides(duration_s=duration_s)
    if not walls:
        scenario = replace(scenario, arena=replace(scenario.arena, walls=False))
    return scenario.resolve()


def box_wall_builder(scenario):
    """Reconstruction of the earlier wall design: four collidable boxes whose
    inner faces coincide with the current collision planes, with explicit
    contact pairs to every leg *and* body segment (like any obstacle)."""
    from flygym import SingleFlySimulation
    from src.studio.motor import TICK_SECONDS
    from src.studio.world import WALL_RGBA, StudioArena, make_fly

    open_scenario = replace(scenario, arena=replace(scenario.arena, walls=False))
    arena = StudioArena(open_scenario)
    arena.scenario = scenario
    hx, hy = scenario.arena.half_size_mm
    t, h = 0.25, scenario.arena.wall_height_mm
    world = arena.root_element.worldbody
    for name, pos, size in (("wall_n", (0, hy + t, h), (hx + 2 * t, t, h)),
                            ("wall_s", (0, -hy - t, h), (hx + 2 * t, t, h)),
                            ("wall_e", (hx + t, 0, h), (t, hy, h)),
                            ("wall_w", (-hx - t, 0, h), (t, hy, h))):
        world.add("geom", name=name, type="box", pos=pos, size=size, rgba=WALL_RGBA)
        arena.obstacle_geoms.append(name)
    fly = make_fly(scenario)
    sim = SingleFlySimulation(fly=fly, arena=arena, cameras=[], timestep=TICK_SECONDS)
    return sim, arena, fly


def make_engine(cls, scenario, fast, builder=None):
    import src.studio.engine as engine_mod
    original = engine_mod.build_simulation
    if builder is not None:
        engine_mod.build_simulation = builder
    try:
        return cls(scenario, fast=fast)
    finally:
        engine_mod.build_simulation = original


def engine_classes():
    """Candidate stepping variants (script-local subclasses)."""
    import mujoco
    from src.studio.engine import StudioEngine

    VEL = mujoco.mjtStage.mjSTAGE_VEL

    class ForwardSkipEngine(StudioEngine):
        """fast + replace the trailing mj_forward by mj_forwardSkip(VEL): the
        position/velocity stages were just computed by dm_control's mj_step1
        on the same qpos/qvel, so only actuation/acceleration/constraint and
        acceleration sensors are recomputed."""

        def _physics_tick(self, action):
            self.sim.arena.step(dt=self.sim.timestep, physics=self.physics)
            self.fly.pre_step(action, self.sim)
            self.physics.step()
            self.sim.curr_time += self.sim.timestep
            mujoco.mj_forwardSkip(self.model, self.data, VEL, 0)
            self.physics._dirty = False

    class DirectCtrlEngine(ForwardSkipEngine):
        """ForwardSkipEngine + write ctrl through precomputed actuator indices
        instead of dm_control ``physics.bind(...)`` each tick."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            assert self.fly.head_stabilization_model is None
            assert self.fly.enable_adhesion
            self._act = np.asarray(self.physics.bind(self.fly.actuators).element_id)
            self._adh = np.asarray(self.physics.bind(self.fly.adhesion_actuators).element_id)

        def _physics_tick(self, action):
            self.sim.arena.step(dt=self.sim.timestep, physics=self.physics)
            ctrl = self.data.ctrl
            ctrl[self._act] = action["joints"]
            ctrl[self._adh] = action["adhesion"]
            self.fly._last_adhesion = action["adhesion"]
            self.physics.step()
            self.sim.curr_time += self.sim.timestep
            mujoco.mj_forwardSkip(self.model, self.data, VEL, 0)
            self.physics._dirty = False

    class Step2ForwardEngine(DirectCtrlEngine):
        """DirectCtrlEngine but mj_step2 + full mj_forward (skips dm_control's
        mj_step1 and its Python wrapper); warning counters checked like
        dm_control's check_invalid_state."""

        def _physics_tick(self, action):
            self.sim.arena.step(dt=self.sim.timestep, physics=self.physics)
            ctrl = self.data.ctrl
            ctrl[self._act] = action["joints"]
            ctrl[self._adh] = action["adhesion"]
            self.fly._last_adhesion = action["adhesion"]
            warn = self.data.warning.number
            before = warn.sum()
            mujoco.mj_step2(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)
            if warn.sum() != before:
                raise RuntimeError("MuJoCo warning raised during step")
            self.sim.curr_time += self.sim.timestep
            self.physics._dirty = False

    return {"reference_sim_step": (StudioEngine, False),
            "fast (current)": (StudioEngine, True),
            "fast+forwardSkip": (ForwardSkipEngine, True),
            "fast+forwardSkip+directCtrl": (DirectCtrlEngine, True),
            "fast+step2+forward+directCtrl": (Step2ForwardEngine, True)}


def model_info(model, data):
    import mujoco
    return {"nq": model.nq, "nv": model.nv, "nu": model.nu, "nbody": model.nbody,
            "ngeom": model.ngeom, "npair": model.npair, "nsensor": model.nsensor,
            "ncon_at_state": int(data.ncon), "nefc_at_state": int(data.nefc),
            "state_size": mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION),
            "timestep_s": float(model.opt.timestep),
            "integrator": int(model.opt.integrator), "solver": int(model.opt.solver),
            "iterations": int(model.opt.iterations)}


# ------------------------------------------------------- 1. raw MuJoCo
def raw_mujoco(model, state, ticks, repeats):
    import mujoco
    SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
    VEL = mujoco.mjtStage.mjSTAGE_VEL
    d = mujoco.MjData(model)

    def reset():
        mujoco.mj_setState(model, d, state, SPEC)
        mujoco.mj_forward(model, d)

    def legacy():  # dm_control Physics.step (Euler): step2 then step1
        mujoco.mj_step2(model, d)
        mujoco.mj_step1(model, d)

    def legacy_forward():  # + FlyGym's observation-triggered forward
        mujoco.mj_step2(model, d)
        mujoco.mj_step1(model, d)
        mujoco.mj_forward(model, d)

    def legacy_skip():
        mujoco.mj_step2(model, d)
        mujoco.mj_step1(model, d)
        mujoco.mj_forwardSkip(model, d, VEL, 0)

    out = {}
    ops = {"mj_step": lambda: mujoco.mj_step(model, d),
           "mj_step2+mj_step1 (dm_control step)": legacy,
           "mj_step2+mj_step1+mj_forward (studio fast tick)": legacy_forward,
           "mj_step2+mj_step1+mj_forwardSkip(VEL)": legacy_skip,
           "mj_step2+mj_forward": lambda: (mujoco.mj_step2(model, d),
                                          mujoco.mj_forward(model, d)),
           "mj_forward (same state)": lambda: mujoco.mj_forward(model, d),
           "mj_collision (same state)": lambda: mujoco.mj_collision(model, d)}
    for name, fn in ops.items():
        out[name] = bench(fn, ticks, repeats, setup=reset)
    reset()
    out["model"] = model_info(model, d)
    out["note"] = ("constant ctrl from the captured state (fly standing/pushing); "
                   "per-tick cost of walking also includes Python control")
    return out


# -------------------------------------------- 2/3/10. engine stepping
def engine_stepping(chunk, chunks, quick):
    import mujoco
    variants = engine_classes()
    scenario = studio_scenario()
    engines = {}
    for name, (cls, fast) in variants.items():
        t0 = clock()
        engines[name] = make_engine(cls, scenario, fast)
        engines[name].setup_s = clock() - t0
    timings = {name: [] for name in engines}
    identical = {name: True for name in engines}
    first_mismatch = {}
    loads = []
    for k in range(chunks):
        end = (k + 1) * chunk
        loads.append(load())
        for name, engine in engines.items():
            t0 = clock()
            engine.advance(end)
            timings[name].append((clock() - t0) / chunk * 1e6)
        ref = engines["reference_sim_step"].integration_state()
        for name, engine in engines.items():
            same = np.array_equal(ref, engine.integration_state())
            if not same and identical[name]:
                first_mismatch[name] = end
            identical[name] &= same
    result = {"scenario": SCENARIO_ID, "ticks_per_engine": chunk * chunks, "chunk_ticks": chunk,
              "loadavg_per_chunk": loads, "variants": {}}
    for name, engine in engines.items():
        prof = engine.profile
        ticks = engine.tick
        controls = -(-ticks // 20)
        total = sum(timings[name]) * chunk / 1e6
        accounted = prof["control"] + prof["gait"] + prof["physics"] + prof["contacts"]
        result["variants"][name] = {
            "us_per_tick": summarize(timings[name], "us/tick", chunk),
            "sim_seconds_per_wall_second": ticks * 1e-4 / total,
            "bit_identical_to_sim_step": bool(identical[name]),
            "first_mismatch_tick": first_mismatch.get(name),
            "setup_s": engine.setup_s,
            "profile_us_per_tick": {
                "physics": prof["physics"] / ticks * 1e6,
                "gait_action": prof["gait"] / ticks * 1e6,
                "control_update_amortized": prof["control"] / ticks * 1e6,
                "contacts_amortized": prof["contacts"] / ticks * 1e6,
                "unaccounted_loop_overhead": (total - accounted) / ticks * 1e6},
            "profile_us_per_control_update": {
                "control": prof["control"] / controls * 1e6,
                "read_contacts+edges": prof["contacts"] / controls * 1e6}}
    fast_engine = engines["fast (current)"]
    model = fast_engine.model
    result["model"] = model_info(model, fast_engine.data)
    return engines, result


# ------------------------------------------------- 3. orchestration
def orchestration(engine, repeats, inner):
    from src.studio.controller import ScriptedController
    from src.studio.motor import LEGS, Gait

    out = {}
    gait = Gait(3)
    gait.set_drive(1.0, 1.0)
    out["Gait.action (walking)"] = bench(gait.action, inner, repeats)
    probe = Gait(3)
    probe.set_drive(0.0, 0.0)
    probe.set_probe(True)
    for _ in range(2000):
        probe.action()
    out["Gait.action (probing)"] = bench(probe.action, inner, repeats)
    out["cpg.step"] = bench(gait.cpg.step, inner, repeats)
    steps = gait.steps
    phase, mag = 1.3, 1.0
    out["PreprogrammedSteps.get_joint_angles x6"] = bench(
        lambda: [steps.get_joint_angles(leg, phase, mag) for leg in LEGS], inner // 5, repeats)
    out["PreprogrammedSteps.get_adhesion_onoff x6"] = bench(
        lambda: [steps.get_adhesion_onoff(leg, phase) for leg in LEGS], inner // 5, repeats)
    controller = ScriptedController(engine.scenario)
    pose = engine.pose()
    ticks = iter(range(0, 10**9, 20))
    out["ScriptedController.update"] = bench(
        lambda: controller.update(next(ticks), pose, set()), inner // 5, repeats)
    out["StudioEngine.pose"] = bench(engine.pose, inner, repeats)
    return out


# ---------------------------------------------- 4. observation
def observation(engine, body, repeats, inner):
    out = {"studio fly.get_observation": bench(
        lambda: engine.fly.get_observation(engine.sim), inner, repeats)}
    if body is not None:
        out["phase31 fly.get_observation (olfaction)"] = bench(
            lambda: body.sim.fly.get_observation(body.sim), inner, repeats)
    out["ncon_at_state"] = int(engine.data.ncon)
    return out


# ------------------------------------------------- 5. contacts
def loop_read_contacts(engine):
    """Reference Python loop over data.contact, same semantics as read_contacts."""
    data, index = engine.data, engine.index
    pairs, stance = set(), set()
    for k in range(data.ncon):
        c = data.contact[k]
        if c.exclude != 0 or c.efc_address < 0:
            continue
        a, b = int(c.geom1), int(c.geom2)
        fa, fb = index.is_fly[a], index.is_fly[b]
        if fa == fb:
            continue
        fly_geom, other = (a, b) if fa else (b, a)
        target = index.target.get(other)
        if target is None:
            continue
        if target in ("ground", "terrain"):
            leg = index.leg.get(fly_geom)
            if leg:
                stance.add(leg)
        else:
            pairs.add((target, index.part[fly_geom]))
    return pairs, len(stance)


def contacts(engine, body, repeats, inner):
    out = {"ncon": int(engine.data.ncon)}
    assert engine.read_contacts() == loop_read_contacts(engine)
    out["StudioEngine.read_contacts (vectorized)"] = bench(engine.read_contacts, inner, repeats)
    out["python loop over data.contact"] = bench(lambda: loop_read_contacts(engine),
                                                 inner, repeats)
    out["results_equal"] = True
    if body is not None:
        out["phase31 Body._patch_contacts (python loop, called every tick)"] = bench(
            body._patch_contacts, inner, repeats)
        prepare_body(body)
        assert vector_patch_contacts(body) == body._patch_contacts()
        out["phase31 vectorized patch contacts (script-local)"] = bench(
            lambda: vector_patch_contacts(body), inner, repeats)
        out["phase31_ncon"] = int(body.data.ncon)
        out["phase31_patch_contacts_at_state"] = sorted(map(list, body._patch_contacts()))
    return out


def wall_variants(ticks, repeats):
    """Per-tick cost of the studio fast path for plane walls / no walls / box walls."""
    import mujoco
    from src.studio.engine import StudioEngine
    SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
    scenario = studio_scenario()
    builds = {"plane walls (current)": (scenario, None),
              "walls disabled": (studio_scenario(walls=False), None),
              "box walls (reconstructed earlier design)": (scenario, box_wall_builder)}
    out = {}
    states = {}
    for name, (scn, builder) in builds.items():
        engine = make_engine(StudioEngine, scn, True, builder)
        samples, loads = [], []
        for r in range(repeats):
            loads.append(load())
            t0 = clock()
            engine.advance(engine.tick + ticks)
            samples.append((clock() - t0) / ticks * 1e6)
        states[name] = engine.integration_state()
        m, d = engine.model, engine.data
        coll = bench(lambda: mujoco.mj_collision(m, d), 2000, 3)
        mujoco.mj_forward(m, d)
        out[name] = {"us_per_tick": summarize(samples, "us/tick", ticks),
                     "loadavg": loads, "mj_collision_us": coll,
                     "npair": int(m.npair), "ngeom": int(m.ngeom),
                     "wall_pairs": int(sum(1 for i in range(m.npair) if (
                         mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(m.pair_geom2[i]))
                         or "").startswith("wall_") or (mujoco.mj_id2name(
                             m, mujoco.mjtObj.mjOBJ_GEOM, int(m.pair_geom1[i])) or ""
                         ).startswith("wall_"))),
                     "ncon_end": int(d.ncon), "ticks_run": engine.tick,
                     "final_x_mm": float(engine.pose().x)}
        engine.close()
    out["plane_vs_box_final_state_identical"] = bool(np.array_equal(
        states["plane walls (current)"], states["box walls (reconstructed earlier design)"]))
    out["note"] = ("walls-disabled also disables the controller's wall repulsion, so its "
                   "trajectory differs; plane vs box walls run the same controller")
    return out


# ------------------------------------------------- 6/7. render, cameras
def rendering(episode, frames_per, repeats):
    import mujoco
    from src.studio.render import Scene, cinematic_camera, preset_camera

    t0 = clock()
    scene = Scene(episode)
    setup = clock() - t0
    out = {"Scene() construction_s": setup, "configs": []}
    n = episode.n_frames
    off = {"trajectory": False, "mode_ring": False, "contacts": False, "target": False,
           "highlight": False}
    counter = [0]
    stride = max(1, n // frames_per)

    def rewind():  # every repeat/config renders the same frame indices
        counter[0] = 0

    def one(w, h, overlays):
        i = (counter[0] * stride) % n
        counter[0] += 1
        pos = episode.frames["pos"][i]
        cam = preset_camera("follow", pos, episode.frames["heading"][i] or 0.0)
        return scene.render(i, cam, w, h, overlays)

    for samples in (4, 0):
        scene.model.vis.quality.offsamples = samples
        for r in list(scene.renderers.values()):
            r.close()
        scene.renderers.clear()
        for w, h in ((640, 360), (1280, 720), (1600, 900)):
            t0 = clock()
            one(w, h, None)  # creates the renderer
            first = clock() - t0
            for label, overlays in (("overlays on", None), ("overlays off", off)):
                stat = bench(lambda: one(w, h, overlays), frames_per, repeats, unit="ms",
                             scale=1e3, setup=rewind)
                out["configs"].append({"width": w, "height": h, "offsamples": samples,
                                       "overlays": label, "ms_per_frame": stat,
                                       "first_frame_incl_renderer_ms": first * 1e3})
    scene.model.vis.quality.offsamples = 4
    for r in list(scene.renderers.values()):
        r.close()
    scene.renderers.clear()
    one(1280, 720, off)  # warm-up: renderer creation
    # Per-overlay cost at 1280x720, offsamples 4 (each overlay alone).
    breakdown = {}
    for key in ("highlight", "trajectory", "mode_ring", "contacts", "target"):
        only = dict(off)
        only[key] = True
        breakdown[key + " only"] = bench(lambda: one(1280, 720, only), frames_per, repeats,
                                         unit="ms", scale=1e3, setup=rewind)
    breakdown["none"] = bench(lambda: one(1280, 720, off), frames_per, repeats, unit="ms",
                              scale=1e3, setup=rewind)
    breakdown["all (default)"] = bench(lambda: one(1280, 720, None), frames_per, repeats,
                                       unit="ms", scale=1e3, setup=rewind)
    # Script-local candidate: draw the trajectory with at most 120 segments.
    original = Scene._trajectory

    def capped(self, scn, index):
        pos, mode = self.episode.frames["pos"], self.episode.frames["mode"]
        from src.studio.controller import MODES
        from src.studio.render import MODE_RGBA
        step = max(1, -(-index // 120))
        previous = None
        for i in list(range(0, index + 1, step)) + ([index] if index % step else []):
            p = pos[i]
            if p is None or not np.isfinite(p[0]):
                continue
            point = np.array([p[0], p[1], 0.03])
            if previous is not None and scn.ngeom < scn.maxgeom - 8:
                color = MODE_RGBA[MODES[mode[i]]] if mode[i] is not None else (.43, .86, .74, .6)
                geom = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3),
                                    np.zeros(3), np.zeros(9),
                                    np.asarray(color[:3] + (0.9,), dtype=np.float32))
                mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.035, previous,
                                     point)
                scn.ngeom += 1
            previous = point

    Scene._trajectory = capped
    try:
        only = dict(off)
        only["trajectory"] = True
        breakdown["trajectory only, capped at 120 segments (script-local)"] = bench(
            lambda: one(1280, 720, only), frames_per, repeats, unit="ms", scale=1e3,
            setup=rewind)
    finally:
        Scene._trajectory = original
    out["overlay_breakdown_1280x720_offsamples4"] = breakdown
    # same index (no set_frame / mj_forward) to isolate GL+readback
    scene.set_frame(n // 2)
    out["1280x720 offsamples4 overlays on, same index (no set_frame)"] = bench(
        lambda: scene.render(n // 2, {"distance": 9}, 1280, 720, None), frames_per, repeats,
        unit="ms", scale=1e3)
    pixels = {}
    for w, h in ((640, 360), (1280, 720), (1600, 900)):
        pixels[(w, h)] = one(w, h, None)
    cams = {"preset_camera(follow)": lambda: preset_camera("follow", (1.0, 2.0, 0.3), 0.7),
            "preset_camera(orbit)": lambda: preset_camera("orbit", (1.0, 2.0, 0.3), 0.7, 1.5,
                                                          {"distance": 14}),
            "cinematic_camera": lambda: cinematic_camera(episode, n // 2, 1.5)}
    camera = {name: bench(fn, 20000, 3) for name, fn in cams.items()}
    return scene, out, camera, pixels


# --------------------------------------------------- 8. serialization
def serialization(episode, pixels, repeats):
    import cv2
    from src.studio.server import _clean, _json_default

    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "ep"
        path_before = episode.path
        out["Episode.save (npz compressed + json + checkpoints.json.gz)"] = bench(
            lambda: episode.save(target), 1, repeats, unit="ms", scale=1e3)
        episode.path = path_before
        out["saved_bytes"] = {p.name: p.stat().st_size for p in target.iterdir()}
    out["episode_frames"] = episode.n_frames

    def telemetry_payload(since):
        data = episode.telemetry(since)
        data.update(status=episode.status, error=episode.error, live=False,
                    events=episode.events, validation=episode.meta.get("validation"),
                    performance=episode.meta.get("performance"),
                    rss_bytes=episode.meta.get("rss_bytes", [])[since:])
        return json.dumps(_clean(data), allow_nan=False, default=_json_default)

    out["telemetry endpoint JSON (since=0, full episode)"] = bench(
        lambda: telemetry_payload(0), 20, repeats, unit="ms", scale=1e3)
    out["telemetry endpoint JSON (since=n-10, incremental)"] = bench(
        lambda: telemetry_payload(episode.n_frames - 10), 200, repeats, unit="ms", scale=1e3)
    out["telemetry_full_bytes"] = len(telemetry_payload(0))
    info = episode.describe()
    out["episode describe JSON"] = bench(
        lambda: json.dumps(_clean(info), allow_nan=False, default=_json_default), 50,
        repeats, unit="ms", scale=1e3)
    for (w, h), px in pixels.items():
        bgr = px[:, :, ::-1]
        out[f"cv2 JPEG q85 {w}x{h}"] = bench(
            lambda: cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85]), 30, repeats,
            unit="ms", scale=1e3)
        out[f"jpeg_bytes_{w}x{h}"] = len(cv2.imencode(".jpg", bgr,
                                                      [cv2.IMWRITE_JPEG_QUALITY, 85])[1])
    return out


# ----------------------------------------------------------- 9. IPC
def _ipc_child(conn, n, state_size):
    import numpy as np  # noqa: F811 (child process)
    frame = {"tick": 0, "state": np.random.default_rng(0).random(state_size),
             "pos": [1.0, 2.0, 0.3], "heading": 0.5, "speed": 3.2, "mode": 2,
             "drive": [0.8, 0.9], "probe": 0.0, "stance": 4, "touching": ["bead-1"],
             "target": "bead-1", "wall_s": 1.0, "rss_bytes": 123456789}
    conn.recv()  # go
    t0 = time.perf_counter()
    for i in range(n):
        frame["tick"] = i
        conn.send(("frame", frame))
    conn.send(("done", time.perf_counter() - t0))
    conn.close()


def ipc(state_size, n, repeats):
    import multiprocessing as mp
    import pickle
    ctx = mp.get_context("spawn")
    samples, loads = [], []
    for _ in range(repeats):
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=_ipc_child, args=(child, n, state_size))
        proc.start()
        child.close()
        loads.append(load())
        parent.send("go")
        t0 = clock()
        received = 0
        while True:
            kind, payload = parent.recv()
            if kind == "done":
                break
            received += 1
        elapsed = clock() - t0
        proc.join()
        assert received == n
        samples.append(elapsed / n * 1e6)
    stat = summarize(samples, "us/frame (child send -> parent recv, end to end)", n)
    stat["loadavg"] = loads
    frame = {"tick": 0, "state": np.zeros(state_size), "pos": [1.0, 2.0, 0.3], "heading": 0.5,
             "speed": 3.2, "mode": 2, "drive": [0.8, 0.9], "probe": 0.0, "stance": 4,
             "touching": ["bead-1"], "target": "bead-1", "wall_s": 1.0, "rss_bytes": 1}
    return {"pipe_frame_transfer": stat,
            "frames_per_second_median": 1e6 / stat["median"],
            "pickled_frame_bytes": len(pickle.dumps(("frame", frame))),
            "state_floats": state_size,
            "studio_frame_rate_needed_at_1x_real_time_fps": 100,
            "note": "studio records one frame per 100 ticks (10 ms simulated)"}


# --------------------------------------------------- 10. capture
def capture(engine, repeats, inner):
    import mujoco
    state = np.empty(engine.state_size)
    return {"StudioEngine.frame()": bench(engine.frame, inner, repeats),
            "mj_getState(INTEGRATION) alone": bench(
                lambda: mujoco.mj_getState(engine.model, engine.data, state,
                                           mujoco.mjtState.mjSTATE_INTEGRATION), inner, repeats),
            "StudioEngine.snapshot() (checkpoint, every 5000 ticks)": bench(
                engine.snapshot, inner // 10, repeats)}


# ---------------------------------------------------- 11. replay
def replay(repeats):
    from src.phase31.replay import Recording
    from src.studio import episode as ep
    from src.studio.render import Scene

    out = {"load_studio_episode": {}}
    for directory in sorted(ep.EPISODE_DIR.glob("*/episode.json")):
        d = directory.parent
        stat = bench(lambda: ep.load_studio_episode(d), 1, repeats, unit="ms", scale=1e3)
        stat["frames"] = ep.load_studio_episode(d).n_frames
        out["load_studio_episode"][d.name] = stat
    cache_files = list((ROOT / "results/local/studio/cache").glob("population-*.json"))
    out["phase31_population_cache_present_before"] = bool(cache_files)
    ep.load_phase31_episode(PHASE31_NPZ)  # ensure cache exists (writes under results/local)
    out["load_phase31_episode (population cache hit)"] = bench(
        lambda: ep.load_phase31_episode(PHASE31_NPZ), 1, repeats, unit="ms", scale=1e3)
    recording = Recording.read(PHASE31_NPZ)

    def uncached_population():
        groups = recording.population_ticks()
        end = int(recording.ticks[-1])
        edges = np.append(np.arange(0, end, ep.POPULATION_BIN_TICKS, dtype=np.int64), end)
        return {name: np.histogram(t, bins=edges)[0].tolist() for name, t in groups.items()}

    out["phase31 population histograms, uncached (computation only)"] = bench(
        uncached_population, 1, max(2, repeats - 1), unit="ms", scale=1e3)
    out["Recording.read(integrated20.npz)"] = bench(
        lambda: Recording.read(PHASE31_NPZ), 1, repeats, unit="ms", scale=1e3)
    return out


def set_frame_cost(scene, repeats):
    n = scene.episode.n_frames

    def sweep():
        for i in range(n):
            scene.set_frame(i)
        scene.loaded = -1

    stat = bench(sweep, 1, repeats, unit="us", scale=1e6)
    for key in ("median", "min", "max", "p25", "p75"):
        stat[key] /= n
    stat["unit"] = "us/frame (mj_setState + mj_forward)"
    stat["frames"] = n
    return stat


# ----------------------------------------------- end-to-end episodes
def end_to_end_studio(duration_s, repeats):
    import src.studio.engine as engine_mod
    scenario = studio_scenario(duration_s=duration_s)
    variants = engine_classes()
    chosen = ["reference_sim_step", "fast (current)", "fast+forwardSkip+directCtrl"]
    out = {name: {"sim_s_per_wall_s": [], "wall_s": [], "loadavg": []} for name in chosen}
    finals = {}
    original = engine_mod.StudioEngine
    for _ in range(repeats):
        for name in chosen:
            cls, fast = variants[name]
            engine_mod.StudioEngine = cls
            try:
                out[name]["loadavg"].append(load())
                t0 = clock()
                frames, events, checkpoints, stats = engine_mod.run_episode(scenario, fast=fast)
                total = clock() - t0
            finally:
                engine_mod.StudioEngine = original
            out[name]["sim_s_per_wall_s"].append(stats["sim_seconds_per_wall_second"])
            out[name]["wall_s"].append(stats["wall_s"])
            out[name]["setup_s"] = stats["setup_s"]
            out[name]["total_incl_setup_s"] = total
            out[name]["frames"] = len(frames)
            states = np.stack([f["state"] for f in frames])
            finals[name] = states
    ref = finals["reference_sim_step"]
    for name in chosen:
        out[name]["all_frame_states_bit_identical_to_reference"] = bool(
            np.array_equal(ref, finals[name]))
        out[name]["median_sim_s_per_wall_s"] = float(np.median(out[name]["sim_s_per_wall_s"]))
    out["scenario"], out["duration_s"] = SCENARIO_ID, duration_s
    return out


def prepare_body(body):
    """Precompute indices used by the script-local Phase 3.1 fast loop."""
    if hasattr(body, "_prof_up_adr"):
        return
    physics, fly, m = body.sim.physics, body.sim.fly, body.model
    sid = physics.bind(fly._body_sensors[6]).element_id
    body._prof_up_adr = int(m.sensor_adr[sid]) + 2
    body._prof_act = np.asarray(physics.bind(fly.actuators).element_id)
    body._prof_adh = np.asarray(physics.bind(fly.adhesion_actuators).element_id)
    body._prof_ground = body.ground
    tarsus_leg = np.full(m.ngeom, -1)
    legs = sorted(set(body.tarsi.values()))
    for g, leg in body.tarsi.items():
        tarsus_leg[g] = legs.index(leg)
    body._prof_tarsus_leg, body._prof_legs = tarsus_leg, legs


def verify_long(scenario_ids, duration_s):
    """Full-length bit-identity check of the recommended stepping variant against
    the current ``fast`` path (which tests already tie to ``sim.step``):
    every recorded frame state, every event and every checkpoint state."""
    import src.studio.engine as engine_mod
    from src.studio.scenario import list_scenarios
    available = {s.id: s for s in list_scenarios()}
    variants = engine_classes()
    out = {}
    original = engine_mod.StudioEngine
    for sid in scenario_ids:
        scenario = available[sid]
        if duration_s is not None:
            scenario = scenario.with_overrides(duration_s=min(duration_s, scenario.duration_s))
        scenario = scenario.resolve()
        runs = {}
        for name in ("fast (current)", "fast+forwardSkip+directCtrl"):
            cls, fast = variants[name]
            engine_mod.StudioEngine = cls
            try:
                before = load()
                frames, events, checkpoints, stats = engine_mod.run_episode(scenario, fast=fast)
            finally:
                engine_mod.StudioEngine = original
            runs[name] = (frames, events, checkpoints, stats, before)
        (fa, ea, ca, sa, la), (fb, eb, cb, sb, lb) = runs.values()
        out[sid] = {
            "ticks": sa["ticks"], "frames": len(fa),
            "frame_states_identical": len(fa) == len(fb) and all(
                np.array_equal(x["state"], y["state"]) for x, y in zip(fa, fb)),
            "telemetry_identical": [
                {k: v for k, v in x.items() if k not in ("state", "wall_s")} for x in fa] == [
                {k: v for k, v in y.items() if k not in ("state", "wall_s")} for y in fb],
            "events_identical": ea == eb, "events": len(ea),
            "contact_events": sum(1 for e in ea if e["type"] == "contact"),
            "checkpoints_identical": [c["state"] for c in ca] == [c["state"] for c in cb],
            "sim_s_per_wall_s": {"fast (current)": sa["sim_seconds_per_wall_second"],
                                 "fast+forwardSkip+directCtrl":
                                     sb["sim_seconds_per_wall_second"]},
            "loadavg_at_start": {"fast (current)": la, "fast+forwardSkip+directCtrl": lb}}
        log(sid, out[sid])
    return out


def phase31_fast_advance(body, end, motor, vectorized_contacts=False, skip=False):
    """Equivalent of Body.advance without per-tick observation dictionaries.

    Kept: CPG + preprogrammed steps, nonfinite joint check, arena hook,
    pre_step, dm_control physics.step (with its invalid-state check), the
    observation-triggered forward, flip detection (same sensor), per-tick
    resource-patch contacts and edges, end-of-window checks. The observation is
    built once at the end of the window (only ``sense()`` consumes it)."""
    import mujoco
    from src.phase31.arena import BodyFault
    sim, physics, fly = body.sim, body.sim.physics, body.sim.fly
    m, d = body.model, body.data
    prepare_body(body)
    if body.fault is not None:
        raise BodyFault(body.fault)
    body.cpg.intrinsic_amps[:] = np.repeat(motor, 3)
    body.contact_edges = []
    VEL = mujoco.mjtStage.mjSTAGE_VEL
    patch = (lambda: vector_patch_contacts(body)) if vectorized_contacts else body._patch_contacts
    while body.tick < end:
        body.cpg.step()
        joints, adhesion = [], []
        for i, leg in enumerate(body.steps.legs):
            phase = body.cpg.curr_phases[i]
            joints.append(body.steps.get_joint_angles(leg, phase, body.cpg.curr_magnitudes[i]))
            adhesion.append(body.cpg.intrinsic_amps[i] == 0
                            or body.steps.get_adhesion_onoff(leg, phase))
        action = {"joints": np.concatenate(joints), "adhesion": np.asarray(adhesion, dtype=int)}
        if not np.isfinite(action["joints"]).all():
            raise BodyFault("Nonfinite joint targets")
        sim.arena.step(dt=sim.timestep, physics=physics)
        if skip:
            d.ctrl[body._prof_act] = action["joints"]
            d.ctrl[body._prof_adh] = action["adhesion"]
            fly._last_adhesion = action["adhesion"]
            physics.step()
            mujoco.mj_forwardSkip(m, d, VEL, 0)
        else:
            fly.pre_step(action, sim)
            physics.step()
            physics.forward()
        physics._dirty = False
        sim.curr_time += sim.timestep
        body.tick += 1
        body.has_flipped |= bool(d.sensordata[body._prof_up_adr] < 0)
        current = patch()
        for pair in sorted(body.contacts - current):
            body.contact_edges.append(body._contact(pair, "exit"))
        for pair in sorted(current - body.contacts):
            body.contact_edges.append(body._contact(pair, "enter"))
        body.contacts = current
    body.observation = fly.get_observation(sim)
    if not all(np.isfinite(v).all() for v in body.observation.values()):
        raise BodyFault(f"Nonfinite observation at tick {body.tick}")
    body._assert_tick()
    if not np.isfinite(body.render_state()).all():
        raise BodyFault(f"Nonfinite integration state at tick {body.tick}")
    return body.sense()


def vector_patch_contacts(body):
    """Vectorized Body._patch_contacts (same result set)."""
    d = body.data
    n = d.ncon
    if n == 0:
        return set()
    c = d.contact
    g1, g2 = c.geom1[:n], c.geom2[:n]
    ok = (c.exclude[:n] == 0) & (c.efc_address[:n] >= 0)
    g = body._prof_ground
    leg_geom = np.where(g1 == g, g2, np.where(g2 == g, g1, -1))
    ok &= leg_geom >= 0
    legs = np.where(ok, body._prof_tarsus_leg[np.maximum(leg_geom, 0)], -1)
    keep = legs >= 0
    if not keep.any():
        return set()
    xy = c.pos[:n, :2][keep]
    legs = legs[keep]
    out = set()
    for kind, s in body.resources.items():
        inside = (xy[:, 0] - s.x_mm) ** 2 + (xy[:, 1] - s.y_mm) ** 2 <= s.radius_mm ** 2
        for li in np.unique(legs[inside]):
            out.add((kind, body._prof_legs[li]))
    return out


def end_to_end_phase31(windows, repeats_note=None):
    from src.phase31.arena import Body, scripted_motor
    bodies = {"Body.advance (reference, sim.step)": Body(seed=0),
              "fast loop (physics.forward kept)": Body(seed=0),
              "fast loop + forwardSkip + directCtrl + vectorized patch contacts": Body(seed=0)}
    funcs = {"Body.advance (reference, sim.step)": lambda b, e, m: b.advance(e, m),
             "fast loop (physics.forward kept)": lambda b, e, m: phase31_fast_advance(b, e, m),
             "fast loop + forwardSkip + directCtrl + vectorized patch contacts":
                 lambda b, e, m: phase31_fast_advance(b, e, m, True, True)}
    times = {k: [] for k in bodies}
    identical = {k: True for k in bodies}
    sense_equal = {k: True for k in bodies}
    loads = []
    window = 200
    for w in range(windows):
        end = (w + 1) * window
        motor = scripted_motor(end - window)
        loads.append(load())
        senses = {}
        for name, body in bodies.items():
            t0 = clock()
            senses[name] = funcs[name](body, end, motor)
            times[name].append((clock() - t0) / window * 1e6)
        ref_name = "Body.advance (reference, sim.step)"
        ref = bodies[ref_name].render_state()
        ref_sense = json.dumps(senses[ref_name], sort_keys=True)
        for name, body in bodies.items():
            identical[name] &= bool(np.array_equal(ref, body.render_state()))
            sense_equal[name] &= json.dumps(senses[name], sort_keys=True) == ref_sense
    out = {"windows": windows, "ticks_per_window": window, "loadavg_per_window": loads}
    for name in bodies:
        total = sum(times[name]) * window / 1e6
        out[name] = {"us_per_tick": summarize(times[name], "us/tick (per 20 ms window)", window),
                     "sim_s_per_wall_s": windows * window * 1e-4 / total,
                     "integration_state_bit_identical_every_window": identical[name],
                     "sense_output_identical_every_window": sense_equal[name]}
        bodies[name].close()
    return out


# ------------------------------------------------------------------ main
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="tiny counts (smoke test)")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--verify-long", action="store_true",
                        help="also run full-length bit-identity checks (~3-4 min)")
    args = parser.parse_args()
    q = args.quick
    R = 2 if q else 5
    import mujoco
    import flygym
    from src.phase31.arena import Body, scripted_motor
    from src.studio.episode import EPISODE_DIR, load_studio_episode

    started = clock()
    result = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
              "script": "experiments/studio_profile.py", "quick": q,
              "machine": {"platform": platform.platform(), "processor": platform.processor(),
                          "cpu_count": os.cpu_count(), "python": sys.version.split()[0],
                          "mujoco": mujoco.__version__,
                          "flygym": getattr(flygym, "__version__", "1.1.0"),
                          "numpy": np.__version__},
              "loadavg_start": load(), "reference": {
                  "phase31_integrated_sim_s_per_wall_s": json.loads(
                      (ROOT / "results/phase31/integrated20.json").read_text())[
                      "simulation_seconds_per_wall_second"]}}

    log("2/3/10: engine stepping variants + bit identity")
    engines, result["2_engine_stepping"] = engine_stepping(
        chunk=300 if q else 1000, chunks=2 if q else 4, quick=q)
    fast = engines["fast (current)"]
    log("10: capture")
    result["10_capture"] = capture(fast, R, 200 if q else 2000)
    log("Phase 3.1 body for raw/observation/contacts")
    body = Body(seed=0)
    for k in range(10 if q else 20):
        body.advance((k + 1) * 200, scripted_motor(k * 200))
    log("1: raw MuJoCo")
    result["1_raw_mujoco"] = {
        "studio_" + SCENARIO_ID: raw_mujoco(fast.model, fast.integration_state(),
                                            200 if q else 1000, R),
        "phase31_body": raw_mujoco(body.model, body.render_state(), 200 if q else 1000, R)}
    log("3: orchestration")
    result["3_orchestration"] = orchestration(fast, R, 500 if q else 5000)
    log("4: observation")
    result["4_observation"] = observation(fast, body, R, 200 if q else 2000)
    log("5: contacts")
    result["5_contacts"] = contacts(fast, body, R, 500 if q else 5000)
    body.close()
    for engine in engines.values():
        engine.close()
    del engines, fast
    log("5b: wall variants")
    result["5_wall_variants"] = wall_variants(300 if q else 2000, 2 if q else 3)

    log("6/7: rendering + cameras")
    episode_dir = EPISODE_DIR / EPISODE_ID
    if not episode_dir.exists():
        episode_dir = sorted(EPISODE_DIR.glob("*/episode.json"))[0].parent
    episode = load_studio_episode(episode_dir)
    scene, result["6_rendering"], result["7_cameras"], pixels = rendering(
        episode, 5 if q else 20, 2 if q else 3)
    result["6_rendering"]["episode"] = episode.id
    log("11: set_frame")
    result["11_replay"] = {"Scene.set_frame studio": set_frame_cost(scene, 2 if q else 3)}
    scene.close()
    log("8: serialization")
    result["8_serialization"] = serialization(episode, pixels, R)
    log("9: IPC")
    result["9_ipc"] = ipc(fast_state_size(), 500 if q else 5000, 2 if q else 3)
    log("11: replay decoding")
    result["11_replay"].update(replay(2 if q else 3))
    from src.studio.episode import load_phase31_episode
    from src.studio.render import Scene
    p31 = load_phase31_episode(PHASE31_NPZ)
    p31_scene = Scene(p31)
    result["11_replay"]["Scene.set_frame phase31"] = set_frame_cost(p31_scene, 2 if q else 3)
    p31_scene.close()
    del p31, p31_scene

    log("end-to-end studio episodes")
    result["end_to_end_studio"] = end_to_end_studio(0.05 if q else 0.4, 1 if q else 2)
    log("end-to-end phase 3.1 loop")
    result["end_to_end_phase31"] = end_to_end_phase31(3 if q else 15)
    if args.verify_long:
        log("long bit-identity verification")
        result["verify_long"] = verify_long(["stop-and-probe", "multi-object"],
                                            0.1 if q else 3.0)
    result["loadavg_end"] = load()
    result["profile_runtime_s"] = clock() - started
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    log(f"wrote {out} in {result['profile_runtime_s']:.0f} s")


def fast_state_size():
    import mujoco
    from src.studio.engine import STATE_SPEC, build_simulation
    sim, _, _ = build_simulation(studio_scenario())
    size = mujoco.mj_stateSize(sim.physics.model.ptr, STATE_SPEC)
    sim.close()
    return size


if __name__ == "__main__":
    main()
