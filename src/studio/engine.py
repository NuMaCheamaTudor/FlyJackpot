"""Studio simulation engine: FlyGym body + scripted controller + recorder.

Stepping is numerically identical to ``SingleFlySimulation.step`` (verified
bit-for-bit in tests): each tick runs the arena hook, ``fly.pre_step``,
``physics.step`` and the ``mj_forward`` that FlyGym's observation read
triggers. The optimization is that the Python observation dictionary (and its
per-contact Python loops) is only built when needed instead of every tick.
The timestep (0.1 ms), integrator and solver settings are FlyGym defaults.
"""
from __future__ import annotations

import math
import time

import mujoco
import numpy as np
from flygym import SingleFlySimulation

from src.studio.controller import CONTROL_TICKS, MODE_CODE, Pose, ScriptedController
from src.studio.motor import TICK_SECONDS, Gait
from src.studio.scenario import Scenario
from src.studio.world import StudioArena, make_fly

LEG_PREFIXES = ("LF", "LM", "LH", "RF", "RM", "RH")

STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
CHECKPOINT_EVERY_TICKS = 5000


class EngineFault(RuntimeError):
    """The simulation entered an invalid state (nonfinite, flipped, ...)."""


def build_simulation(scenario: Scenario):
    arena = StudioArena(scenario)
    fly = make_fly(scenario)
    sim = SingleFlySimulation(fly=fly, arena=arena, cameras=[], timestep=TICK_SECONDS)
    return sim, arena, fly


class GeomIndex:
    """Classifies MuJoCo geoms into fly parts, objects, walls, terrain, ground."""

    def __init__(self, sim, arena, fly):
        model = sim.physics.model
        self.part = {}
        self.leg = {}
        self.target = {}
        for geom in range(model.ngeom):
            name = model.id2name(geom, "geom") or ""
            body = model.id2name(int(model.geom_bodyid[geom]), "body") or ""
            if body.startswith(f"{fly.name}/"):
                part = body.split("/")[-1]
                self.part[geom] = part
                if len(part) >= 7 and part[2:8] == "Tarsus":
                    self.leg[geom] = part[:2]
            elif name.startswith("obj_"):
                self.target[geom] = arena.object_geoms[name]
            elif name.startswith("wall_"):
                self.target[geom] = "wall"
            elif name.startswith("terrain_"):
                self.target[geom] = "terrain"
            elif name == "ground" or name.startswith("groundblock"):
                self.target[geom] = "ground"
        size = max(model.ngeom, 1)
        self.is_fly = np.zeros(size, dtype=bool)
        self.is_fly[list(self.part)] = True


class StudioEngine:
    """One deterministic episode of a studio scenario."""

    def __init__(self, scenario: Scenario, fast: bool = True):
        self.scenario = scenario.resolve()
        self.fast = fast
        self.sim, self.arena, self.fly = build_simulation(self.scenario)
        self.physics = self.sim.physics
        self.model, self.data = self.physics.model.ptr, self.physics.data.ptr
        self.sim.reset(seed=self.scenario.seed)
        self.gait = Gait(self.scenario.seed)
        self.controller = ScriptedController(self.scenario)
        self.index = GeomIndex(self.sim, self.arena, self.fly)
        self.thorax = self.physics.model.name2id(f"{self.fly.name}/Thorax", "body")
        self.state_size = mujoco.mj_stateSize(self.model, STATE_SPEC)
        self.tick = 0
        self.contacts = set()
        self.contact_events = []
        self.flipped = False
        self.profile = {"control": 0.0, "gait": 0.0, "physics": 0.0, "contacts": 0.0,
                        "capture": 0.0}
        self._last_xy = self.data.xpos[self.thorax, :2].copy()
        self._last_frame_tick = 0
        self.speed = 0.0

    # ----------------------------------------------------------- reading
    def pose(self):
        x, y = self.data.xpos[self.thorax, :2]
        rot = self.data.xmat[self.thorax].reshape(3, 3)
        return Pose(float(x), float(y), math.atan2(rot[1, 0], rot[0, 0]), self.speed)

    def read_contacts(self):
        """Set of (target, fly part) pairs currently in contact (vectorized)."""
        data, index = self.data, self.index
        n = data.ncon
        if n == 0:
            return set(), 0
        contact = data.contact
        g1, g2 = contact.geom1[:n], contact.geom2[:n]
        active = (contact.exclude[:n] == 0) & (contact.efc_address[:n] >= 0)
        fly1, fly2 = index.is_fly[g1], index.is_fly[g2]
        pairs, stance = set(), set()
        for a, b in zip(g1[active & (fly1 ^ fly2)], g2[active & (fly1 ^ fly2)]):
            fly_geom, other = (a, b) if index.is_fly[a] else (b, a)
            target = index.target.get(int(other))
            if target is None:
                continue
            if target in ("ground", "terrain"):
                leg = index.leg.get(int(fly_geom))
                if leg:
                    stance.add(leg)
            else:
                pairs.add((target, index.part[int(fly_geom)]))
        return pairs, len(stance)

    def integration_state(self):
        state = np.empty(self.state_size, dtype=np.float64)
        mujoco.mj_getState(self.model, self.data, state, STATE_SPEC)
        return state

    # ---------------------------------------------------------- stepping
    def _physics_tick(self, action):
        if self.fast:
            self.sim.arena.step(dt=self.sim.timestep, physics=self.physics)
            self.fly.pre_step(action, self.sim)
            self.physics.step()
            self.sim.curr_time += self.sim.timestep
            # FlyGym's per-tick observation read triggers a full forward pass, which
            # must be kept for numerical identity with sim.step(). physics.step() ends
            # with mj_step1, which already ran the position/velocity stages for this
            # exact state, so only the later stages are recomputed here. Bit-identical
            # to sim.step() (tests/test_studio_engine.py, experiments/studio_profile.py).
            mujoco.mj_forwardSkip(self.model, self.data, mujoco.mjtStage.mjSTAGE_VEL, 0)
            self.physics._dirty = False  # exactly what physics.forward() clears
        else:
            self.sim.step(action)

    def advance(self, end_tick):
        """Advance to ``end_tick`` (exclusive bound on the number of ticks run)."""
        if end_tick <= self.tick:
            raise ValueError("end_tick must be later than the current tick")
        clock = time.perf_counter
        prof = self.profile
        while self.tick < end_tick:
            if self.tick % CONTROL_TICKS == 0:
                began = clock()
                touching, stance = self.read_contacts()
                self._contact_edges(touching)
                self.stance = stance
                prof["contacts"] += clock() - began
                began = clock()
                rot_z = self.data.xmat[self.thorax, 8]
                if rot_z < 0 and not self.flipped:
                    self.flipped = True
                    self.controller.events.append({"tick": self.tick, "type": "fault",
                                                   "label": "Body flipped"})
                (left, right), probe = self.controller.update(
                    self.tick, self.pose(), {t for t, _ in touching},
                    {t for t, part in touching if not part.startswith(LEG_PREFIXES)})
                self.gait.set_drive(left, right)
                self.gait.set_probe(probe)
                prof["control"] += clock() - began
            began = clock()
            action = self.gait.action()
            mid = clock()
            self._physics_tick(action)
            prof["gait"] += mid - began
            prof["physics"] += clock() - mid
            self.tick += 1
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise EngineFault(f"nonfinite physics state at tick {self.tick}")

    def _contact_edges(self, current):
        for target, part in sorted(current - self.contacts):
            self.contact_events.append({"tick": self.tick, "type": "contact", "edge": "enter",
                                        "target": target, "part": part,
                                        "label": f"{part} touches {target}"})
        for target, part in sorted(self.contacts - current):
            self.contact_events.append({"tick": self.tick, "type": "contact", "edge": "exit",
                                        "target": target, "part": part,
                                        "label": f"{part} leaves {target}"})
        self.contacts = current

    # ----------------------------------------------------------- frames
    def frame(self):
        """Telemetry for the current tick (recorded at the frame interval)."""
        began = time.perf_counter()
        xyz = self.data.xpos[self.thorax].copy()
        dt = (self.tick - self._last_frame_tick) * TICK_SECONDS
        if dt > 0:
            self.speed = float(np.linalg.norm(xyz[:2] - self._last_xy) / dt)
        self._last_xy, self._last_frame_tick = xyz[:2].copy(), self.tick
        pose = self.pose()
        objects = sorted({t for t, _ in self.contacts})
        frame = {"tick": self.tick, "state": self.integration_state(),
                 "pos": xyz.tolist(), "heading": pose.heading, "speed": self.speed,
                 "mode": MODE_CODE[self.controller.mode],
                 "drive": list(self.gait.drive), "probe": self.gait.probe_level,
                 "stance": getattr(self, "stance", 0), "touching": objects,
                 "target": self.controller.target}
        self.profile["capture"] += time.perf_counter() - began
        return frame

    def drain_events(self):
        events = self.controller.events[self._event_cursor():] + self.contact_events
        self._sent_controller_events = len(self.controller.events)
        self.contact_events = []
        return sorted(events, key=lambda e: e["tick"])

    def _event_cursor(self):
        return getattr(self, "_sent_controller_events", 0)

    # ------------------------------------------------------ checkpoints
    def snapshot(self):
        return {"tick": self.tick, "flygym_time": self.sim.curr_time,
                "state": self.integration_state().tolist(),
                "gait": self.gait.snapshot(), "controller": self.controller.snapshot(),
                "contacts": sorted(map(list, self.contacts)), "speed": self.speed,
                "last_xy": self._last_xy.tolist(), "last_frame_tick": self._last_frame_tick,
                "flipped": self.flipped, "stance": getattr(self, "stance", 0),
                "adhesion": self.fly._last_adhesion.tolist(),
                "env_rng": self.sim.np_random.bit_generator.state,
                "sent_events": self._event_cursor()}

    def restore(self, snap):
        state = np.asarray(snap["state"], dtype=np.float64)
        if state.shape != (self.state_size,):
            raise ValueError("checkpoint does not match this scenario's physics model")
        mujoco.mj_setState(self.model, self.data, state, STATE_SPEC)
        # Recreate dm_control's post-step position/velocity cache (cf. Phase 3.1).
        mujoco.mj_step1(self.model, self.data)
        self.tick = snap["tick"]
        self.sim.curr_time = snap["flygym_time"]
        self.gait.restore(snap["gait"])
        self.controller.restore(snap["controller"])
        self.contacts = {tuple(p) for p in snap["contacts"]}
        self.speed = snap["speed"]
        self._last_xy = np.asarray(snap["last_xy"])
        self._last_frame_tick = snap["last_frame_tick"]
        self.flipped = snap["flipped"]
        self.stance = snap["stance"]
        self.fly._last_adhesion = np.asarray(snap["adhesion"], dtype=int)
        self.sim.np_random.bit_generator.state = snap["env_rng"]
        self._sent_controller_events = min(snap["sent_events"], len(self.controller.events))
        self.contact_events = []

    def close(self):
        self.sim.close()


def run_episode(scenario, on_frame=None, on_events=None, should_stop=None, fast=True,
                checkpoint_every=CHECKPOINT_EVERY_TICKS, start_from=None):
    """Run a full episode, streaming frames. Returns (frames, events, checkpoints, stats)."""
    t0 = time.perf_counter()
    engine = StudioEngine(scenario, fast=fast)
    setup_s = time.perf_counter() - t0
    frames, events, checkpoints = [], [], []
    try:
        if start_from is not None:
            engine.restore(start_from)
        else:
            checkpoints.append(engine.snapshot())
            frames.append(engine.frame())
            if on_frame:
                on_frame(frames[-1])
        step = engine.scenario.frame_ticks
        total = engine.scenario.ticks
        started = time.perf_counter()
        stopped = False
        while engine.tick < total:
            if should_stop and should_stop():
                stopped = True
                break
            engine.advance(min(total, engine.tick + step))
            frame = engine.frame()
            frame["wall_s"] = time.perf_counter() - started
            frames.append(frame)
            new = engine.drain_events()
            events.extend(new)
            if on_frame:
                on_frame(frame)
            if on_events and new:
                on_events(new)
            if engine.tick % checkpoint_every == 0 and engine.tick < total:
                checkpoints.append(engine.snapshot())
        wall = time.perf_counter() - started
        ticks_run = engine.tick - (start_from["tick"] if start_from else 0)
        stats = {"setup_s": setup_s, "wall_s": wall, "ticks": ticks_run,
                 "stopped_early": stopped, "flipped": engine.flipped,
                 "sim_seconds_per_wall_second": ticks_run * TICK_SECONDS / wall if wall else None,
                 "profile_s": dict(engine.profile), "fast_stepping": fast,
                 "state_size": engine.state_size}
        return frames, events, checkpoints, stats
    finally:
        engine.close()
