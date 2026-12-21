"""FlyGym body and sensory fixtures for the 0.1 ms Phase 3.1 bridge."""

from dataclasses import dataclass
import math
from numbers import Real

import mujoco
import numpy as np
from flygym import Fly, SingleFlySimulation
from flygym.arena import FlatTerrain
from flygym.examples.locomotion import PreprogrammedSteps

from experiments.flygym_smoke import make_cpg

TICK_SECONDS = 1e-4
STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
ARENA_VERSION = "flyjackpot-arena-v1"
SENSOR_ORDER = ["left_palp", "right_palp", "left_antenna", "right_antenna"]
SOURCE_RGB = {"sugar": (0.95, 0.54, 0.13), "water": (0.13, 0.54, 0.88),
              "odor": (0.62, 0.40, 0.86)}


class BodyFault(RuntimeError):
    """The body must stop until restored or reset."""


@dataclass(frozen=True)
class Source:
    kind: str
    x_mm: float
    y_mm: float
    radius_mm: float
    strength: float

    def __post_init__(self):
        if self.kind not in SOURCE_RGB:
            raise ValueError(f"Unknown source kind {self.kind}")
        if (not all(math.isfinite(x) for x in (self.x_mm, self.y_mm, self.radius_mm,
                                               self.strength))
                or self.radius_mm <= 0 or self.strength < 0):
            raise ValueError("Source coordinates and strength must be finite")


DEFAULT_SOURCES = (
    Source("sugar", 4.5, 0.8, 1.65, 100.0),
    Source("water", 11.5, 2.4, 1.75, 0.0),
    Source("odor", 7.8, -3.1, 1.0, 1.0),
)


class SensoryArena(FlatTerrain):
    """Flat walking surface with configurable, labeled resource fixtures.

    Sugar and water mark patches of the collision plane. Their concentrations
    are fixture parameters. Odor is a bounded stationary geometric field in
    arbitrary intensity units. The phase defines no receptor or feeding model.
    """

    def __init__(self, sources=DEFAULT_SOURCES):
        super().__init__()
        self.sources = tuple(sources)
        if len({source.kind for source in self.sources}) != len(self.sources):
            raise ValueError("Use one source per kind in this arena version")
        assets = self.root_element.asset
        # FlatTerrain creates one unnamed checker texture.
        texture = assets.find_all("texture")[0]
        texture.rgb1 = (0.29, 0.34, 0.34)
        texture.rgb2 = (0.36, 0.41, 0.40)
        grid = assets.find("material", "grid")
        grid.texrepeat = (56, 56)
        grid.reflectance = 0.0
        world = self.root_element.worldbody
        for source in self.sources:
            color = SOURCE_RGB[source.kind]
            center = (source.x_mm, source.y_mm, 0.017)
            # Sites are visual only and cannot add collision pairs.
            world.add("site", name=f"{source.kind}_patch", type="cylinder",
                      pos=center, size=(source.radius_mm, 0.009), rgba=(*color, 0.83))
            world.add("site", name=f"{source.kind}_rim", type="cylinder",
                      pos=(source.x_mm, source.y_mm, 0.009),
                      size=(source.radius_mm + 0.09, 0.006), rgba=(*color, 0.34))
            if source.kind == "odor":
                world.add("site", name="odor_emitter", type="sphere",
                          pos=(source.x_mm, source.y_mm, 0.35),
                          size=(0.35,), rgba=(*color, 0.92))

    @property
    def odor_dimensions(self):
        return 1

    def get_olfaction(self, sensor_pos):
        intensity = np.zeros(len(sensor_pos))
        for source in self.sources:
            if source.kind == "odor":
                delta = sensor_pos - (source.x_mm, source.y_mm, 0.35)
                intensity += source.strength / (
                    1 + np.einsum("ij,ij->i", delta, delta) / source.radius_mm**2
                )
        return intensity[None, :]


def scripted_motor(tick):
    """Small scripted changes in gait amplitude, held by the bridge."""
    if 20_000 <= tick < 25_000:
        return (0.85, 1.0)
    if 55_000 <= tick < 60_000:
        return (1.0, 0.85)
    if 80_000 <= tick < 84_000:
        return (0.7, 0.7)
    return (1.0, 1.0)


class Body:
    """Owns the physical fly, peripheral controller and local sensors."""

    def __init__(self, seed=0, sources=DEFAULT_SOURCES):
        self.seed = seed
        self.tick = 0
        self.fault = None
        self.arena = SensoryArena(sources)
        fly = Fly(enable_olfaction=True, enable_adhesion=True, init_pose="stretch",
                  control="position")
        self.sim = SingleFlySimulation(fly=fly, arena=self.arena, cameras=[],
                                       timestep=TICK_SECONDS)
        self.model = self.sim.physics.model.ptr
        self.data = self.sim.physics.data.ptr
        self.ground = self.sim.physics.model.name2id("ground", "geom")
        self.tarsi = {}
        for geom in range(self.model.ngeom):
            body = int(self.model.geom_bodyid[geom])
            name = (self.sim.physics.model.id2name(body, "body") or "").split("/")[-1]
            if len(name) == 9 and name[-7:-1] == "Tarsus":
                self.tarsi[geom] = name[:2]
        self.resources = {source.kind: source for source in self.arena.sources
                          if source.kind in ("sugar", "water")}
        self.state_size = mujoco.mj_stateSize(self.model, STATE_SPEC)
        self.cpg = make_cpg(TICK_SECONDS, seed)
        self.steps = PreprogrammedSteps()
        self.cpg.random_state.seed(seed)
        self.cpg.reset()
        self.observation, _ = self.sim.reset(seed=seed)
        self.has_flipped = False
        self.contacts = self._patch_contacts()
        self.contact_edges = []

    def _patch_contacts(self):
        contacts = set()
        for contact in self.data.contact:
            if contact.exclude or contact.efc_address < 0:
                continue
            if contact.geom1 == self.ground:
                leg = self.tarsi.get(contact.geom2)
            elif contact.geom2 == self.ground:
                leg = self.tarsi.get(contact.geom1)
            else:
                continue
            if leg is None:
                continue
            x, y = contact.pos[:2]
            for kind, source in self.resources.items():
                if (x - source.x_mm)**2 + (y - source.y_mm)**2 <= source.radius_mm**2:
                    contacts.add((kind, leg))
        return contacts

    def _contact(self, pair, edge=None):
        kind, leg = pair
        event = {"source": kind, "kind": kind, "organ": "tarsus", "leg": leg,
                 "side": "left" if leg[0] == "L" else "right"}
        field = "concentration_mM" if kind == "sugar" else "osmolality_mOsm_per_kg"
        event[field] = self.resources[kind].strength
        if edge:
            event.update(tick=self.tick, edge=edge)
        return event

    def sense(self):
        return {
            "tick": self.tick,
            "position_mm": self.observation["fly"][0].tolist(),
            "flipped": self.has_flipped,
            "odor": {"tick": self.tick, "channel": "synthetic_fixture",
                     "unit": "arbitrary_intensity", "sensor_order": list(SENSOR_ORDER),
                     "values": self.observation["odor_intensity"][0].tolist()},
            "contacts": [self._contact(pair) for pair in sorted(self.contacts)],
            "contact_edges": list(self.contact_edges),
        }

    def advance(self, end, motor):
        if self.fault is not None:
            raise BodyFault(self.fault)
        if type(end) is not int or end <= self.tick:
            raise ValueError("Expected a strictly later integer end tick")
        if (len(motor) != 2 or not all(isinstance(value, Real) and not isinstance(value, bool)
                                       and math.isfinite(value) and 0 <= value <= 1
                                       for value in motor)):
            raise ValueError("Expected finite left/right drive values in [0, 1]")
        self.cpg.intrinsic_amps[:] = np.repeat(motor, 3)
        self.contact_edges = []
        try:
            while self.tick < end:
                self.cpg.step()
                joints, adhesion = [], []
                for i, leg in enumerate(self.steps.legs):
                    phase = self.cpg.curr_phases[i]
                    joints.append(self.steps.get_joint_angles(
                        leg, phase, self.cpg.curr_magnitudes[i]
                    ))
                    adhesion.append(
                        self.cpg.intrinsic_amps[i] == 0
                        or self.steps.get_adhesion_onoff(leg, phase)
                    )
                action = {"joints": np.concatenate(joints),
                          "adhesion": np.asarray(adhesion, dtype=int)}
                if not np.isfinite(action["joints"]).all():
                    raise BodyFault("Nonfinite joint targets")
                observation, _, terminated, truncated, info = self.sim.step(action)
                self.tick += 1
                self.has_flipped |= bool(info["flip"])
                if terminated or truncated:
                    raise BodyFault(f"FlyGym terminated/truncated at tick {self.tick}")
                if not all(np.isfinite(value).all() for value in observation.values()):
                    raise BodyFault(f"Nonfinite observation at tick {self.tick}")
                self.observation = observation
                current = self._patch_contacts()
                for pair in sorted(self.contacts - current):
                    self.contact_edges.append(self._contact(pair, "exit"))
                for pair in sorted(current - self.contacts):
                    self.contact_edges.append(self._contact(pair, "enter"))
                self.contacts = current
            self._assert_tick()
            if not np.isfinite(self.render_state()).all():
                raise BodyFault(f"Nonfinite integration state at tick {self.tick}")
        except Exception as exc:
            self.fault = f"{type(exc).__name__} at tick {self.tick}: {exc}"
            raise BodyFault(self.fault) from exc
        return self.sense()

    def _assert_tick(self):
        for value in (self.data.time, self.sim.curr_time):
            if not math.isclose(value, self.tick * TICK_SECONDS, abs_tol=1e-8, rel_tol=0):
                raise BodyFault(f"Physics clock {value:.12g}s disagrees with tick {self.tick}")

    def render_state(self):
        state = np.empty(self.state_size, dtype=np.float64)
        mujoco.mj_getState(self.model, self.data, state, STATE_SPEC)
        return state

    def load_render_state(self, state, tick):
        """Read a recorded state for rendering without running the integrator."""
        state = np.asarray(state, dtype=np.float64)
        if state.shape != (self.state_size,) or not np.isfinite(state).all():
            raise ValueError("Invalid recorded MuJoCo integration state")
        if not math.isclose(state[0], tick * TICK_SECONDS, abs_tol=1e-8, rel_tol=0):
            raise ValueError("Recorded MuJoCo state has the wrong timestamp")
        mujoco.mj_setState(self.model, self.data, state, STATE_SPEC)
        # Match dm_control's post-step position/velocity cache for the next Euler tick.
        mujoco.mj_step1(self.model, self.data)
        self.tick = tick
        self.sim.curr_time = float(state[0])

    def snapshot(self):
        if self.fault is not None:
            raise BodyFault(self.fault)
        algo, keys, position, has_gaussian, gaussian = self.cpg.random_state.get_state()
        return {
            "arena": ARENA_VERSION,
            "sources": [vars(source).copy() for source in self.arena.sources],
            "seed": self.seed,
            "tick": self.tick,
            "flygym_time": self.sim.curr_time,
            "integration_state": self.render_state().tolist(),
            "phases": self.cpg.curr_phases.tolist(),
            "magnitudes": self.cpg.curr_magnitudes.tolist(),
            "amplitudes": self.cpg.intrinsic_amps.tolist(),
            "cpg_rng": (algo, keys.tolist(), position, has_gaussian, gaussian),
            "env_rng": self.sim.np_random.bit_generator.state,
            "observation": {key: value.tolist() for key, value in self.observation.items()},
            "adhesion": self.sim.fly._last_adhesion.tolist(),
            "contacts": [list(pair) for pair in sorted(self.contacts)],
            "contact_edges": list(self.contact_edges),
            "flipped": self.has_flipped,
        }

    def restore(self, snapshot):
        if (snapshot["arena"] != ARENA_VERSION or snapshot["seed"] != self.seed
                or snapshot["sources"] != [vars(source) for source in self.arena.sources]):
            raise ValueError("Body checkpoint arena, source configuration or seed mismatch")
        self.load_render_state(snapshot["integration_state"], snapshot["tick"])
        self.sim.curr_time = snapshot["flygym_time"]
        for array, key in [(self.cpg.curr_phases, "phases"),
                           (self.cpg.curr_magnitudes, "magnitudes"),
                           (self.cpg.intrinsic_amps, "amplitudes")]:
            array[:] = snapshot[key]
        self.cpg.random_state.set_state(tuple(snapshot["cpg_rng"]))
        self.sim.np_random.bit_generator.state = snapshot["env_rng"]
        self.observation = {key: np.asarray(value, dtype=np.float32)
                            for key, value in snapshot["observation"].items()}
        self.sim.fly._last_adhesion = np.asarray(snapshot["adhesion"], dtype=int)
        self.contacts = {tuple(pair) for pair in snapshot["contacts"]}
        self.contact_edges = list(snapshot["contact_edges"])
        self.has_flipped = snapshot["flipped"]
        self._assert_tick()
        self.fault = None

    def close(self):
        self.sim.close()
        self.sim.physics.free()
