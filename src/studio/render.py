"""Offscreen rendering of recorded episodes, with camera presets and overlays.

Rendering never integrates physics: a recorded integration state is loaded
into a separate ``MjData`` and ``mj_forward`` computes the derived quantities
(geometry poses, contact points) needed for drawing.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from src.studio.controller import MODES

STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
MAX_W, MAX_H = 1600, 1000
MODE_RGBA = {
    "walk": (0.43, 0.86, 0.74, 0.55), "turn": (0.66, 0.50, 0.95, 0.6),
    "approach": (0.33, 0.62, 0.98, 0.6), "avoid": (0.98, 0.60, 0.25, 0.6),
    "stop": (0.95, 0.33, 0.33, 0.65), "probe": (0.99, 0.85, 0.25, 0.75),
    "resume": (0.55, 0.90, 0.45, 0.6), "done": (0.6, 0.6, 0.6, 0.5),
    "recover": (0.95, 0.45, 0.75, 0.65),
}
CAMERA_PRESETS = ("follow", "orbit", "top", "close", "cinematic")


class Scene:
    """A render-only reconstruction of an episode's physics model."""

    def __init__(self, episode):
        self.episode = episode
        self.objects = {}
        if episode.kind == "studio":
            from src.studio.engine import build_simulation
            self._sim, arena, fly = build_simulation(episode.scenario.resolve())
            model = self._sim.physics.model.ptr
            prefix = fly.name
            for name, obj_id in arena.object_geoms.items():
                self.objects[obj_id] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        else:
            from src.phase31.arena import Body
            recording = episode.recording
            self._body = Body(seed=recording.seed, sources=recording.sources)
            self._sim = self._body.sim
            model = self._body.model
            prefix = self._sim.fly.name
        self.model = model
        self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, MAX_W)
        self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, MAX_H)
        self.model.vis.quality.offsamples = 4
        # Visual-only: keep the far clipping plane beyond the zoomed-out camera.
        extent = max(float(self.model.stat.extent), 1e-3)
        self.model.vis.map.zfar = max(float(self.model.vis.map.zfar), 600.0 / extent)
        self.data = mujoco.MjData(model)
        self.thorax = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}/Thorax")
        self.fly_bodies = {b for b in range(model.nbody)
                           if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
                               ).startswith(f"{prefix}/")}
        self.state_size = mujoco.mj_stateSize(model, STATE_SPEC)
        if episode.states and episode.states[0].shape[0] != self.state_size:
            raise ValueError("recorded states do not match the reconstructed physics model")
        self.base_rgba = model.geom_rgba.copy()
        self.renderers = {}
        self.option = mujoco.MjvOption()
        self.loaded = -1

    # ------------------------------------------------------------ state
    def set_frame(self, index):
        if index == self.loaded:
            return
        state = self.episode.states[index]
        mujoco.mj_setState(self.model, self.data, state, STATE_SPEC)
        mujoco.mj_forward(self.model, self.data)
        self.loaded = index

    def thorax_pose(self):
        pos = self.data.xpos[self.thorax].copy()
        rot = self.data.xmat[self.thorax].reshape(3, 3)
        return pos, math.atan2(rot[1, 0], rot[0, 0])

    def derive_kinematics(self):
        """Fill heading/position/speed for recordings that lack them (Phase 3.1)."""
        frames = self.episode.frames
        previous = None
        for i in range(self.episode.n_frames):
            if frames["heading"][i] is not None:
                continue
            self.set_frame(i)
            pos, heading = self.thorax_pose()
            frames["pos"][i] = pos.tolist()
            frames["heading"][i] = heading
            if previous is None:
                frames["speed"][i] = 0.0
            else:
                dt = (self.episode.ticks[i] - self.episode.ticks[i - 1]) * 1e-4
                frames["speed"][i] = float(np.linalg.norm(pos[:2] - previous[:2]) / dt)
            previous = pos
        self.loaded = -1

    def fly_object_contacts(self):
        """Contact points between the fly and scenario objects (after set_frame)."""
        points = []
        geom_body = self.model.geom_bodyid
        targets = {g: o for o, g in self.objects.items()}
        for k in range(self.data.ncon):
            contact = self.data.contact[k]
            g1, g2 = contact.geom1, contact.geom2
            fly1, fly2 = geom_body[g1] in self.fly_bodies, geom_body[g2] in self.fly_bodies
            if fly1 == fly2:
                continue
            other = g2 if fly1 else g1
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, other) or ""
            if other in targets or name.startswith("wall_"):
                points.append((contact.pos.copy(), targets.get(other, "wall")))
        return points

    # ----------------------------------------------------------- render
    def renderer(self, width, height):
        key = (width, height)
        if key not in self.renderers:
            if len(self.renderers) > 3:
                self.renderers.pop(next(iter(self.renderers))).close()
            self.renderers[key] = mujoco.Renderer(self.model, height, width)
        return self.renderers[key]

    def render(self, index, camera, width=1280, height=720, overlays=None):
        overlays = overlays or {}
        width = int(np.clip(width, 160, MAX_W))
        height = int(np.clip(height, 120, MAX_H))
        self.set_frame(index)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        def finite(key, default):
            try:
                value = float(camera.get(key, default))
            except (TypeError, ValueError):
                return default
            return value if math.isfinite(value) else default
        cam.azimuth = finite("azimuth", 135.0) % 360.0
        cam.elevation = float(np.clip(finite("elevation", -35.0), -89.9, 89.9))
        cam.distance = float(np.clip(finite("distance", 9.0), 0.8, 150))
        lookat = camera.get("lookat")
        if lookat is not None:
            lookat = np.asarray(lookat, dtype=float).reshape(-1)  # malformed -> ValueError
            if lookat.shape != (3,):
                raise ValueError("camera lookat must be three numbers")
        ok = lookat is not None and bool(np.all(np.isfinite(lookat)))
        cam.lookat[:] = lookat if ok else self.data.xpos[self.thorax]
        touched = set(self.episode.frames["touching"][index] or [])
        target = self.episode.frames["target"][index]
        self.model.geom_rgba[:] = self.base_rgba
        if overlays.get("highlight", True):
            for obj_id, geom in self.objects.items():
                if obj_id in touched:
                    self.model.geom_rgba[geom] = (1.0, 0.25, 0.35, 1.0)
        option = self.option
        option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = bool(overlays.get("all_contacts"))
        option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = bool(overlays.get("all_contacts"))
        r = self.renderer(width, height)
        r.update_scene(self.data, camera=cam, scene_option=option)
        scene = r.scene
        if overlays.get("trajectory", True):
            self._trajectory(scene, index)
        if overlays.get("mode_ring", True):
            mode = self.episode.frames["mode"][index]
            if mode is not None:
                pos, heading = self.thorax_pose()
                back = 0.45  # centre the disc under the body, not the thorax origin
                _add(scene, mujoco.mjtGeom.mjGEOM_ELLIPSOID, (1.1, 1.1, 0.012),
                     (pos[0] - back * math.cos(heading), pos[1] - back * math.sin(heading), 0.0),
                     np.eye(3), MODE_RGBA[MODES[mode]])
        if overlays.get("contacts", True):
            for pos, _ in self.fly_object_contacts():
                _add(scene, mujoco.mjtGeom.mjGEOM_SPHERE, (0.07, 0.07, 0.07), pos,
                     np.eye(3), (1.0, 0.15, 0.25, 0.95))
        if overlays.get("target", True) and target and target in self.objects:
            geom = self.objects[target]
            top = self.data.geom_xpos[geom].copy()
            top[2] += self.model.geom_rbound[geom] + 0.35
            frm = top + np.array([0, 0, 1.3])
            _arrow(scene, frm, top, (0.99, 0.85, 0.25, 0.9))
        pixels = r.render()
        self.model.geom_rgba[:] = self.base_rgba
        return pixels

    def _trajectory(self, scene, index):
        pos = self.episode.frames["pos"]
        mode = self.episode.frames["mode"]
        step = max(1, -(-index // 120))  # at most ~120 segments (visual only)
        indices = list(range(0, index + 1, step))
        if indices[-1] != index:
            indices.append(index)
        previous = None
        for i in indices:
            p = pos[i]
            if p is None or not np.isfinite(p[0]):
                continue
            point = np.array([p[0], p[1], 0.03])
            if previous is not None and scene.ngeom < scene.maxgeom - 8:
                color = MODE_RGBA[MODES[mode[i]]] if mode[i] is not None else (0.43, 0.86, 0.74, .6)
                geom = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3),
                                    np.zeros(3), np.zeros(9), np.asarray(color[:3] + (0.9,),
                                                                         dtype=np.float32))
                mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.035,
                                     previous, point)
                scene.ngeom += 1
            previous = point

    def close(self):
        for r in self.renderers.values():
            r.close()
        self.renderers.clear()
        try:
            self._sim.close()
        except Exception:
            pass


def _add(scene, kind, size, pos, mat, rgba):
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], kind, np.asarray(size, dtype=float),
                        np.asarray(pos, dtype=float), np.asarray(mat, dtype=float).ravel(),
                        np.asarray(rgba, dtype=np.float32))
    scene.ngeom += 1


def _arrow(scene, start, end, rgba):
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3),
                        np.zeros(9), np.asarray(rgba, dtype=np.float32))
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.22, start, end)
    scene.ngeom += 1


def preset_camera(preset, pos, heading, t=0.0, base=None):
    """Camera parameters for a named preset (shared by export; mirrored in JS)."""
    base = base or {}
    x, y = float(pos[0]), float(pos[1])
    z = float(pos[2]) if len(pos) > 2 and math.isfinite(float(pos[2])) else 0.9
    behind = math.degrees(heading)  # MuJoCo azimuth = viewing direction
    if preset == "top":
        return {"azimuth": 90.0, "elevation": -89.9, "distance": base.get("distance", 30.0),
                "lookat": [x, y, 0.0]}
    if preset == "close":
        return {"azimuth": math.degrees(heading) + 145, "elevation": -18.0, "distance": 4.2,
                "lookat": [x + 0.7 * math.cos(heading), y + 0.7 * math.sin(heading),
                           max(0.5, z - 0.4)]}
    if preset == "orbit":
        return {"azimuth": base.get("azimuth", 135.0) + 12.0 * t, "elevation": -32.0,
                "distance": base.get("distance", 14.0), "lookat": [x, y, 0.3]}
    # follow: behind and above the fly, looking slightly ahead
    return {"azimuth": behind, "elevation": -30.0, "distance": base.get("distance", 9.0),
            "lookat": [x + 1.0 * math.cos(heading), y + 1.0 * math.sin(heading), 0.3]}


def cinematic_camera(episode, index, t):
    """Event-aware replay camera: close-ups during probes, top view on turns."""
    mode = episode.frames["mode"][index]
    name = MODES[mode] if mode is not None else "walk"
    pos, heading = episode.frames["pos"][index], episode.frames["heading"][index] or 0.0
    if name in ("stop", "probe"):
        return preset_camera("close", pos, heading)
    if name == "turn":
        return preset_camera("orbit", pos, heading, t, {"distance": 11.0})
    return preset_camera("follow", pos, heading)
