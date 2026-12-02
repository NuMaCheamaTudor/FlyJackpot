"""Live Phase 1.0 visualization: .venv/bin/mjpython experiments/flygym_live.py.

Space: pause/resume. R/Backspace: seeded fly, controller and camera reset.
Q/Escape or window close: quit. Drag: orbit; scroll: zoom.
The original 0.1 ms physics and upstream CPG are unchanged. Scene updates are
capped at 30 Hz; simulation slows down when compute cannot keep up with real time.
"""
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import sys
import time

# Keep incidental Matplotlib/font caches local, including with the exact launcher.
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
sys.path.insert(0, str(ROOT))

from experiments.flygym_smoke import make_cpg

TIMESTEP = 1e-4
SEED = 0
SCENE_HZ = 30


def make_simulation():
    import numpy as np
    from flygym import Fly, SingleFlySimulation
    from flygym.examples.locomotion import PreprogrammedSteps

    np.random.seed(SEED)
    cpg = make_cpg(TIMESTEP, SEED)
    fly = Fly(enable_adhesion=True, draw_adhesion=True, init_pose="stretch", control="position")
    sim = SingleFlySimulation(fly=fly, cameras=[], timestep=TIMESTEP)
    # Plane XY size only controls rendering: zero draws the already infinite
    # collision plane to the horizon as the fly walks past the default +/-100 mm.
    ground = sim.physics.model.name2id("ground", "geom")
    sim.physics.model.geom_size[ground, :2] = 0
    reset_simulation(sim, cpg)
    return sim, cpg, PreprogrammedSteps()


def reset_simulation(sim, cpg):
    """Replay the original seed, including oscillator phases and fly pose."""
    cpg.random_state.seed(SEED)
    cpg.reset()
    sim.reset(seed=SEED)


def advance(sim, cpg, steps):
    """One exact upstream CPG/action/physics step, without camera rendering/history."""
    import numpy as np

    cpg.step()
    joints, adhesion = [], []
    for i, leg in enumerate(steps.legs):
        joints.append(steps.get_joint_angles(leg, cpg.curr_phases[i], cpg.curr_magnitudes[i]))
        adhesion.append(steps.get_adhesion_onoff(leg, cpg.curr_phases[i]))
    obs, _, terminated, truncated, _ = sim.step({
        "joints": np.array(np.concatenate(joints)),
        "adhesion": np.array(adhesion).astype(int),
    })
    if terminated or truncated:
        raise RuntimeError(f"Physics terminated/truncated at t={sim.curr_time:.6f}s")
    return obs


def follow_camera(viewer, sim):
    import mujoco
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.lookat[:] = sim.physics.bind(sim.fly.thorax).xpos
    viewer.cam.distance = 5.5
    viewer.cam.azimuth = 135
    viewer.cam.elevation = -20


def main():
    import numpy as np
    import mujoco
    import mujoco.viewer

    sim, cpg, steps = make_simulation()
    events = SimpleQueue()
    # Callbacks run on the Cocoa UI thread; all simulation changes stay here.
    def on_key(key):
        if key == 32:
            events.put("pause")
        elif key in (ord("R"), 259):
            events.put("reset")
        elif key in (ord("Q"), 256):
            events.put("quit")

    print("Live NeuroMechFly | Space pause/resume | R/Backspace reset | drag orbit | scroll zoom | Q/Escape quit", flush=True)
    interval = 1 / SCENE_HZ
    paused = False
    rtf = 0.0
    origin = sample_wall = time.perf_counter()
    sample_sim = sim.curr_time
    try:
        # dm_control .ptr exposes the SAME native objects stepped by FlyGym.
        with mujoco.viewer.launch_passive(
            sim.physics.model.ptr, sim.physics.data.ptr,
            key_callback=on_key, show_left_ui=False, show_right_ui=False,
        ) as viewer:
            with viewer.lock():
                follow_camera(viewer, sim)
                viewer.user_scn.ngeom = 1
                label = viewer.user_scn.geoms[0]
                mujoco.mjv_initGeom(label, mujoco.mjtGeom.mjGEOM_LABEL,
                                   np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.ones(4))
            # Viewer initialization is excluded from pacing and measured RTF.
            origin = sample_wall = time.perf_counter()
            while viewer.is_running():
                frame_start = time.perf_counter()
                deadline = frame_start + interval
                reset_requested = False
                try:
                    while True:
                        event = events.get_nowait()
                        if event == "quit":
                            viewer.close()
                            break
                        if event == "pause":
                            paused = not paused
                            origin = frame_start - sim.curr_time
                            sample_wall = frame_start
                            sample_sim, rtf = sim.curr_time, 0.0
                            print("Paused" if paused else "Running", flush=True)
                        elif event == "reset":
                            reset_requested = True
                except Empty:
                    pass
                if not viewer.is_running():
                    break
                # Apply native reset requests first, then restore FlyGym pose/CPG.
                viewer.sync()
                native_reset = sim.physics.data.time < sim.curr_time - TIMESTEP / 2
                if reset_requested or native_reset:
                    with viewer.lock():
                        reset_simulation(sim, cpg)
                        follow_camera(viewer, sim)
                    origin = sample_wall = time.perf_counter()
                    sample_sim, rtf = 0.0, 0.0
                    print("Reset to seed 0, t=0", flush=True)
                if paused:
                    origin = time.perf_counter() - sim.curr_time
                else:
                    # Preserve every 0.1 ms physics step. Never enlarge dt or skip
                    # steps to catch up; limit wall-time batches for responsive UI.
                    target = deadline - origin
                    with viewer.lock():
                        while sim.curr_time < target and time.perf_counter() < deadline:
                            advance(sim, cpg, steps)
                now = time.perf_counter()
                if now - sample_wall >= 1:
                    rtf = (sim.curr_time - sample_sim) / (now - sample_wall)
                    sample_wall, sample_sim = now, sim.curr_time
                    print(f"t={sim.curr_time:.4f}s | RTF={rtf:.3f}x | {'paused' if paused else 'running'}", flush=True)
                with viewer.lock():
                    # Explicit follow is reliable through passive-viewer resets;
                    # leave azimuth/elevation/distance alone for mouse orbit/zoom.
                    position = sim.physics.bind(sim.fly.thorax).xpos
                    viewer.cam.lookat[:] = position
                    label.pos[:] = position + [0, 0, 1.3]
                    rate = "paused" if paused else f"{rtf:.2f}x"
                    label.label = f"{sim.curr_time:.2f}s | {rate}"
                # Scene state reaches the UI on the next loop's single sync.
                time.sleep(max(0, deadline - time.perf_counter()))
    except KeyboardInterrupt:
        pass
    finally:
        sim.close()
        print("Viewer closed; simulation resources released.", flush=True)


if __name__ == "__main__":
    main()
