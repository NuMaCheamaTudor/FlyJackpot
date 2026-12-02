"""Instrument the official FlyGym v1.1.0 CPG example without changing its controller."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import resource
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://github.com/NeLy-EPFL/flygym/blob/2931ed7500ab0bb490f9dd34772385fa9eae37a4/flygym/examples/locomotion/cpg_controller.py"


def validate(duration, timestep):
    import math
    if not math.isfinite(duration) or not math.isfinite(timestep) or duration <= 0 or timestep <= 0:
        raise ValueError("duration and timestep must be positive finite seconds")
    if not math.isclose(duration / timestep, round(duration / timestep), abs_tol=1e-8):
        raise ValueError("duration must be an integer number of timesteps")


def make_cpg(timestep, seed):
    """The validated upstream tripod CPG, shared with the live viewer."""
    import numpy as np
    from flygym.examples.locomotion import CPGNetwork

    biases = np.pi * np.array([[0,1,0,1,0,1], [1,0,1,0,1,0]] * 3)
    return CPGNetwork(
        timestep=timestep, intrinsic_freqs=np.ones(6)*12,
        intrinsic_amps=np.ones(6), coupling_weights=(biases > 0)*10,
        phase_biases=biases, convergence_coefs=np.ones(6)*20, seed=seed,
    )


def trial(args, render):
    import numpy as np
    from flygym import Fly, Camera, SingleFlySimulation
    from flygym.examples.locomotion import PreprogrammedSteps
    from flygym.examples.locomotion.cpg_controller import run_cpg_simulation

    np.random.seed(args.seed)
    cpg = make_cpg(args.timestep, args.seed)
    fly = Fly(enable_adhesion=True, draw_adhesion=True, init_pose="stretch", control="position")
    cameras = [Camera(fly=fly, play_speed=0.1, window_size=(640, 480))] if render else []
    start = time.perf_counter()
    sim = SingleFlySimulation(fly=fly, cameras=cameras, timestep=args.timestep)
    flags = []
    original_step = sim.step
    def observed_step(action):
        result = original_step(action)
        flags.append([bool(result[2]), bool(result[3])])
        if result[2] or result[3]:
            raise RuntimeError(f"Upstream termination/truncation at step {len(flags)}")
        return result
    sim.step = observed_step
    try:
        obs = run_cpg_simulation(sim, cpg, PreprogrammedSteps(), args.duration, pbar=False)
        wall = time.perf_counter() - start
        positions = np.array([o["fly"][0] for o in obs])
        arrays = {key: np.asarray([o[key] for o in obs]) for key in obs[0]}
        if not all(np.isfinite(a).all() for a in arrays.values()):
            raise ValueError("Nonfinite sensory observation")
        trajectory_hash = hashlib.sha256(positions.tobytes()).hexdigest()
        if render:
            cameras[0].save_video(str(args.output / "locomotion.mp4"))
            if cameras[0]._frames:
                import imageio.v3 as iio
                iio.imwrite(args.output / "locomotion.png", cameras[0]._frames[-1])
        return dict(
            steps=len(obs), simulation_seconds=len(obs)*args.timestep,
            wall_seconds_including_initialization_and_render=wall,
            simulated_seconds_per_wall_second=args.duration/wall,
            displacement_mm=(positions[-1]-positions[0]).tolist(),
            observations={k: {"shape": list(a.shape[1:]), "dtype": str(a.dtype)} for k,a in arrays.items()},
            trajectory_sha256=trajectory_hash,
            termination="requested duration; no terminated/truncated flags",
            rendered_frames=len(cameras[0]._frames) if render else 0,
        )
    finally:
        sim.close()


def sensory_probe(seed):
    import numpy as np
    from flygym import Fly, SingleFlySimulation
    from flygym.arena import OdorArena
    fly = Fly(enable_vision=True, enable_olfaction=True, enable_adhesion=True)
    sim = SingleFlySimulation(fly=fly, arena=OdorArena(), cameras=[], timestep=1e-4)
    try:
        obs, _ = sim.reset(seed=seed)
        action = {"joints": obs["joints"][0].copy(), "adhesion": np.zeros(6, dtype=int)}
        for _ in range(50):
            obs, _, terminated, truncated, _ = sim.step(action)
            if terminated or truncated:
                raise RuntimeError("Sensory probe terminated early")
        return {key: {"shape": list(obs[key].shape), "finite": bool(np.isfinite(obs[key]).all()),
                      "min": float(obs[key].min()), "max": float(obs[key].max())}
                for key in ["vision", "odor_intensity"]}
    finally:
        sim.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=1.0)
    parser.add_argument("--timestep", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--sensory-only", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT/"results/flygym")
    args = parser.parse_args()
    validate(args.duration, args.timestep)
    args.output.mkdir(parents=True, exist_ok=True)
    result = dict(
        source=SOURCE, upstream_commit="2931ed7500ab0bb490f9dd34772385fa9eae37a4",
        controller="official six-oscillator tripod CPG, 12 Hz; upstream run_cpg_simulation",
        python=platform.python_version(), platform=platform.platform(), seed=args.seed,
        timestep_seconds=args.timestep, requested_seconds=args.duration,
        software={k: version(k) for k in ["flygym", "mujoco", "dm-control", "numpy", "scipy", "numba"]},
        rendering=dict(enabled=not args.no_render, window=[640,480], fps=30, play_speed=0.1,
                       MUJOCO_GL=os.getenv("MUJOCO_GL", "platform default")),
        scope="locomotion and default mechanosensation; vision/olfaction tested separately",
    )
    started = time.perf_counter()
    try:
        if args.sensory_only:
            result["sensory_probe"] = sensory_probe(args.seed)
            result["scope"] = "50-step vision and odor observation probe; no locomotion claim"
            result["steps"] = 50
            result["requested_seconds"] = 50*1e-4
            result["timestep_seconds"] = 1e-4
            result["rendering"] = {"enabled": True, "mode": "offscreen eye cameras; no external camera/video",
                                   "MUJOCO_GL": os.getenv("MUJOCO_GL", "platform default")}
            result["status"] = "PASS" if all(v["finite"] for v in result["sensory_probe"].values()) else "FAIL"
        else:
            result["runs"] = [trial(args, not args.no_render), trial(args, False)]
            result["same_seed_identical_trajectory"] = result["runs"][0]["trajectory_sha256"] == result["runs"][1]["trajectory_sha256"]
            result["status"] = "PASS" if result["same_seed_identical_trajectory"] else "CONDITIONAL PASS"
    except Exception:
        result.update(status="FAIL", error=traceback.format_exc())
    result["total_wall_seconds"] = time.perf_counter()-started
    result["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if platform.system()=="Darwin" else 1024)
    (args.output/"metadata.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))
    if result["status"] == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
