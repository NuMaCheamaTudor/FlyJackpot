"""Research Studio: episode storage, playback synchronization, timeline
seeking, camera presets, offscreen rendering, MP4 export, automated scenario
checks and read-only Phase 3.1 playback."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from src.studio import episode as episode_module
from src.studio.engine import run_episode
from src.studio.episode import (Episode, TELEMETRY_FIELDS, list_saved_episodes, load_episode,
                                load_studio_episode)
from src.studio.render import CAMERA_PRESETS, Scene, cinematic_camera, preset_camera
from src.studio.scenario import ROOT, SCENARIO_DIR, load_scenario
from src.studio.validate import CHECKS, evaluate

PHASE31 = ROOT / "results/phase31/integrated20.npz"
INVENTORY = ROOT / "data/processed/circuits/inventory_630.parquet"


def build_episode(scenario, frames, events, checkpoints=(), episode_id="unit-episode"):
    episode = Episode(episode_id, "studio", {"name": scenario.name, "seed": scenario.seed,
                                             "scenario_id": scenario.id}, scenario.resolve())
    for frame in frames:
        episode.add_frame(frame)
    episode.events = list(events)
    episode.checkpoints = list(checkpoints)
    return episode


@pytest.fixture(scope="module")
def recorded():
    """A real 0.06 s approach episode (7 frames at 10 ms)."""
    scenario = load_scenario(SCENARIO_DIR / "03-approach-object.json").with_overrides(
        duration_s=0.06)
    frames, events, checkpoints, _ = run_episode(scenario, checkpoint_every=200)
    return scenario, frames, events, checkpoints


@pytest.fixture()
def episode(recorded):
    scenario, frames, events, checkpoints = recorded
    return build_episode(scenario, copy.deepcopy(frames), events, checkpoints)


@pytest.fixture(scope="module")
def scene(recorded):
    scenario, frames, events, checkpoints = recorded
    scene = Scene(build_episode(scenario, frames, events, checkpoints))
    yield scene
    scene.close()


# ============================================================ synchronization
def test_frame_at_tick_boundaries(episode):
    assert episode.ticks == [0, 100, 200, 300, 400, 500, 600]
    assert episode.frame_at_tick(-50) == 0
    assert episode.frame_at_tick(0) == 0
    assert episode.frame_at_tick(99) == 0
    assert episode.frame_at_tick(100) == 1
    assert episode.frame_at_tick(150) == 1
    assert episode.frame_at_tick(599) == 5
    assert episode.frame_at_tick(600) == 6
    assert episode.frame_at_tick(10**9) == 6
    for index, tick in enumerate(episode.ticks):
        assert episode.frame_at_tick(tick) == index


def test_states_and_telemetry_stay_aligned(episode, recorded):
    _, frames, _, _ = recorded
    assert episode.n_frames == len(frames) == len(episode.states)
    for name in TELEMETRY_FIELDS:
        assert len(episode.frames[name]) == episode.n_frames, name
    for i, frame in enumerate(frames):
        assert np.array_equal(episode.states[i], frame["state"])
        assert episode.frames["pos"][i] == frame["pos"]
        assert episode.frames["tick"][i] == frame["tick"]


def test_telemetry_since_slicing(episode):
    full = episode.telemetry()
    assert full["since"] == 0 and full["n_frames"] == 7 and full["tick"] == episode.ticks
    part = episode.telemetry(4)
    assert part["since"] == 4 and part["n_frames"] == 7
    for name in TELEMETRY_FIELDS:
        assert part[name] == full[name][4:], name
    beyond = episode.telemetry(50)
    assert all(beyond[name] == [] for name in TELEMETRY_FIELDS)
    # Incremental polling reassembles the full stream.
    rebuilt = episode.telemetry(0)["tick"][:3] + episode.telemetry(3)["tick"]
    assert rebuilt == episode.ticks
    json.dumps(full, allow_nan=False)


def test_summary_and_describe_serializable(episode):
    summary = episode.summary()
    assert summary["frames"] == 7 and summary["duration_s"] == pytest.approx(0.06)
    described = episode.describe()
    assert described["checkpoints"] == [0, 200, 400]
    assert described["scenario"]["id"] == "approach-object"
    json.dumps(described, allow_nan=False)


# ================================================================ save / load
def test_save_load_roundtrip(episode, tmp_path):
    directory = episode.save(tmp_path / "ep")
    assert {p.name for p in directory.iterdir()} >= {"episode.npz", "episode.json",
                                                     "checkpoints.json.gz"}
    loaded = load_studio_episode(directory)
    assert loaded.id == episode.id and loaded.kind == "studio"
    assert loaded.ticks == episode.ticks
    for a, b in zip(loaded.states, episode.states):
        assert np.array_equal(a, b)
    for name in TELEMETRY_FIELDS:
        if name == "pos" or name == "drive":
            np.testing.assert_array_equal(np.asarray(loaded.frames[name]),
                                          np.asarray(episode.frames[name]))
        elif name not in ("wall_s",):
            assert loaded.frames[name] == episode.frames[name], name
    assert loaded.events == json.loads(json.dumps(episode.events))
    assert [c["tick"] for c in loaded.checkpoints] == [0, 200, 400]
    assert loaded.scenario == episode.scenario
    assert loaded.meta["provenance"] == episode_module.PROVENANCE["saved"]
    # Dispatch through load_episode by directory and by episode.json.
    assert load_episode(directory).ticks == episode.ticks
    assert load_episode(directory / "episode.json").ticks == episode.ticks


def test_saved_checkpoint_restores_engine(episode, tmp_path):
    from src.studio.engine import StudioEngine
    loaded = load_studio_episode(episode.save(tmp_path / "ep"))
    engine = StudioEngine(loaded.scenario)
    try:
        engine.restore(loaded.checkpoints[1])
        engine.advance(400)
        assert np.array_equal(engine.integration_state(), loaded.states[4])
    finally:
        engine.close()


def test_tampered_state_stream_rejected(episode, tmp_path):
    directory = episode.save(tmp_path / "ep")
    with np.load(directory / "episode.npz") as pack:
        arrays = {k: pack[k] for k in pack.files}
    arrays["states"][3, 5] += 1e-9
    np.savez_compressed(directory / "episode.npz", **arrays)
    with pytest.raises(ValueError, match="integrity"):
        load_studio_episode(directory)


def test_wrong_format_and_inconsistent_counts_rejected(episode, tmp_path):
    directory = episode.save(tmp_path / "ep")
    meta = json.loads((directory / "episode.json").read_text())
    bad = dict(meta, format="something-else")
    (directory / "episode.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="not a studio episode"):
        load_studio_episode(directory)
    bad = dict(meta, touching=meta["touching"][:-1])
    (directory / "episode.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="inconsistent"):
        load_studio_episode(directory)


def test_load_episode_rejects_unknown_paths(tmp_path):
    other = tmp_path / "notes.txt"
    other.write_text("hello")
    with pytest.raises(ValueError, match="unrecognized"):
        load_episode(other)


def test_only_studio_episodes_are_saved(tmp_path):
    with pytest.raises(ValueError):
        Episode("p", "phase31", {}).save(tmp_path)


@pytest.fixture()
def repo_tmp():
    """Scratch directory inside the repository (results/local is git-ignored);
    episode listings report repository-relative paths."""
    import uuid
    path = ROOT / "results/local/studio" / f"pytest-{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)


def test_list_saved_episodes(episode, repo_tmp, monkeypatch):
    monkeypatch.setattr(episode_module, "EPISODE_DIR", repo_tmp)
    directory = episode.save()                     # default location -> patched dir
    assert directory == repo_tmp / episode.id
    (repo_tmp / "junk").mkdir()
    (repo_tmp / "junk" / "episode.json").write_text("{broken")
    listed = list_saved_episodes()
    studio = [e for e in listed if e["kind"] == "studio"]
    assert [e["id"] for e in studio] == [episode.id]
    assert studio[0]["frames"] == 7
    assert episode.summary()["path"] == str(directory.relative_to(ROOT))


def test_summary_for_episode_outside_repository(episode, tmp_path):
    loaded = load_episode(episode.save(tmp_path / "outside"))
    assert loaded.summary()["frames"] == 7


# ================================================================= validation
def test_evaluate_scenario_checks(episode):
    results = evaluate(episode)
    assert [r["check"] for r in results] == [c["check"] for c in episode.scenario.validation]
    for result in results:
        assert set(result) == {"check", "params", "passed", "value", "detail"}
        assert isinstance(result["passed"], bool)
    no_flip = [r for r in results if r["check"] == "no_flip"]
    assert no_flip and no_flip[0]["passed"]
    json.dumps(results)


def test_evaluate_every_check_runs(episode):
    results = evaluate(episode, [{"check": name} for name in CHECKS])
    assert len(results) == len(CHECKS)
    assert not any(str(r["detail"]).startswith("error") for r in results), results


def test_evaluate_reports_errors_instead_of_raising(episode):
    episode.scenario = None   # in_arena needs the arena size
    results = evaluate(episode, [{"check": "in_arena"}, {"check": "path_length", "min_mm": 0}])
    assert results[0]["passed"] is False and results[0]["detail"].startswith("error")
    assert results[1]["passed"] is True


def test_evaluate_on_synthetic_telemetry(episode):
    episode.events = [{"tick": 0, "type": "interaction_start", "target": "bead", "label": "x"},
                      {"tick": 10, "type": "interaction_end", "touched": True, "label": "y"},
                      {"tick": 20, "type": "waypoint", "label": "z"},
                      {"tick": 30, "type": "mode", "to": "probe", "label": "m"}]
    checks = [{"check": "interactions", "min": 1}, {"check": "interactions", "min": 2},
              {"check": "probe_contact", "min": 1}, {"check": "waypoints", "min": 1},
              {"check": "modes", "include": ["probe"]}, {"check": "modes", "include": ["avoid"]}]
    assert [r["passed"] for r in evaluate(episode, checks)] == [True, False, True, True,
                                                                 True, False]


# ===================================================================== cameras
@pytest.mark.parametrize("preset", [p for p in CAMERA_PRESETS if p != "cinematic"])
def test_preset_camera_parameters(preset):
    for heading in (0.0, 1.0, -2.5):
        cam = preset_camera(preset, [1.0, -2.0, 0.3], heading, t=1.5)
        assert set(cam) == {"azimuth", "elevation", "distance", "lookat"}
        assert all(math.isfinite(cam[k]) for k in ("azimuth", "elevation", "distance"))
        assert -90 <= cam["elevation"] < 0 and cam["distance"] > 0
        assert len(cam["lookat"]) == 3 and all(math.isfinite(v) for v in cam["lookat"])
    top = preset_camera("top", [1, 2, 0], 0.3)
    assert top["lookat"][:2] == [1.0, 2.0] and top["elevation"] < -89


def test_preset_camera_base_and_time():
    a = preset_camera("orbit", [0, 0, 0], 0.0, t=0.0)
    b = preset_camera("orbit", [0, 0, 0], 0.0, t=2.0)
    assert b["azimuth"] - a["azimuth"] == pytest.approx(24.0)
    assert preset_camera("follow", [0, 0, 0], 0.0, base={"distance": 3.0})["distance"] == 3.0
    # Unknown presets fall back to follow rather than failing.
    assert preset_camera("bogus", [0, 0, 0], 0.0) == preset_camera("follow", [0, 0, 0], 0.0)


def test_cinematic_camera_follows_mode(episode):
    from src.studio.controller import MODE_CODE
    pos, heading = episode.frames["pos"][2], episode.frames["heading"][2]
    episode.frames["mode"][2] = MODE_CODE["probe"]
    assert cinematic_camera(episode, 2, 0.0) == preset_camera("close", pos, heading)
    episode.frames["mode"][2] = MODE_CODE["walk"]
    assert cinematic_camera(episode, 2, 0.0) == preset_camera("follow", pos, heading)
    episode.frames["mode"][2] = MODE_CODE["turn"]
    assert cinematic_camera(episode, 2, 1.0)["distance"] == 11.0


def test_render_each_camera(scene, episode):
    images = {}
    pos, heading = episode.frames["pos"][3], episode.frames["heading"][3]
    for preset in CAMERA_PRESETS:
        cam = (cinematic_camera(episode, 3, 0.0) if preset == "cinematic"
               else preset_camera(preset, pos, heading))
        image = scene.render(3, cam, 240, 160)
        assert image.shape == (160, 240, 3) and image.dtype == np.uint8
        assert image.std() > 5, preset     # not a blank frame
        images[preset] = image
    for a in ("follow", "top", "close"):
        for b in ("follow", "top", "close"):
            if a < b:
                assert np.abs(images[a].astype(int) - images[b].astype(int)).mean() > 2, (a, b)


def test_render_seeking_changes_pose_and_is_repeatable(scene):
    cam = {"azimuth": 90, "elevation": -60, "distance": 5, "lookat": [-3.5, -3.0, 0]}
    first = scene.render(0, cam, 200, 160, {"trajectory": False})
    last = scene.render(6, cam, 200, 160, {"trajectory": False})
    again = scene.render(0, cam, 200, 160, {"trajectory": False})
    assert np.array_equal(first, again)
    assert not np.array_equal(first, last)
    scene.set_frame(4)
    assert scene.loaded == 4


def test_render_overlays_toggle(scene):
    cam = preset_camera("top", [-3.5, -3, 0], 0.0, base={"distance": 6})
    plain = scene.render(6, cam, 200, 160, {"trajectory": False, "mode_ring": False,
                                             "target": False})
    decorated = scene.render(6, cam, 200, 160)
    assert not np.array_equal(plain, decorated)


@pytest.mark.parametrize("camera,size", [
    ({"elevation": 1e9, "distance": -5}, (50, 50000)),
    ({"distance": 1e12, "azimuth": -1e6}, (10**6, 10)),
    ({"lookat": [1e6, -1e6, 0]}, (0, 0)),
    ({}, (161, 121)),
])
def test_render_clamps_extreme_values(scene, camera, size):
    image = scene.render(1, camera, *size)
    h, w = image.shape[:2]
    assert 160 <= w <= 1600 and 120 <= h <= 1000
    assert np.isfinite(image).all()


@pytest.mark.parametrize("camera", [{"distance": float("nan")}, {"azimuth": float("inf")}])
def test_render_nonfinite_camera_falls_back(scene, camera):
    image = scene.render(1, camera, 200, 160)
    assert image.max() > 0


def test_scene_rejects_mismatched_states(episode):
    episode.states = [s[:-2] for s in episode.states]
    with pytest.raises(ValueError, match="do not match"):
        Scene(episode)


# ====================================================================== export
FFPROBE = shutil.which("ffprobe")


def _video_frames(path):
    out = subprocess.run([FFPROBE, "-v", "error", "-count_frames", "-select_streams", "v:0",
                          "-show_entries", "stream=nb_read_frames,width,height,codec_name",
                          "-of", "json", str(path)], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)["streams"][0]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_export_short_mp4(episode, tmp_path):
    from src.studio.export import export
    output = tmp_path / "clip.mp4"
    progress = []
    meta = export(episode, output, camera="follow", fps=50, speed=1.0, width=161, height=121,
                  progress=progress.append)
    assert output.exists() and output.stat().st_size > 1000
    assert not (tmp_path / "clip.partial.mp4").exists()
    sidecar = json.loads(output.with_suffix(".json").read_text())
    assert sidecar["mp4_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    # 0.06 s at 50 fps -> samples at 0, 20, 40, 60 ms.
    expected = [episode.frame_at_tick(round(t * 1e4)) for t in np.arange(0, 0.06 + 1e-9, 0.02)]
    assert meta["video_frames"] == len(expected) == 4
    assert meta["distinct_recorded_frames"] == len(set(expected))
    assert meta["first_tick"] == 0 and meta["last_tick"] == episode.ticks[-1]
    assert (meta["width"], meta["height"]) == (160, 120)   # forced even for H.264
    assert progress and progress[-1] == 1.0
    if FFPROBE:
        stream = _video_frames(output)
        assert stream["codec_name"] == "h264"
        assert int(stream["nb_read_frames"]) == meta["video_frames"]
        assert (stream["width"], stream["height"]) == (160, 120)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_export_speed_changes_sampling(episode, tmp_path):
    from src.studio.export import export
    slow = export(episode, tmp_path / "slow.mp4", camera="top", fps=20, speed=0.5,
                  width=160, height=120)
    fast = export(episode, tmp_path / "fast.mp4", camera="cinematic", fps=20, speed=2.0,
                  width=160, height=120)
    # 0.06 s of recording: 0.12 s of video at half speed, 0.03 s at double speed.
    # Video frame k shows the last recorded frame at or before k / fps * speed.
    def sampled(fps, speed):
        times = np.arange(0, 0.06 / speed + 1e-9, 1 / fps)
        return [episode.ticks[episode.frame_at_tick(round(t * speed * 1e4))] for t in times]
    assert sampled(20, 0.5) == [0, 200, 500] and sampled(20, 2.0) == [0]
    assert slow["video_frames"] == 3 and fast["video_frames"] == 1
    assert slow["last_tick"] == 500 and fast["last_tick"] == 0


@pytest.mark.parametrize("kwargs,fragment", [
    ({"camera": "drone"}, "camera"), ({"fps": 0}, "fps"), ({"fps": 120}, "fps"),
    ({"speed": 0.0}, "speed"), ({"speed": float("nan")}, "speed"),
])
def test_export_rejects_bad_options(episode, tmp_path, kwargs, fragment):
    from src.studio.export import export
    with pytest.raises(ValueError, match=fragment):
        export(episode, tmp_path / "bad.mp4", **kwargs)
    assert not (tmp_path / "bad.mp4").exists()


def test_export_rejects_single_frame_episode(recorded, tmp_path):
    from src.studio.export import export
    scenario, frames, events, _ = recorded
    tiny = build_episode(scenario, frames[:1], events)
    with pytest.raises(ValueError, match="two frames"):
        export(tiny, tmp_path / "tiny.mp4")


# ================================================================== phase 3.1
needs_phase31 = pytest.mark.skipif(not (PHASE31.exists() and INVENTORY.exists()),
                                   reason="Phase 3.1 recording or v630 inventory missing")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def phase31():
    sidecars = [PHASE31, PHASE31.with_suffix(".json"), PHASE31.with_suffix(".windows.jsonl.gz")]
    before = {p: _sha(p) for p in sidecars if p.exists()}
    episode = load_episode(PHASE31.relative_to(ROOT))
    after = {p: _sha(p) for p in before}
    return episode, before, after


@needs_phase31
def test_phase31_loads_read_only_with_manifest(phase31):
    episode, before, after = phase31
    assert before == after                 # nothing written back
    assert episode.kind == "phase31" and episode.id == "phase31-integrated20"
    assert episode.meta["manifest_verified"] is True
    assert episode.meta["brain_active"] is True
    assert episode.meta["spikes"] > 0
    assert episode.meta["provenance"] == episode_module.PROVENANCE["phase31"]
    assert episode.n_frames > 100 and episode.ticks[0] == 0
    assert np.all(np.diff(episode.ticks) > 0)
    with pytest.raises(ValueError):
        episode.save()


@needs_phase31
def test_phase31_population_and_runtime(phase31):
    episode, _, _ = phase31
    population = episode.population
    assert population and "Whole C0" in population["groups"]
    bins = population["bin_ticks"]
    assert bins[0] == 0 and bins[-1] == episode.ticks[-1]
    whole = population["groups"]["Whole C0"]
    assert len(whole) == len(bins) - 1
    assert sum(whole) == episode.meta["spikes"]
    for counts in population["groups"].values():
        assert len(counts) == len(whole) and all(c <= w for c, w in zip(counts, whole))
    if episode.runtime is not None:
        assert episode.runtime and episode.frames["wall_s"][0] == 0.0
        walls = [w for w in episode.frames["wall_s"] if w is not None]
        assert walls == sorted(walls)
    for event in episode.events:
        assert 0 <= event["tick"] <= episode.ticks[-1] and event["label"]


@needs_phase31
def test_phase31_scene_derives_kinematics_and_renders(phase31):
    episode, _, _ = phase31
    episode = copy.copy(episode)
    episode.frames = {k: list(v) for k, v in episode.frames.items()}
    assert episode.frames["heading"][5] is None
    scene = Scene(episode)
    try:
        scene.derive_kinematics()
        assert all(h is not None and math.isfinite(h) for h in episode.frames["heading"])
        assert all(s is not None and math.isfinite(s) for s in episode.frames["speed"])
        index = episode.frame_at_tick(50000)
        image = scene.render(index, preset_camera("follow", episode.frames["pos"][index],
                                                  episode.frames["heading"][index]), 200, 160)
        assert image.shape == (160, 200, 3) and image.std() > 5
    finally:
        scene.close()


@needs_phase31
def test_phase31_tampered_copy_fails_manifest(tmp_path):
    from src.phase31.replay import Recording
    copy_npz = tmp_path / PHASE31.name
    shutil.copy(PHASE31, copy_npz)
    manifest = json.loads(PHASE31.with_suffix(".json").read_text())
    if manifest.get("format") != "flyjackpot-phase31-v1":
        pytest.skip("recording has no verifiable manifest")
    manifest["pose_stream_sha256"] = "0" * 64
    copy_npz.with_suffix(".json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="integrity"):
        Recording.read(copy_npz)
