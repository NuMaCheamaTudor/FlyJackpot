"""Research Studio: HTTP/WebSocket API, live simulation worker lifecycle
(pause/resume/stop, injected failures), export jobs and invalid-input handling.

The server's periodic callbacks (``Studio.pump`` / ``Studio.pump_jobs``) are
called manually. Saved episodes and exports go to a git-ignored scratch
directory inside results/local that is removed afterwards.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shutil
import struct
import time
import uuid

import pytest
import tornado.httpclient
from tornado.testing import AsyncHTTPTestCase, gen_test
from tornado.websocket import websocket_connect

from src.studio import episode as episode_module
from src.studio import server
from src.studio.engine import run_episode
from src.studio.episode import Episode
from src.studio.runner import LiveRun
from src.studio.scenario import ROOT, SCENARIO_DIR, load_scenario

PHASE31 = ROOT / "results/phase31/integrated20.npz"
INVENTORY = ROOT / "data/processed/circuits/inventory_630.parquet"
LIVE_TIMEOUT_S = 90
CRASH_TIMEOUT_S = 20


def wait_until(predicate, timeout, pump=None, interval=0.05):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pump:
            pump()
        if predicate():
            return True
        time.sleep(interval)
    return False


# ===================================================================== runner
def _approach(duration_s=0.05):
    return load_scenario(SCENARIO_DIR / "03-approach-object.json").with_overrides(
        duration_s=duration_s).resolve()


def test_live_run_completes_with_frames_and_checkpoints():
    scenario = _approach(0.05)
    episode = Episode("runner-ok", "studio", {}, scenario)
    run = LiveRun(scenario, episode)
    try:
        assert episode.status in ("starting", "running")
        assert wait_until(run.drain, LIVE_TIMEOUT_S), "worker never finished"
        assert episode.status == "complete" and episode.error is None
        assert episode.ticks == [0, 100, 200, 300, 400, 500]
        assert run.stats["ticks"] == 500 and run.stats["peak_rss_bytes"] > 0
        assert [c["tick"] for c in episode.checkpoints] == [0]
        assert len(episode.meta["rss_bytes"]) == episode.n_frames
    finally:
        run.close()


def test_live_run_matches_in_process_engine():
    """The worker process produces the same physics states as an in-process run."""
    scenario = _approach(0.05)
    episode = Episode("runner-same", "studio", {}, scenario)
    run = LiveRun(scenario, episode)
    try:
        assert wait_until(run.drain, LIVE_TIMEOUT_S)
    finally:
        run.close()
    frames, *_ = run_episode(scenario)
    assert episode.ticks == [f["tick"] for f in frames]
    for state, frame in zip(episode.states, frames):
        assert (state == frame["state"]).all()


def test_worker_exception_reported_as_failure():
    """A Python exception inside the worker is reported with its traceback."""
    scenario = replace(_approach(), seed=-5)          # bypasses validation in this process
    episode = Episode("runner-exc", "studio", {}, scenario)
    run = LiveRun(scenario, episode)
    try:
        assert wait_until(run.drain, LIVE_TIMEOUT_S)
        assert episode.status == "failed"
        assert "seed" in episode.error and "ScenarioError" in episode.meta["traceback"]
    finally:
        run.close()


def test_unknown_runner_command_rejected():
    scenario = _approach(0.05)
    episode = Episode("runner-cmd", "studio", {}, scenario)
    run = LiveRun(scenario, episode)
    try:
        with pytest.raises(ValueError):
            run.command("explode")
        assert wait_until(run.drain, LIVE_TIMEOUT_S)
    finally:
        run.close()


def test_crashed_worker_reported_as_failure_with_partial_frames():
    scenario = _approach(0.1)
    episode = Episode("runner-crash", "studio", {}, scenario)
    run = LiveRun(scenario, episode, {"fail_at_tick": 300})
    try:
        finished = wait_until(run.drain, CRASH_TIMEOUT_S)
        assert not run.process.is_alive() and run.process.exitcode == 17
        assert 0 < episode.n_frames < 11          # partial frames are kept
        assert episode.ticks[-1] == 300
        assert finished, f"drain() never reported completion (status {episode.status!r})"
        assert episode.status == "failed"
        assert "exit code 17" in episode.error
    finally:
        run.close()


# ===================================================================== server
class StudioServerTest(AsyncHTTPTestCase):
    """End-to-end API tests against a real tornado application."""

    scratch: Path
    _saved_globals: dict
    _live_id = None

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.scratch = ROOT / "results/local/studio" / f"pytest-server-{uuid.uuid4().hex[:8]}"
        (cls.scratch / "episodes").mkdir(parents=True)
        (cls.scratch / "exports").mkdir(parents=True)
        cls._saved_globals = {"episode_dir": episode_module.EPISODE_DIR,
                              "export_dir": server.EXPORT_DIR, "studio": server.STUDIO}
        episode_module.EPISODE_DIR = cls.scratch / "episodes"
        server.EXPORT_DIR = cls.scratch / "exports"
        server.STUDIO = server.Studio()

    @classmethod
    def tearDownClass(cls):
        studio = server.STUDIO
        for run in list(studio.runs.values()):
            run.close()
        for job in studio.jobs.values():
            if job["process"].is_alive():
                job["process"].terminate()
            job["conn"].close()
        for scene in list(studio.scenes.values()):
            scene.close()
        episode_module.EPISODE_DIR = cls._saved_globals["episode_dir"]
        server.EXPORT_DIR = cls._saved_globals["export_dir"]
        server.STUDIO = cls._saved_globals["studio"]
        shutil.rmtree(cls.scratch, ignore_errors=True)
        super().tearDownClass()

    def get_app(self):
        return server.make_app()

    def get_async_test_timeout(self):
        return 60

    # ----------------------------------------------------------- helpers
    @property
    def studio(self):
        return server.STUDIO

    def api(self, path, method="GET", body=None, raw=None):
        kwargs = {"method": method, "raise_error": False}
        if method == "POST":
            kwargs["body"] = raw if raw is not None else json.dumps(body or {})
        response = self.fetch(path, **kwargs)
        data = json.loads(response.body) if response.body else None
        return response.code, data

    def assert_error(self, path, code, method="GET", body=None, raw=None, fragment=None):
        status, data = self.api(path, method, body, raw)
        self.assertEqual(status, code, data)
        self.assertIsInstance(data, dict)
        self.assertIn("error", data)
        self.assertTrue(data["error"])
        if fragment:
            self.assertIn(fragment.lower(), data["error"].lower())
        return data

    def pump(self):
        self.studio.pump()
        self.studio.pump_jobs()

    def in_process_episode(self):
        """A completed episode computed in-process (no worker), for rendering tests."""
        if "unit-render" not in self.studio.episodes:
            scenario = _approach(0.05)
            frames, events, checkpoints, _ = run_episode(scenario)
            episode = Episode("unit-render", "studio", {"name": "unit"}, scenario)
            for frame in frames:
                episode.add_frame(frame)
            episode.events = events
            self.studio.episodes[episode.id] = episode
        return self.studio.episodes["unit-render"]

    def live_episode(self):
        """Run one short edited live episode through the API (shared by tests)."""
        cls = type(self)
        if cls._live_id is None:
            objects = [{"id": "bead", "kind": "bead", "x": 1.5, "y": 1.0, "size": 0.45},
                       {"id": "extra-block", "kind": "block", "x": 6, "y": -6, "size": 0.6,
                        "height": 0.5}]
            status, data = self.api("/api/runs", "POST",
                                    {"scenario_id": "approach-object", "seed": 9,
                                     "duration_s": 0.05, "objects": objects})
            self.assertEqual(status, 201, data)
            episode_id = data["episode"]["id"]
            self.assertTrue(wait_until(lambda: episode_id not in self.studio.runs,
                                       LIVE_TIMEOUT_S, self.pump))
            cls._live_id = episode_id
        return cls._live_id

    # ------------------------------------------------------------- state
    def test_state_lists_scenarios_and_cameras(self):
        status, data = self.api("/api/state")
        self.assertEqual(status, 200)
        ids = {s["id"] for s in data["scenarios"]}
        self.assertEqual(ids, {s.id for s in self.studio.scenarios.values()})
        self.assertGreaterEqual(len(ids), 7)
        self.assertIn("cinematic", data["cameras"])
        self.assertIsInstance(data["episodes"], list)

    def test_system_metrics(self):
        status, data = self.api("/api/system")
        self.assertEqual(status, 200)
        self.assertGreater(data["server_rss_bytes"], 0)
        self.assertIn("render_ms_mean", data)

    # --------------------------------------------------------- scenarios
    def test_scenario_layout_per_seed(self):
        s3, a = self.api("/api/scenarios/randomized-layout?seed=3")
        s3b, b = self.api("/api/scenarios/randomized-layout?seed=3")
        s4, c = self.api("/api/scenarios/randomized-layout?seed=4")
        self.assertEqual((s3, s3b, s4), (200, 200, 200))
        self.assertEqual(a, b)
        self.assertNotEqual(a["layout_sha256"], c["layout_sha256"])
        self.assertIsNone(a["scenario"]["random_layout"])
        self.assertEqual(a["scenario"]["seed"], 3)
        self.assertGreater(len(a["scenario"]["objects"]), 0)

    def test_scenario_errors(self):
        self.assert_error("/api/scenarios/does-not-exist", 404)
        self.assert_error("/api/scenarios/randomized-layout?seed=abc", 400)
        self.assert_error("/api/scenarios/randomized-layout?seed=-1", 400, fragment="seed")

    # -------------------------------------------------------------- runs
    def test_run_rejects_invalid_requests_without_spawning(self):
        before = dict(self.studio.runs)
        url = "/api/runs"
        self.assert_error(url, 400, "POST", raw="{not json", fragment="JSON")
        self.assert_error(url, 400, "POST", raw="[1, 2]", fragment="JSON object")
        self.assert_error(url, 400, "POST", {}, fragment="unknown scenario")
        self.assert_error(url, 400, "POST", {"scenario_id": "nope"}, fragment="unknown scenario")
        self.assert_error(url, 400, "POST", {"scenario_id": "recorded-c0"}, fragment="replayed")
        base = {"scenario_id": "approach-object"}
        for override, fragment in (
                ({"seed": True}, "seed"), ({"seed": "7"}, "seed"), ({"seed": -3}, "seed"),
                ({"duration_s": 0.12345}, "whole number"), ({"duration_s": 99}, "duration_s"),
                ({"duration_s": "1"}, "duration_s"),
                ({"objects": [{"id": "x", "kind": "laser", "x": 1, "y": 1}]}, "unknown kind"),
                ({"objects": [{"id": "x", "kind": "pillar", "x": 50, "y": 0}]}, "outside"),
                ({"objects": [{"id": "x"}]}, None), ({"objects": [7]}, None),
                ({"start": {"x": 2.5, "y": 2.5}}, "overlaps"), ({"start": {"q": 1}}, None),
                ({"start": {"x": 100}}, "start.x"), ({"fail_at_tick": "soon"}, None)):
            self.assert_error(url, 400, "POST", {**base, **override}, fragment=fragment)
        self.assertEqual(dict(self.studio.runs), before)

    def test_command_on_unknown_or_finished_episode(self):
        self.assert_error("/api/runs/no-such-episode/pause", 409, "POST")
        episode_id = self.live_episode()
        for command in ("pause", "resume", "stop"):
            self.assert_error(f"/api/runs/{episode_id}/{command}", 409, "POST")

    def test_live_run_end_to_end(self):
        episode_id = self.live_episode()
        status, info = self.api(f"/api/episodes/{episode_id}")
        self.assertEqual(status, 200)
        self.assertEqual(info["status"], "complete")
        self.assertFalse(info["live"])
        self.assertEqual(info["frames"], 6)
        self.assertTrue(info["meta"]["edited"])
        self.assertEqual(info["seed"], 9)
        objects = {o["id"]: o for o in info["scenario"]["objects"]}
        self.assertEqual(set(objects), {"bead", "extra-block"})
        self.assertEqual((objects["bead"]["x"], objects["bead"]["y"]), (1.5, 1.0))
        self.assertTrue(info["path"].startswith("results/local/studio/pytest-server-"))
        saved = ROOT / info["path"]
        self.assertTrue((saved / "episode.npz").exists())
        validation = info["meta"]["validation"]
        self.assertEqual(len(validation), len(self.studio.scenarios["approach-object"]
                                              .validation))
        # Telemetry polling with ?since.
        status, full = self.api(f"/api/episodes/{episode_id}/telemetry")
        self.assertEqual(status, 200)
        self.assertEqual(full["tick"], [0, 100, 200, 300, 400, 500])
        self.assertEqual(len(full["rss_bytes"]), 6)
        status, tail = self.api(f"/api/episodes/{episode_id}/telemetry?since=4")
        self.assertEqual(tail["tick"], [400, 500])
        self.assertEqual(tail["pos"], full["pos"][4:])
        self.assertEqual(tail["since"], 4)
        self.assertEqual(tail["n_frames"], 6)
        status, empty = self.api(f"/api/episodes/{episode_id}/telemetry?since=60")
        self.assertEqual(empty["tick"], [])
        # A fresh Studio finds the saved episode on disk (reload by id).
        server.STUDIO.episodes.pop(episode_id)
        status, again = self.api(f"/api/episodes/{episode_id}")
        self.assertEqual(status, 200)
        self.assertEqual(again["frames"], 6)
        self.assertIn("Saved studio episode", again["provenance"])

    def test_pause_resume_stop(self):
        status, data = self.api("/api/runs", "POST",
                                {"scenario_id": "free-exploration", "duration_s": 3.0})
        self.assertEqual(status, 201, data)
        episode_id = data["episode"]["id"]
        episode = self.studio.episodes[episode_id]
        try:
            self.assert_error(f"/api/runs/{episode_id}/teleport", 400, "POST")
            self.assertTrue(wait_until(lambda: episode.n_frames >= 2, LIVE_TIMEOUT_S, self.pump))
            status, _ = self.api(f"/api/runs/{episode_id}/pause", "POST")
            self.assertEqual(status, 200)
            self.assertTrue(wait_until(lambda: episode.status == "paused", 30, self.pump))
            time.sleep(0.3)
            self.pump()
            frozen = episode.n_frames
            time.sleep(0.8)
            self.pump()
            self.assertEqual(episode.n_frames, frozen, "frames arrived while paused")
            status, _ = self.api(f"/api/runs/{episode_id}/resume", "POST")
            self.assertEqual(status, 200)
            self.assertTrue(wait_until(lambda: episode.n_frames > frozen + 1, 30, self.pump))
            self.assertEqual(episode.status, "running")
            status, data = self.api(f"/api/runs/{episode_id}/stop", "POST")
            self.assertEqual((status, data["status"]), (200, "stopping"))
            self.assertTrue(wait_until(lambda: episode_id not in self.studio.runs, 30,
                                       self.pump))
            self.assertEqual(episode.status, "stopped")
            self.assertTrue(episode.meta["performance"]["stopped_early"])
            self.assertLess(episode.ticks[-1], 30000)
            self.assertIsNotNone(episode.path)    # partial episodes are saved too
        finally:
            run = self.studio.runs.pop(episode_id, None)
            if run:
                run.close()

    def test_injected_worker_crash_reported(self):
        status, data = self.api("/api/runs", "POST", {"scenario_id": "approach-object",
                                                      "duration_s": 0.1, "fail_at_tick": 300})
        self.assertEqual(status, 201, data)
        episode_id = data["episode"]["id"]
        episode = self.studio.episodes[episode_id]
        try:
            finished = wait_until(lambda: episode_id not in self.studio.runs, CRASH_TIMEOUT_S,
                                  self.pump)
            self.assertTrue(finished, f"crash never reported (status {episode.status!r})")
            status, info = self.api(f"/api/episodes/{episode_id}")
            self.assertEqual(info["status"], "failed")
            self.assertIn("exit code", info["error"])
            self.assertTrue(0 < info["frames"] < 11)
            # The server keeps serving requests.
            self.assertEqual(self.api("/api/state")[0], 200)
        finally:
            run = self.studio.runs.pop(episode_id, None)
            if run:
                run.close()

    # ---------------------------------------------------------- episodes
    def test_unknown_episode_errors(self):
        self.assert_error("/api/episodes/ghost-episode", 404, fragment="unknown episode")
        self.assert_error("/api/episodes/ghost-episode/telemetry", 404)
        self.assert_error("/api/episodes/ghost-episode/export", 404, "POST", {})
        self.assert_error("/api/jobs/nojob", 404)

    def test_telemetry_negative_since(self):
        episode = self.in_process_episode()
        self.assert_error(f"/api/episodes/{episode.id}/telemetry?since=-1", 400)

    def test_telemetry_non_integer_since(self):
        episode = self.in_process_episode()
        self.assert_error(f"/api/episodes/{episode.id}/telemetry?since=abc", 400)

    def test_load_errors(self):
        url = "/api/episodes/load"
        self.assert_error(url, 400, "POST", raw="nope", fragment="JSON")
        self.assert_error(url, 400, "POST", {}, fragment="path")
        self.assert_error(url, 400, "POST", {"path": 42}, fragment="path")
        self.assert_error(url, 404, "POST", {"path": "results/does/not/exist.npz"})
        self.assert_error(url, 400, "POST", {"path": "pyproject.toml"}, fragment="unrecognized")

    def test_load_non_episode_directory(self):
        self.assert_error("/api/episodes/load", 400, "POST", {"path": "configs"})

    @pytest.mark.skipif(not (PHASE31.exists() and INVENTORY.exists()),
                        reason="Phase 3.1 recording or v630 inventory missing")
    def test_load_phase31_recording(self):
        status, data = self.api("/api/episodes/load", "POST",
                                {"path": "results/phase31/integrated20.npz"})
        self.assertEqual(status, 200, data)
        episode_id = data["episode"]["id"]
        self.assertEqual(episode_id, "phase31-integrated20")
        status, info = self.api(f"/api/episodes/{episode_id}")
        self.assertEqual(status, 200)
        self.assertTrue(info["meta"]["manifest_verified"])
        self.assertIn("Whole C0", info["population"]["groups"])
        status, telemetry = self.api(f"/api/episodes/{episode_id}/telemetry?since=10")
        self.assertTrue(all(h is not None for h in telemetry["heading"]))
        self.assert_error("/api/runs", 400, "POST", {"scenario_id": "recorded-c0"})

    # ------------------------------------------------------------ export
    def test_export_validation(self):
        episode = self.in_process_episode()   # never saved -> not exportable
        self.assert_error(f"/api/episodes/{episode.id}/export", 400, "POST", {},
                          fragment="saved")
        live = self.live_episode()
        url = f"/api/episodes/{live}/export"
        self.assert_error(url, 400, "POST", {"camera": "drone"}, fragment="camera")
        self.assert_error(url, 400, "POST", {"fps": "fast"})
        self.assert_error(url, 400, "POST", raw="{", fragment="JSON")

    def test_export_job_success_and_failure(self):
        live = self.live_episode()
        url = f"/api/episodes/{live}/export"
        status, data = self.api(url, "POST", {"camera": "top", "fps": 20, "width": 160,
                                              "height": 120})
        self.assertEqual(status, 202, data)
        good = data["job"]
        status, bad = self.api(url, "POST", {"camera": "follow", "fps": 0, "width": 160,
                                             "height": 120})
        self.assertEqual(status, 202, bad)       # validated inside the export process
        bad = bad["job"]
        done = lambda: all(self.studio.jobs[j]["status"] != "running" for j in (good, bad))
        self.assertTrue(wait_until(done, LIVE_TIMEOUT_S, self.pump))
        status, job = self.api(f"/api/jobs/{good}")
        self.assertEqual(status, 200)
        self.assertEqual(job["status"], "done", job)
        self.assertEqual(job["progress"], 1.0)
        meta = job["meta"]
        self.assertEqual(meta["video_frames"], 2)            # 0.05 s at 20 fps
        self.assertEqual((meta["width"], meta["height"]), (160, 120))
        output = server.EXPORT_DIR / job["output"]
        self.assertTrue(output.exists() and output.stat().st_size > 500)
        self.assertTrue(output.with_suffix(".json").exists())
        status, job = self.api(f"/api/jobs/{bad}")
        self.assertEqual(job["status"], "failed")
        self.assertIn("fps", job["error"])

    # --------------------------------------------------------- websocket
    def ws_url(self):
        return self.get_url("/ws/render").replace("http://", "ws://")

    @gen_test(timeout=60)
    async def test_websocket_render(self):
        episode = self.in_process_episode()
        conn = await websocket_connect(self.ws_url())
        try:
            request = {"req": 41, "episode": episode.id, "index": 999,
                       "camera": {"azimuth": 120, "elevation": -40, "distance": 8},
                       "width": 320, "height": 200, "quality": 70}
            conn.write_message(json.dumps(request))
            reply = await conn.read_message()
            self.assertIsInstance(reply, bytes)
            req, index, render_ms, encode_ms = struct.unpack("<IIff", reply[:16])
            self.assertEqual(req, 41)
            self.assertEqual(index, episode.n_frames - 1)       # clamped
            self.assertGreaterEqual(render_ms, 0)
            self.assertEqual(reply[16:18], b"\xff\xd8")          # JPEG
            # Camera switching: a different camera gives a different image.
            conn.write_message(json.dumps({**request, "req": 42, "index": 1,
                                           "camera": {"azimuth": 0, "elevation": -89,
                                                      "distance": 20}}))
            other = await conn.read_message()
            self.assertEqual(struct.unpack("<IIff", other[:16])[:2], (42, 1))
            self.assertNotEqual(other[16:], reply[16:])
        finally:
            conn.close()

    @gen_test(timeout=60)
    async def test_websocket_bad_requests_get_json_errors(self):
        episode = self.in_process_episode()
        conn = await websocket_connect(self.ws_url())
        try:
            for message, req in (("{broken", None),
                                 (json.dumps({"req": 1}), 1),
                                 (json.dumps({"req": 2, "episode": "ghost"}), 2),
                                 (json.dumps({"req": 3, "episode": episode.id,
                                              "index": "first"}), 3),
                                 (json.dumps({"req": 4, "episode": episode.id,
                                              "camera": {"lookat": "here"}}), 4),
                                 (json.dumps([1, 2]), None)):
                conn.write_message(message)
                reply = await conn.read_message()
                self.assertIsInstance(reply, str, message)
                data = json.loads(reply)
                self.assertTrue(data["error"], message)
                self.assertEqual(data["req"], req)
            # The connection survives errors.
            conn.write_message(json.dumps({"req": 5, "episode": episode.id, "index": 0,
                                           "width": 160, "height": 120}))
            reply = await conn.read_message()
            self.assertIsInstance(reply, bytes)
        finally:
            conn.close()

    @gen_test(timeout=30)
    async def test_websocket_rejects_foreign_origin(self):
        request = tornado.httpclient.HTTPRequest(self.ws_url(),
                                                 headers={"Origin": "http://evil.example"})
        with self.assertRaises(tornado.httpclient.HTTPClientError) as info:
            await websocket_connect(request)
        self.assertEqual(info.exception.code, 403)
