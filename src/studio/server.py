"""FlyJackpot Research Studio: local HTTP/WebSocket server.

Serves the browser interface, supervises live simulation workers, loads
recorded episodes, renders frames on request and runs video export jobs.
Binds to 127.0.0.1 only.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import os
from pathlib import Path
import struct
import time
import traceback
import uuid

os.environ.setdefault("MPLBACKEND", "Agg")

import cv2
import numpy as np
import psutil
import tornado.ioloop
import tornado.web
import tornado.websocket

from src.studio import STUDIO_VERSION
from src.studio.episode import (EPISODE_DIR, PROVENANCE, Episode, list_saved_episodes,
                                load_episode)
from src.studio.render import CAMERA_PRESETS, Scene
from src.studio.runner import CTX, LiveRun
from src.studio.scenario import ROOT, ScenarioError, list_scenarios
from src.studio.validate import evaluate

WEB = Path(__file__).resolve().parent / "web"
EXPORT_DIR = ROOT / "results/local/studio/exports"


class Studio:
    """Application state shared by all handlers (single local user)."""

    def __init__(self):
        self.scenarios = {s.id: s for s in list_scenarios()}
        self.episodes: OrderedDict[str, Episode] = OrderedDict()
        self.runs: dict[str, LiveRun] = {}
        self.scenes: OrderedDict[str, Scene] = OrderedDict()
        self.jobs = {}
        self.process = psutil.Process()
        self.render_stats = {"frames": 0, "render_s": 0.0, "encode_s": 0.0}

    # -------------------------------------------------------- episodes
    def episode(self, episode_id):
        if episode_id not in self.episodes:
            for entry in list_saved_episodes():
                if entry["id"] == episode_id:
                    self.load(entry["path"])
                    break
        if episode_id not in self.episodes:
            raise tornado.web.HTTPError(404, reason=f"unknown episode {episode_id}")
        self.episodes.move_to_end(episode_id)
        return self.episodes[episode_id]

    def load(self, path):
        episode = load_episode(path)
        self.episodes[episode.id] = episode
        if episode.kind == "phase31":
            self.scene(episode.id).derive_kinematics()
        while len(self.episodes) > 12:
            old, _ = self.episodes.popitem(last=False)
            if old in self.runs:
                self.episodes[old] = _
                break
            self.drop_scene(old)
        return episode

    def scene(self, episode_id):
        if episode_id not in self.scenes:
            self.scenes[episode_id] = Scene(self.episodes[episode_id])
            while len(self.scenes) > 3:
                _, scene = self.scenes.popitem(last=False)
                scene.close()
        self.scenes.move_to_end(episode_id)
        return self.scenes[episode_id]

    def drop_scene(self, episode_id):
        scene = self.scenes.pop(episode_id, None)
        if scene:
            scene.close()

    # ------------------------------------------------------------ runs
    def start_run(self, body):
        scenario_id = body.get("scenario_id")
        if scenario_id not in self.scenarios:
            raise ScenarioError(f"unknown scenario {scenario_id!r}")
        base = self.scenarios[scenario_id]
        if base.controller.mode == "recorded-c0":
            raise ScenarioError("recorded-c0 scenarios are replayed, not computed live")
        if len([r for r in self.runs.values() if r.process.is_alive()]) >= 2:
            raise ScenarioError("two simulations are already running; stop one first")
        scenario = base.with_overrides(seed=body.get("seed"), duration_s=body.get("duration_s"),
                                       objects=body.get("objects"), start=body.get("start"),
                                       targets=body.get("targets"))
        scenario = scenario.resolve()
        episode_id = f"{scenario.id}-s{scenario.seed}-{time.strftime('%Y%m%d-%H%M%S')}"
        episode_id += f"-{uuid.uuid4().hex[:4]}"
        meta = {"name": scenario.name, "scenario_id": scenario.id, "seed": scenario.seed,
                "controller": scenario.controller.label, "provenance": PROVENANCE["live"],
                "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "layout_sha256": scenario.layout_hash(), "studio_version": STUDIO_VERSION,
                "edited": bool(body.get("objects") is not None or body.get("start")),
                "duration_s": scenario.duration_s}
        episode = Episode(episode_id, "studio", meta, scenario)
        options = {"fast": True}
        if body.get("fail_at_tick") is not None:
            options["fail_at_tick"] = int(body["fail_at_tick"])
        self.episodes[episode_id] = episode
        self.runs[episode_id] = LiveRun(scenario, episode, options)
        return episode

    def pump(self):
        for episode_id, run in list(self.runs.items()):
            if run.drain():
                episode = run.episode
                episode.meta["performance"] = run.stats
                if episode.status in ("complete", "stopped") and episode.n_frames > 1:
                    episode.meta["validation"] = evaluate(episode)
                if episode.n_frames > 1:
                    try:
                        episode.save()
                    except Exception as exc:
                        episode.error = f"save failed: {exc}"
                run.close()
                del self.runs[episode_id]

    # ------------------------------------------------------------ jobs
    def start_export(self, episode_id, options):
        episode = self.episode(episode_id)
        if episode.status not in ("complete", "stopped", "failed") or episode.path is None:
            raise ScenarioError("export needs a finished, saved episode")
        camera = options.get("camera", "cinematic")
        if camera not in CAMERA_PRESETS:
            raise ScenarioError(f"camera must be one of {CAMERA_PRESETS}")
        opts = {"camera": camera, "fps": int(options.get("fps", 30)),
                "speed": float(options.get("speed", 1.0)),
                "width": int(options.get("width", 1280)), "height": int(options.get("height", 720))}
        stamp = time.strftime("%Y%m%d-%H%M%S")
        output = EXPORT_DIR / f"{episode.id}-{camera}-{stamp}.mp4"
        from src.studio.export import _job
        parent, child = CTX.Pipe()
        process = CTX.Process(target=_job, args=(child, str(episode.path), str(output), opts),
                              daemon=True)
        process.start()
        child.close()
        job_id = uuid.uuid4().hex[:10]
        self.jobs[job_id] = {"id": job_id, "episode": episode.id, "status": "running",
                             "progress": 0.0, "output": output.name, "options": opts,
                             "process": process, "conn": parent, "meta": None, "error": None}
        return job_id

    def pump_jobs(self):
        for job in self.jobs.values():
            if job["status"] != "running":
                continue
            try:
                while job["conn"].poll():
                    kind, payload = job["conn"].recv()
                    if kind == "progress":
                        job["progress"] = payload
                    elif kind == "done":
                        job["status"], job["meta"], job["progress"] = "done", payload, 1.0
                    elif kind == "error":
                        job["status"], job["error"] = "failed", payload
            except (EOFError, OSError):
                pass
            if job["status"] == "running" and not job["process"].is_alive() \
                    and not job["conn"].poll():
                job["status"] = "failed"
                job["error"] = job["error"] or f"export process exited ({job['process'].exitcode})"

    def system(self):
        workers = []
        for run in self.runs.values():
            try:
                workers.append(psutil.Process(run.process.pid).memory_info().rss)
            except psutil.Error:
                pass
        stats = self.render_stats
        frames = max(1, stats["frames"])
        return {"server_rss_bytes": self.process.memory_info().rss,
                "worker_rss_bytes": workers, "cpu_count": os.cpu_count(),
                "system_available_bytes": psutil.virtual_memory().available,
                "render_ms_mean": 1000 * stats["render_s"] / frames,
                "encode_ms_mean": 1000 * stats["encode_s"] / frames,
                "rendered_frames": stats["frames"]}


STUDIO: Studio | None = None


class Base(tornado.web.RequestHandler):
    def set_default_headers(self):
        self.set_header("Cache-Control", "no-store")

    def body(self):
        if not self.request.body:
            return {}
        try:
            data = json.loads(self.request.body)
        except json.JSONDecodeError:
            raise tornado.web.HTTPError(400, reason="request body is not valid JSON")
        if not isinstance(data, dict):
            raise tornado.web.HTTPError(400, reason="request body must be a JSON object")
        return data

    def send(self, data, status=200):
        self.set_status(status)
        self.set_header("Content-Type", "application/json")
        self.finish(json.dumps(data, allow_nan=False, default=_json_default))

    def write_error(self, status_code, **kwargs):
        message = self._reason
        if "exc_info" in kwargs:
            exc = kwargs["exc_info"][1]
            if not isinstance(exc, tornado.web.HTTPError):
                message = f"{type(exc).__name__}: {exc}"
        self.set_header("Content-Type", "application/json")
        self.finish(json.dumps({"error": message}))

    def guard(self, func, *args):
        try:
            return func(*args)
        except ScenarioError as exc:
            self.send({"error": str(exc)}, 400)
        except (ValueError, KeyError, TypeError) as exc:
            self.send({"error": f"{type(exc).__name__}: {exc}"}, 400)
        except OSError as exc:
            self.send({"error": f"cannot read episode: {exc}"}, 400)


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not serializable: {type(value)}")


def _clean(value):
    """Replace non-finite floats (e.g. missing positions) with None."""
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, list):
        return [_clean(v) for v in value]
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    return value


class StateHandler(Base):
    def get(self):
        self.send({"version": STUDIO_VERSION,
                   "scenarios": [{"id": s.id, "name": s.name, "description": s.description,
                                  "expected_behavior": s.expected_behavior, "seed": s.seed,
                                  "duration_s": s.duration_s, "mode": s.controller.mode,
                                  "controller": s.controller.label, "accent": s.accent,
                                  "recording": s.recording}
                                 for s in STUDIO.scenarios.values()],
                   "episodes": self.episodes(), "cameras": list(CAMERA_PRESETS)})

    @staticmethod
    def episodes():
        listed = {e["id"]: e for e in list_saved_episodes()}
        for episode in STUDIO.episodes.values():
            listed[episode.id] = episode.summary()
        return sorted(listed.values(), key=lambda e: (e["kind"] != "phase31",
                                                      e.get("created") or ""), reverse=True)


class ScenarioHandler(Base):
    def get(self, scenario_id):
        if scenario_id not in STUDIO.scenarios:
            raise tornado.web.HTTPError(404, reason="unknown scenario")
        seed = self.get_argument("seed", None)
        scenario = STUDIO.scenarios[scenario_id]
        result = self.guard(lambda: scenario.with_overrides(
            seed=int(seed) if seed is not None else None).resolve())
        if result is not None:
            self.send({"scenario": result.to_dict(), "layout_sha256": result.layout_hash()})


class RunsHandler(Base):
    def post(self):
        episode = self.guard(STUDIO.start_run, self.body())
        if episode is not None:
            self.send({"episode": episode.summary()}, 201)


class RunCommandHandler(Base):
    def post(self, episode_id, command):
        run = STUDIO.runs.get(episode_id)
        if run is None:
            raise tornado.web.HTTPError(409, reason="episode has no active simulation")
        if command not in ("pause", "resume", "stop"):
            raise tornado.web.HTTPError(400, reason="command must be pause, resume or stop")
        run.command(command)
        self.send({"status": run.episode.status})


class EpisodeHandler(Base):
    def get(self, episode_id):
        episode = STUDIO.episode(episode_id)
        info = episode.describe()
        info["live"] = episode_id in STUDIO.runs
        self.send(_clean(info))


class TelemetryHandler(Base):
    def get(self, episode_id):
        episode = STUDIO.episode(episode_id)
        try:
            since = int(self.get_argument("since", "0"))
        except ValueError:
            raise tornado.web.HTTPError(400, reason="since must be an integer") from None
        if since < 0:
            raise tornado.web.HTTPError(400, reason="since must be >= 0")
        data = episode.telemetry(since)
        data.update(status=episode.status, error=episode.error,
                    live=episode_id in STUDIO.runs, events=episode.events,
                    validation=episode.meta.get("validation"),
                    performance=episode.meta.get("performance"),
                    rss_bytes=episode.meta.get("rss_bytes", [])[since:])
        self.send(_clean(data))


class LoadHandler(Base):
    def post(self):
        path = self.body().get("path")
        if not path or not isinstance(path, str):
            raise tornado.web.HTTPError(400, reason="path is required")
        resolved = (ROOT / path).resolve() if not Path(path).is_absolute() else Path(path)
        if not resolved.exists():
            self.send({"error": f"no such file or directory: {path}"}, 404)
            return
        episode = self.guard(STUDIO.load, resolved)
        if episode is not None:
            self.send({"episode": episode.summary()})


class ExportHandler(Base):
    def post(self, episode_id):
        job = self.guard(STUDIO.start_export, episode_id, self.body())
        if job is not None:
            self.send({"job": job}, 202)


class JobHandler(Base):
    def get(self, job_id):
        job = STUDIO.jobs.get(job_id)
        if job is None:
            raise tornado.web.HTTPError(404, reason="unknown job")
        self.send({k: v for k, v in job.items() if k not in ("process", "conn")})


class SystemHandler(Base):
    def get(self):
        self.send(STUDIO.system())


class RenderSocket(tornado.websocket.WebSocketHandler):
    """Request/response rendering: one JSON request -> one JPEG reply."""

    def check_origin(self, origin):
        return origin.startswith(("http://127.0.0.1", "http://localhost"))

    def on_message(self, message):
        try:
            request = json.loads(message)
            episode = STUDIO.episode(request["episode"])
            if episode.n_frames == 0:
                raise ValueError("episode has no frames yet")
            index = int(np.clip(request.get("index", 0), 0, episode.n_frames - 1))
            scene = STUDIO.scene(episode.id)
            t0 = time.perf_counter()
            pixels = scene.render(index, request.get("camera", {}),
                                  request.get("width", 1280), request.get("height", 720),
                                  request.get("overlays"))
            t1 = time.perf_counter()
            ok, jpeg = cv2.imencode(".jpg", pixels[:, :, ::-1],
                                    [cv2.IMWRITE_JPEG_QUALITY, int(request.get("quality", 85))])
            t2 = time.perf_counter()
            stats = STUDIO.render_stats
            stats["frames"] += 1
            stats["render_s"] += t1 - t0
            stats["encode_s"] += t2 - t1
            header = struct.pack("<IIff", int(request.get("req", 0)), index,
                                 (t1 - t0) * 1000, (t2 - t1) * 1000)
            self.write_message(header + jpeg.tobytes(), binary=True)
        except Exception as exc:
            self.write_message(json.dumps({"error": f"{type(exc).__name__}: {exc}",
                                           "req": _req(message)}))


def _req(message):
    try:
        return json.loads(message).get("req")
    except Exception:
        return None


class NoCacheStatic(tornado.web.StaticFileHandler):
    """Interface files are revalidated on every load (no stale app.js)."""

    def set_extra_headers(self, path):
        self.set_header("Cache-Control", "no-cache")


def make_app():
    return tornado.web.Application([
        (r"/api/state", StateHandler),
        (r"/api/scenarios/([\w-]+)", ScenarioHandler),
        (r"/api/runs", RunsHandler),
        (r"/api/runs/([\w-]+)/(\w+)", RunCommandHandler),
        (r"/api/episodes/load", LoadHandler),
        (r"/api/episodes/([\w.-]+)", EpisodeHandler),
        (r"/api/episodes/([\w.-]+)/telemetry", TelemetryHandler),
        (r"/api/episodes/([\w.-]+)/export", ExportHandler),
        (r"/api/jobs/(\w+)", JobHandler),
        (r"/api/system", SystemHandler),
        (r"/ws/render", RenderSocket),
        (r"/exports/(.*)", tornado.web.StaticFileHandler, {"path": str(EXPORT_DIR)}),
        (r"/(.*)", NoCacheStatic, {"path": str(WEB),
                                                   "default_filename": "index.html"}),
    ], websocket_max_message_size=1 << 20)


def main():
    global STUDIO
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--preload", default="phase31-integrated20",
                        help="episode id to load at start ('' for none)")
    args = parser.parse_args()
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    EPISODE_DIR.mkdir(parents=True, exist_ok=True)
    STUDIO = Studio()
    if args.preload:
        try:
            STUDIO.episode(args.preload)
        except Exception:
            traceback.print_exc()
    app = make_app()
    app.listen(args.port, address="127.0.0.1")
    tornado.ioloop.PeriodicCallback(STUDIO.pump, 40).start()
    tornado.ioloop.PeriodicCallback(STUDIO.pump_jobs, 250).start()
    print(f"FlyJackpot Research Studio {STUDIO_VERSION}: http://127.0.0.1:{args.port}/",
          flush=True)
    tornado.ioloop.IOLoop.current().start()


if __name__ == "__main__":
    main()
