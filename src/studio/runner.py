"""Live simulation worker process and its supervisor.

Physics runs in a separate *spawned* process so the interface, renderer and
replay stay responsive, and so a crash in the simulation cannot take the
application down. The worker streams frames, events and checkpoints over a
pipe and obeys pause / resume / stop commands between frames.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
import traceback

from src.studio.scenario import Scenario

CTX = mp.get_context("spawn")


def _worker(conn, scenario_dict, options):
    os.environ.setdefault("MUJOCO_GL", "disable")
    try:
        import psutil

        from src.studio.engine import run_episode

        scenario = Scenario.from_dict(scenario_dict)
        process = psutil.Process()
        paused = False
        stop = False

        def poll():
            nonlocal paused, stop
            while conn.poll() or paused:
                if not conn.poll(0.05):
                    continue
                command = conn.recv()
                if command == "pause":
                    paused = True
                    conn.send(("status", "paused"))
                elif command == "resume":
                    paused = False
                    conn.send(("status", "running"))
                elif command == "stop":
                    stop = True
                    paused = False
                if stop:
                    break
            return stop

        def on_frame(frame):
            frame["rss_bytes"] = process.memory_info().rss
            conn.send(("frame", frame))

        if options.get("fail_at_tick") is not None:
            # Fault-injection hook used by the automated failure tests.
            limit = options["fail_at_tick"]
            original = on_frame

            def on_frame(frame):  # noqa: F811
                original(frame)
                if frame["tick"] >= limit:
                    os._exit(17)

        conn.send(("status", "running"))
        frames, events, checkpoints, stats = run_episode(
            scenario, on_frame=on_frame, on_events=lambda ev: conn.send(("events", ev)),
            should_stop=poll, fast=options.get("fast", True))
        stats["peak_rss_bytes"] = process.memory_info().rss
        conn.send(("checkpoints", checkpoints))
        conn.send(("done", stats))
    except Exception:
        try:
            conn.send(("error", traceback.format_exc()))
        except Exception:
            pass
    finally:
        conn.close()


class LiveRun:
    """Supervises one worker; the server drains messages into an Episode."""

    def __init__(self, scenario: Scenario, episode, options=None):
        self.episode = episode
        self.scenario = scenario
        parent, child = CTX.Pipe()
        self.conn = parent
        self.process = CTX.Process(target=_worker, args=(child, scenario.to_dict(),
                                                         options or {}), daemon=True)
        self.started = time.time()
        self.stats = None
        self.process.start()
        child.close()
        episode.status = "starting"

    def command(self, name):
        if name not in ("pause", "resume", "stop"):
            raise ValueError(f"unknown command {name}")
        if self.process.is_alive():
            self.conn.send(name)
            if name == "stop":
                self.episode.status = "stopping"

    def drain(self, limit=400):
        """Move pending worker messages into the episode. Returns True when finished."""
        episode = self.episode
        handled = 0
        try:
            while handled < limit and self.conn.poll():
                kind, payload = self.conn.recv()
                handled += 1
                if kind == "frame":
                    episode.add_frame(payload)
                    episode.meta.setdefault("rss_bytes", []).append(payload.get("rss_bytes"))
                elif kind == "events":
                    episode.events.extend(payload)
                elif kind == "status":
                    episode.status = payload
                elif kind == "checkpoints":
                    episode.checkpoints = payload
                elif kind == "done":
                    self.stats = payload
                    episode.status = "stopped" if payload.get("stopped_early") else "complete"
                    return True
                elif kind == "error":
                    episode.status, episode.error = "failed", payload.strip().splitlines()[-1]
                    episode.meta["traceback"] = payload
                    return True
        except (EOFError, OSError):
            self._eof = True  # pipe closed: poll() stays True on EOF, so remember it
        if not self.process.is_alive() and (getattr(self, "_eof", False) or not self.conn.poll()):
            if episode.status not in ("complete", "stopped", "failed"):
                episode.status = "failed"
                episode.error = (f"simulation process exited unexpectedly "
                                 f"(exit code {self.process.exitcode})")
            return True
        return False

    def close(self):
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(2)
        self.conn.close()
