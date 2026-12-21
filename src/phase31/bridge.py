"""Phase 3.1 lockstep coordinator. Wire v1: one JSON object per line, one request in flight."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import shutil
import select
import subprocess
import threading
import time
import uuid

VERSION = 1
TICK_S = 0.0001
GRAPH = (127_400, 14_687_178)
MAX_FRAME = 16 * 1024 * 1024
ROOT = Path(__file__).resolve().parents[2]


class BridgeFault(RuntimeError):
    """The episode is no longer safe to advance."""


def bounded_motor(values):
    """Return bounded CPG drive and an explicit saturation flag; invalid values stop."""
    if type(values) not in (tuple, list) or len(values) != 2 or any(
        type(x) not in (int, float) or not math.isfinite(x) for x in values
    ):
        raise BridgeFault("expected two finite CPG drive values")
    bounded = tuple(min(1.0, max(0.0, float(x))) for x in values)
    return bounded, tuple(values) != bounded


class LocalBrain:
    """Subprocess transport. Failed or timed out transactions poison the connection."""

    def __init__(self, *, episode=None, seed=0, mode="pulses", timeout_s=15.0,
                 log=None, command=None, refractory_free=()):
        self.episode = episode or uuid.uuid4().hex
        self.timeout_s = timeout_s
        self.pending = None
        self.failed = False
        self.closed = False
        self.inbox = Queue()
        python = os.environ.get("FLYJACKPOT_BRIAN_PYTHON",
                                str(ROOT / "configs/neural/.venv/bin/python"))
        args = command or [python, "-m", "src.phase31.worker"]
        self.process = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=log, bufsize=-1)
        os.set_blocking(self.process.stdin.fileno(), False)
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        try:
            self.send("start", seed=seed, mode=mode, timeout_s=max(timeout_s, 180),
                      refractory_free=list(refractory_free))
            self.hello = self.receive()
            if ((self.hello.get("neurons"), self.hello.get("connections")) != GRAPH
                    or self.hello.get("tick") != 0 or self.hello.get("dt_s") != TICK_S):
                raise BridgeFault("worker did not initialize unmodified full C0 at tick zero")
        except BaseException:
            self.close()
            raise

    def _read(self):
        try:
            while True:
                data = self.process.stdout.readline(MAX_FRAME + 1)
                if not data:
                    break
                if len(data) > MAX_FRAME or not data.endswith(b"\n"):
                    self.inbox.put(BridgeFault("invalid or oversized worker frame"))
                    return
                self.inbox.put((time.perf_counter(), data))
        except (OSError, ValueError):
            pass
        self.inbox.put(BridgeFault("brain disconnected"))

    def send(self, op, *, timeout_s=None, **fields):
        if self.failed or self.pending is not None:
            raise BridgeFault("worker transport unavailable or already busy")
        request = {"v": VERSION, "op": op, "episode": self.episode, **fields}
        data = (json.dumps(request, separators=(",", ":"), allow_nan=False) + "\n").encode()
        if len(data) > MAX_FRAME:
            raise BridgeFault("oversized request")
        started = time.perf_counter()
        deadline = started + (timeout_s or self.timeout_s)
        self.pending = (op, deadline)
        fd = self.process.stdin.fileno()
        remaining = memoryview(data)
        try:
            while remaining:
                available = deadline - time.perf_counter()
                if available <= 0 or not select.select([], [fd], [], available)[1]:
                    raise BridgeFault(f"brain {op} write timeout")
                try:
                    written = os.write(fd, remaining)
                except BlockingIOError:
                    continue
                remaining = remaining[written:]
        except (OSError, ValueError, BridgeFault) as exc:
            self.failed = True
            if isinstance(exc, BridgeFault):
                raise
            raise BridgeFault("brain write failed") from exc

    def receive(self):
        if self.failed or self.pending is None:
            raise BridgeFault("no pending transaction")
        op, deadline = self.pending
        try:
            received = self.inbox.get(timeout=max(0.0, deadline - time.perf_counter()))
            if isinstance(received, BridgeFault):
                raise received
            arrival, message = received
            if arrival > deadline:
                raise BridgeFault(f"brain {op} timeout")
            reply = json.loads(message, parse_constant=_reject_constant)
            if (not isinstance(reply, dict) or type(reply.get("v")) is not int
                    or reply["v"] != VERSION or reply.get("op") != op
                    or reply.get("episode") != self.episode):
                raise BridgeFault("worker envelope mismatch")
            if reply.get("ok") is not True:
                raise BridgeFault(f"brain {op} rejected: {reply.get('error', reply)}")
            return reply
        except Empty as exc:
            self.failed = True
            raise BridgeFault(f"brain {op} timeout") from exc
        except (BridgeFault, ValueError, UnicodeError) as exc:
            self.failed = True
            if isinstance(exc, BridgeFault):
                raise
            raise BridgeFault("worker sent malformed JSON") from exc
        finally:
            self.pending = None

    def close(self):
        if self.closed:
            return
        self.closed = self.failed = True
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.reader.join(timeout=2)
        self.process.stdin.close()
        self.process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _reject_constant(token):
    raise ValueError(f"nonfinite JSON value: {token}")


def events(value, start, end, ids):
    """Validate identities, chronology, half-open bounds and per-cell uniqueness."""
    if not isinstance(value, list):
        raise BridgeFault("missing event stream")
    result = []
    previous = start
    seen = set()
    for event in value:
        if not isinstance(event, (list, tuple)) or len(event) != 2:
            raise BridgeFault("invalid event")
        tick, rid = event
        if type(tick) is not int or not previous <= tick < end:
            raise BridgeFault("event outside acknowledged interval or out of order")
        if type(rid) is not str or rid not in ids:
            raise BridgeFault(f"invalid v630 root ID: {rid!r}")
        pair = (tick, rid)
        if pair in seen:
            raise BridgeFault("duplicate event")
        seen.add(pair)
        result.append(pair)
        previous = tick
    return result


def sensory_only(frame, tick):
    if type(frame.get("tick")) is not int or frame["tick"] != tick:
        raise BridgeFault("body observation has the wrong tick")
    # Explicit allowlist: evaluator pose and source coordinates never reach C0.
    local = {key: frame[key] for key in ("tick", "odor", "contacts", "contact_edges", "contact_forces",
                                        "sensor_age_ticks") if key in frame}
    for edge in local.get("contact_edges", []):
        if type(edge.get("tick")) is not int or not 0 <= edge["tick"] <= tick:
            raise BridgeFault("contact edge has a future or invalid tick")
    try:
        json.dumps(local, allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise BridgeFault("invalid body sensory frame") from exc
    return local


class Lockstep:
    """Owns commit boundaries; a fault stops the episode even if a plant advanced."""

    def __init__(self, brain, body, ids, *, motor=(1.0, 1.0)):
        self.brain, self.body, self.ids = brain, body, ids
        self.tick = self.seq = 0
        self.frame = body.sense()
        sensory_only(self.frame, 0)
        self.motor, saturated = bounded_motor(motor)
        self.saturations = int(saturated)
        self.fault = None

    def step(self, end, pulses, next_motor):
        """Apply held drive now; next_motor is eligible only after both acknowledgements."""
        if self.fault is not None:
            raise BridgeFault(f"episode stopped: {self.fault}")
        started = time.perf_counter()
        try:
            start = self.tick
            if type(end) is not int or not start < end <= start + 200:
                raise BridgeFault("window must contain 1 to 200 ticks")
            staged_motor, saturated = bounded_motor(next_motor)
            pulses = events(pulses, start, end, self.ids)
            sample = sensory_only(self.frame, start)
            sent = time.perf_counter()
            self.brain.send("step", seq=self.seq, start=start, end=end,
                            sensory=sample, pulses=pulses)
            physics_start = time.perf_counter()
            frame = self.body.advance(end, self.motor)
            physics_s = time.perf_counter() - physics_start
            reply = self.brain.receive()
            wait_end = time.perf_counter()
            identity = tuple(reply.get(k) for k in ("seq", "start", "end"))
            if any(type(value) is not int for value in identity) or identity != (self.seq, start, end):
                raise BridgeFault("stale, duplicate, or noncontiguous step reply")
            if reply.get("finite") is not True or self.body.tick != end:
                raise BridgeFault("nonfinite brain state or body tick drift")
            spikes = events(reply.get("spikes"), start, end, self.ids)
            applied = events(reply.get("applied_pulses"), start, end, self.ids)
            suppressed = events(reply.get("suppressed_pulses"), start, end, self.ids)
            if sorted(applied + suppressed) != sorted(pulses):
                raise BridgeFault("brain did not acknowledge every commanded pulse")
            brain_s = reply.get("brain_s")
            if type(brain_s) not in (float, int) or not math.isfinite(brain_s) or brain_s < 0:
                raise BridgeFault("invalid brain timing")
            sensory_only(frame, end)
            result = {"seq": self.seq, "start": start, "end": end, "frame": frame,
                      "motor": self.motor, "next_motor": staged_motor, "saturated": saturated,
                      "spikes": spikes, "pulse_count": len(pulses), "applied_pulses": len(applied),
                      "suppressed_pulses": len(suppressed),
                      "brain_s": brain_s, "physics_s": physics_s,
                      "bridge_s": (physics_start - started)
                      + max(0.0, wait_end - physics_start - max(physics_s, brain_s))
                      + (time.perf_counter() - wait_end),
                      "window_s": time.perf_counter() - started,
                      "wire_physics_overlap_s": wait_end - sent}
            self.seq += 1
            self.tick, self.frame, self.motor = end, frame, staged_motor
            self.saturations += int(saturated)
            return result
        except Exception as exc:
            self.fault = str(exc)
            self.motor = (0.0, 0.0)
            self.brain.close()
            raise BridgeFault(f"stopped at committed tick {self.tick}: {exc}") from exc

    def checkpoint(self, folder):
        """Atomically publish a paired worker/body checkpoint at a committed boundary."""
        path = Path(folder).absolute()
        if self.fault or path.exists():
            raise BridgeFault("checkpoint requires a healthy boundary and a fresh path")
        staging = path.with_name(path.name + "." + uuid.uuid4().hex)
        staging.mkdir(parents=True)
        try:
            self.brain.send("checkpoint", path=str(staging / "brain.state"))
            reply = self.brain.receive()
            self._check_checkpoint_ack(reply, self.tick, self.seq)
            metadata = {"version": VERSION, "episode": self.brain.episode,
                        "tick": self.tick, "seq": self.seq, "motor": self.motor,
                        "frame": self.frame, "saturations": self.saturations,
                        "body": self.body.snapshot()}
            (staging / "bridge.json").write_text(json.dumps(metadata, allow_nan=False))
            staging.rename(path)
        finally:
            if staging.exists():
                shutil.rmtree(staging)

    @staticmethod
    def _check_checkpoint_ack(reply, tick, seq):
        if (reply.get("tick"), reply.get("seq")) != (tick, seq):
            raise BridgeFault("checkpoint clock or sequence mismatch")

    def restore(self, folder):
        if self.fault:
            raise BridgeFault("restore requires a fresh healthy coordinator")
        path = Path(folder).absolute()
        try:
            data = json.loads((path / "bridge.json").read_text(), parse_constant=_reject_constant)
            if data["version"] != VERSION or data["episode"] != self.brain.episode:
                raise BridgeFault("checkpoint belongs to a different protocol/episode")
            self.brain.send("restore", path=str(path / "brain.state"))
            reply = self.brain.receive()
            self._check_checkpoint_ack(reply, data["tick"], data["seq"])
            self.body.restore(data["body"])
            if self.body.tick != data["tick"]:
                raise BridgeFault("restored body clock mismatch")
            sensory_only(data["frame"], data["tick"])
            motor, saturated = bounded_motor(data["motor"])
            if saturated:
                raise BridgeFault("checkpoint has an invalid held command")
            self.tick, self.seq, self.frame = data["tick"], data["seq"], data["frame"]
            self.motor, self.saturations = motor, data["saturations"]
        except Exception as exc:
            self.fault = str(exc)
            self.motor = (0.0, 0.0)
            self.brain.close()
            raise BridgeFault(f"restore failed: {exc}") from exc
