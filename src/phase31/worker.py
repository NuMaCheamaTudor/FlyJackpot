"""Private newline JSON transport for the isolated Phase 3.1 Brian worker."""

import json
import math
import sys
import traceback

from src.phase31.brain import Brain, DT, GRAPH_SHA, SHAPE

VERSION = 1
MAX_LINE = 16 * 1024 * 1024
MAX_STEP = 10_000


class ProtocolError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def require(condition, code, message):
    if not condition:
        raise ProtocolError(code, message)


def root_id(value):
    require(isinstance(value, str) and value.isascii() and value.isdecimal()
            and 1 <= len(value) <= 19 and value[0] != "0", "invalid_id", "Expected a decimal v630 root ID")
    return int(value)


def finite_number_tree(value):
    if isinstance(value, list):
        return all(finite_number_tree(item) for item in value)
    return type(value) is int or (type(value) is float and math.isfinite(value))


def valid_odor(value, tick):
    if isinstance(value, dict):
        stamp = value.get("tick")
        return (type(stamp) is int and 0 <= stamp <= tick
                and isinstance(value.get("values"), list)
                and finite_number_tree(value["values"]))
    return isinstance(value, list) and finite_number_tree(value)


def wire_events(events):
    return [[int(tick), str(root)] for tick, root in events]


class Session:
    def __init__(self):
        self.brain = None
        self.episode = None
        self.next_seq = 0

    def reply(self, request):
        require(isinstance(request, dict), "bad_request", "Expected a JSON object")
        v, episode, op = (request.get(key) for key in ("v", "episode", "op"))
        require(type(v) is int and v == VERSION, "version", "Unsupported protocol version")
        require(isinstance(episode, str) and 0 < len(episode) <= 256, "episode", "Invalid episode ID")
        if op == "start":
            require(self.brain is None, "already_started", "Worker owns exactly one episode")
            require(type(request.get("seed")) is int and 0 <= request["seed"] < 2**32,
                    "bad_request", "Expected an unsigned 32-bit seed")
            mode = request.get("mode", "pulses")
            require(mode in ("pulses", "sugar100", "water160"), "bad_request", "Unknown input mode")
            free = request.get("refractory_free", [])
            require(isinstance(free, list), "bad_request", "Expected refractory_free ID array")
            free = [root_id(item) for item in free]
            require(len(free) == len(set(free)) and not (free and mode != "pulses"),
                    "bad_request", "Invalid refractory_free targets")
            try:
                self.brain = Brain(seed=request["seed"], mode=mode, refractory_free=free)
            except ValueError as ex:
                if str(ex).startswith("Unknown v630 root ID"):
                    raise ProtocolError("invalid_id", str(ex)) from ex
                raise
            self.episode = episode
            return {"tick": 0, "seq": 0, "next_seq": 0, "dt_s": DT,
                    "neurons": SHAPE[0], "connections": SHAPE[1], "graph_sha256": list(GRAPH_SHA),
                    "init_s": self.brain.init_s, "prepare_s": self.brain.first_prepare_s}
        require(self.brain is not None and episode == self.episode, "episode", "Wrong or missing episode")
        if op == "step":
            seq, start, end = (request.get(key) for key in ("seq", "start", "end"))
            require(type(seq) is int and seq == self.next_seq, "sequence", "Nonconsecutive sequence")
            require(type(start) is int and type(end) is int and start == self.brain.tick
                    and start < end <= start + MAX_STEP and end < 2**31,
                    "window", "Step must match the next half-open brain window")
            sensory = request.get("sensory")
            require(isinstance(sensory, dict) and type(sensory.get("tick")) is int and sensory["tick"] == start,
                    "sensory", "Expected a sensory frame latched at the window start")
            require(valid_odor(sensory.get("odor", []), start), "sensory",
                    "Odor readings must be finite and sampled at or before the window start")
            raw = request.get("pulses", [])
            require(isinstance(raw, list), "pulse", "Expected pulse array")
            require(not raw or self.brain.mode == "pulses", "pulse", "Native mode rejects prescribed pulses")
            pulses = []
            for item in raw:
                require(isinstance(item, list) and len(item) == 2, "pulse", "Expected [tick,root_id]")
                tick, root = item[0], root_id(item[1])
                require(root in self.brain.index, "invalid_id", f"Unknown v630 root ID: {root}")
                require(type(tick) is int and start <= tick < end, "pulse", "Pulse outside step window")
                pulses.append((tick, root))
            require(len(set(pulses)) == len(pulses), "pulse", "Duplicate pulse")
            result = self.brain.advance(end, sorted(pulses))
            self.next_seq += 1
            return {"seq": seq, "next_seq": self.next_seq, "start": start, "end": end, "tick": self.brain.tick,
                    "spikes": wire_events(zip(result["ticks"], result["ids"])),
                    "applied_pulses": wire_events(result["delivered"]),
                    "suppressed_pulses": wire_events(result["suppressed"]),
                    "finite": result["finite"], "brain_s": result["brain_s"], "prepare_s": result["prepare_s"]}
        if op in ("checkpoint", "restore"):
            path = request.get("path")
            require(isinstance(path, str) and 0 < len(path) <= 4096 and "\0" not in path,
                    "checkpoint", "Expected a local checkpoint path")
            if op == "checkpoint":
                self.brain.store(path, context={"episode": self.episode, "next_seq": self.next_seq})
            else:
                meta = self.brain.restore(path, expected_context={"episode": self.episode})
                self.next_seq = meta["next_seq"]
                require(type(self.next_seq) is int and 0 <= self.next_seq <= self.brain.tick,
                        "checkpoint", "Invalid restored sequence")
        else:
            require(op in ("state", "stop"), "operation", "Unsupported operation")
        return {"tick": self.brain.tick, "seq": self.next_seq, "next_seq": self.next_seq,
                "state_sha256": self.brain.state_fingerprint()}


def main():
    session = Session()
    while True:
        line = sys.stdin.buffer.readline(MAX_LINE + 1)
        if not line:
            return 0
        request = {}
        fatal = len(line) > MAX_LINE
        try:
            require(not fatal, "bad_request", "Request exceeds size limit")
            try:
                request = json.loads(line)
            except (ValueError, UnicodeDecodeError) as ex:
                raise ProtocolError("bad_request", "Malformed JSON") from ex
            payload = {"ok": True} | session.reply(request)
        except ProtocolError as ex:
            payload = {"ok": False, "code": ex.code, "error": str(ex)}
        except Exception as ex:
            # A runtime error may have occurred after an irreversible update.
            # Fail closed and require an explicit restart from a checkpoint.
            traceback.print_exc(file=sys.stderr)
            payload = {"ok": False, "code": "simulator_fault", "error": str(ex)}
            fatal = True
        if not isinstance(request, dict):
            request = {}
        response = {"v": VERSION, "op": request.get("op"), "episode": request.get("episode")} | payload
        print(json.dumps(response, separators=(",", ":"), allow_nan=False), flush=True)
        if fatal:
            return 1
        if response["ok"] and response["op"] == "stop":
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
