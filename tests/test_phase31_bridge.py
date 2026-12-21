"""Contract tests for causal commits and fault isolation without requiring the full graph."""
import sys

import pytest

from src.phase31.bridge import BridgeFault, LocalBrain, Lockstep, bounded_motor, events

ID = "720575940621184572"


class Body:
    def __init__(self):
        self.tick = 0
        self.commands = []
        self.crash = False

    def sense(self):
        return {"tick": self.tick, "position_mm": [123, 456, 0],
                "odor": {"tick": self.tick, "values": [[0, 0, 0, 0]]}, "contact_edges": []}

    def advance(self, end, motor):
        self.commands.append(motor)
        if self.crash:
            raise RuntimeError("injected MuJoCo fault")
        self.tick = end
        return self.sense()


class Worker:
    def __init__(self):
        self.requests = []
        self.edit = {}
        self.closed = False

    def send(self, op, **fields):
        self.requests.append((op, fields))

    def receive(self):
        _, request = self.requests[-1]
        return dict({"seq": request["seq"], "start": request["start"], "end": request["end"],
                     "finite": True, "spikes": [[request["start"], ID]],
                     "applied_pulses": request["pulses"], "suppressed_pulses": [], "brain_s": .001},
                    **self.edit)

    def close(self):
        self.closed = True


def test_causal_observations_and_delayed_held_command():
    b, w = Body(), Worker()
    c = Lockstep(w, b, {ID})
    first = c.step(1, [(0, ID)], (.9, .8))
    second = c.step(51, [], (.2, .3))
    assert b.commands == [(1, 1), (.9, .8)]
    assert first["spikes"] == [(0, ID)] and second["spikes"] == [(1, ID)]
    assert c.seq == 2 and c.tick == 51
    assert [r["sensory"]["tick"] for _, r in w.requests] == [0, 1]
    assert all("position_mm" not in r["sensory"] for _, r in w.requests)


def test_motor_saturation_is_explicit_and_never_sent_out_of_range():
    b, w = Body(), Worker()
    c = Lockstep(w, b, {ID})
    assert c.step(100, [], (-.25, 1.3))["saturated"]
    assert c.saturations == 1
    assert c.step(200, [], (1, 1))["motor"] == (0, 1)
    with pytest.raises(BridgeFault, match="finite"):
        bounded_motor((float("nan"), 1))


@pytest.mark.parametrize("edits,match", [
    ({"seq": 46}, "stale"),
    ({"spikes": [[0, "0"]]}, "invalid v630"),
    ({"spikes": [[0, ID], [0, ID]]}, "duplicate"),
    ({"spikes": [[100, ID]]}, "outside"),
    ({"applied_pulses": []}, "acknowledge every"),
    ({"finite": False}, "nonfinite"),
])
def test_bad_acknowledgement_stops_without_commit(edits, match):
    b, w = Body(), Worker()
    w.edit = edits
    c = Lockstep(w, b, {ID})
    with pytest.raises(BridgeFault, match=match):
        c.step(100, [(0, ID)], (.7, .8))
    assert c.tick == c.seq == 0 and c.motor == (0, 0) and w.closed
    with pytest.raises(BridgeFault, match="episode stopped"):
        c.step(100, [], (1, 1))


def test_simulator_exception_stops_both_sides():
    b, w = Body(), Worker()
    b.crash = True
    c = Lockstep(w, b, {ID})
    with pytest.raises(BridgeFault, match="injected MuJoCo fault"):
        c.step(100, [], (1, 1))
    assert c.tick == 0 and w.closed and c.motor == (0, 0)


def test_identity_and_boundary_validation():
    with pytest.raises(BridgeFault, match="invalid v630"):
        events([(0, int(ID))], 0, 1, {ID})
    with pytest.raises(BridgeFault, match="outside"):
        events([(1, ID), (0, ID)], 0, 2, {ID})


def test_worker_timeout_kills_transport_and_does_not_commit():
    command = [sys.executable, "-u", "-c", """
import json, sys, time
r = json.loads(sys.stdin.readline())
print(json.dumps(dict(v=1, op='start', episode=r['episode'], ok=True,
                      neurons=127400, connections=14687178, tick=0, dt_s=.0001)), flush=True)
sys.stdin.readline()
time.sleep(30)
"""]
    with LocalBrain(command=command, timeout_s=.08) as worker:
        bridge = Lockstep(worker, Body(), {ID})
        with pytest.raises(BridgeFault, match="brain step timeout"):
            bridge.step(50, [], (1, 1))
        assert worker.process.poll() is not None
        assert bridge.tick == 0


def test_transport_write_timeout_if_worker_stops_reading():
    command = [sys.executable, "-u", "-c", """
import json, sys, time
r = json.loads(sys.stdin.readline())
print(json.dumps(dict(v=1, op='start', episode=r['episode'], ok=True,
                      neurons=127400, connections=14687178, tick=0, dt_s=.0001)), flush=True)
time.sleep(30)
"""]
    with LocalBrain(command=command, timeout_s=.08) as worker:
        with pytest.raises(BridgeFault, match="write timeout"):
            worker.send("step", data="x" * (1024 * 1024))
        assert worker.failed
