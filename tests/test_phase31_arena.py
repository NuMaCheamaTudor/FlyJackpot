"""Integration checks with the pinned FlyGym plant and recording format."""

import hashlib
import json

import numpy as np
import pytest

from src.phase31.arena import Body, TICK_SECONDS
from src.phase31.replay import Recording


def test_new_body_resumes_checkpoint_with_exact_full_state_and_sensor_frames():
    first = Body(seed=0)
    second = Body(seed=0)
    try:
        # Capture during patch activity so edge tracking is part of the checkpoint.
        first.advance(1700, (1.0, 1.0))
        point = json.loads(json.dumps(first.snapshot(), allow_nan=False))
        assert first.sense()["contact_edges"]
        next_frame = first.advance(2067, (0.93, 1.0))

        second.restore(point)
        np.testing.assert_array_equal(second.render_state(), point["integration_state"])
        assert second.sense()["contact_edges"] == point["contact_edges"]
        assert second.advance(2067, (0.93, 1.0)) == next_frame
        np.testing.assert_array_equal(second.render_state(), first.render_state())
        assert all(1700 < event["tick"] <= 2067 and event["organ"] == "tarsus"
                   for event in next_frame["contact_edges"])
        assert next_frame["odor"]["tick"] == second.tick == 2067
        assert np.isclose(second.render_state()[0], TICK_SECONDS * 2067, rtol=0, atol=1e-10)
    finally:
        first.close()
        second.close()


def test_body_rejects_unbounded_control_and_stops_after_physics_fault(monkeypatch):
    from src.phase31.arena import BodyFault

    body = Body()
    try:
        with pytest.raises(ValueError, match="finite left/right"):
            body.advance(1, (np.inf, 1.0))
        with pytest.raises(ValueError, match="finite left/right"):
            body.advance(1, (-0.01, 1.0))
        assert body.tick == 0
        state = body.snapshot()

        def sim_failure(_):
            raise RuntimeError("Injected physics fault")

        with monkeypatch.context() as patch:
            patch.setattr(body.sim, "step", sim_failure)
            with pytest.raises(BodyFault, match="Injected physics fault"):
                body.advance(1, (1.0, 1.0))

        with pytest.raises(BodyFault, match="Injected physics fault"):
            body.advance(1, (1.0, 1.0))
        body.restore(state)
        assert body.advance(1, (1.0, 1.0))["tick"] == 1
    finally:
        body.close()


def test_replay_rejects_lookahead_and_duplicate_spikes(tmp_path):
    path = tmp_path / "episode.npz"
    ticks = np.array([0, 8])
    states = np.array([[0, -0.5], [8e-4, 0.5]])
    ids = np.array([720575940660219265] * 2, dtype=np.int64)
    np.savez(path, ticks=ticks, states=states, spike_ticks=[4, 8], spike_ids=ids)
    with pytest.raises(ValueError, match="half-open"):
        Recording.read(path)
    np.savez(path, ticks=ticks, states=states, spike_ticks=[5, 5], spike_ids=ids)
    with pytest.raises(ValueError, match="Duplicate spike"):
        Recording.read(path)


def test_verified_replay_matches_pose_and_spike_manifest(tmp_path):
    path = tmp_path / "verified.npz"
    ticks = np.array([0, 10], dtype=np.int64)
    states = np.array([[0, -0.5], [1e-3, 0.5]])
    spike_ticks = np.array([4], dtype=np.int64)
    spike_ids = np.array([720575940660219265], dtype=np.int64)
    path.with_suffix(".json").write_text(json.dumps({
        "format": "flyjackpot-phase31-v1",
        "pose_stream_sha256": hashlib.sha256(ticks.tobytes() + states.tobytes()).hexdigest(),
        "spike_stream_sha256": hashlib.sha256(spike_ids.tobytes() + spike_ticks.tobytes()).hexdigest(),
    }))
    np.savez(path, ticks=ticks, states=states, spike_ticks=spike_ticks, spike_ids=spike_ids)
    assert Recording.read(path).manifest_verified
    spike_ticks[0] += 1
    np.savez(path, ticks=ticks, states=states, spike_ticks=spike_ticks, spike_ids=spike_ids)
    with pytest.raises(ValueError, match="integrity check failed for spike_stream"):
        Recording.read(path)
