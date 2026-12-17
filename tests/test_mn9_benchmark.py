"""Numerical, isolation and reproducibility checks for Phase 2.1."""

import json

import numpy as np
import pytest
from scipy.optimize import check_grad

from src import mn9_benchmark as benchmark
from src.mn9_metrics import bootstrap_indices, interval, score_trial
from src.mn9_models import (
    aggregate, lag_design, linear_states, poisson_glm, poisson_loss, predict, rate_states,
)
from src.mn9_protocol import event_counts, load_config, official_ids, stimulus_matrix, trials


def test_protocol_has_disjoint_trials_and_both_modalities():
    config = load_config()
    for split, expected in (("train", 30), ("validation", 15), ("test", 15)):
        cases = list(trials(config, (split,)))
        assert len(cases) == expected
        assert {case["source"] for case in cases} == {"neu_sugar", "neu_water"}
    all_cases = list(trials(config, ("train", "validation", "test")))
    assert len({case["seed"] for case in all_cases}) == 60
    assert {case["condition"] for case in trials(config, ("test",))} == {
        "sugar80", "water120", "sugar160"
    }


def test_poisson_gradient_and_known_mean():
    x = np.array([[1., 0.], [1., 1.], [1., .3], [1., .5]])
    y = np.array([0., 1., 2., 3.])
    coef = np.array([.5, -.8])
    assert check_grad(lambda c: poisson_loss(c, x, y, .1)[0],
                      lambda c: poisson_loss(c, x, y, .1)[1], coef) < 1e-6
    constant = np.ones((8, 1))
    targets = np.tile([[2., 0.]], (8, 1))
    fitted = poisson_glm(constant, targets, .1, [-20, 3], [-6, 6])
    np.testing.assert_allclose(np.exp(constant @ fitted)[:, 0], 2.)
    assert np.exp(fitted[0, 1]) < 1e-6


def test_linear_impulse_response_and_projection():
    u = np.zeros((200, 2))
    u[0, 0] = 1
    state = linear_states(u, [5])
    decay = np.exp(-1)
    np.testing.assert_allclose(state[:5, 1], [0, *(1 - decay) * decay**np.arange(4)])
    assert state[-1, 1] < 1e-60
    result, negative = predict("M3", u, {"tau_ms": [5], "coefficients": [[-1., 1.], [0., 0.], [0., 0.]]})
    assert negative == len(u)
    np.testing.assert_array_equal(result[0], [0, 1])


def test_recurrent_update_is_bounded_and_contracting():
    graph = {"W": [[.7, -.2], [.1, -.7]], "B": [[.1, 0.], [0., .2]]}
    u = np.zeros((300, 2))
    u[:40] = 40
    state = rate_states(u, graph, tau_ms=10, recurrent_gain=.8, input_gain=4)
    np.testing.assert_array_equal(state[0], [0, 0])
    np.testing.assert_allclose(state[1], -np.expm1(-.5) * np.tanh([16, 32]))
    assert np.all((state >= 0) & (state <= 1))
    assert np.max(state[-1]) < 1e-20


@pytest.mark.parametrize("model, specification", [
    ("M2", {"graph": {"W": [[.4, -.1], [.2, -.5]], "B": [[.3, .2], [.1, .2]]},
            "tau_ms": 10, "recurrent_gain": .8, "input_gain": 1., "coefficients": [1., 2.]}),
    ("M3", {"tau_ms": [5], "coefficients": [[0., 0.], [1., 1.], [1., 1.]]}),
    ("M4", {"lag_windows": [[1, 1], [2, 4]],
            "coefficients": [[0., 0.], [1., 1.], [1., 1.], [1., 1.], [1., 1.]]}),
])
def test_prediction_prefix_cannot_see_concurrent_or_future_pulses(model, specification):
    original = np.zeros((20, 2))
    changed = original.copy()
    changed[7:, 0] = 4
    before, _ = predict(model, original, specification)
    after, _ = predict(model, changed, specification)
    np.testing.assert_array_equal(before[:8], after[:8])
    assert not np.array_equal(before[8:], after[8:])
    np.testing.assert_array_equal(after, predict(model, changed, specification)[0])


def test_lag_indices_and_padding():
    u = np.zeros((6, 2))
    u[0, 0] = 1.
    observed = lag_design(u, [[1, 1], [2, 3]])
    np.testing.assert_allclose(observed[:, 1], [0, .5, 0, 0, 0, 0])
    np.testing.assert_allclose(observed[:, 3], [0, 0, 1/3, 1/3, 0, 0])
    with pytest.raises(ValueError, match="strictly causal"):
        lag_design(u, [[0, 1]])


def test_stimulus_rejects_embedded_labels(tmp_path):
    config = load_config()
    trial = next(trials(config, ("train",)))
    ids = official_ids(trial["source"])
    pulses = np.zeros((len(ids), 10_000), dtype=np.uint8)
    path = tmp_path / "stimulus.npz"
    np.savez(path, ids=ids, pulses=pulses, targets=np.zeros((200, 2)))
    with pytest.raises(ValueError, match="only stimulus"):
        stimulus_matrix(path, trial, config)
    np.savez(path, ids=ids, pulses=pulses)
    np.testing.assert_array_equal(stimulus_matrix(path, trial, config)[1], pulses)


def test_freeze_is_required_before_test_and_fit_cannot_follow_test(monkeypatch, tmp_path):
    monkeypatch.setattr(benchmark, "FREEZE", tmp_path / "freeze.json")
    monkeypatch.setattr(benchmark, "WORK", tmp_path)
    config = load_config()
    with pytest.raises(FileNotFoundError):
        benchmark.evaluate(config, {})
    (tmp_path / "test").mkdir()
    with pytest.raises(ValueError, match="after test"):
        benchmark.fit(config, {})


def test_freeze_rejects_edited_fit(monkeypatch, tmp_path):
    monkeypatch.setattr(benchmark, "FREEZE", tmp_path / "freeze.json")
    monkeypatch.setattr(benchmark, "RESULTS", tmp_path)
    monkeypatch.setattr(benchmark, "code_hashes", lambda: {})
    artifact = tmp_path / "fitted.json"
    artifact.write_text("{}")
    benchmark.FREEZE.write_text(json.dumps({
        "protocol_sha256": benchmark.PROTOCOL_SHA, "inputs": {}, "source_sha256": {},
        "frozen_files": {artifact.name: benchmark.sha(artifact)},
    }))
    benchmark.checked_freeze({})
    artifact.write_text('{"tampered": true}')
    with pytest.raises(ValueError, match="changed"):
        benchmark.checked_freeze({})


def test_event_bins_and_common_onset_scores():
    config = load_config()
    ids = np.asarray(config["mn9_ids"], dtype=np.int64)
    fine = event_counts(np.array([ids[0], ids[0], ids[1]]), np.array([199, 200, 9999]), config)
    observed = aggregate(fine, 4)
    np.testing.assert_array_equal(observed[[0, 1, 49]], [[1, 0], [1, 0], [0, 1]])
    pred = np.zeros_like(observed, dtype=float)
    pred[1, 0] = 1.5
    score = score_trial(observed, pred, .02)
    assert score["trial_count_mae"] == .75
    assert score["onset"] == [[0., 20.], [980., None]]
    assert score["onset_matched_sum_ms"] == 20
    assert score["onset_missing"] == 1
    assert score["onset_capped_mae_ms"] == 20


def test_trial_bootstrap_is_reproducible_and_stratified():
    labels = np.array(["a", "a", "b", "b", "b"])
    draws = bootstrap_indices(labels, 1000, 12)
    np.testing.assert_array_equal(draws, bootstrap_indices(labels, 1000, 12))
    np.testing.assert_array_equal((labels[draws] == "a").sum(axis=1), 2)
    assert interval(np.ones(5), draws)["ci95"] == [1, 1]
