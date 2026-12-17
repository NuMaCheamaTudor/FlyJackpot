"""Common observed/expected-count metrics and stratified computational-trial intervals."""

import numpy as np


def score_trial(observed, expected, bin_s):
    if (observed.shape != expected.shape or observed.shape[1] != 2
            or not np.isfinite(expected).all() or np.any(expected < 0)):
        raise ValueError("Invalid common count arrays")
    delta = expected - observed
    count_delta = delta.sum(axis=0)
    duration = len(observed) * bin_s
    onset = []
    for observed_cell, expected_cell in zip(observed.T, expected.T):
        hits = [np.flatnonzero(cell >= 1) for cell in (observed_cell, expected_cell)]
        bins = [int(hit[0]) if hit.size else None for hit in hits]
        onset.append([None if index is None else index * bin_s * 1000 for index in bins])
    endpoint_ms = duration * 1000
    capped = [abs((a if a is not None else endpoint_ms)
                  - (b if b is not None else endpoint_ms)) for a, b in onset]
    matched = [abs(a - b) for a, b in onset if a is not None and b is not None]
    return {
        "rate_rmse_hz": float(np.sqrt(np.mean(count_delta**2)) / duration),
        "rate_mae_hz": float(np.mean(np.abs(count_delta)) / duration),
        "bin_rmse_count": float(np.sqrt(np.mean(delta**2))),
        "bin_mae_count": float(np.mean(np.abs(delta))),
        "temporal_rmse_hz": float(np.sqrt(np.mean(delta**2)) / bin_s),
        "trial_count_mae": float(np.mean(np.abs(count_delta))),
        "trial_count_bias": float(np.mean(count_delta)),
        "onset_capped_mae_ms": float(np.mean(capped)),
        "onset_matched_sum_ms": float(sum(matched)),
        "onset_matched": len(matched),
        "onset_missing": sum(a is not None and b is None for a, b in onset),
        "onset_extra": sum(a is None and b is not None for a, b in onset),
        "onset": onset,
    }


def bootstrap_indices(conditions, repetitions, seed):
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(conditions == label) for label in np.unique(conditions)]
    return np.concatenate([rng.choice(s, size=(repetitions, len(s))) for s in strata], axis=1)


def interval(values, indices):
    low, high = np.quantile(values[indices].mean(axis=1), [.025, .975])
    return {"n_trials": len(values), "mean": float(values.mean()),
            "sd": float(values.std(ddof=1)), "ci95": [float(low), float(high)]}
