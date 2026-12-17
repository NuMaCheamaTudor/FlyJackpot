"""Independent continuous-rate, state-space and Poisson MN9 predictors."""

from itertools import product

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.sparse.csgraph import dijkstra

from src.mn9_protocol import PROCESSED, official_ids


def population_graph(config):
    """Compress C4 by input identity, MN9 identity, distance and outgoing sign."""
    folder = PROCESSED / "C4"
    ids = pd.read_csv(folder / "neurons.csv", index_col=0).index
    cols = ["Presynaptic_Index", "Postsynaptic_Index", "Connectivity", "Excitatory",
            "Excitatory x Connectivity"]
    edges = pd.read_parquet(folder / "connections.parquet", columns=cols)
    pre, post, count, sign, weight = (edges[col].to_numpy() for col in cols)
    mn9 = ids.get_indexer(np.asarray(config["mn9_ids"], dtype=np.int64))
    if (mn9 < 0).any():
        raise ValueError("Missing MN9 in C4")
    selected = count >= 5
    adjacency = sparse.csr_matrix((np.ones(selected.sum()), (post[selected], pre[selected])),
                                  shape=(len(ids), len(ids)))
    distance = dijkstra(adjacency, directed=True, indices=mn9, min_only=True, unweighted=True)
    band = np.clip(distance, 1, 5).astype(int) - 1
    inhibitory = np.bincount(pre[sign < 0], minlength=len(ids)) > 0
    excitatory = np.bincount(pre[sign > 0], minlength=len(ids)) > 0
    if np.any(excitatory & inhibitory):
        raise ValueError("Expected one fixed sign per presynaptic neuron")
    group = 2 * band + inhibitory
    group[mn9] = [10, 11]
    for i, name in enumerate(("neu_sugar", "neu_water")):
        inputs = ids.get_indexer(official_ids(name))
        if (inputs < 0).any() or np.any(group[inputs] >= 10):
            raise ValueError("Missing or overlapping C4 input population")
        group[inputs] = 12 + i
    totals = np.bincount(group[post] * 14 + group[pre], weights=weight, minlength=14**2)
    totals = totals.reshape(14, 14)
    population_sizes = np.bincount(group, minlength=14)
    mean_incoming = totals[:12] / np.maximum(population_sizes[:12, None], 1)
    # Normalize total absolute signed input per receiving group. Zero rows remain zero.
    normalized = mean_incoming / np.maximum(np.abs(mean_incoming).sum(axis=1, keepdims=True), 1)
    return {
        "W": normalized[:, :12].tolist(), "B": normalized[:, 12:].tolist(),
        "population_sizes": population_sizes.tolist(),
        "population_order": [f"distance_{band}_{kind}" for band in [1, 2, 3, 4, "5plus"]
                             for kind in ("non_inhibitory", "inhibitory")]
                            + ["MN9_1", "MN9_2", "sugar", "water"],
        "raw_signed_weights": totals.tolist(),
    }


def rate_states(inputs, graph, tau_ms, recurrent_gain, input_gain):
    """Exact leak update with a rectified, saturating recurrent drive."""
    W, B = np.asarray(graph["W"]), np.asarray(graph["B"])
    alpha = -np.expm1(-5.0 / tau_ms)
    state = np.zeros(len(W))
    result = np.empty((len(inputs), 2))
    drives = inputs @ B.T * input_gain
    for i, drive in enumerate(drives):
        result[i] = state[-2:]
        target = np.tanh(np.maximum(0, recurrent_gain * (W @ state) + drive))
        state += alpha * (target - state)
    return result


def linear_states(inputs, tau_ms):
    """Stable diagonal A, causal modality-specific exponential states, zero initial state."""
    decay = np.exp(-5.0 / np.asarray(tau_ms, dtype=float))
    state = np.zeros((2, len(decay)))
    design = np.ones((len(inputs), 2 * len(decay) + 1))
    for i, stimulus in enumerate(inputs):
        design[i, 1:] = state.ravel()
        state = decay * state + (1 - decay) * stimulus[:, None]
    return design


def lag_design(inputs, windows):
    """Lagged block means with a fixed bounded stimulus transform and intercept."""
    padded = np.vstack((np.zeros((1, 2)), np.cumsum(inputs, axis=0)))
    bins = np.arange(len(inputs))
    columns = [np.ones((len(inputs), 1))]
    for first, last in windows:
        if first < 1 or last < first:
            raise ValueError("All lag windows must be strictly causal")
        values = (padded[np.maximum(0, bins - first + 1)]
                  - padded[np.maximum(0, bins - last)]) / (last - first + 1)
        columns.append(values / (1 + values))
    return np.column_stack(columns)


def ridge(design, targets, penalty):
    """Ridge in per-row mean loss units, leaving the intercept unpenalized."""
    regularizer = np.eye(design.shape[1]) * penalty
    regularizer[0, 0] = 0
    return np.linalg.solve(design.T @ design / len(design) + regularizer,
                           design.T @ targets / len(design))


def poisson_loss(coef, design, counts, penalty):
    eta = design @ coef
    mean = np.exp(eta)
    objective = np.mean(mean - counts * eta) + penalty / 2 * (coef[1:] @ coef[1:])
    gradient = design.T @ (mean - counts) / len(design)
    gradient[1:] += penalty * coef[1:]
    return objective, gradient


def poisson_glm(design, counts, penalty, intercept_bounds, coefficient_bounds):
    coefficients = []
    for observed in counts.T:
        initial = np.zeros(design.shape[1])
        initial[0] = np.clip(np.log(max(observed.mean(), 1e-8)), *intercept_bounds)
        fitted = minimize(poisson_loss, initial, (design, observed, penalty), jac=True,
                          method="L-BFGS-B", options={"maxiter": 300, "gtol": 1e-8},
                          bounds=[intercept_bounds] + [coefficient_bounds] * (len(initial) - 1))
        if not fitted.success or not np.isfinite(fitted.x).all():
            raise RuntimeError(f"Poisson optimizer: {fitted.message}")
        coefficients.append(fitted.x)
    return np.column_stack(coefficients)


def design_matrix(model, inputs, specification):
    if model == "M2":
        return rate_states(inputs, specification["graph"], specification["tau_ms"],
                           specification["recurrent_gain"], specification["input_gain"])
    if model == "M3":
        return linear_states(inputs, specification["tau_ms"])
    if model == "M4":
        return lag_design(inputs, specification["lag_windows"])
    raise ValueError(model)


def predict(model, inputs, specification):
    """Read only stimulus features and a fixed fitted specification."""
    design = design_matrix(model, inputs, specification)
    coefficients = np.asarray(specification["coefficients"])
    if model == "M2":
        raw = design * coefficients
    else:
        raw = design @ coefficients
    if not np.isfinite(raw).all():
        raise FloatingPointError("Nonfinite prediction")
    if model == "M4":
        return np.exp(raw), 0
    return np.maximum(raw, 0), int((raw < 0).sum())


def aggregate(counts, factor):
    return counts.reshape(*counts.shape[:-2], -1, factor, counts.shape[-1]).sum(axis=-2)


def grid(model, config, graph=None):
    spec = config["models"][model]
    if model == "M2":
        for tau, recurrent, drive in product(spec["tau_ms"], spec["recurrent_gain"], spec["input_gain"]):
            yield dict(graph=graph, tau_ms=tau, recurrent_gain=recurrent, input_gain=drive,
                       penalty=spec["readout_l2"])
    elif model == "M3":
        for times, penalty in product(spec["tau_ms_by_bank"], spec["readout_l2"]):
            yield dict(tau_ms=times, penalty=penalty)
    elif model == "M4":
        for windows, penalty in product(spec["lag_windows_steps"], spec["coefficient_l2"]):
            yield dict(lag_windows=windows, penalty=penalty,
                       intercept_bounds=spec["intercept_bounds"],
                       coefficient_bounds=spec["coefficient_bounds"])
    else:
        raise ValueError(model)


def fit_family(model, config, train_x, train_y, validation_x, validation_y):
    if len(train_x) != 30 or len(validation_x) != 15:
        raise ValueError("Fit requires only the frozen 30 training and 15 validation trials")
    graph = population_graph(config) if model == "M2" else None
    factor = config["evaluation_bin_ticks"] // config["predict_step_ticks"]
    train_counts = np.concatenate(train_y)
    validation_counts = aggregate(validation_y, factor)
    specifications, scores = [], []
    for index, specification in enumerate(grid(model, config, graph)):
        design = np.concatenate([design_matrix(model, x, specification) for x in train_x])
        penalty = specification["penalty"]
        if model == "M2":
            coefficient = np.maximum(0, (design * train_counts).mean(axis=0)
                                     / ((design**2).mean(axis=0) + penalty))
        elif model == "M3":
            coefficient = ridge(design, train_counts, penalty)
        else:
            coefficient = poisson_glm(design, train_counts, penalty,
                                      specification["intercept_bounds"],
                                      specification["coefficient_bounds"])
        specification["coefficients"] = coefficient.tolist()
        specification["fitted_coefficients"] = int(coefficient.size)
        predictions = np.asarray([predict(model, x, specification)[0] for x in validation_x])
        score = float(np.sqrt(np.mean((aggregate(predictions, factor) - validation_counts)**2)))
        specifications.append(specification)
        scores.append({"grid_index": index, "validation_bin_rmse": score,
                       **{k: v for k, v in specification.items()
                          if k not in ("graph", "coefficients")}})
    selected = min(range(len(scores)), key=lambda index: (scores[index]["validation_bin_rmse"], index))
    return {"selected_index": selected, "specification": specifications[selected], "grid_scores": scores}
