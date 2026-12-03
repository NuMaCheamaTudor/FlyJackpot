"""Complete predefined populations, including silent and omitted neurons."""
import numpy as np
from scipy import stats


def interval(values):
    x = np.asarray(values, dtype=float)
    n = len(x)
    mean = float(x.mean())
    sd = float(x.std(ddof=1)) if n > 1 else None
    half = float(stats.t.ppf(.975, n - 1) * sd / np.sqrt(n)) if n > 1 else None
    return {"n_trials": n, "mean": mean, "sd": sd,
            "ci95": [mean - half, mean + half] if half is not None else None}


def paired_stats(reference, candidate, matched):
    if not matched:
        return {"paired": False, "reason": "Actual external inputs are not identical"}
    delta = np.asarray(candidate, float) - np.asarray(reference, float)
    result = interval(delta)
    result.update(paired=True, standardized_paired_effect=(result["mean"] / result["sd"] if result["sd"] else None))
    return result


def responses(spikes, ids, duration, bin_s=.02):
    """Histogram by exact original root ID, retaining zero rows."""
    import pandas as pd
    index = pd.Index(ids)
    row = index.get_indexer(spikes["ids"])
    keep = row >= 0
    bins = max(1, int(np.ceil(duration / bin_s)))
    hist = np.zeros((len(ids), bins), dtype=np.int32)
    times = spikes["ticks"][keep] * .0001
    col = np.minimum((times / bin_s).astype(int), bins - 1)
    np.add.at(hist, (row[keep], col), 1)
    onset = np.full(len(ids), np.inf)
    np.minimum.at(onset, row[keep], times)
    return hist.sum(axis=1) / duration, onset, hist / bin_s


def compare(reference, candidate, duration, mask_present):
    r, ro, rt = reference
    c, co, ct = candidate
    if not len(r):
        return {"nodes": 0, "status": "unidentified in this version"}
    varying = len(r) > 1 and np.ptp(r) > 0 and np.ptp(c) > 0
    both = np.isfinite(ro) & np.isfinite(co)
    return {"nodes": len(r), "omitted_nodes": int((~mask_present).sum()),
            "reference_active": int((r > 0).sum()), "candidate_active": int((c > 0).sum()),
            "rate_rmse_hz": float(np.sqrt(np.mean((c-r)**2))), "rate_mae_hz": float(np.mean(abs(c-r))),
            "pearson": float(stats.pearsonr(r, c).statistic) if varying else None,
            "spearman": float(stats.spearmanr(r, c).statistic) if varying else None,
            "undefined_correlation_reason": None if varying else "Constant or insufficient rate vector",
            "mean_rate_delta_hz": float((c-r).mean()), "count_delta": int(round((c-r).sum() * duration)),
            "reference_count": int(round(r.sum() * duration)), "candidate_count": int(round(c.sum() * duration)),
            "onset_mae_s": float(abs(co[both]-ro[both]).mean()) if both.any() else None,
            "onset_comparable_nodes": int(both.sum()), "missing_responses": int((np.isfinite(ro) & ~np.isfinite(co)).sum()),
            "extra_responses": int((~np.isfinite(ro) & np.isfinite(co)).sum()),
            "temporal_rmse_hz": float(np.sqrt(np.mean((ct-rt)**2))),
            "population_rate_quantiles": {"reference": np.quantile(r, [0, .5, .9, .99, 1]).tolist(),
                                          "candidate": np.quantile(c, [0, .5, .9, .99, 1]).tolist()}}


def accuracy_pass(metrics, cfg, coverage):
    reasons = []
    for pop in cfg["required_population_coverage"]:
        if coverage[pop]["omitted"]:
            reasons.append(f"missing {pop}")
    if metrics["core"]["rate_rmse_hz"] > cfg["core_rmse_max_hz"]:
        reasons.append("core RMSE")
    mn = metrics["MN9"]
    # Both MN9 cells count, including a silent reference cell.
    limit = max(cfg["mn9_absolute_error_hz"], cfg["mn9_relative_error"] * metrics["mn9_max_reference_hz"])
    if metrics["mn9_max_absolute_error_hz"] > limit:
        reasons.append("MN9 rate")
    if mn["missing_responses"] or mn["extra_responses"] or (mn["onset_mae_s"] is not None and mn["onset_mae_s"] > cfg["mn9_onset_max_s"]):
        reasons.append("MN9 onset/response")
    e = metrics["evaluation"]
    if abs(e["count_delta"]) > max(cfg["eval_count_absolute_error"], cfg["eval_count_relative_error"] * e["reference_count"]):
        reasons.append("evaluation spike count")
    return {"pass": not reasons, "reasons": reasons}
