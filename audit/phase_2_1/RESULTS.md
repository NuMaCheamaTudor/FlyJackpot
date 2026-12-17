# Phase 2.1 final test results (MN9 benchmark)

All numbers are copied from the tracked artifacts in `results/mn9_benchmark/`. These artifacts were regenerated from the raw counts and re-verified offline on 2026-12-17 (`experiments/mn9_evidence.py --verify-only` and `audit/phase_2_1/verify_integrity.py`: 32 hash checks, 0 failures). The target is the **full v630 Shiu LIF simulation (C0)**. It is a computational reference, not biological ground truth.

## Design recap

| Item | Value |
|---|---|
| Targets | v630 MN9 `720575940660219265` (MN9 1) and `720575940645521262` (MN9 2) |
| Trials | 30 train (sugar80, sugar120, water120 × 10), 15 validation (× 5), 15 test (sugar80, water120, sugar160 × 5). One unique seed per trial (101–130, 201–215, 301–315) |
| Test generalisation | Sugar 160 Hz is outside the trained sugar frequencies (80/120 Hz) |
| Protocol / freeze | Protocol `ace3a9f` (SHA256 `7acd7a0a…8362`). Fit freeze committed and pushed at `2b0c574` (21:41:42 +0200). Earliest test artifact at 21:44:05 +0200. Evaluation completed 19:46:44Z |
| Primary metrics | Per-trial whole-trial rate RMSE (Hz) and 20 ms count RMSE over 2 cells × 50 bins, with equal weighting of cells and trials |
| Uncertainty | 10,000 stratified percentile bootstrap resamples of trials (seed 91281). Paired differences vs M1 share resample indices |

## Selected models (chosen on validation only)

| Model | Family | Grid size | Selected entry | Validation 20 ms RMSE | Fitted coefficients | Fixed structure |
|---|---|---|---|---|---|---|
| M1 | C4 reduced connectome LIF (spiking) | none | none | none | 0 | 39,588 neurons, 5,372,508 signed edges |
| M2 | Connectome-derived nonlinear recurrent rate model | 12 | τ = 10 ms, recurrent gain 0.4, input gain 4.0 | 1.268 | 2 | 12 states, 146 group weights |
| M3 | Stable linear state-space filter bank | 9 | τ = {5, 20, 60, 160} ms, L2 = 0.001 | 0.786 | 18 | 8 states |
| M4 | Stimulus-only Poisson GLM | 6 | 4 lag windows, L2 = 0.001 | 0.787 | 18 | none |

## Final test results: all 15 test trials (mean, 95% bootstrap CI)

| Model | Rate RMSE (Hz) | 20 ms count RMSE | Count bias (spikes/s) | Onset MAE incl. misses (ms) | Onset matched / missing / extra |
|---|---|---|---|---|---|
| **M1** C4 LIF | **3.60** [2.26, 5.10] | 0.784 [0.756, 0.814] | −1.33 [−3.43, 0.87] | **28** [0, 77] | 21 / 1 / 1 |
| M2 rate | 42.30 [40.58, 44.04] | 1.063 [1.029, 1.100] | −41.79 [−43.56, −40.06] | 680 [648, 735] | 0 / 22 / 0 |
| M3 LDS | 5.08 [3.38, 7.01] | **0.633** [0.607, 0.658] | 1.85 [−0.14, 3.76] | 140 [66, 219] | 17 / 5 / 0 |
| M4 GLM | 4.74 [3.07, 6.64] | **0.633** [0.608, 0.657] | 1.26 [−0.72, 3.15] | 200 [168, 255] | 15 / 7 / 0 |
| *constant (diagnostic)* | 8.43 | 0.654 | −3.67 | 363 | 10 / 12 / 0 |

The constant row is a training-only per-modality, per-cell mean. It is a reference floor, not a candidate.

### Per-condition means

| Rate RMSE (Hz) | Sugar 80 | Water 120 | Sugar 160* |
|---|---|---|---|
| M1 | 4.46 | 0.28 | 6.06 |
| M2 | 52.08 | 0.29 | 74.54 |
| M3 | 5.37 | 0.83 | 9.05 |
| M4 | 5.78 | 1.40 | 7.04 |
| constant | 8.24 | 0.35 | 16.70 |

| 20 ms count RMSE | Sugar 80 | Water 120 | Sugar 160* |
|---|---|---|---|
| M1 | 1.189 | 0.040 | 1.124 |
| M2 | 1.427 | 0.040 | 1.724 |
| M3 | 0.969 | 0.062 | 0.869 |
| M4 | 0.972 | 0.063 | 0.864 |
| constant | 0.988 | 0.044 | 0.929 |

### Paired differences vs M1 (model − M1; positive = worse than M1)

| Model | Δ rate RMSE (Hz) | Δ 20 ms count RMSE | Δ onset MAE (ms) |
|---|---|---|---|
| M2 | +38.70 [36.66, 40.41] | +0.279 [0.232, 0.329] | +652 [575, 733] |
| M3 | +1.48 [0.36, 2.63] | −0.151 [−0.190, −0.111] | +112 [19, 199] |
| M4 | +1.14 [0.05, 2.23] | −0.151 [−0.189, −0.113] | +172 [95, 252] |

Per-condition paired rate-RMSE intervals for M3 and M4 include zero on sugar80 (M3) and sugar160 (M3 and M4), with only 5 trials each.

### Inference cost (15 isolated serial workers per model, 1 BLAS thread, this Mac)

| Model | Core compute (s) | Worker total (s) | Peak RSS (MiB) | Fit compute (s) | Fit peak RSS (MiB) |
|---|---|---|---|---|---|
| C0 full LIF (target generation, 60 runs) | 2.44 simulation | 6.31 mean (5.33 median) | 1,955 | none | none |
| M1 | 0.842 | 2.814 | 995 | none | none |
| M2 | 0.00085 | 0.464 | 113 | 0.70 | 740 |
| M3 | 0.00064 | 0.422 | 113 | 0.21 | 114 |
| M4 | 0.00017 | 0.422 | 113 | 0.04 | 114 |

For M2–M4 the worker total is dominated by Python start-up and imports. Their core compute is roughly three to almost four orders of magnitude below M1.

## What the results support

1. **M1 (C4 LIF) is the most accurate on whole-trial rate and onset.** It has the lowest rate RMSE in every condition, including the out-of-range sugar 160 Hz. Its paired rate-RMSE advantage over M3 and M4 has a 95% interval that excludes zero across all test trials. It detects 21 of 22 C0 onsets with 0 ms conditional error.
2. **M3 and M4 are the most accurate on 20 ms count RMSE**, by about 0.15 counts per bin over M1 (paired CI excludes zero). Most of this advantage comes from predicting smooth expected counts, while M1 and C0 are single stochastic spike realisations. The training-only constant predictor also beats M1 on this metric (0.654 vs 0.784). The 20 ms RMSE therefore mainly rewards conditional-mean prediction and does not show better dynamics.
3. **M2 fails the task.** Its expected MN9 output stays near zero for sugar (count bias −41.8 spikes/s; no onset detected in any sugar trial). It matches C0 only on water, where C0 itself is almost silent. The selected configuration had the worst validation score of the three fitted families, so this is a genuine negative result for the coarse 12-group aggregation and not a test-time artefact.
4. **Cost:** the fitted reduced models are roughly 990× (M2) to 5,000× (M4) cheaper than M1 in core compute and use about 9× less memory. M1 is about 2.9× faster than C0 in core simulation and uses about half the memory.

## Scientific limitations (must accompany any use of these numbers)

- **No biological validation.** C0 is a simulation of one connectome. The two MN9 cells, one female fly specimen and the computational seeds are not independent biological samples.
- **Small test set.** Five trials per condition, so the bootstrap intervals are exploratory. Water 120 Hz is nearly silent in C0 (MN9 1 silent in 3 of 5 trials, MN9 2 in 5 of 5), so it hardly discriminates between models.
- **Metric asymmetry.** Spike-sampling models (M1) and expected-count models (M2–M4) are scored on the same count RMSE. That favours expected-count models (see the constant baseline). Report rate, temporal, onset and count bias together, and do not rank on a single metric.
- **Onset definition.** The first 20 ms bin with a count of at least 1 is coarse and threshold-dependent. Applied to a mean expected-count curve, it is a different statistic from the onset of a spike train. M3 also emits 716 negative raw 5 ms predictions, which are clipped to zero for scoring.
- **Narrow task.** Two motor-output neurons under gustatory pulses. Nothing here tests mushroom-body processing, learning, behaviour or body control. The original Phase 2.0 C0–C4 selection is a separate result: C0 was retained because no reduction passed all original criteria. This benchmark does not revise that decision.
- **Timing depends on hardware and software** (Apple-silicon macOS, Python 3.11.14, numpy 1.26.4, scipy 1.14.1, Brian2 runtime in a separate locked environment).

## Verification record

| Check | Result |
|---|---|
| Protocol, 10 source files, 6 data inputs, fitted models and calibration manifest vs `fit_freeze.json` | all match (`integrity_verification.json`) |
| 9 evaluation artifacts vs `evaluation_manifest.json` | all match |
| Portable re-verification from tracked artifacts | 60 stimulus files, 360 count series, 75 test scores, 288 aggregate/paired rows (`portable_verification.json`) |
| Independent recomputation of test rate RMSE from `counts_5ms.csv.gz` | M1 3.5993, M2 42.2996, M3 5.0843, M4 4.7409 (identical) |
| Original Phase 2.0 files (inventory of 335) | 0 changed, 0 missing (`baseline_preservation_final.json`) |
| Benchmark tests `tests/test_mn9_benchmark.py` | 13 passed (`pytest_mn9_benchmark.txt`) |
| Full regression suite | 36 passed, 0 failed (`pytest_full_regression.txt`) |
| Notebook `notebooks/03_mn9_benchmark.ipynb` | executed 6/6 code cells, 0 errors |
