# FlyJackpot Phase 2.1 midterm readiness

The four-model comparison is complete. The written preliminary report remains the outstanding mandatory deliverable. This audit updates the Phase 2.0 readiness assessment for the December 18 midterm.

| University requirement | Verdict | Exact evidence and scope |
|---|---|---|
| 1. Five relevant scientific papers and related-work analysis | **PASS** | [Literature matrix](../../research/literature_matrix.csv) and [bibliography](../../research/references.bib) contain 23 analytical entries. The [methods notes](METHODS.md) add references for population rate modeling and point-process encoding. |
| 2. Dataset presentation, provenance, validity, collection, diversity, dimensions and EDA | **PASS for the Phase 2 task** | [Acquisition manifest](../../configs/datasets.json), [FAFB EDA](../../notebooks/01_fafb783.ipynb), [benchmark EDA](../../notebooks/03_mn9_benchmark.ipynb), [trial EDA table](../../results/mn9_benchmark/dataset_eda.csv), and [pulse design](../../results/mn9_benchmark/stimulus_design.json). The anatomy is a serial-section EM reconstruction with segmentation, synapse detection and proofreading. v630 supplies the functional model. v783 remains a separate anatomical release of the same specimen. |
| 3. At least four different models compared | **PASS** | [LIF worker](../../experiments/circuit_neural.py), [three additional model families](../../src/mn9_models.py) and [four measured comparison rows](../../results/mn9_benchmark/model_scorecard.csv). M1 is C4 LIF. M2 uses bounded nonlinear recurrence, M3 a stable linear state-space model, and M4 a stimulus-only Poisson GLM. |
| 4. At least two evaluation and comparison methods | **PASS** | Four complementary measures were reported together. On test, rate RMSE ranks M1 first (3.60 Hz). 20 ms count RMSE ranks M3/M4 first (0.633). Onset and resource costs are also reported (see [RESULTS.md](RESULTS.md)). [Final test trial metrics](../../results/mn9_benchmark/trial_metrics.csv) cover response fidelity, onset and observed/expected counts. [Uncertainty and paired differences](../../results/mn9_benchmark/paired_vs_m1.csv) use matched trials. [Resource summaries](../../results/mn9_benchmark/summary.csv) cover timed inference and peak RSS. |
| 5. Written preliminary report, runnable code, datasets and experimental results | **PARTIAL** | [Final numerical results](RESULTS.md), [runnable entry point](../../experiments/mn9_benchmark.py), [frozen protocol](../../configs/mn9_benchmark.json), [raw and aggregate result manifest](../../results/mn9_benchmark/evaluation_manifest.json), [executed notebook](../../notebooks/03_mn9_benchmark.ipynb) and [manual report evidence](REPORT_EVIDENCE.md) are ready. Manual authorship of the preliminary academic report remains. |

The anatomical dataset contains 127,400 model neurons and 14,687,178 original directed connections in v630. The v783 EDA covers 139,255 proofread neurons and 16,847,997 pair-neuropil rows, representing 54,492,922 reconstructed synapse counts. The benchmark includes 60 new one-second trials with one unique seed per trial, two target cells, 200 count intervals at 5 ms, and 50 bins at 20 ms for primary temporal scoring. It uses both sugar and water receptor populations. The biological sample is one seven-day-old female fly. The reward-data inventory contains samples from a separate published experiment, outside the common task. [Anatomical EDA and biological sample](../../results/eda.json), [release mapping](../../results/circuits/version_mapping.json), [benchmark split and exact cases](../../results/mn9_benchmark/case_manifest.csv).

The protocol was committed at `ace3a9f`. Calibration and validation used 45 C0 runs and the models were frozen at `2b0c574` before the new test targets were generated. Each final condition has five unique seeds. C4 pulse delivery matched C0's measured external pulses in all 60 runs. The other models use strictly prior 5 ms blocks of the same input pulses. C0 provides the computational targets. The original C0–C4 experiment remains a separate benchmark with its original negative selection. [Phase 2.0 selection](../../results/circuits/selection.json), [fit freeze](../../results/mn9_benchmark/fit_freeze.json).

Each assessment applies to the five supplied university requirements. The scientific comparison has a narrow sensorimotor target. It does not answer whether a candidate preserves active mushroom-body processing, biological responses, learning or body control.

## Final verification (2026-12-17, after the interrupted session was resumed)

| Check | Outcome | Evidence |
|---|---|---|
| Final test evaluation | 15/15 frozen test cases complete for C0, M1 (C4), M2, M3 and M4. No case was rerun or refit | [integrity_verification.json](integrity_verification.json) |
| Freeze integrity | Protocol, 10 source files, 6 data inputs, fitted models and calibration manifest match `fit_freeze.json`. 9 evaluation artifacts match `evaluation_manifest.json`. 32 checks, 0 failures | `verify_integrity.py` |
| Chronology | Fit freeze pushed 21:41:42 +0200. First test artifact 21:44:05 +0200. Evaluation finished 21:46:44 +0200 | local remote-tracking reflog, file times |
| Portable re-verification | Scores, aggregates and paired rows recomputed from tracked artifacts and identical | [portable_verification.json](../../results/mn9_benchmark/portable_verification.json) |
| Original C0–C4 work | 335 inventoried Phase 2.0 files unchanged | [baseline_preservation_final.json](baseline_preservation_final.json) |
| Tests | 13/13 benchmark tests. Full suite 36/36 | [pytest_mn9_benchmark.txt](pytest_mn9_benchmark.txt), [pytest_full_regression.txt](pytest_full_regression.txt) |
| Notebook | `03_mn9_benchmark.ipynb` executed, 6/6 code cells, 0 errors | notebook outputs |

Headline numbers (test, mean of 15 trials): rate RMSE M1 3.60 Hz, M2 42.30, M3 5.08, M4 4.74. The 20 ms count RMSE is M1 0.784, M2 1.063, M3 0.633, M4 0.633, and the constant diagnostic is 0.654. M2 is a documented negative result. See [RESULTS.md](RESULTS.md) for intervals, per-condition values, costs and the limitations to quote alongside them.
