**Midterm audit evidence package**

> **Update (Phase 2.1, 2026-12-17):** Requirement 3 (four distinct models) is now addressed by the completed MN9 benchmark. See `audit/phase_2_1/AUDIT.md` and `audit/phase_2_1/RESULTS.md`. Apart from this note, the folder remains the Phase 2.0 record.

Start with [the prioritized audit](/Users/itservice/Documents/FlyJackpot/audit/midterm_2026-12-17/AUDIT.md). The [manual report outline](/Users/itservice/Documents/FlyJackpot/audit/midterm_2026-12-17/REPORT_OUTLINE.md) provides section prompts and asset choices. The [distinct-model benchmark plan](/Users/itservice/Documents/FlyJackpot/audit/midterm_2026-12-17/MODEL_BENCHMARK_PLAN.md) is a proposal only: no new model results were fabricated or implemented.

| Requirement | Status |
|---|---|
| Five papers and related-work analysis | PASS — 23 analytical records |
| Dataset provenance, validity, dimensions, diversity and EDA | PASS for Phase 2 anatomy/simulation; behavioral dataset incomplete |
| Four distinct compared model families | FAIL |
| Two evaluation/comparison methods | PASS |
| Written report, runnable code, data and results | PARTIAL — academic report absent |

**Evidence and assets**

| File | Purpose |
|---|---|
| `repository_inventory.csv` | 335 original scientific/project files, bytes and SHA256 hashes |
| `preservation_verification.json` | All original files rehashed unchanged; Git HEAD unchanged |
| `input_verification.json` | 15 selected acquisition files and 2 reward samples verified; 3 excluded full products listed |
| `dataset_dimensions.json` | Dimensions/schema of all 11 local raw data files |
| `annotation_missingness.csv`, `nt_confidence.csv`, `annotation_distributions.csv`, `graph_quality.csv` | New descriptive EDA tables with explicit denominators and missing-schema distinction |
| `candidate_comparison.csv` | Six configurations of one LIF model; original calibration accuracy and costs |
| `recomputed_trial_metrics.csv` | All 22 comparisons recomputed; supplementary active-union error diagnostic |
| `case_verification.json`, `phase1_verification.json` | Saved local output hash/count/event validation |
| `summary_verification.json`, `eda_verification.json`, `verification_summary.json` | Aggregate, raw-data and evidence-check outcomes |
| `fresh_neural_verification.json`, `fresh_neural/` | Four isolated reruns of existing trials, exact event/pulse equality |
| `runtime_verification.json`, `live_verification.json`, `fresh_sensory/metadata.json` | Actual current tests, live controls and sensory outcomes |
| `notebook_inventory.json` | Cell sources, execution counts, errors and exported image names |
| `figures/` | 11 unmodified saved notebook PNGs and 3 new plots in PNG/SVG |
| `*.log` | Command logs, including failed attempts; these files are Git-ignored by the original repository policy |

New figures: [annotation quality](/Users/itservice/Documents/FlyJackpot/audit/midterm_2026-12-17/figures/annotation_quality.png), [degree/strength ECDF](/Users/itservice/Documents/FlyJackpot/audit/midterm_2026-12-17/figures/degree_strength_ecdf.png), [C4 validation](/Users/itservice/Documents/FlyJackpot/audit/midterm_2026-12-17/figures/c4_validation.png). SVG copies are available alongside PNGs. Existing notebook figures retain original cell/output names. See the report outline for captions and correct qualifications.

**Repeat verification without overwriting original baselines**

Run from the FlyJackpot repository root in the existing environments:

```sh
.venv/bin/python audit/midterm_2026-12-17/verify_evidence.py
.venv/bin/python audit/midterm_2026-12-17/eda_evidence.py
.venv/bin/python audit/midterm_2026-12-17/verify_summaries.py
.venv/bin/python audit/midterm_2026-12-17/rerun_neural.py
.venv/bin/mjpython -m pytest -q -ra
```

The audit scripts regenerate only audit outputs (plus ordinary runtime caches). `rerun_neural.py` runs four existing one-second cases serially under the original 6 GiB/180 s worker limits. It does not rerun or overwrite the 30-trial baselines. Do not use the project experiment scripts with their default output locations just to regenerate this audit: some default commands overwrite saved reports or outputs.

For the live presentation:

```sh
.venv/bin/mjpython experiments/flygym_live.py
```

Space pauses/resumes; R resets; Q exits. These controls were observed working. The live viewer’s median observed RTF was 0.059×; one simulated second takes much longer than one wall-clock second. Native macOS graphics access is necessary in this environment.

For a fresh offscreen sensory check, use regular Python as documented in the project README:

```sh
MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.cache/matplotlib" \
  .venv/bin/python experiments/flygym_smoke.py --sensory-only \
  --output audit/midterm_2026-12-17/fresh_sensory
```

The offscreen sensory script aborted under `mjpython` with a Cocoa main-thread exception, then passed with regular Python. This launcher distinction is recorded, not silently omitted. All 23 tests passed with native `mjpython`; the initial sandboxed test launcher aborted before collecting tests. Existing saved EDA/statistics were fully recomputed or checked, but notebook kernels and a clean environment install were not rerun.

**Submission handoff**

The evidence package is local and is not a self-contained dataset archive. `fresh_eda/configs` and `fresh_eda/data/raw` are links to original local inputs. Do not interpret that audit directory as an independent portable copy. A clean Git clone omits raw/processed datasets, spike Parquet/NPZ files, videos, local case logs, upstream downloaded code, and environments. Preserve originals locally; supply an appropriate local submission bundle or acquisition/reproduction instructions, respecting the annotation licensing caveat in the manifest. No upload, archive redistribution, commit or push was performed.

The report author should choose a small subset of the figures, retain exact source references and explain the negative result. Do not count this technical audit or its outline as the missing academic preliminary report.
