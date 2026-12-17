Run from the FlyJackpot repository root. The comparison figures, executed notebook, seeds, pulse events, MN9 spikes, outputs and metrics are in the branch.

1. Open `notebooks/03_mn9_benchmark.ipynb` and show its saved EDA, trial distributions, and paired comparisons. The three slide-ready PNG/SVG pairs are in `results/mn9_benchmark/figures`.
2. Run `.venv/bin/python experiments/mn9_evidence.py --verify-only` to reconstruct all pulse arrays and MN9 counts and verify the benchmark scores. The tracked stimulus design supplies the receptor order. When the original Shiu notebook is present, the verifier also checks its pinned hash and confirms both ID lists.
3. For an actual simulation rerun, retain both pinned Python environments, the original v630 inputs, and `data/processed/circuits/C4`. Run `.venv/bin/python experiments/mn9_benchmark.py all`. The default path resumes the original run after checking the freeze and result hashes. For a fresh repeat of the frozen trial seeds, use an independent checkout and transfer the local acquisition inputs and C4 files. Keep the published fitted manifest for comparison. The new processes will refresh performance measurements.
4. To launch the separate FlyGym demonstration on this Mac, run `.venv/bin/mjpython experiments/flygym_live.py`. Space pauses, R resets, and Q exits. The saved fallback is `results/flygym/locomotion.png` or the locally available `results/flygym/locomotion.mp4`. The physics demo uses the upstream CPG and was observed running below real time.

For a fresh connected installation, follow the root README for the two locked environments, data acquisition and Phase 2 C4 preparation. Before preparing C4 on another machine, confirm the baseline v630 input revisions. Existing candidate input checks are byte-exact. A different software environment or regenerated Parquet representation may require transferring the original C4 inputs from the benchmark machine. Prepare input files before disconnecting. The current benchmark archive contains the exogenous stimulus events and both target neurons' data. The local-only full-network Brian2 worker outputs are under `results/local/mn9_benchmark`.

The live presentation can run from saved evidence without rerunning the full simulator batch. For classroom timing, open the notebook and selected figures first and start the CPG demo separately. Use the model table and time-course panels to explain the scope of the common task before discussing the error numbers.

For an offline test of the figures and the delivered manifest, use `.venv/bin/python experiments/mn9_evidence.py` in the root environment. Re-render the notebook with `.venv/bin/jupyter nbconvert --to notebook --execute notebooks/03_mn9_benchmark.ipynb --inplace --ExecutePreprocessor.timeout=300`.

## Verification commands (all offline, from the repository root)

```bash
.venv/bin/python audit/phase_2_1/verify_integrity.py        # 32 freeze/evaluation hash checks + chronology -> integrity_verification.json
.venv/bin/python experiments/mn9_evidence.py --verify-only   # recompute scores/aggregates from tracked artifacts
.venv/bin/python experiments/mn9_evidence.py                 # also re-render the three figures (data files unchanged)
.venv/bin/python -m pytest -q tests/test_mn9_benchmark.py    # 13 benchmark tests
.venv/bin/python -m pytest -q                                # full regression suite (36 tests, ~45 s incl. FlyGym)
```

While `fit_freeze.json` exists, `experiments/mn9_benchmark.py fit` only re-verifies the freeze hashes and reuses the frozen models. It never refits, and it raises an error if test data exist without a freeze. Do not delete the freeze to force a refit. Numerical results and limitations to show are in [RESULTS.md](RESULTS.md).
