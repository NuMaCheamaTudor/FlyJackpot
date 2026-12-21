# FlyJackpot

## Objective and current scope

University computational neuroscience research on food-reward learning in an embodied adult *Drosophila melanogaster* model. Phase 1 verifies scientific sources, biomechanics, connectome inputs and one published neural experiment. Phase 2 tests version-consistent anatomical circuit reductions against the unchanged full-brain reference. It does not implement a reward device, gambling mechanics, new learning agents or transmitter/metabolic dynamics.

Verified bibliographic records and evidence limitations are in [the literature matrix](research/literature_matrix.csv) and [BibTeX bibliography](research/references.bib). These are research notes for independent review, not a final academic report. Four published computational approaches are identified (Shiu, Bennett, Springer, Jiang); only the original Shiu implementation is exercised here.

## Installation

Run commands from the repository root with [uv](https://docs.astral.sh/uv/). Native macOS arm64 is the tested platform. No system Python packages are changed.

```sh
export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.cache/python"
export MPLBACKEND=Agg
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export XDG_CACHE_HOME="$PWD/.cache"
uv python install 3.11.14 3.10.19
uv sync --locked
uv sync --project configs/neural --python 3.10.19 --locked
```

The root environment pins FlyGym 1.1.0, MuJoCo 3.2.3, NumPy 1.26.4, SciPy 1.14.1 and Pandas 2.2.3 to retain the publication-era API. The isolated neural environment preserves Brian2 2.5.1, NumPy 1.22.3, SciPy 1.8.1 and Pandas 1.4.3 from the original numerical stack, with native macOS packages instead of its Windows-specific Conda builds. Both environments have complete `uv.lock` files.

[FlyGym 2.x](https://neuromechfly.org/2.1.1/migration/) is a different API: direct scene composition/state access replaces Gymnasium observations/actions. Current 2.1.1 requires Python ≥3.12, NumPy ≥2 and MuJoCo ≥3.16. Official locomotion and vision interfaces exist; olfaction has no matching interface in the inspected source. It is not a drop-in update. The migrated `flygym-gymnasium` package is a separate alternative, not the package used in this reproduction.

## Dataset acquisition

```sh
.venv/bin/python experiments/acquire.py all
```

[The manifest](configs/datasets.json) supplies immutable source revisions, versions, access conditions, licenses, schemas, sizes, local paths and SHA256 checksums. Existing files are verified; mismatches stop acquisition without altering raw data. Raw and processed scientific datasets are ignored by Git.

The minimum selected inputs total approximately 1 GB: aggregate v783 connectivity, proofread IDs, publication annotations, a neuropil count table, original v630 model inputs and small numerical reference outputs. The 9.5 GB synapse-coordinate table is explicitly excluded. Public Zenodo/GitHub downloads need no credentials; the live Codex portal requires sign-in. The annotation repository has no standalone license at the pinned revision: use it locally and confirm the paper's supplemental-data licensing scope before redistribution.

## Experiments

```sh
.venv/bin/python experiments/environment.py
.venv/bin/python experiments/flygym_smoke.py
.venv/bin/python experiments/flygym_smoke.py --sensory-only --output results/sensory
configs/neural/.venv/bin/python experiments/shiu_reproduce.py --input-hz 100
.venv/bin/python experiments/compare_shiu.py
JUPYTER_RUNTIME_DIR="$PWD/.cache/jupyter" IPYTHONDIR="$PWD/.cache/ipython" \
  .venv/bin/jupyter nbconvert --to notebook --execute notebooks/01_fafb783.ipynb \
  --inplace --ExecutePreprocessor.timeout=300
.venv/bin/python -m pytest -q
```

To repeat the additional default-example baseline and independent first-trial seed check:

```sh
configs/neural/.venv/bin/python experiments/shiu_reproduce.py --input-hz 150 --output results/shiu150
configs/neural/.venv/bin/python experiments/shiu_reproduce.py --input-hz 150 --trials 1 --output results/local/shiu_probe
```

FlyGym executes the official CPG controller twice with a controlled seed and checks position trajectories. The separate sensory probe exercises vision and odor observations. Native offscreen graphics works on this Mac; Codex's restricted Cocoa/XPC sandbox stalled imports, so graphics commands required native execution access. Linux EGL/OSMesa alternatives were not tested.

For the Phase 1.0 live physics viewer on macOS, use:

```sh
.venv/bin/mjpython experiments/flygym_live.py
```

Drag to rotate and scroll to zoom. Space pauses or resumes; R/Backspace resets the fly, controller and camera to seed 0; Q/Escape or window closure exits. Simulation time and measured real-time factor appear above the fly and in the console. Scene updates are capped at 30 Hz; the unchanged 0.1 ms physics runs as quickly as hardware allows, up to real time. The existing infinite collision plane is also rendered infinitely so the ground stays visible during continuous walking.

With uv's standalone Python, MuJoCo 3.2.3's launcher omits the Python and macOS system library search directories. This Mac has the local launcher compatibility fix; repeat it after rebuilding the virtual environment. It changes no dependency versions or binaries:

```sh
.venv/bin/python experiments/configure_mjpython.py
```

The neural command runs 30 one-second trials of the original 100 Hz sugar-sensing condition, serially, with seed 0. Upstream code is downloaded as a small licensed subset into `.external/shiu`, without source modifications. Its generic example's prose, current default and stored output differ in stimulation frequency; comparison uses the explicitly named 100 Hz reference. Seeds and generating software for that reference are unavailable, so comparisons are descriptive rather than a prespecified equivalence test.

Experiment JSON metadata, compact rate tables and the rendering screenshot are in `results/flygym`, `results/sensory`, `results/shiu100` and `results/shiu150`; the environment audit and connectome metrics are in `results`. Videos and spike-event Parquet files stay local and ignored by Git. The executed notebook contains actual tables and plots. The full brain has 127,400 neurons and 14,687,178 model connections; run one neural process at a time on memory-constrained machines. Measured resource use is recorded per experiment rather than promised for other hardware.

## Circuit extraction and validation (Phase 2)

```sh
.venv/bin/python experiments/acquire.py phase2
.venv/bin/python experiments/circuit_sources.py
.venv/bin/python experiments/circuit_prepare.py
.venv/bin/python experiments/circuit_validate.py --stage pilot
.venv/bin/python experiments/circuit_validate.py --stage all
JUPYTER_RUNTIME_DIR="$PWD/.cache/jupyter" IPYTHONDIR="$PWD/.cache/ipython" \
  .venv/bin/jupyter nbconvert --to notebook --execute notebooks/02_circuit_reduction.ipynb \
  --inplace --ExecutePreprocessor.timeout=300
.venv/bin/mjpython -m pytest -q
```

[The saved protocol](configs/circuit_protocol.json) defines candidates, seeds, conditions, engineering tolerances and resource limits. Extraction uses official v630 annotation release v1.1.0; v783 anatomy remains separate. Thresholds 5/10/20/50 affect anatomical node selection only. Functional candidates preserve original node order, IDs, internal edges and signed weights. C1 is the annotated core; C2 adds one or two upstream hops and sensory populations; C3 adds return-path intermediates; C4 adds input-to-MN9 corridors and anatomically downstream descending candidates. These graph criteria do not establish walking control.

Six 0.1-second pilots, eighteen 1-second calibration trials, twelve 1-second held-out trials and one calibration-only boundary replay were completed serially, plus an independent exact candidate repeat. Calibration uses sugar100 seeds 0/1/2; held-out conditions are sugar200 and water160 seeds 11/12/13. These are selected official stimulus conditions with fewer trials, not complete paper reproductions. Phase 1's verified 30-trial results remain unchanged.

The first same-seed pilot failed actual input equality. Amendment A1 was recorded before calibration: C0 still uses original PoissonInput, while candidates receive its measured exogenous stimulus pulses by original ID/time through zero-delay voltage increments. These pulses are external experimental stimulation, not brain spikes or states. All retained stimulus pulses are verified from before/after voltage measurements. The monitored C0 seed-0 trial exactly matches saved Phase 1 events. Recorded endogenous boundary activity is supplied only in the explicitly labeled calibration replay, never to autonomous held-out candidates.

No candidate passed all predeclared criteria; C0 remains selected. C4 contains 39,588 neurons and 5,372,508 internal connections, retains 99.884% of incoming core synaptic weight, and achieves calibration evaluation-rate RMSE 0.151 Hz (trial SD 0.021; 95% t interval 0.099–0.202). It fails one MN9 rate tolerance and the 2× total-runtime target (observed 1.878×, approximately 52% lower peak RSS). Held-out sugar200 passes the accuracy criteria, but all water160 trials fail MN9 onset criteria. Calibration-only recorded boundary replay gives zero error on the predefined evaluation set; this full-brain-dependent diagnostic is ineligible for selection. Three computational trials give limited uncertainty estimates, not biological replication. All 6,270 core neurons are silent in the sugar calibration reference; zero core error and undefined correlations do not validate active Mushroom Body processing. The informative responses in these assays are sensory, descending and MN9 activity.

[The executed notebook](notebooks/02_circuit_reduction.ipynb) contains actual population, boundary, threshold, connectivity, anatomical-anchor, activity, performance and Pareto figures. Compact outputs are in `results/circuits`; per-neuron inventories, sparse matrices and exact candidate inputs remain ignored under `data/processed/circuits`, with spike events and logs in `results/local/circuits`. Validation resumes completed cases only after checking protocol and data/output checksums. Workers are serial, limited to 6 GiB RSS and 180 seconds each; preparation peaked near 3.9 GiB. Initialization, compilation and simulation times are separate; first-frequency compilation must not be interpreted as steady-state speedup.

Official shared annotation anchors cover 99.858% of original v630 model IDs, but anchor correspondence does not validate whole-neuron identity after splits/merges. No complete validated v630↔v783 mapping was acquired; none is applied to functional experiments. Missing annotation fields remain unresolved. The reward-data inventory checks public ZIP64 directories and two small empirical MAT/CSV samples (CRC/SHA256); it avoids the 6.49 GB full archive. Those data may support future behavior-only calibration with held-out animals and contingencies after schema/exclusion review. No reward-learning model was fitted.

## Research Studio (interactive application)

```sh
./studio                      # start the application and open http://127.0.0.1:8765/
./studio serve --port 8765    # server only
./studio run stop-and-probe   # compute a scenario headlessly into a saved episode
./studio export results/local/studio/episodes/<id> --output demo.mp4 --camera cinematic
```

The studio is a local browser application (Tornado server bound to 127.0.0.1, MuJoCo offscreen rendering, no external services or new dependencies). Left: scenario selection, seed, duration and an arena layout editor (place/remove beads, posts, pillars, blocks and floor patches; drag the start marker, shift-drag to set heading). Centre: the 3D viewport with follow, free-orbit (drag, shift/right-drag pan, wheel zoom), top-down, close-up and event-aware cinematic cameras. Right: recorded telemetry (pose, speed, heading, drive, controller mode, ground/object contacts, compute throughput, memory, events and automated scenario checks); for the Phase 3.1 recording also exact recorded population spike counts and per-window brain/physics runtime. Bottom: play/pause, stop, frame stepping, replay, 0.05–4× speed, a scrubbable timeline with event and mode markers, live-simulation pause/resume/stop, and MP4 export. Keyboard: space, ←/→, 1–5 (cameras), R.

Scenarios live in `configs/studio/scenarios/*.json` (schema `flyjackpot-studio-scenario-v1`): free exploration, obstacle navigation, approaching an object, stopping and probing an object, multiple-object exploration, seeded randomized layouts and the recorded full-C0 Phase 3.1 playback. Each has a seed, an explicit controller mode, the expected software behaviour and automated checks evaluated after every run.

**Provenance labels.** *Live computation* means FlyGym/MuJoCo physics is being stepped now in a supervised worker process. *Saved episode* replays recorded integration states without stepping. *Recorded playback · Phase 3.1* replays `results/phase31/integrated20.npz` read-only after verifying its manifest hashes. All behaviour in studio scenarios comes from an explicitly labelled **scripted diagnostic controller** (ground-truth pose, obstacle boundary following, a scripted foreleg "probe" animation). It is a software fixture: it is not driven by the C0 model and is not a scientific result. In the Phase 3.1 recording the body followed a scripted CPG schedule; recorded spikes did not steer it.

Studio stepping is bit-identical to FlyGym's `SingleFlySimulation.step` (verified in tests); it only avoids building FlyGym's Python observation dictionary every tick. Timestep, integrator and solver settings are FlyGym defaults; nothing in `src/phase31`, the C0 graph or frozen results is modified. Episodes and exports are written to `results/local/studio/` (ignored by Git). Measured performance is in `results/studio/PERFORMANCE.md` and the validation report in `results/studio/REPORT.md`.

## Essential scientific limitations

FAFB is one 7-day-old female specimen. Segmentation v783 and annotation release v2.1.0 match by exact root-ID sets; v630 reproduction inputs remain separate. Counts reconstructed from EM are anatomical evidence; transmitter classifications are predictions. Neither establishes receptor dynamics, release concentrations or functional synaptic conductance. Simulation seeds are computational repeats, not biological replicates.

The anatomical MB cores and expanded candidates are not biologically validated reductions. Phase 2 quantifies their boundaries and computational response errors; no reduced candidate meets all engineering acceptance criteria. ALPNs do not exhaust MB sensory inputs, and a high retained synaptic-weight fraction does not guarantee response preservation.

Shiu's fixed-weight model has no learning, neuromodulation or metabolism. FlyGym odor intensity is not gustatory spiking, and feeding motor-neuron output is not a walking command. The brain connectome lacks a complete VNC-to-muscle mapping. Although the selected physics and neural timesteps both equal 0.1 ms, stateful synchronization, calibrated sensory encoders and motor decoding remain unimplemented and unvalidated. Real-time execution is not established.

Reward-prediction errors are model quantities, not direct dopamine measurements. Hunger/satiety require independent biological justification. Rat/human near-miss findings do not establish near-miss responses or addiction in flies. Phase 2 ends here; advancing to plasticity, brain–body integration or a reward environment requires explicit approval.
