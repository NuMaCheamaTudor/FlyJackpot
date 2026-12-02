# FlyJackpot

## Objective and current scope

University computational neuroscience research on food-reward learning in an embodied adult *Drosophila melanogaster* model. Phase 1 verifies scientific sources, biomechanics, connectome inputs and one published neural experiment. It does not implement a reward device, gambling mechanics, new learning agents or transmitter/metabolic dynamics.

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

## Essential scientific limitations

FAFB is one 7-day-old female specimen. Segmentation v783 and annotation release v2.1.0 match by exact root-ID sets; v630 reproduction inputs remain separate. Counts reconstructed from EM are anatomical evidence; transmitter classifications are predictions. Neither establishes receptor dynamics, release concentrations or functional synaptic conductance. Simulation seeds are computational repeats, not biological replicates.

The extracted labelled MB core is an anatomical candidate set, not a validated functional reduction. Its excluded boundary connections are quantified. ALPNs do not exhaust MB sensory inputs; feedback, descending pathways and internal-state circuitry require review before dynamical reduction.

Shiu's fixed-weight model has no learning, neuromodulation or metabolism. FlyGym odor intensity is not gustatory spiking, and feeding motor-neuron output is not a walking command. The brain connectome lacks a complete VNC-to-muscle mapping. Although the selected physics and neural timesteps both equal 0.1 ms, stateful synchronization, calibrated sensory encoders and motor decoding remain unimplemented and unvalidated. Real-time execution is not established.

Reward-prediction errors are model quantities, not direct dopamine measurements. Hunger/satiety require independent biological justification. Rat/human near-miss findings do not establish near-miss responses or addiction in flies. Phase 1 ends here; advancing requires explicit approval.
