# Phase 3.1 acceptance

**CONDITIONAL PASS** for the offline full-C0 runtime, bridge, and controlled assay entry. The physiological odor pathway remains gated. The body uses scripted CPG commands. Arena readings and C0 outputs are recorded, with no neural motor mapping, intake, or reinforcement enabled.

The branch starts at `66ee25d52c9612ab22b6841d10782d954d3100f0`. All 335 Phase 2 inventory entries and 15 pinned inputs were checked. No baseline paths were changed by this branch. The two existing local metadata edits were left in place. All 36 original tests passed without skips in a clean checkout with original fixtures; the in-place baseline hash test flags the existing edits. All 32 benchmark integrity checks passed, along with 18 new tests for the bridge, arena, replay, and assay protocol.

| Acceptance item | Evidence |
| --- | --- |
| Full C0, 0.1 ms | 127,400 neurons and 14,687,178 directed connection rows, pinned input hashes, unchanged reference weights, signs, solver, refractory rules and 18-tick delays. Brian2 2.5.1 and FlyGym 1.1.0 / MuJoCo 3.2.3 use separate locked environments. |
| Frozen input and spike parity | Sugar100 seed 0: 9,609 spikes. Water160 seed 11: 5,578. Native input arrays and prescribed replay both reproduce all ordered IDs and integer ticks. Monolithic, 5/10/20 ms and irregular windows (including one tick) preserve reference terminal arrays. The new synthetic odor fixture reproduced all 356,160 spikes from one-shot execution under irregular chunking. [Neural evidence](brain_validation.json) |
| Delay and RNG restart | At tick 4,987, a fresh process resumed with 2,398 queued synaptic deliveries and the buffered RNG cursor at 3,680. It reproduced every suffix event and the terminal state exactly. [Neural evidence](brain_validation.json) |
| Causality and faults | At boundary `k` the worker sees sensor samples and contact edges stamped through `k`. Physics holds the previous bounded drive while C0 steps; the next command is committed after both acknowledge `k+W`. Pose and source coordinates stay on the evaluator side. Contact frames retain original edge ticks. Unknown IDs, injected FlyGym termination, read/write timeouts, stale responses, invalid event ledgers and nonfinite replies stop the episode at the last committed boundary. Saturation is logged and the applied command stays within its bounds. [Fault and sweep evidence](bridge_validation.json) |
| Long run and replay | 100,000 ticks (10.000 s), 500 acknowledged windows, 30,494 spikes, 9,768 delivered pulses, zero drift, loss, duplicates, invalid commands or nonfinite states. A fresh worker and body resumed at tick 50,000; all remaining spike IDs/ticks, MuJoCo integration vectors including warmstart, commands, sensory frames and terminal C0 state matched. Recorded throughput was 0.0488× with 532 ms window p95. [Run manifest](../../results/phase31/integrated20.json) · [Monolithic check](integrated_parity.json) |
| Memory | A fresh 12-second integrated run exactly matched every recorded body state and spike in the first 10 seconds. It had zero violations through 120,000 ticks; post-warmup peak RSS grew 3.62% in the host and 0% in the worker (limit 10%). [Integrated stress](integrated_stress.json). Separate 20-second, full-C0 sugar stress: 200,000 ticks, 197,682 spikes, no duplicate events, finite state at every boundary and 0.034% peak RSS growth after 2 seconds of warmup (limit 10%). [Memory evidence](brain_stress.json) |

Reference trials retain their native per-modality refractory setting. In the integrated fixture, the union of the frozen sugar and water pulse targets explicitly uses the upstream zero-refractory direct-input rule. The prerecorded pulses are scheduled at fixed offsets independently of contact and odor geometry. The contact ledger contains 776 distinct tarsal edges with no duplicates and a maximum sampling lag of 19.9 ms.

All **242 full-C0 assay trials** completed (2 frozen references, 60 calibration runs and 180 held-out runs; 42 conditions). All 112 direct target checks passed and all 14 blank/sham trials were silent. Sugar and water elicited MN9 responses while the six Mushroom Body groups remained silent. Water depolarized sampled Kenyon cells and an APL cell below threshold, resolving some of the apparent inactivity. Both reviewed DM1 and VA2 pathways, and their PN bypasses, could recruit Mushroom Body activity. The synthetic odor patterns recruited roughly 63–64% of Kenyon cells; activity persisted through recovery, and equal-pulse identity shuffles also recruited roughly 63%. APL output silencing raised recruitment to about 94%. Those results fail the prespecified odor pathway gate. The original weights remain intact in runtime; assay variants are isolated and labeled. [Assay report and commands](MB_ASSAYS.md) · [Paired results and negative cases](assay_results.json)

The worker reuses Brian's prepared Cython schedule and C++ delay queue for an entire episode. At 20 ms, stock repeated calls took 9.253 wall seconds per simulated second (6.534 s of repeated preparation); the persistent version took 2.813 s and matched the reference. The one-thread [C++ probe](cpp_probe.json) used frozen pulses and the same graph: 2.414 s executable wall time after a 6.399 s build, with exact sugar spike IDs/ticks. Its terminal voltage bits differed, and interactive step and restart were not demonstrated. Cython remains the validated backend.

| Integrated window | Brain p50 / p95 | Physics p50 / p95 | Bridge p50 / p95 | Sim s per wall s |
| --- | ---: | ---: | ---: | ---: |
| 5 ms | 13.60 / 15.41 ms | 96.86 / 125.77 ms | 0.16 / 0.22 ms | 0.0505 |
| 10 ms | 25.12 / 28.08 ms | 199.69 / 269.61 ms | 0.23 / 0.31 ms | 0.0486 |
| 20 ms | 47.68 / 57.67 ms | 401.84 / 546.40 ms | 0.34 / 0.44 ms | 0.0478 |

The one-second sweeps ran alongside other tests. Brain and physics overlap; bridge timings cover coordination and residual transport. All sweeps agree at 51 common body ticks and reproduce the same ordered spike stream and terminal neural arrays. Physics dominates; real-time criteria were not met. The [video](../../results/phase31/integrated20.mp4) uses all 501 saved body states at 50 fps, with tracking, top and close cameras and exact previous-50-ms population counts. FFmpeg decoded all frames. Render p50/p95 were 9.70/12.60 ms (HUD 3.49/4.31 ms), and 10 s exported in 7.53 s. Peak RSS was 1,008 MiB for replay and 168 MiB for the encoder. [Render evidence](../../results/phase31/integrated20.render.json) · [Activity plot](../../results/phase31/activity.png)

Optional NVIDIA evaluation: start with [Brian2CUDA](https://brian2cuda.readthedocs.io/en/latest/introduction/) on a separate Linux host. Pin the GPU, driver/toolkit, Brian/backend versions, compiler flags and FP64 with fast math disabled. Begin with the exact C0 graph and CPU-generated frozen sugar, water and odor pulses to isolate numerical differences from RNG differences. Require ordered spike and terminal-state parity before testing live windows, device RNG restart, delayed events, 5/10/20 ms transfers, and the complete 10-second bridge loop. Measure compile time, peak VRAM, transfer, compute and end-to-end p50/p95 independently. Evaluate [GeNN](https://brian2genn.readthedocs.io/en/stable/introduction/) as a separate port. A change in accumulation order or failure to restore device state keeps a backend experimental.

Reproduce from the repository root with the locked environments and previously acquired inputs:

```sh
audit/phase_3_1/verify_baseline.sh
MUJOCO_GL=disable MPLBACKEND=Agg MPLCONFIGDIR=.cache/matplotlib \
  .venv/bin/python -m pytest -q tests/test_phase31_*.py
MPLCONFIGDIR=.cache/matplotlib configs/neural/.venv/bin/python -m audit.phase_3_1.brain_validation
MPLCONFIGDIR=.cache/matplotlib configs/neural/.venv/bin/python -m audit.phase_3_1.brain_validation --stress 20 --output results/local/phase31/brain_stress.json
MPLCONFIGDIR=.cache/matplotlib configs/neural/.venv/bin/python -m audit.phase_3_1.cpp_probe --build-dir /tmp/flyjackpot-cpp-new
./phase31 simulate --duration 10 --window-ms 20 --verify-restart --output results/local/phase31/replica.npz
./phase31 simulate --duration 12 --window-ms 20 --output results/local/phase31/extended.npz
MPLCONFIGDIR=.cache/matplotlib configs/neural/.venv/bin/python \
  -m audit.phase_3_1.integrated_parity results/phase31/integrated20.npz --prefix-of results/local/phase31/extended.npz
for w in 5 10 20; do
  ./phase31 simulate --duration 1 --window-ms "$w" --output "results/local/phase31/replica-${w}.npz"
done
MUJOCO_GL=disable MPLBACKEND=Agg MPLCONFIGDIR=.cache/matplotlib \
  .venv/bin/python -m audit.phase_3_1.bridge_validation --faults --windows results/local/phase31/replica-{5,10,20}.npz
MPLCONFIGDIR=.cache/matplotlib configs/neural/.venv/bin/python \
  -m audit.phase_3_1.integrated_parity results/phase31/integrated20.npz
./phase31 replay results/phase31/integrated20.npz --output results/local/phase31/replica.mp4 --fps 50 --activity-plot results/local/phase31/replica.png
```

For the body-only fixture add `--body-only` to `simulate`. For the assay run and analysis commands see [MB_ASSAYS.md](MB_ASSAYS.md).
