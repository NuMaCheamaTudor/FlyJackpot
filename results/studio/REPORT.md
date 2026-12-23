# Research Studio: implementation and validation report

Merged into `main`. Built 2026-12-21; stability pass 2026-12-23, see [STABILITY.md](STABILITY.md). Machine: Apple M1 Pro, 8 cores, 16 GB, macOS.

## What was built

A local browser application (`./studio`) on top of the existing FlyGym 1.1.0 / MuJoCo 3.2.3 body and the recorded Phase 3.1 episode. It adds no new dependencies, uses no external services and binds only to 127.0.0.1.

| Area | Delivered |
|---|---|
| Scenarios | 7 JSON scenarios in `configs/studio/scenarios/` with seed, controller mode, expected behaviour and automated checks: free exploration, obstacle navigation, approach object, stop and probe, multiple objects, seeded random layout, recorded full-C0 playback |
| Environment | Configurable arena: size, walls, flat/ridged/pebble terrain, pillars, blocks, beads, posts, floor patches, start pose; seeded layout generation; layout hash |
| Editing | In-browser layout editor: place and remove objects, drag the start, set heading; an edited layout runs live |
| Behaviour | Explicitly labelled scripted diagnostic controller: walk, turn (arc; three-point back-up or turn on the spot when space is tight), approach, avoid, stop, scripted foreleg probe, resume, scripted recovery, done; drive commands are rate-limited (see STABILITY.md) |
| Live runs | Supervised worker process with streaming telemetry, pause/resume/stop, crash reporting, and saved episodes with checkpoints and integrity hashes |
| Viewport | Offscreen MuJoCo rendering over WebSocket; follow, free orbit (rotate/pan/zoom), top-down, close-up and event-aware cinematic cameras; smooth transitions; overlays for trajectory, contacts, mode ring and target marker |
| Telemetry | Simulation and compute time, throughput, pose, speed, heading, drive, controller mode, ground and object contacts, worker memory, events and checks. Phase 3.1: exact recorded population spike counts and brain/physics runtime per window |
| Replay | Scrubbable timeline with event and mode markers; play, pause, step and replay; 0.05–4× speed; click events or the minimap to seek; load saved episodes by path |
| Export | MP4 (H.264) with a labelled HUD, from the GUI or `./studio export`, plus a metadata JSON |

**Provenance** is shown in the UI as three labels. *Live computation* means physics is being stepped now. *Saved episode* means recorded integration states are replayed. *Recorded playback · Phase 3.1* means the frozen `integrated20` recording, loaded read-only after its manifest hashes are verified.

No neural activity is synthesized. Population activity appears only for the Phase 3.1 recording, as counts from its spike file. In that recording the body followed a scripted CPG schedule and the spikes did not steer it; the UI states this.

## Scientific preservation

- **Unchanged:** `src/phase31`, the C0 graph, frozen results, benchmarks and fixtures.
- **Phase 3.1 replay:** goes through `Recording.read` and does not re-simulate.
- **Studio physics:** stepping uses FlyGym's default timestep, integrator, solver and contact pairs. The fast path is bit-identical to `SingleFlySimulation.step`.
- **Integrity audit:** `audit/phase_2_1` runs 32 hash checks with 0 failures.
- **User's local changes:** `results/environment.json`, `results/flygym/metadata.json` and the untracked `src/phase32/` were left untouched and were not committed.

## Tests

| Suite | Result |
|---|---|
| Studio tests (`tests/test_studio_*.py`, 219 tests) | **219 passed** |
| Whole suite in the working tree (273 tests) | 272 passed, **1 failed**: `test_circuits.py::test_reference_and_baseline_preserved` |
| Whole suite in a fresh clone, with the local data copied in | **273 passed, 0 skipped, 0 failed** |
| Whole suite in a fresh clone, nothing added | 256 passed, 16 skipped, **1 failed**: `test_actual_matched_inputs_and_reference_seed_replay` |

The one failure is caused by the user's preserved local edit of `results/environment.json`, which is a baseline-hashed file. In a fresh clone the same test passes. In a bare clone the 16 skips and the one failure occur because the downloaded data and local recordings are gitignored; that failing test does not check for its recordings and raises `FileNotFoundError`.

**What the studio tests cover:**
- scenario loading and about 48 invalid configurations;
- deterministic seeded layouts;
- object placement and removal;
- controller state transitions;
- bit-identical fast stepping;
- deterministic reset and checkpoint restore;
- contact enter and exit events;
- telemetry slicing and seeking;
- save and load with tamper detection;
- camera presets and invalid camera values;
- MP4 export (ffprobe);
- read-only Phase 3.1 loading;
- live worker completion, crash and pause/resume/stop;
- HTTP and WebSocket error handling;
- cross-origin WebSocket rejection.

**Bugs found by the test suite and fixed:**
1. A crashed worker was never reported as failed.
2. Restoring a checkpoint dropped controller events.
3. Two bad requests returned 500 instead of 400.
4. Paths outside the repository raised errors.
5. Malformed scenario sections leaked the wrong exception types.
6. Non-finite camera values produced black frames.

**Demo episodes** (`results/local/studio/episodes/demo-*`, final code): all six scripted scenarios pass every automated check.

## GUI verification (Chrome, real interaction)

Verified by clicking and dragging in the running app:
- scenario switching (all 7);
- play, pause, stop, frame stepping, replay and the speed selector;
- timeline scrubbing and click-to-seek on events;
- every camera preset, plus orbit drag and zoom during playback;
- layout editing (added a bead and a pillar) followed by a live run that visited both targets and passed its checks;
- live pause and resume (frame count frozen while paused, then continued) and stop;
- a random-seed live run of the randomized layout;
- recorded full-C0 playback with the population heatmap and runtime chart;
- MP4 export from the GUI.

**Defects found in the GUI and fixed:**
- the follow camera viewed the fly from the front;
- the close-up camera clipped into the fly at spawn;
- stale JavaScript was served from cache;
- a long export link overflowed the page layout;
- the far clipping plane blanked the zoomed-out orbit view.

A GIF of the walkthrough is at `results/local/studio/gui/flyjackpot_studio_gui_walkthrough.gif`.

## Performance (measured; details in `PERFORMANCE.md`)

| Path | Simulated s per wall s |
|---|---|
| Phase 3.1 integrated run, body + full C0 brain (reference, unchanged) | 0.0488 |
| Studio, FlyGym `sim.step` | 0.049–0.064 |
| Studio fast path, before profiling | 0.077 |
| Studio fast path with `mj_forwardSkip` (adopted, bit-identical) | 0.077–0.105 (0.075–0.099 for the six demos run two at a time) |

- **Where the time goes:** a tick is dominated by MuJoCo itself (about 570 µs for `mj_step`; collision detection is about 45% of a forward pass, over 2715 contact pairs). Python orchestration is about 5%.
- **Viewport rendering** at 1280×720 to 1600×1000 takes 10–15 ms to render plus 5–7 ms for JPEG, which gives 27–50 fps in the browser.
- **Export** writes about 35 video frames per second of wall time.
- **Not done:** faster-than-real-time physics. It would need fewer contact pairs or solver changes, which would alter the numerics, so none were made.

## Limitations and remaining blockers (honest)

- **Behaviour is scripted.** The controller uses ground-truth pose and is a software fixture. It is not driven by C0 and is not a scientific result. It is labelled as such everywhere: UI banner, HUD, exports and README.
- **The live full-C0 brain is not offered in the GUI.** The brain plus body runs at 0.0488× and needs several GB of memory. The brain is available as verified recorded playback only.
- **Physics is slower than real time,** about 10–13× slower for studio scenes.
- **Cosmetic issues:**
  - event labels sometimes repeat the kind ("bead bead-1");
  - in the Phase 3.1 arena the plain background shows past the floor edge when fully zoomed out.
- **GUI testing scope:** GUI behaviour was verified interactively in Chrome. Browser automation is not part of the pytest suite; the API and WebSocket are.

## Artifacts

- Launcher: `./studio` (`./studio serve | run | export`).
- Exports: `results/local/studio/exports/final-multi-object-cinematic.mp4`, `final-stop-and-probe-close.mp4`, `final-obstacle-navigation-top.mp4`, `final-recorded-c0-follow.mp4`, and GUI exports.
- Profiling: `experiments/studio_profile.py`, `results/studio/performance.json`, `results/studio/PERFORMANCE.md`.
