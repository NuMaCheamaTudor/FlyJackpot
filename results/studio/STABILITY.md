# Research Studio: stability and robustness pass

Merged into `main`. Milestone closed 2026-12-23 with the limitations below. Machine: Apple M1 Pro, 8 cores, 16 GB, macOS.

This covers the **scripted diagnostic controller** and its motor command only. It is software robustness evidence, not a scientific result. The C0 model, `src/phase31`, the frozen benchmarks and MuJoCo's timestep, solver, integrator and contact settings are unchanged.

## Result

193 seeded episodes, identical layouts before (`aec9d64`) and after, scored by the same analyzer (`src/studio/robustness.py`):

| Metric | Before | After |
|---|---|---|
| Episodes with any flag | 192 / 193 (99%) | **98 / 193 (51%)** |
| Total stuck time | 72.2 s | **9.5 s** |
| Longest stuck time in one episode | 4.84 s | **0.79 s** |
| Longest single turn | 6.35 s | **1.80 s** (watchdog limit) |
| Most mode changes in 1 s | 53 | **8** |
| Most left/right pivot reversals in 2 s | 182 | **3** |
| Longest continuous body contact | 3.09 s | **0.08 s** |
| Obstacle and wall collisions | 7291 | **2165** (-70%) |
| Largest drive step between frames | 2.2 | **0.08** |
| Episodes with a flip | 10 | **0** |
| Highest body lift | 2.33 mm | **0.77 mm** |
| Probes completed | 253 / 486 | 245 / 486 |

Flagged episodes by reason:

| Reason | Before | After |
|---|---|---|
| Pivot oscillation | 162 | 4 (exactly at the threshold of 3) |
| Body lifted (> 0.35 mm) | 155 | 42 |
| Stuck (any 1 s window with < 0.5 mm and < 25 deg net change) | 99 | 74 |
| Endless pivot (> 2 s) | 82 | 0 |
| Mode chatter (> 8 per s) | 77 | 0 |
| Flip | 10 | 0 |
| Persistent body contact (> 0.5 s) | 1 | 0 |

## What still gets flagged

**Half of the episodes still carry a flag**, because the thresholds were fixed before tuning and one 10 ms frame is enough. No episode stays stuck, spins or oscillates.

- **Stuck (74):** short pauses. The watchdog needs 0.6 s to notice a lack of progress, and backing up and returning to the same spot also counts. The number of flagged episodes fell far less than the stuck *time* (-87%); on the dev set it rose from 17 to 19.
- **Body lifted (42):** in the cases inspected, bounces of 10-60 ms while turning, with no object in contact.
- **Very cramped layouts:** two in the fuzzer stayed wedged in its crude body model. Both got free in the real physics.

## Known limitation: collisions remain

Collisions are counted but were never a failure flag, so the flag rate above does not include them. A collision is any body part, legs included, starting to touch an obstacle or wall outside a deliberate probe.

- **Every one of the 193 episodes still has at least one** (192 before). The median per episode fell from 35 to 7, and the maximum from 111 to 54.
- **20 episodes have more collisions than before**, most clearly `user-edited-s2` (7 to 46), `randomized-s386` (10 to 45), `tight-s262` (11 to 46) and `multi-object-s2` (7 to 36).
- Contacts are now brief: body contact never lasts over 0.08 s (3.09 s before), and total contact time fell from 378 s to 120 s.

| Layout type | Episodes | Collisions per episode |
|---|---|---|
| dense (12 obstacles) | 72 | 36.1 -> 12.0 |
| tight (9 mm half-width arena) | 36 | 34.2 -> 12.4 |
| randomized | 64 | 43.9 -> 7.8 |
| multi-object | 6 | 36.5 -> 26.8 |
| manual-test layout | 3 | 66.0 -> 31.0 |
| obstacle navigation | 4 | 26.0 -> 8.0 |
| free exploration | 4 | 15.5 -> 15.0 |
| stop and probe / approach | 4 | 15.8 -> 1.3 |

## Known limitation: fewer probes completed

The controller completes 245 of 486 probes (50.4%), down from 253 (52.1%). Per episode, 40 improved, 43 got worse and 102 were unchanged; episodes with no probe at all rose from 12 to 16, and 16 targets were abandoned.

**The drop is larger on the only unseen set: 38 to 27 of 70 (54% to 39%).** It is concentrated in cramped layouts: dense 93 to 81 and tight 51 to 46, against 89 to 96 on ordinary randomized ones. The likely reason is that detours, back-ups and recoveries use up time in a 6 s episode; this was not tested separately.

## By set

Each held-out set was new when first run. The first five each exposed a fault that was then fixed, so **only `verify` was unseen by the final code.**

| Set | Episodes | Flagged | Stuck time (s) | Probes | Role, or fault it exposed |
|---|---|---|---|---|---|
| dev | 37 | 37 -> 22 | 15.6 -> 2.9 | 40 -> 43 of 66 | used for tuning |
| held-out | 26 | 26 -> 13 | 7.0 -> 1.1 | 39 -> 35 of 70 | narrow-gap livelock |
| fresh | 26 | 25 -> 17 | 6.9 -> 1.5 | 35 -> 35 of 70 | turn/resume chatter |
| unseen | 26 | 26 -> 8 | 14.5 -> 0.3 | 30 -> 38 of 70 | recovery loop |
| final | 26 | 26 -> 13 | 11.7 -> 0.9 | 32 -> 37 of 70 | permanent wedge |
| confirm | 26 | 26 -> 13 | 8.5 -> 1.2 | 39 -> 30 of 70 | stale turn goal |
| **verify** | 26 | **26 -> 12** | **8.1 -> 1.6** | 38 -> 27 of 70 | **never used for a change** |

Per-episode data: `stability.json`.

## Verification and evaluation limits

**Checked on 2026-12-23:**
- **All 386 episodes were run.** Each saved recording covers its full duration without gaps, on the layout its configuration defines. Re-scoring them reproduces every per-episode value in `stability.json`.
- **The runs are reproducible.** 76 episodes were executed again from fresh clones of both commits: the whole `verify` set and 12 random others, before and after. All 76 were bit-identical in every recorded array except wall-clock time.
- **The held-out layouts are intact.** All 193 layouts differ. The 26 `verify` layouts appear only in their one before/after pair, and the controller has not changed since.
- **The thresholds are the original ones.** All eight were set before the first baseline run and never changed. The collision count was added during tuning, applies equally to both sides and fails no episode.

**Limits:**
- `verify` has only 26 episodes. Its 46% flag rate has a 95% interval of roughly 29% to 65%.
- It uses new seeds from the same layout generators as the tuning sets, so it does not show how the controller handles different kinds of arena.
- It was the sixth held-out set. The plan was not registered in advance; sets were added each time one exposed a fault.
- Episodes last 2 to 9 s. "No permanent stuck state" is not shown for longer runs.
- 310 of the 386 episodes were checked by re-scoring, not by running them again. Bit-identical results were only tested on this machine.
- The recordings are gitignored, so re-scoring needs this machine or a new run.

## Faults found and fixed

| Observed | Cause | Fix |
|---|---|---|
| Six seconds of spinning beside a probed bead | The heading error flips between +180 and -180 deg, and the pivot reversed with it | Turns commit to one direction |
| Body bouncing and climbing | Full-power turning on the spot | Measured low-bounce arc (`turn_sweep.json`); back up when there is no room; turn on the spot last |
| Abrupt transitions | The drive command stepped by up to 2.2 | Ramp of at most 8 per second |
| Never giving up | No progress check or deadline | Watchdog, labelled `recover` mode, target deadlines |
| Up to 46 turn/resume changes per second (`dense-s131`) | A goal re-chosen on the other side counted as an overshoot | Only a nearly aligned turn can overshoot; 0.15 s minimum gap between turns |
| 150 recoveries in 0.6 s (`tight-s244`) | Recovery had zero length without room to back up, and the next turn kept an expired timer | Recovery always acts; the timer restarts |
| Permanently wedged (`tight-s264`) | Every recovery repeated the same blocked turn | Repeated recoveries alternate between backing, turning and walking out |
| Full circle before a target straight ahead (manual-test layout) | A new target did not replace the goal of a turn in progress | It does now |

The "avoid" label is also held for at least 0.15 s. That affects the label, not the steering, and lowers the mode-change count slightly.

## GUI check

The failing manual test (seed 4751, 9 s, with an added pillar and bead) was rebuilt in the browser editor and run live. The original recording completed 1 of 4 probes, then spun beside the first bead for 6 s with 111 obstacle collisions. The new run completed 3 of 4 with no stuck time, no recoveries and 14 collisions, and passed the scenario's checks. It still gets one flag, for a brief 0.61 mm bounce. The browser console showed no errors.

## Tests

`tests/test_studio_stability.py` has 32 tests, including two physics runs, one of them on the layout from the failing manual test. The tests for the loop faults were confirmed to fail on the code before each fix.

`experiments/studio_controller_fuzz.py` runs the state machine alone over about 1500 layouts in a minute with a crude kinematic body. It is a search tool for loops, not a model of the fly.

## Reproduce

```sh
export PYTHONPATH=. MPLBACKEND=Agg
.venv/bin/python experiments/studio_stress.py --label after --set verify --workers 7
.venv/bin/python experiments/studio_controller_fuzz.py --count 1500
```

`experiments/studio_stability_report.py` rebuilds `stability.json` from the saved local runs (gitignored). For "before", run the same script in a worktree of `aec9d64` with `studio_stress.py` and `robustness.py` copied in.
