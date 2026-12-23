# Research Studio: stability and robustness pass

Branch `fix/studio-stability`. Date: 2026-12-23. Machine: Apple M1 Pro, 8 cores, 16 GB, macOS.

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
- **Probes:** about the same overall, but uneven: 38 to 27 and 39 to 30 on the last two sets, 30 to 38 on another. The controller now detours and backs up instead of pushing through.
- **Very cramped layouts:** two in the fuzzer stayed wedged in its crude body model. Both got free in the real physics.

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
