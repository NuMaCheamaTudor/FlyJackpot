"""Stress-test the scripted studio controller over many deterministic configurations.

Runs scenarios x seeds (plus generated layouts that were not used while tuning)
through the unchanged FlyGym physics, analyses every episode with
``src.studio.robustness.analyze`` and writes per-episode metrics and failure
rates. Software robustness evidence only; nothing here is a scientific result.

    PYTHONPATH=. .venv/bin/python experiments/studio_stress.py --label before
    PYTHONPATH=. .venv/bin/python experiments/studio_stress.py --label after --set heldout

Episodes are saved under results/local/studio/stress/<label>/ so that any
failure can be opened in the studio (Load path) and reproduced exactly.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
import multiprocessing as mp
from pathlib import Path
import time

OUT = Path("results/local/studio/stress")
USER_EPISODE = Path("results/local/studio/episodes/multi-object-s4751-20261221-133114-2c8e")


def configs(which):
    """(name, builder-args) pairs; deterministic and independent of the code under test."""
    items = []
    if which in ("dev", "all"):
        items += [(f"randomized-s{s}", ("scenario", "randomized-layout", s, 6.0, None))
                  for s in range(1, 17)]
        items += [(f"multi-object-s{s}", ("scenario", "multi-object", s, 8.0, None))
                  for s in range(1, 7)]
        items += [(f"obstacle-nav-s{s}", ("scenario", "obstacle-navigation", s, 6.0, None))
                  for s in range(1, 5)]
        items += [(f"free-explore-s{s}", ("scenario", "free-exploration", s, 6.0, None))
                  for s in range(1, 5)]
        items += [(f"stop-probe-s{s}", ("scenario", "stop-and-probe", s, 4.0, None))
                  for s in (1, 2)]
        items += [(f"approach-s{s}", ("scenario", "approach-object", s, 3.0, None))
                  for s in (1, 2)]
        items += [(f"user-edited-s{s}", ("user", None, s, 9.0, None)) for s in (4751, 1, 2)]
    if which in ("heldout", "all"):
        # Configurations never run while the controller was being changed.
        items += [(f"dense-s{s}", ("dense", "randomized-layout", s, 6.0,
                                    {"obstacles": 12, "targets": 3, "min_gap_mm": 1.5}))
                  for s in range(101, 113)]
        items += [(f"tight-s{s}", ("tight", "randomized-layout", s, 6.0,
                                    {"obstacles": 5, "targets": 3, "min_gap_mm": 1.5}))
                  for s in range(201, 207)]
        items += [(f"randomized-s{s}", ("scenario", "randomized-layout", s, 6.0, None))
                  for s in range(301, 309)]
    if which in ("fresh", "all"):
        # Second held-out set. The first one was used once to diagnose a narrow-gap
        # livelock, so it no longer counts as unseen. This one in turn exposed the
        # turn/resume chatter (dense-s131), which was then fixed.
        items += [(f"dense-s{s}", ("dense", "randomized-layout", s, 6.0,
                                    {"obstacles": 12, "targets": 3, "min_gap_mm": 1.5}))
                  for s in range(121, 133)]
        items += [(f"tight-s{s}", ("tight", "randomized-layout", s, 6.0,
                                    {"obstacles": 5, "targets": 3, "min_gap_mm": 1.5}))
                  for s in range(221, 227)]
        items += [(f"randomized-s{s}", ("scenario", "randomized-layout", s, 6.0, None))
                  for s in range(321, 329)]
    if which in ("unseen", "all"):
        # Third held-out set; it exposed the recovery loop (tight-s244), then fixed.
        items += [(f"dense-s{s}", ("dense", "randomized-layout", s, 6.0,
                                    {"obstacles": 12, "targets": 3, "min_gap_mm": 1.5}))
                  for s in range(141, 153)]
        items += [(f"tight-s{s}", ("tight", "randomized-layout", s, 6.0,
                                    {"obstacles": 5, "targets": 3, "min_gap_mm": 1.5}))
                  for s in range(241, 247)]
        items += [(f"randomized-s{s}", ("scenario", "randomized-layout", s, 6.0, None))
                  for s in range(341, 349)]
    if which in ("final", "all"):
        # Fourth held-out set; it exposed the permanent wedge (tight-s264), then fixed.
        items += [(f"dense-s{s}", ("dense", "randomized-layout", s, 6.0,
                                    {"obstacles": 12, "targets": 3, "min_gap_mm": 1.5}))
                  for s in range(161, 173)]
        items += [(f"tight-s{s}", ("tight", "randomized-layout", s, 6.0,
                                    {"obstacles": 5, "targets": 3, "min_gap_mm": 1.5}))
                  for s in range(261, 267)]
        items += [(f"randomized-s{s}", ("scenario", "randomized-layout", s, 6.0, None))
                  for s in range(361, 369)]
    if which in ("confirm", "all"):
        # Fifth held-out set; it showed fewer probes, traced to stale turn goals, then fixed.
        items += [(f"dense-s{s}", ("dense", "randomized-layout", s, 6.0,
                                    {"obstacles": 12, "targets": 3, "min_gap_mm": 1.5}))
                  for s in range(181, 193)]
        items += [(f"tight-s{s}", ("tight", "randomized-layout", s, 6.0,
                                    {"obstacles": 5, "targets": 3, "min_gap_mm": 1.5}))
                  for s in range(281, 287)]
        items += [(f"randomized-s{s}", ("scenario", "randomized-layout", s, 6.0, None))
                  for s in range(381, 389)]
    if which in ("verify", "all"):
        # Sixth held-out set: first run after the last controller change.
        items += [(f"dense-s{s}", ("dense", "randomized-layout", s, 6.0,
                                    {"obstacles": 12, "targets": 3, "min_gap_mm": 1.5}))
                  for s in range(401, 413)]
        items += [(f"tight-s{s}", ("tight", "randomized-layout", s, 6.0,
                                    {"obstacles": 5, "targets": 3, "min_gap_mm": 1.5}))
                  for s in range(421, 427)]
        items += [(f"randomized-s{s}", ("scenario", "randomized-layout", s, 6.0, None))
                  for s in range(441, 449)]
    return items


def build(spec):
    from src.studio.scenario import RandomLayout, Scenario, list_scenarios
    kind, scenario_id, seed, duration, layout = spec
    if kind == "user":
        data = json.loads((USER_EPISODE / "episode.json").read_text())["scenario"]
        scenario = Scenario.from_dict(data)
        return scenario.with_overrides(seed=seed, duration_s=duration)
    base = next(s for s in list_scenarios() if s.id == scenario_id)
    scenario = base.with_overrides(seed=seed, duration_s=duration)
    if kind in ("dense", "tight"):
        arena = scenario.arena
        if kind == "tight":
            arena = replace(arena, half_size_mm=(9.0, 9.0))
        scenario = replace(scenario, arena=arena,
                           random_layout=RandomLayout(keep_clear_mm=3.5, **layout)).validate()
    return scenario.resolve()


def run_one(name, spec, label):
    import numpy as np  # noqa: F401  (worker import)
    from src.studio.engine import EngineFault, run_episode
    from src.studio.episode import Episode
    from src.studio.robustness import analyze
    scenario = build(spec)
    episode = Episode(f"stress-{label}-{name}", "studio",
                      {"name": name, "scenario_id": scenario.id, "seed": scenario.seed,
                       "controller": scenario.controller.label, "stress": label}, scenario)
    began = time.perf_counter()
    try:
        frames, events, checkpoints, stats = run_episode(scenario, checkpoint_every=10**9)
    except EngineFault as exc:
        return {"name": name, "failed": True, "reasons": ["crash"], "error": str(exc)}
    for frame in frames:
        episode.add_frame(frame)
    episode.events = events
    episode.save(OUT / label / name)
    result = analyze(episode)
    result.update(name=name, seed=scenario.seed, wall_s=round(time.perf_counter() - began, 1),
                  layout_sha256=scenario.layout_hash()[:12])
    return result


def summarize(rows):
    n = len(rows)
    reasons = Counter(r for row in rows for r in row.get("reasons", []))
    targets = sum(r.get("targets", 0) for r in rows)
    done = sum(r.get("probes_completed", 0) for r in rows)
    return {"episodes": n,
            "failed": sum(1 for r in rows if r["failed"]),
            "failure_rate": round(sum(1 for r in rows if r["failed"]) / max(n, 1), 3),
            "by_reason": {k: {"episodes": v, "rate": round(v / n, 3)}
                          for k, v in sorted(reasons.items())},
            "stuck_s_total": round(sum(r.get("stuck_s", 0) for r in rows), 2),
            "max_longest_turn_s": max((r.get("longest_turn_s", 0) for r in rows), default=0),
            "max_drive_jump": max((r.get("max_drive_jump", 0) for r in rows), default=0),
            "median_p99_yaw_rate_deg_s": float(sorted(r.get("p99_yaw_rate_deg_s", 0)
                                                      for r in rows)[n // 2]) if n else 0,
            "obstacle_collisions_total": sum(r.get("obstacle_collisions", 0) for r in rows),
            "obstacle_contact_s_total": round(sum(r.get("obstacle_contact_s", 0) for r in rows), 2),
            "probe_targets": targets, "probes_completed": done,
            "targets_abandoned": sum(r.get("targets_abandoned", 0) for r in rows),
            "recoveries": sum(r.get("recoveries", 0) for r in rows)}


def write_report(label, set_name, rows, wall_s):
    rows.sort(key=lambda r: r["name"])
    sets = {"dev": [r for r in rows if r["name"] in {n for n, _ in configs("dev")}],
            "heldout": [r for r in rows if r["name"] in {n for n, _ in configs("heldout")}],
            "fresh": [r for r in rows if r["name"] in {n for n, _ in configs("fresh")}],
            "unseen": [r for r in rows if r["name"] in {n for n, _ in configs("unseen")}],
            "final": [r for r in rows if r["name"] in {n for n, _ in configs("final")}],
            "confirm": [r for r in rows if r["name"] in {n for n, _ in configs("confirm")}],
            "verify": [r for r in rows if r["name"] in {n for n, _ in configs("verify")}]}
    report = {"label": label, "set": set_name, "wall_s": wall_s,
              "summary": {k: summarize(v) for k, v in sets.items() if v}, "episodes": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{label}.json"
    path.write_text(json.dumps(report, indent=1))
    print(json.dumps(report["summary"], indent=1))
    print("wrote", path)
    return report


def rescore(label):
    from src.studio.episode import load_studio_episode
    from src.studio.robustness import analyze
    previous = {r["name"]: r for r in json.loads((OUT / f"{label}.json").read_text())["episodes"]}
    rows = []
    for name, old in previous.items():
        if "crash" in old.get("reasons", []):
            rows.append(old)
            continue
        result = analyze(load_studio_episode(OUT / label / name))
        result.update({k: old.get(k) for k in ("name", "seed", "wall_s", "layout_sha256")})
        rows.append(result)
    return write_report(label, "rescored", rows, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--set", default="all", choices=("dev", "heldout", "fresh", "unseen", "final", "confirm", "verify", "all"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--only", help="comma-separated config names")
    parser.add_argument("--rescore", action="store_true",
                        help="re-analyse the saved episodes of --label with the current analyser")
    args = parser.parse_args()
    if args.rescore:
        return rescore(args.label)
    items = configs(args.set)
    if args.only:
        wanted = set(args.only.split(","))
        items = [i for i in items if i[0] in wanted]
    rows, began = [], time.perf_counter()
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(run_one, name, spec, args.label): name for name, spec in items}
        for future in as_completed(futures):
            try:
                row = future.result()
            except Exception as exc:  # a crash is a failure, not a harness error
                row = {"name": futures[future], "failed": True, "reasons": ["crash"],
                       "error": repr(exc)}
            rows.append(row)
            print(json.dumps({k: row.get(k) for k in ("name", "failed", "reasons", "stuck_s",
                                                      "longest_turn_s", "probes_completed",
                                                      "targets")}), flush=True)
    write_report(args.label, args.set, rows, round(time.perf_counter() - began))


if __name__ == "__main__":
    main()
