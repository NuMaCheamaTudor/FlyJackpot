"""Headless studio commands: run scenarios to saved episodes and validate them."""
from __future__ import annotations

import argparse
import json
import time

from src.studio import STUDIO_VERSION
from src.studio.engine import run_episode
from src.studio.episode import PROVENANCE, Episode
from src.studio.scenario import SCENARIO_DIR, list_scenarios
from src.studio.validate import evaluate


def run(scenario, episode_id=None, fast=True):
    scenario = scenario.resolve()
    episode_id = episode_id or f"{scenario.id}-s{scenario.seed}-{time.strftime('%Y%m%d-%H%M%S')}"
    episode = Episode(episode_id, "studio", {
        "name": scenario.name, "scenario_id": scenario.id, "seed": scenario.seed,
        "controller": scenario.controller.label, "provenance": PROVENANCE["live"],
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "layout_sha256": scenario.layout_hash(),
        "studio_version": STUDIO_VERSION, "edited": False, "duration_s": scenario.duration_s},
        scenario)
    frames, events, checkpoints, stats = run_episode(scenario, fast=fast)
    for frame in frames:
        episode.add_frame(frame)
    episode.events = events
    episode.checkpoints = checkpoints
    episode.status = "complete"
    episode.meta["performance"] = stats
    episode.meta["validation"] = evaluate(episode)
    episode.save()
    return episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenarios", nargs="*", help="scenario ids (default: all live ones)")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--id", help="episode id (single scenario only)")
    args = parser.parse_args()
    available = {s.id: s for s in list_scenarios(SCENARIO_DIR)
                 if s.controller.mode != "recorded-c0"}
    chosen = args.scenarios or list(available)
    for scenario_id in chosen:
        scenario = available[scenario_id].with_overrides(seed=args.seed,
                                                         duration_s=args.duration)
        episode = run(scenario, args.id)
        perf = episode.meta["performance"]
        print(json.dumps({"episode": episode.id, "path": str(episode.path),
                          "frames": episode.n_frames,
                          "sim_seconds_per_wall_second": perf["sim_seconds_per_wall_second"],
                          "validation": [(v["check"], v["passed"], v["value"])
                                         for v in episode.meta["validation"]]}), flush=True)


if __name__ == "__main__":
    main()
