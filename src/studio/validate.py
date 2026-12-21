"""Automated scenario expectations, evaluated on recorded episodes.

These check *software behaviour* of scripted scenarios (did the controller
turn, stop, probe, avoid ...). They are not scientific validation.
"""
from __future__ import annotations

import math

import numpy as np

from src.studio.controller import MODES


def _events(episode, kind):
    return [e for e in episode.events if e.get("type") == kind]


def _interactions(episode, check):
    n = len(_events(episode, "interaction_start"))
    return n >= check.get("min", 1), n, "interaction_start events"


def _probe_contact(episode, check):
    n = sum(1 for e in _events(episode, "interaction_end") if e.get("touched"))
    return n >= check.get("min", 1), n, "probes with recorded fly-object contact"


def _modes(episode, check):
    seen = {MODES[m] for m in episode.frames["mode"] if m is not None}
    seen |= {e["to"] for e in _events(episode, "mode")}
    missing = [m for m in check.get("include", []) if m not in seen]
    return not missing, sorted(seen), f"missing {missing}" if missing else "all modes visited"


def _heading_change(episode, check):
    heading = np.unwrap(np.asarray([h for h in episode.frames["heading"] if h is not None]))
    total = float(np.degrees(np.abs(np.diff(heading)).sum())) if len(heading) > 1 else 0.0
    return total >= check.get("min_deg", 90), round(total, 1), "cumulative |Δheading| (deg)"


def _path_length(episode, check):
    pos = np.asarray([p[:2] for p in episode.frames["pos"] if p is not None], dtype=float)
    length = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()) if len(pos) > 1 else 0.0
    return length >= check.get("min_mm", 1), round(length, 2), "path length (mm)"


def _no_flip(episode, check):
    flips = _events(episode, "fault")
    return not flips, len(flips), "fault events"


def _in_arena(episode, check):
    hx, hy = episode.scenario.arena.half_size_mm
    pos = np.asarray([p[:2] for p in episode.frames["pos"]], dtype=float)
    worst = float(max(np.max(np.abs(pos[:, 0]) - hx), np.max(np.abs(pos[:, 1]) - hy)))
    return worst <= 0, round(worst, 3), "max excursion beyond the arena edge (mm)"


def _stopped(episode, check):
    ticks = np.asarray(episode.ticks)
    slow = np.asarray([(s or 0) < check.get("speed_mm_s", 3.0) for s in episode.frames["speed"]])
    best, start = 0.0, None
    for i, flag in enumerate(slow):
        if flag and start is None:
            start = i
        if (not flag or i == len(slow) - 1) and start is not None:
            end = i if flag else i - 1
            best = max(best, (ticks[end] - ticks[start]) * 1e-4)
            start = None
    return best >= check.get("min_s", 0.2), round(best, 3), "longest slow span (s)"


def _waypoints(episode, check):
    n = len(_events(episode, "waypoint"))
    return n >= check.get("min", 1), n, "waypoints reached"


def _obstacle_contacts(episode, check):
    obstacles = {o.id for o in episode.scenario.objects if o.collides and not o.interactive}
    n = sum(1 for e in _events(episode, "contact")
            if e.get("edge") == "enter" and (e.get("target") in obstacles
                                             or e.get("target") == "wall"))
    return n <= check.get("max", 50), n, "contact onsets with obstacles/walls"


def _speed(episode, check):
    values = [s for s in episode.frames["speed"] if s is not None]
    peak = float(np.max(values)) if values else 0.0
    return peak >= check.get("min_peak_mm_s", 5), round(peak, 2), "peak speed (mm/s)"


CHECKS = {"interactions": _interactions, "probe_contact": _probe_contact, "modes": _modes,
          "heading_change": _heading_change, "path_length": _path_length, "no_flip": _no_flip,
          "in_arena": _in_arena, "stopped": _stopped, "waypoints": _waypoints,
          "obstacle_contacts": _obstacle_contacts, "speed": _speed}


def evaluate(episode, checks=None):
    """Run a scenario's checks; returns a list of result dicts."""
    checks = checks if checks is not None else (episode.scenario.validation
                                                if episode.scenario else ())
    results = []
    for check in checks:
        name = check["check"]
        try:
            passed, value, detail = CHECKS[name](episode, check)
        except Exception as exc:  # report rather than crash the interface
            passed, value, detail = False, None, f"error: {exc}"
        results.append({"check": name, "params": {k: v for k, v in check.items()
                                                   if k != "check"},
                        "passed": bool(passed), "value": value, "detail": detail})
    return results


def wrap_deg(value):
    return (value + 180) % 360 - 180


__all__ = ["CHECKS", "evaluate", "math"]
