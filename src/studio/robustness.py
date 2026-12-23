"""Failure detectors for scripted studio episodes (software robustness metrics).

These quantify failures of the *scripted diagnostic controller* and of the
interaction between it and the physics: stuck episodes, endless pivoting,
mode chatter, persistent body-obstacle contact, climbing onto objects,
abrupt drive changes, flips and crashes. They measure software behaviour
only and carry no biological meaning.
"""
from __future__ import annotations

import math

import numpy as np

from src.studio.controller import MODES

LEGS = ("LF", "LM", "LH", "RF", "RM", "RH")
LOCOMOTION = {"walk", "turn", "approach", "avoid", "resume", "recover"}

# Thresholds used to classify an episode as failed (fixed before tuning).
STUCK_WINDOW_S = 1.0        # a stuck window: <0.5 mm and <25 deg net change in 1 s
STUCK_DISP_MM = 0.5
STUCK_TURN_DEG = 25.0
SPIN_MAX_S = 2.0            # continuous pivoting longer than this
CHATTER_MAX_PER_S = 8       # mode transitions within any 1 s window
REVERSALS_MAX = 3           # pivot direction reversals within any 2 s window
BODY_CONTACT_MAX_S = 0.5    # continuous non-leg contact with an obstacle/wall
CLIMB_MM = 0.35             # thorax height above the episode median


def is_body_part(part: str) -> bool:
    return not part.startswith(LEGS)


def _mode_at(ticks, modes, tick):
    i = int(np.searchsorted(ticks, tick, side="right")) - 1
    m = modes[max(i, 0)]
    return MODES[m] if m is not None and m < len(MODES) else None


def _body_contact_spans(episode, ticks, modes):
    """Longest continuous non-leg contact with a non-target obstacle or wall (s)."""
    open_parts = {}          # target -> set of body parts in contact
    since = {}
    longest, total = 0.0, 0.0
    hits = 0
    for event in sorted((e for e in episode.events if e.get("type") == "contact"),
                        key=lambda e: e["tick"]):
        part, target = event.get("part", ""), event.get("target")
        if not is_body_part(part) or target in (None, "ground", "terrain"):
            continue
        parts = open_parts.setdefault(target, set())
        if event["edge"] == "enter":
            if not parts:
                since[target] = event["tick"]
                mode = _mode_at(ticks, modes, event["tick"])
                if mode not in ("stop", "probe"):
                    hits += 1
            parts.add(part)
        else:
            parts.discard(part)
            if not parts and target in since:
                span = (event["tick"] - since.pop(target)) * 1e-4
                mode = _mode_at(ticks, modes, event["tick"])
                if mode not in ("stop", "probe"):
                    longest = max(longest, span)
                    total += span
    end = ticks[-1] if len(ticks) else 0
    for target, start in since.items():
        if open_parts.get(target):
            longest = max(longest, (end - start) * 1e-4)
    return longest, total, hits


def analyze(episode) -> dict:
    """Robustness metrics and failure flags for a scripted studio episode."""
    f = episode.frames
    ticks = np.asarray(f["tick"], dtype=np.int64)
    n = len(ticks)
    out = {"frames": n, "duration_s": float(ticks[-1] * 1e-4) if n else 0.0}
    if n < 3:
        out.update(failed=True, reasons=["too few frames"])
        return out
    dt = float(np.median(np.diff(ticks))) * 1e-4
    pos = np.asarray([p[:3] for p in f["pos"]], dtype=float)
    heading = np.unwrap(np.asarray(f["heading"], dtype=float))
    modes = [m for m in f["mode"]]
    mode_names = [MODES[m] if m is not None and m < len(MODES) else None for m in modes]
    drive = np.asarray(f["drive"], dtype=float)

    # Stuck: no translation and no rotation for a full window while locomoting.
    w = max(1, int(round(STUCK_WINDOW_S / dt)))
    stuck = np.zeros(n, dtype=bool)
    for i in range(w, n):
        if all(m in LOCOMOTION for m in mode_names[i - w:i + 1]):
            disp = np.linalg.norm(pos[i, :2] - pos[i - w, :2])
            turn = abs(math.degrees(heading[i] - heading[i - w]))
            stuck[i] = disp < STUCK_DISP_MM and turn < STUCK_TURN_DEG
    out["stuck_s"] = round(float(stuck.sum() * dt), 3)

    # Endless pivoting.
    longest_turn, run = 0, 0
    for m in mode_names:
        run = run + 1 if m == "turn" else 0
        longest_turn = max(longest_turn, run)
    out["longest_turn_s"] = round(longest_turn * dt, 3)

    # Mode chatter (from transition events) and pivot direction reversals.
    mode_ticks = np.asarray(sorted(e["tick"] for e in episode.events
                                   if e.get("type") == "mode"), dtype=np.int64)
    if len(mode_ticks):
        right = np.searchsorted(mode_ticks, mode_ticks + 10_000, side="left")
        out["max_mode_changes_per_s"] = int((right - np.arange(len(mode_ticks))).max())
    else:
        out["max_mode_changes_per_s"] = 0
    pivot = np.where((drive[:, 0] < -0.2) & (drive[:, 1] > 0.2), 1,
                     np.where((drive[:, 0] > 0.2) & (drive[:, 1] < -0.2), -1, 0))
    reversal_ticks, last = [], 0
    for i, p in enumerate(pivot):
        if p != 0:
            if last != 0 and p != last:
                reversal_ticks.append(ticks[i])
            last = p
    rt = np.asarray(reversal_ticks, dtype=np.int64)
    if len(rt):
        right = np.searchsorted(rt, rt + 20_000, side="left")
        out["max_pivot_reversals_2s"] = int((right - np.arange(len(rt))).max())
    else:
        out["max_pivot_reversals_2s"] = 0
    out["pivot_reversals"] = len(rt)

    # Contacts and climbing.
    longest, total, hits = _body_contact_spans(episode, ticks, modes)
    out["longest_body_contact_s"] = round(longest, 3)
    out["body_contact_s"] = round(total, 3)
    out["body_hits"] = hits
    settled = ticks >= 3000          # skip the drop from the spawn height
    z = pos[settled, 2] if settled.any() else pos[:, 2]
    out["max_rise_mm"] = round(float(z.max() - np.median(z)), 3)

    # Any-part contact with obstacles/walls the controller is not deliberately visiting.
    collidable = ({o.id for o in episode.scenario.objects if o.collides} | {"wall"}
                  if episode.scenario else {"wall"})
    in_contact = np.zeros(n, dtype=bool)
    for i in range(n):
        if mode_names[i] in ("stop", "probe"):
            continue
        hit = set(f["touching"][i] or ()) & collidable
        hit.discard(f["target"][i])
        in_contact[i] = bool(hit)
    out["obstacle_contact_s"] = round(float(in_contact.sum() * dt), 3)
    out["obstacle_collisions"] = int(np.sum(in_contact[1:] & ~in_contact[:-1])
                                     + int(in_contact[0]))

    # Abruptness of commanded drive (per frame interval) and of body rotation.
    jumps = np.abs(np.diff(drive, axis=0)).max(axis=1)
    out["max_drive_jump"] = round(float(jumps.max()), 3)
    out["drive_jumps_over_0_5"] = int((jumps > 0.5).sum())
    yaw_rate = np.abs(np.diff(heading)) / dt
    out["p99_yaw_rate_deg_s"] = round(float(np.degrees(np.percentile(yaw_rate, 99))), 1)

    # Task outcome.
    ev = episode.events
    out["targets"] = len(episode.scenario.controller.targets) if episode.scenario else 0
    out["probes_completed"] = sum(1 for e in ev if e.get("type") == "interaction_end")
    out["targets_abandoned"] = sum(1 for e in ev if e.get("type") == "target_abandoned")
    out["recoveries"] = sum(1 for e in ev if e.get("type") == "recovery")
    out["faults"] = sum(1 for e in ev if e.get("type") == "fault")
    if episode.scenario:
        hx, hy = episode.scenario.arena.half_size_mm
        out["outside_arena"] = bool(np.any(np.abs(pos[:, 0]) > hx)
                                    or np.any(np.abs(pos[:, 1]) > hy))
    else:
        out["outside_arena"] = False
    path = float(np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1).sum())
    out["path_mm"] = round(path, 2)

    reasons = []
    if out["stuck_s"] > 0:
        reasons.append("stuck")
    if out["longest_turn_s"] > SPIN_MAX_S:
        reasons.append("endless pivot")
    if out["max_mode_changes_per_s"] > CHATTER_MAX_PER_S:
        reasons.append("mode chatter")
    if out["max_pivot_reversals_2s"] >= REVERSALS_MAX:
        reasons.append("pivot oscillation")
    if out["longest_body_contact_s"] > BODY_CONTACT_MAX_S:
        reasons.append("persistent body contact")
    if out["max_rise_mm"] > CLIMB_MM:
        reasons.append("body lifted (climb or bounce)")
    if out["faults"]:
        reasons.append("flip")
    if out["outside_arena"]:
        reasons.append("left arena")
    out["reasons"] = reasons
    out["failed"] = bool(reasons)
    return out
