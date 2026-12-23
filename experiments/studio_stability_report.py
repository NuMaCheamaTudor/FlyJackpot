"""Combine before/after stress runs into results/studio/stability.json and print tables.

    PYTHONPATH=. .venv/bin/python experiments/studio_stability_report.py

Refuses to report when a run is incomplete, crashed, or used a different layout.
"""
from __future__ import annotations

import json
from pathlib import Path

from experiments.studio_stress import OUT, configs, summarize

SETS = ("dev", "heldout", "fresh", "unseen", "final", "confirm", "verify")
BEFORE = ("before", "before-fresh", "before-unseen", "before-final", "before-confirm",
          "before-verify")
AFTER = tuple(f"v5-{s}" for s in SETS)
KEEP = ("name", "failed", "reasons", "stuck_s", "longest_turn_s", "max_mode_changes_per_s",
        "max_pivot_reversals_2s", "longest_body_contact_s", "max_rise_mm", "obstacle_collisions",
        "max_drive_jump", "targets", "probes_completed", "targets_abandoned", "recoveries",
        "faults", "layout_sha256")


def load(labels):
    rows = {}
    for label in labels:
        for row in json.loads((OUT / f"{label}.json").read_text())["episodes"]:
            if "error" in row:
                raise SystemExit(f"{label}/{row['name']} crashed: {row['error']}")
            rows[row["name"]] = row
    return rows


def main():
    before, after = load(BEFORE), load(AFTER)
    names = {s: [n for n, _ in configs(s)] for s in SETS}
    expected = {n for group in names.values() for n in group}
    if set(before) != expected or set(after) != expected:
        raise SystemExit("incomplete runs")
    changed = [n for n in expected if before[n]["layout_sha256"] != after[n]["layout_sha256"]]
    if changed:
        raise SystemExit(f"layouts differ: {changed}")
    summary = {}
    for s in SETS:
        summary[s] = {}
        for key, rows in (("before", before), ("after", after)):
            group = [rows[n] for n in names[s]]
            summary[s][key] = {**summarize(group),
                               "max_stuck_s": max(r["stuck_s"] for r in group),
                               "max_mode_changes_per_s": max(r["max_mode_changes_per_s"]
                                                             for r in group),
                               "max_pivot_reversals_2s": max(r["max_pivot_reversals_2s"]
                                                             for r in group),
                               "max_rise_mm": max(r["max_rise_mm"] for r in group),
                               "flips": sum(r["faults"] > 0 for r in group)}
    report = {"note": "Software robustness of the scripted diagnostic controller; "
                      "not a scientific result.",
              "summary": summary,
              "episodes": {k: [{f: rows[n][f] for f in KEEP} for n in sorted(expected)]
                           for k, rows in (("before", before), ("after", after))}}
    Path("results/studio/stability.json").write_text(json.dumps(report, indent=1) + "\n")
    metrics = [k for k in summary["dev"]["before"] if k != "by_reason"]
    print("| Metric | " + " | ".join(SETS) + " |\n|---|" + "---|" * len(SETS))
    for m in metrics:
        print(f"| {m} | " + " | ".join(f"{summary[s]['before'][m]} -> {summary[s]['after'][m]}"
                                       for s in SETS) + " |")
    reasons = sorted({r for s in SETS for k in ("before", "after")
                      for r in summary[s][k]["by_reason"]})
    for r in reasons:
        print(f"| reason: {r} | " + " | ".join(
            " -> ".join(str(summary[s][k]["by_reason"].get(r, {"episodes": 0})["episodes"])
                        for k in ("before", "after")) for s in SETS) + " |")
    for n in sorted(expected):
        if after[n]["failed"]:
            print(n, {f: after[n][f] for f in ("reasons", "stuck_s", "max_rise_mm",
                                               "max_mode_changes_per_s", "recoveries")})


if __name__ == "__main__":
    main()
