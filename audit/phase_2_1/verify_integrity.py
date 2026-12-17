"""Re-check the Phase 2.1 protocol, fit-freeze and evaluation hashes and the freeze/test chronology.

Run from the repository root: .venv/bin/python audit/phase_2_1/verify_integrity.py
Writes audit/phase_2_1/integrity_verification.json and exits non-zero on any mismatch.
"""

import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/mn9_benchmark"
FREEZE_COMMIT = "2b0c574"
PROTOCOL_COMMIT = "ace3a9f"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def main():
    freeze = json.loads((RESULTS / "fit_freeze.json").read_text())
    manifest = json.loads((RESULTS / "evaluation_manifest.json").read_text())
    checks = {}
    checks["protocol"] = sha(ROOT / "configs/mn9_benchmark.json") == freeze["protocol_sha256"]
    checks["protocol_unchanged_since_freeze_commit"] = not git("diff", "--name-only", PROTOCOL_COMMIT, "--",
                                                                "configs/mn9_benchmark.json")
    checks["fit_freeze_unchanged_since_freeze_commit"] = not git(
        "diff", "--name-only", FREEZE_COMMIT, "--", "results/mn9_benchmark/fit_freeze.json",
        "results/mn9_benchmark/fitted_models.json", "results/mn9_benchmark/calibration_manifest.json")
    for group in ("inputs", "source_sha256"):
        for name, digest in freeze[group].items():
            path = ROOT / name
            checks[f"{group}:{name}"] = path.exists() and sha(path) == digest if group == "source_sha256" \
                else (sha(path) == digest if path.exists() else "absent (local-only input)")
    for name, digest in freeze["frozen_files"].items():
        checks[f"frozen:{name}"] = sha(RESULTS / name) == digest
    checks["evaluation:fit_freeze"] = sha(RESULTS / "fit_freeze.json") == manifest["fit_freeze_sha256"]
    checks["evaluation:protocol"] = manifest["protocol_sha256"] == freeze["protocol_sha256"]
    for name, digest in manifest["artifacts"].items():
        checks[f"evaluation:{name}"] = sha(RESULTS / name) == digest

    freeze_time = dt.datetime.fromisoformat(git("show", "-s", "--format=%cI", FREEZE_COMMIT))
    completed = dt.datetime.fromisoformat(manifest["completed_at_utc"].replace("Z", "+00:00"))
    chronology = {"freeze_commit": FREEZE_COMMIT, "freeze_commit_time": freeze_time.isoformat(),
                  "fit_freeze_recorded_utc": freeze["frozen_at_utc"],
                  "evaluation_completed_utc": manifest["completed_at_utc"],
                  "freeze_commit_precedes_evaluation_completion": freeze_time < completed}
    local_test = ROOT / "results/local/mn9_benchmark/test"
    if local_test.exists():
        stamps = [p.stat().st_mtime for p in local_test.rglob("*")]
        earliest = dt.datetime.fromtimestamp(min(stamps), dt.timezone.utc)
        chronology["earliest_local_test_artifact_utc"] = earliest.isoformat()
        chronology["freeze_commit_precedes_first_test_artifact"] = freeze_time < earliest
        cases = sorted(p.relative_to(local_test).as_posix() for p in local_test.glob("*/*"))
        expected = {"C0", "C4", "M2_pred.json", "M2_predict.npz", "M3_pred.json", "M3_predict.npz",
                    "M4_pred.json", "M4_predict.npz", "stimulus"}
        complete = [c for c in cases if expected <= {p.name for p in (local_test / c).iterdir()}]
        chronology["local_test_cases"] = len(cases)
        chronology["local_test_cases_complete_all_models"] = len(complete)

    failures = [k for k, v in checks.items() if v is False]
    failures += [k for k, v in chronology.items() if v is False]
    result = {"checked_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "hash_checks": len(checks), "failures": failures, "checks": checks, "chronology": chronology}
    out = Path(__file__).with_name("integrity_verification.json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{len(checks)} hash checks, {len(failures)} failures -> {out.relative_to(ROOT)}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
