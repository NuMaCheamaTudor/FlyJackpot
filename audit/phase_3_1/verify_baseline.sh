#!/bin/sh
# Re-run the unmodified Phase 3.0 test suite and Phase 2 integrity verifier.
set -eu
project_root=$(cd "$(dirname "$0")/../.." && pwd -P)
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
base=$(cd "$scratch" && pwd -P)/repo
git clone --quiet --shared "$project_root" "$base"
git -C "$base" checkout --quiet --detach 66ee25d52c9612ab22b6841d10782d954d3100f0
for path in .external data results/local results/flygym/locomotion.mp4 results/shiu150/sugarR.parquet results/shiu100/sugarR.parquet
do
    ln -s "$project_root/$path" "$base/$path"
done
cd "$base"
export MUJOCO_GL=disable MPLBACKEND=Agg MPLCONFIGDIR="$project_root/.cache/matplotlib"
"$project_root/.venv/bin/python" -m pytest -q -rs
"$project_root/.venv/bin/python" audit/phase_2_1/verify_integrity.py
