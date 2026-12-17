"""Generate, fit and test the frozen Phase 2.1 MN9 benchmark."""

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

from src.mn9_protocol import load_config, run_lif, trials, verify_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "test", "all"))
    stage = parser.parse_args().stage
    config = load_config()
    inputs = verify_inputs()
    if stage in ("prepare", "all"):
        for trial in trials(config, ("train", "validation")):
            run_lif(trial, config, "C0")
    if stage in ("fit", "all"):
        from src.mn9_benchmark import fit
        fit(config, inputs)
    if stage in ("test", "all"):
        from src.mn9_benchmark import evaluate
        evaluate(config, inputs)


if __name__ == "__main__":
    main()
