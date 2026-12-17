"""Measure fit and inference in fresh, serial processes."""

import argparse
from pathlib import Path
import platform
import resource
import sys
import time

STARTED = time.perf_counter()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.mn9_models import fit_family, predict
from src.mn9_protocol import load_config, write_json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("stage", choices=("fit", "infer"))
parser.add_argument("model", choices=("M2", "M3", "M4"))
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
config = load_config()
with np.load(args.source, allow_pickle=False) as data:
    if args.stage == "fit":
        if set(data.files) != {"train_x", "train_y", "validation_x", "validation_y"}:
            raise ValueError("Unexpected data passed to calibration")
        started = time.perf_counter()
        result = fit_family(args.model, config, data["train_x"], data["train_y"],
                            data["validation_x"], data["validation_y"])
    else:
        if set(data.files) != {"inputs", "fitted_model_json"}:
            raise ValueError("Inference accepts only stimulus features and a frozen model")
        import json
        specification = json.loads(data["fitted_model_json"].item())
        inputs = data["inputs"]
        started = time.perf_counter()
        counts, negative = predict(args.model, inputs, specification)
        result = {"counts": counts.tolist(), "negative_before_projection": negative}
result["compute_s"] = time.perf_counter() - started
result["total_s"] = time.perf_counter() - STARTED
result["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
    1 if platform.system() == "Darwin" else 1024
)
write_json(args.output, result)
