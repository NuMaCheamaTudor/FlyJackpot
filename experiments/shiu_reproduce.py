"""Run the original sugarR example on its original v630 inputs; no replacement model."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import resource
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--input-hz", type=float, default=100.0)
    parser.add_argument("--output", type=Path, default=ROOT/"results/shiu100")
    args = parser.parse_args()
    if args.trials < 1 or not 0 <= args.input_hz <= 1000:
        parser.error("--trials must be positive; --input-hz must be in [0,1000]")
    args.output.mkdir(parents=True, exist_ok=True)
    import brian2 as b2
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(ROOT/".external/shiu"))
    import model

    # Extract the exact ID list from the pinned upstream notebook, never from v783 labels.
    import ast
    notebook = json.loads((ROOT/".external/shiu/example.ipynb").read_text())
    cell = next("".join(c["source"]) for c in notebook["cells"] if "".join(c["source"]).startswith("neu_sugar ="))
    sugar = ast.literal_eval(ast.parse(cell).body[0].value)
    comp = ROOT/"data/raw/shiu630/2023_03_23_completeness_630_final.csv"
    con = ROOT/"data/raw/shiu630/2023_03_23_connectivity_630_final.parquet"
    params = model.default_params.copy()
    params["n_run"] = args.trials
    params["r_poi"] = args.input_hz*b2.Hz
    # The notebook prose says 200 Hz, but the executed code inherits 150 Hz from model.py.
    b2.defaultclock.dt = 0.1*b2.ms
    b2.prefs.codegen.target = "cython"
    b2.prefs.codegen.runtime.cython.cache_dir = str(ROOT/".cache/brian2")
    b2.seed(args.seed)
    np.random.seed(args.seed)
    result = dict(
        upstream_commit="91bdd1e7dcf193f3e7ca5a8933497fcef63b7960", dataset_version="FAFB 630",
        source="https://github.com/philshiu/Drosophila_brain_model/blob/91bdd1e7dcf193f3e7ca5a8933497fcef63b7960/example.ipynb",
        protocol_source="https://github.com/philshiu/Drosophila_brain_model/blob/91bdd1e7dcf193f3e7ca5a8933497fcef63b7960/figures.ipynb (Figure 1D frequency sweep)",
        experiment="official Figure 1D sugarR frequency sweep condition; 21 right labellar sugar GRNs",
        seed=args.seed, trials=args.trials, published_example_trials=30,
        duration_seconds_per_trial=float(params["t_run"]/b2.second),
        timestep_seconds=float(b2.defaultclock.dt/b2.second), input_hz=float(params["r_poi"]/b2.Hz),
        parameters={k:str(v) for k,v in params.items()}, sugar_root_ids=[str(i) for i in sugar],
        simulator_target=str(b2.prefs.codegen.target), n_processes=1, python=platform.python_version(),
        software={k:version(k) for k in ["brian2","numpy","scipy","pandas","pyarrow","Cython","joblib"]},
        changes="No upstream source edits. Serial run_exp; explicit seed, default dt and Cython cache. Input frequency is a documented Figure 1D condition; optional trial-count deviation is explicit.",
    )
    start = time.perf_counter()
    try:
        model.run_exp("sugarR", sugar, args.output, comp, con, params=params, n_proc=1, force_overwrite=True)
        spikes = pd.read_parquet(args.output/"sugarR.parquet")
        neurons = pd.read_csv(comp, index_col=0)
        mn9 = 720575940660219265
        duration = float(params["t_run"]/b2.second)
        rates = spikes.groupby(["trial","flywire_id"]).size().unstack(fill_value=0).reindex(range(args.trials),fill_value=0)/duration
        mn9_rates = rates[mn9] if mn9 in rates else pd.Series(np.zeros(args.trials))
        result.update(status="CONDITIONAL PASS", spike_events=len(spikes), active_neurons=int(spikes.flywire_id.nunique()),
                      network_neurons=len(neurons), completed_trials=int(spikes.trial.nunique()),
                      mn9_root_id=str(mn9), mn9_hz_by_trial=mn9_rates.tolist(),
                      mn9_mean_hz=float(mn9_rates.mean()), mn9_std_hz=float(mn9_rates.std()) if args.trials>1 else None,
                      spike_table_sha256=hashlib.sha256((args.output/"sugarR.parquet").read_bytes()).hexdigest(),
                      termination="requested duration, all trials completed",
                      reference_comparison="Run experiments/compare_shiu.py for the explicitly labelled 100 Hz reference. No matching reference seed or prespecified numerical tolerance is provided. A completed rerun alone is not a full paper reproduction.")
        summary = rates.mean().rename("mean_spike_rate_hz").reset_index()
        summary["flywire_id"] = summary["flywire_id"].astype(str)
        summary.to_csv(args.output/"rates.csv", index=False)
    except Exception:
        result.update(status="FAIL", error=traceback.format_exc())
    result["wall_seconds"] = time.perf_counter()-start
    result["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if platform.system()=="Darwin" else 1024)
    (args.output/"metadata.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
    if result["status"] == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
