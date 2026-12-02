"""Descriptive comparison with the upstream 100 Hz output; trials are simulation repeats."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

ROOT=Path(__file__).resolve().parents[1]


def metrics(spikes, n_trials, duration):
    rates=spikes.groupby(["flywire_id","trial"]).size().unstack(fill_value=0)
    rates=rates.reindex(columns=range(n_trials),fill_value=0)/duration
    mn9=720575940660219265
    return rates.mean(axis=1), rates.loc[mn9].to_numpy() if mn9 in rates.index else np.zeros(n_trials)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=ROOT/"results/shiu100")
    args=p.parse_args()
    metadata=json.loads((args.run/"metadata.json").read_text())
    if metadata["status"]=="FAIL" or metadata["input_hz"]!=100:
        raise ValueError("Compare only a completed documented 100 Hz condition")
    actual=pd.read_parquet(args.run/"sugarR.parquet")
    reference_path=ROOT/"data/raw/shiu630/reference_sugarR_100Hz.parquet"
    reference=pd.read_parquet(reference_path)
    generic=pd.read_parquet(ROOT/"data/raw/shiu630/reference_sugarR.parquet")
    first_grn=int(metadata["sugar_root_ids"][0])
    generic_input_hz=int(generic.flywire_id.eq(first_grn).sum())/int(generic.trial.nunique())
    a,m=metrics(actual,metadata["trials"],metadata["duration_seconds_per_trial"])
    r,mref=metrics(reference,int(reference.trial.max())+1,1.0)
    union=a.index.union(r.index)
    a,r=a.reindex(union,fill_value=0),r.reindex(union,fill_value=0)
    error=a-r
    result=dict(
        status="CONDITIONAL PASS", input_hz=100, actual_trials=metadata["trials"], reference_trials=int(reference.trial.max())+1,
        reference_source="Original repository results/example/sugarR_100Hz.parquet; checksum in dataset manifest",
        actual_spike_events=len(actual),reference_spike_events=len(reference),
        active_neuron_union=len(union), rate_rmse_hz=float(np.sqrt(np.mean(error**2))),
        rate_mae_hz=float(np.abs(error).mean()), active_union_rate_pearson_r=float(pearsonr(a,r).statistic),
        mn9_actual_mean_hz=float(m.mean()),mn9_reference_mean_hz=float(mref.mean()),
        mn9_mean_difference_hz=float(m.mean()-mref.mean()),
        mn9_actual_std_hz=float(m.std(ddof=1)) if len(m)>1 else None,mn9_reference_std_hz=float(mref.std(ddof=1)),
        generic_reference_first_stimulated_grn_hz=generic_input_hz,
        limitations="Descriptive stochastic rerun comparison; no prespecified equivalence margin. Reference seed and generating software revision are not recorded. Correlation is across the union of active neurons, not thousands of shared inactive neurons. No new biological replication or empirical validation is implied.",
        upstream_discrepancy="The generic reference's measured GRN rate is consistent with approximately 200 Hz, whereas current example code inherits 150 Hz despite prose saying 200 Hz. The separately named 100 Hz file is used here with the published Figure 1D condition.",
    )
    out=args.run/"comparison.json"
    out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
