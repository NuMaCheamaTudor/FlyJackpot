"""Check every stored aggregate statistic, Pareto row, and threshold sensitivity row."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy import sparse
from src.circuit_metrics import interval, paired_stats
from src.circuits import populations,select_candidates,threshold_graph,boundary

def load(p):return json.loads((ROOT/p).read_text())
def same(a,b):
 if isinstance(a,dict):
  assert a.keys()==b.keys()
  for k in a:same(a[k],b[k])
 elif isinstance(a,list):
  assert len(a)==len(b)
  for x,y in zip(a,b):same(x,y)
 elif isinstance(a,(int,float)) and not isinstance(a,bool):assert np.isclose(a,b,rtol=1e-10,atol=1e-12),(a,b)
 else:assert a==b,(a,b)
metrics=load('results/circuits/trial_metrics.json')
for s in load('results/circuits/statistics.json'):
 group=[m for m in metrics if all(m[k]==s[k] for k in ['stage','condition','candidate'])]
 same(interval([m['evaluation']['rate_rmse_hz'] for m in group]),s['evaluation_rmse_hz'])
 same(interval([m['mn9_max_absolute_error_hz'] for m in group]),s['mn9_max_error_hz'])
 for name,pop in [('paired_evaluation_count_delta','evaluation'),('mn9_paired_count_delta','MN9')]:
  same(paired_stats([m[pop]['reference_count'] for m in group],[m[pop]['candidate_count'] for m in group],all(m['input_matched'] for m in group)),s[name])
 for pop,fields in s['population_metrics'].items():
  for field,value in fields.items():same(interval([m[pop][field] for m in group]),value)
perf=pd.read_csv(ROOT/'results/circuits/performance.csv')
for s in load('results/circuits/performance_statistics.json'):
 group=perf[(perf.stage==s['stage'])&(perf.candidate==s['candidate'])&(perf.condition==s['condition'])]
 for k,v in s.items():
  if isinstance(v,dict):same(interval(group[k]),v)
pareto=pd.read_csv(ROOT/'results/circuits/pareto.csv');candidates=load('results/circuits/candidates.json')
for r in pareto.to_dict('records'):
 c=candidates[r['candidate']];p=perf[(perf.stage=='calibration')&(perf.candidate==r['candidate'])];ms=[m for m in metrics if m['stage']=='calibration' and m['candidate']==r['candidate']]
 for k in ['nodes','edges','core_input_retention']:same(c[k],r[k])
 same(p.total_s.mean(),r['total_s']);same(p.peak_rss_bytes.mean(),r['peak_rss_bytes'])
 same(float(np.mean([m['evaluation']['rate_rmse_hz'] for m in ms])) if ms else 0.,r['rate_rmse_hz'])
costs=np.column_stack([pareto.rate_rmse_hz,1-pareto.core_input_retention,pareto.total_s,pareto.peak_rss_bytes,pareto.nodes])
for i,r in enumerate(pareto.to_dict('records')):assert r['nondominated']==(not any(np.all(c<=costs[i]) and np.any(c<costs[i]) for j,c in enumerate(costs) if i!=j))
g=sparse.load_npz(ROOT/'data/processed/circuits/graph630.npz');a=pd.read_parquet(ROOT/'data/processed/circuits/inventory_630.parquet');pop=populations(a,630);cfg=load('configs/circuit_protocol.json')
sens=pd.read_csv(ROOT/'results/circuits/threshold_sensitivity.csv')
for threshold in cfg['selection']['sensitivity_thresholds']:
 for name,mask in select_candidates(threshold_graph(g,threshold),pop,cfg['selection']).items():
  row=sens[(sens.threshold==threshold)&(sens.candidate==name)].iloc[0].to_dict()
  for k,v in boundary(g,mask).items():same(v,row[k])
(OUT/'summary_verification.json').write_text(json.dumps({'all_trial_population_intervals_and_paired_statistics_match':True,'all_performance_intervals_match':True,'all_pareto_rows_and_nondominance_match':True,'all_24_threshold_candidate_rows_match':True},indent=2)+'\n')
print('All summary, performance, Pareto and threshold-sensitivity checks passed')
