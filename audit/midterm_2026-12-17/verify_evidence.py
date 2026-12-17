"""Read-only baseline audit; all generated evidence stays next to this script."""
from pathlib import Path
import base64, collections, csv, hashlib, json, os, subprocess, sys
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/matplotlib'))
os.environ.setdefault('MPLBACKEND','Agg')
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.ipc as ipc
from scipy import sparse
from scipy.io import whosmat
from src.circuits import sha, populations, graph_summary
from src.circuit_metrics import responses, accuracy_pass, interval
from experiments.circuit_validate import trial_metrics
from experiments.compare_shiu import metrics as shiu_metrics

def load(p): return json.loads((ROOT/p).read_text())
def save(name,v): (OUT/name).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def same(a,b,path=''):
    if isinstance(a,dict):
        assert a.keys()==b.keys(), (path,'keys',a.keys()^b.keys())
        for k in a: same(a[k],b[k],path+'/'+k)
    elif isinstance(a,list):
        assert len(a)==len(b),(path,'length')
        for i,(x,y) in enumerate(zip(a,b)): same(x,y,path+f'/{i}')
    elif isinstance(a,(int,float)) and not isinstance(a,bool):
        assert np.isclose(a,b,rtol=1e-10,atol=1e-12), (path,a,b)
    else: assert a==b,(path,a,b)

# Snapshot every scientific/project file, including ignored local artifacts.
files=[]
for base in ['src','experiments','tests','configs','research','notebooks','data','results','.external']:
    for p in sorted((ROOT/base).rglob('*')):
        if not p.is_file() or any(x in p.parts for x in ['.venv','__pycache__','.ipynb_checkpoints']): continue
        files.append({'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha(p)})
for name in ['README.md','pyproject.toml','uv.lock','.gitignore','.python-version','LICENSE']:
    p=ROOT/name; files.append({'path':name,'bytes':p.stat().st_size,'sha256':sha(p)})
pd.DataFrame(files).to_csv(OUT/'repository_inventory.csv',index=False)
manifest=load('configs/datasets.json'); checks=[]
for f in manifest['files']:
    p=ROOT/f['local_path']
    if not f.get('download',True):
        checks.append({'id':f['id'],'status':'EXCLUDED_BY_DESIGN','path':f['local_path']}); continue
    assert p.is_file() and p.stat().st_size==f['bytes'] and sha(p)==f['sha256'], f['id']
    if f.get('md5'): assert hashlib.md5(p.read_bytes()).hexdigest()==f['md5']
    checks.append({'id':f['id'],'status':'PASS','path':f['local_path'],'bytes':f['bytes'],'sha256':f['sha256']})
for s in load('results/circuits/reward_inventory.json')['data_samples']:
    assert sha(ROOT/s['local_path'])==s['sha256']
    checks.append({'id':Path(s['local_path']).name,'status':'PASS','path':s['local_path'],'bytes':s['bytes'],'sha256':s['sha256']})
save('input_verification.json',checks)
print('Input checksums verified',len(checks),flush=True)

# All locally stored cases: events, pulse bytes, original input hashes and metadata.
cases=load('results/circuits/cases.json'); cfg=load('configs/circuit_protocol.json')
candidates=load('results/circuits/candidates.json'); hashed={}
def cached_sha(p):
    if str(p) not in hashed: hashed[str(p)]=sha(p)
    return hashed[str(p)]
case_checks=[]
for folder in sorted((ROOT/'results/local/circuits').glob('*')):
    if not (folder/'metadata.json').exists(): continue
    m=json.loads((folder/'metadata.json').read_text())
    for f in ['spikes','inputs']: assert sha(folder/(f+'.npz'))==m[f+'_sha256'],folder
    sp=np.load(folder/'spikes.npz'); inp=np.load(folder/'inputs.npz')
    assert hashlib.sha256(sp['ids'].tobytes()+sp['ticks'].tobytes()).hexdigest()==m['event_hash']
    assert hashlib.sha256(inp['ids'].tobytes()+inp['pulses'].tobytes()).hexdigest()==m['input_hash']
    assert len(sp['ids'])==m['spike_events'] and len(np.unique(sp['ids']))==m['active_neurons']
    assert ((sp['ticks']>=0)&(sp['ticks']<round(m['duration_s']/.0001))).all()
    name=m['candidate']; d=ROOT/'data/processed/circuits'/name
    nf=ROOT/'data/raw/shiu630/2023_03_23_completeness_630_final.csv' if name=='C0' else d/'neurons.csv'
    ef=ROOT/'data/raw/shiu630/2023_03_23_connectivity_630_final.parquet' if name=='C0' else d/'connections.parquet'
    assert cached_sha(nf)==m['neuron_file_sha256'] and cached_sha(ef)==m['connectivity_file_sha256']
    ids=pd.read_csv(nf,index_col=0).index.to_numpy(dtype=np.int64)
    assert np.isin(sp['ids'],ids).all()
    case_checks.append({'folder':str(folder.relative_to(ROOT)),'status':'PASS','events':len(sp['ids']),'protocol_matches_current':m['protocol_sha256']==sha(ROOT/'configs/circuit_protocol.json')})
for c in cases:
    folder=ROOT/'results/local/circuits'/f"{c['stage']}_{c['candidate']}_{c['condition']}_{c['seed']}"
    same(c,json.loads((folder/'metadata.json').read_text()))
for p,h in load('results/circuits/reproducibility.json')['reproduction_source_sha256'].items(): assert sha(ROOT/p)==h,p
save('case_verification.json',case_checks)
print('Case archives verified',len(case_checks),flush=True)

anatomy=pd.read_parquet(ROOT/'data/processed/circuits/inventory_630.parquet'); ids=anatomy.index.to_numpy(dtype=np.int64)
pops=populations(anatomy,630)
masks={k:pops[k] for k in cfg['evaluation_populations']}
masks['core']=np.logical_or.reduce([pops[k] for k in ['KC','ALPN','PAM','PPL1','APL','MBON']])
masks['evaluation']=np.logical_or.reduce(list(masks.values()))
retained={k:pd.read_csv(ROOT/'data/processed/circuits'/k/'neurons.csv',index_col=0).index.to_numpy(dtype=np.int64) for k in candidates}
rows=[]
for saved in load('results/circuits/trial_metrics.json'):
    stage,cand,cond,seed=(saved[k] for k in ['stage','candidate','condition','seed'])
    refstage='calibration' if stage=='replay' else stage
    rf=ROOT/'results/local/circuits'/f'{refstage}_C0_{cond}_{seed}'
    cf=ROOT/'results/local/circuits'/f'{stage}_{cand}_{cond}_{seed}'
    rm=json.loads((rf/'metadata.json').read_text()); cm=json.loads((cf/'metadata.json').read_text())
    new=trial_metrics(rm,rf,cm,cf,masks,ids,retained[cand])
    for k in new:same(new[k],saved[k],f'{stage}/{cand}/{cond}/{seed}/{k}')
    if stage!='replay':same(accuracy_pass(new,cfg['acceptance'],candidates[cand]['populations']),saved['acceptance'])
    # Independent rate arithmetic and active-union diagnostic, not new acceptance criteria.
    rsp=np.load(rf/'spikes.npz'); csp=np.load(cf/'spikes.npz')
    rcounts=pd.Series(rsp['ids']).value_counts().reindex(ids,fill_value=0).to_numpy()/cm['duration_s']
    ccounts=pd.Series(csp['ids']).value_counts().reindex(ids,fill_value=0).to_numpy()/cm['duration_s']
    em=masks['evaluation']; active=em & ((rcounts>0)|(ccounts>0))
    assert np.isclose(np.sqrt(np.mean((rcounts[em]-ccounts[em])**2)),new['evaluation']['rate_rmse_hz'])
    rows.append({'stage':stage,'candidate':cand,'condition':cond,'seed':seed,'evaluation_nodes':int(em.sum()),'reference_active':new['evaluation']['reference_active'],'candidate_active':new['evaluation']['candidate_active'],'active_union_nodes':int(active.sum()),'all_evaluation_rmse_hz':new['evaluation']['rate_rmse_hz'],'active_union_rmse_hz':float(np.sqrt(np.mean((rcounts[active]-ccounts[active])**2))),'mn9_max_error_hz':new['mn9_max_absolute_error_hz'],'mn9_onset_mae_ms':None if new['MN9']['onset_mae_s'] is None else new['MN9']['onset_mae_s']*1000,'core_reference_active':new['core']['reference_active'],'input_matched':new['input_matched'],'accuracy_pass':saved.get('acceptance',{}).get('pass'),'failures':'; '.join(saved.get('acceptance',{}).get('reasons',[]))})
pd.DataFrame(rows).to_csv(OUT/'recomputed_trial_metrics.csv',index=False)
perf=pd.read_csv(ROOT/'results/circuits/performance.csv')
for col in ['initialization_s','compile_s','simulation_s','total_s','peak_rss_bytes','steps_per_s','real_time_factor']:
    np.testing.assert_allclose(perf[col], [c[col] for c in cases],rtol=1e-12)
selection=load('results/circuits/selection.json')
comparison=[]
for name,info in candidates.items():
    c=perf[(perf.stage=='calibration')&(perf.candidate==name)]
    r=perf[(perf.stage=='calibration')&(perf.candidate=='C0')]
    rr=[x for x in rows if x['stage']=='calibration' and x['candidate']==name]
    speed=r.total_s.mean()/c.total_s.mean(); memory=c.peak_rss_bytes.mean()/r.peak_rss_bytes.mean()
    if name!='C0':
        same(speed,selection['calibration'][name]['mean_speedup'])
        same(memory,selection['calibration'][name]['mean_memory_ratio'])
        assert all(x['accuracy_pass'] for x in rr)==selection['calibration'][name]['accuracy_pass']
    comparison.append({'candidate':name,'model_family':'Shiu LIF','nodes':info['nodes'],'edges':info['edges'],'core_input_retention':info['core_input_retention'],'calibration_rmse_mean_hz':np.mean([x['all_evaluation_rmse_hz'] for x in rr]) if rr else 0.,'calibration_accuracy_trials_passed':sum(x['accuracy_pass'] for x in rr) if rr else None,'calibration_trials':len(c),'total_seconds_mean':c.total_s.mean(),'speedup':speed,'peak_rss_gib_mean':c.peak_rss_bytes.mean()/2**30,'memory_ratio':memory,'eligible':selection['calibration'].get(name,{}).get('pass')})
pd.DataFrame(comparison).to_csv(OUT/'candidate_comparison.csv',index=False)
for summary in load('results/circuits/statistics.json'):
    rr=[r for r in rows if all(r[k]==summary[k] for k in ['stage','candidate','condition'])]
    same(interval([r['all_evaluation_rmse_hz'] for r in rr]),summary['evaluation_rmse_hz'])
print('22 comparison records recomputed from spike events',flush=True)

# Published-reference comparison and every available Phase 1 spike table.
phase1=[]
for name in ['shiu100','shiu150','local/shiu_probe']:
    d=ROOT/'results'/name;m=json.loads((d/'metadata.json').read_text());s=pd.read_parquet(d/'sugarR.parquet')
    assert sha(d/'sugarR.parquet')==m['spike_table_sha256']
    assert len(s)==m['spike_events'] and s.trial.nunique()==m['completed_trials']
    assert s.trial.min()==0 and s.trial.max()==m['trials']-1 and s.t.min()>=0 and s.t.max()<1
    rates,mn=shiu_metrics(s,m['trials'],1)
    np.testing.assert_array_equal(mn,m['mn9_hz_by_trial'])
    savedrates=pd.read_csv(d/'rates.csv').set_index('flywire_id').mean_spike_rate_hz
    np.testing.assert_allclose(savedrates.reindex(rates.index),rates)
    phase1.append({'run':name,'events':len(s),'trials':m['trials'],'status':'PASS'})
a=pd.read_parquet(ROOT/'results/shiu100/sugarR.parquet');r=pd.read_parquet(ROOT/'data/raw/shiu630/reference_sugarR_100Hz.parquet')
ar,amn=shiu_metrics(a,30,1);rr,rmn=shiu_metrics(r,30,1);u=ar.index.union(rr.index);delta=ar.reindex(u,fill_value=0)-rr.reindex(u,fill_value=0)
c=load('results/shiu100/comparison.json')
same(float(np.sqrt(np.mean(delta**2))),c['rate_rmse_hz']);same(float(abs(delta).mean()),c['rate_mae_hz'])
same(float(amn.mean()),c['mn9_actual_mean_hz']);same(float(rmn.mean()),c['mn9_reference_mean_hz'])
first=a[a.trial==0];ev=np.load(ROOT/'results/local/circuits/calibration_C0_sugar100_0/spikes.npz')
f=pd.DataFrame({'id':first.flywire_id.to_numpy(),'tick':np.rint(first.t.to_numpy()/.0001).astype(int)}).sort_values(['tick','id']).reset_index(drop=True)
e=pd.DataFrame({'id':ev['ids'],'tick':ev['ticks'].astype(int)}).sort_values(['tick','id']).reset_index(drop=True)
pd.testing.assert_frame_equal(f,e)
save('phase1_verification.json',phase1)

# Notebook execution and presentation-ready copies of existing figures.
figdir=OUT/'figures';figdir.mkdir(exist_ok=True)
notebooks=[]
for path in sorted((ROOT/'notebooks').glob('*.ipynb')):
    nb=json.loads(path.read_text());entries=[]
    for i,cell in enumerate(nb['cells']):
        if cell['cell_type']!='code':continue
        entry={'cell_index_zero_based':i,'execution_count':cell.get('execution_count'),'source':''.join(cell['source']),'errors':[],'figures':[]}
        for j,o in enumerate(cell.get('outputs',[])):
            if o['output_type']=='error':entry['errors'].append(o)
            if 'image/png' in o.get('data',{}):
                name=f'{path.stem}_cell{i}_output{j}.png';(figdir/name).write_bytes(base64.b64decode(o['data']['image/png']));entry['figures'].append(name)
        entries.append(entry)
    assert all(c['execution_count'] is not None and not c['errors'] for c in entries)
    notebooks.append({'path':str(path.relative_to(ROOT)),'code_cells':len(entries),'cells':entries})
save('notebook_inventory.json',notebooks)
save('verification_summary.json',{'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'inventory_files':len(files),'manifest_files_verified':sum(f.get('download',True) for f in manifest['files']),'reward_samples_verified':2,'excluded_downloads':[f['id'] for f in manifest['files'] if not f.get('download',True)],'case_archives_verified':len(case_checks),'protocol_cases':dict(collections.Counter(c['stage'] for c in cases)),'comparison_records_recomputed':len(rows),'phase1_spike_tables_verified':len(phase1),'notebook_code_cells':[n['code_cells'] for n in notebooks],'notebook_png_figures':sum(len(c['figures']) for n in notebooks for c in n['cells']),'baseline_seed0_event_equality':True,'all_existing_reproduction_source_hashes_match':True,'scope':'Stored evidence verification; does not itself rerun neural dynamics or prove biological validity.'})
print('Evidence audit complete',flush=True)
