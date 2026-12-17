"""Recompute raw-data EDA into audit-only outputs and create descriptive figures."""
from pathlib import Path
import collections, gc, json, os, sys
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT));os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'));os.environ.setdefault('MPLBACKEND','Agg')
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from scipy import sparse
from scipy.io import loadmat, whosmat
from src import connectome
from src.circuits import graph_summary, graph630
def same(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: same(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): same(x,y)
    elif isinstance(a,(int,float)): assert np.isclose(a,b,rtol=1e-10,atol=1e-12),(a,b)
    else: assert a==b,(a,b)
def save(name,v): (OUT/name).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')

# Existing analyze() writes only inside an isolated audit root.
work=OUT/'fresh_eda'; (work/'data').mkdir(parents=True,exist_ok=True);(work/'results').mkdir(exist_ok=True)
for target,source in [(work/'configs',ROOT/'configs'),(work/'data/raw',ROOT/'data/raw')]:
    if not target.exists():target.symlink_to(source,target_is_directory=True)
connectome.ROOT=work
fresh=connectome.analyze(); saved=json.loads((ROOT/'results/eda.json').read_text())
for k in saved:
    if k!='wall_seconds':same(fresh[k],saved[k])
a=pd.read_parquet(work/'data/processed/fafb783/node_metrics.parquet')
b=pd.read_parquet(ROOT/'data/processed/fafb783/node_metrics.parquet');pd.testing.assert_frame_equal(a,b);del b
for name in ['mb_core_edges.parquet']:
    pd.testing.assert_frame_equal(pd.read_parquet(work/'data/processed/fafb783'/name),pd.read_parquet(ROOT/'data/processed/fafb783'/name))
print('Fresh v783 raw scan matches every saved EDA value and processed node/core edge table',flush=True)
# Fresh v630 graph from raw edges; v783 independent sparse graph from raw Feather.
comp=pd.read_csv(ROOT/'data/raw/shiu630/2023_03_23_completeness_630_final.csv',index_col=0)
edges=pd.read_parquet(ROOT/'data/raw/shiu630/2023_03_23_connectivity_630_final.parquet')
g=graph630(comp.index.to_numpy(),edges);same(graph_summary(g),json.loads((ROOT/'results/circuits/graph630.json').read_text()))
sg=sparse.load_npz(ROOT/'data/processed/circuits/graph630.npz');assert (g!=sg).nnz==0;del sg,edges;gc.collect()
graph_extra=[]
for version in [630,783]:
    if version==783:
        del g;gc.collect();ids=np.load(ROOT/'data/raw/fafb783/proofread_root_ids_783.npy').astype(np.int64);index=pd.Index(ids)
        g=sparse.csr_matrix((len(ids),len(ids)),dtype=np.int64)
        with pa.memory_map(str(ROOT/'data/raw/fafb783/proofread_connections_783.feather'),'r') as stream:
            reader=ipc.open_file(stream)
            for i in range(reader.num_record_batches):
                b=reader.get_batch(i)
                pre=index.get_indexer(b.column('pre_pt_root_id').to_numpy());post=index.get_indexer(b.column('post_pt_root_id').to_numpy())
                assert (pre>=0).all() and (post>=0).all()
                g+=sparse.csr_matrix((b.column('syn_count').to_numpy(),(pre,post)),shape=g.shape)
        same(graph_summary(g),json.loads((ROOT/'results/circuits/graph783.json').read_text()))
    indeg=g.getnnz(axis=0);outdeg=g.getnnz(axis=1)
    graph_extra.append({'version':version,'nodes':g.shape[0],'pairs':g.nnz,'synapse_count':int(g.sum()),'zero_indegree':int((indeg==0).sum()),'zero_outdegree':int((outdeg==0).sum()),'isolated_nodes':int(((indeg==0)&(outdeg==0)).sum()),'density_excluding_self_pairs':g.nnz/(g.shape[0]*(g.shape[0]-1)),'self_pairs':int((g.diagonal()!=0).sum()),'reciprocal_directed_fraction':g.multiply(g.T.sign()).nnz/g.nnz})
del g;gc.collect();pd.DataFrame(graph_extra).to_csv(OUT/'graph_quality.csv',index=False)
print('Both graph summaries recomputed from raw inputs',flush=True)
# Exact shapes for all raw tables, including the auxiliary and reward samples.
cards=[]
for p in sorted((ROOT/'data/raw').rglob('*')):
    if not p.is_file():continue
    entry={'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size}
    if p.suffix in ['.csv','.tsv']:
        df=pd.read_csv(p,sep='\t' if p.suffix=='.tsv' else ',',low_memory=False)
        entry.update(rows=len(df),columns=len(df.columns),fields=list(df.columns));del df
    elif p.suffix=='.parquet':
        pf=pq.ParquetFile(p);entry.update(rows=pf.metadata.num_rows,columns=pf.metadata.num_columns,fields=pf.schema_arrow.names)
    elif p.suffix=='.feather':
        with pa.memory_map(str(p),'r') as f:
            r=ipc.open_file(f);entry.update(rows=sum(r.get_batch(i).num_rows for i in range(r.num_record_batches)),columns=len(r.schema),fields=r.schema.names)
    elif p.suffix=='.npy':
        x=np.load(p,mmap_mode='r');entry.update(shape=list(x.shape),dtype=str(x.dtype))
    elif p.suffix=='.mat':entry['variables']=[{'name':n,'shape':list(s),'type':t} for n,s,t in whosmat(p)]
    cards.append(entry)
save('dataset_dimensions.json',cards)
# Missingness normalized within each version; 630 uses original model-node denominator.
missing=[]; confidence=[]; distribution=[]
for version in [630,783]:
    v=pd.read_parquet(ROOT/f'data/processed/circuits/inventory_{version}.parquet')
    for field in ['cell_class','cell_type','cell_sub_class','hemibrain_type','top_nt','top_nt_conf','known_nt','soma_x','side']:
        missing.append({'version':version,'field':field,'field_available':field in v,'missing':int(v[field].isna().sum()) if field in v else None,'denominator':len(v),'missing_pct':100*v[field].isna().mean() if field in v else None})
    x=v.top_nt_conf.dropna()
    confidence.append({'version':version,'observed_n':len(x),'missing_n':int(v.top_nt_conf.isna().sum()),'min':float(x.min()),'p05':float(x.quantile(.05)),'median':float(x.median()),'p95':float(x.quantile(.95)),'max':float(x.max()),'below_0_5':int((x<.5).sum()),'below_0_8':int((x<.8).sum()),'interpretation':'Descriptive confidence bins; neither validated probability calibration nor a new inclusion rule.'})
    for field in ['side','super_class','cell_class','top_nt']:
        for label,n in v[field].fillna('unlabelled').value_counts().items():distribution.append({'version':version,'field':field,'label':label,'count':int(n),'pct':100*n/len(v)})
pd.DataFrame(missing).to_csv(OUT/'annotation_missingness.csv',index=False);pd.DataFrame(confidence).to_csv(OUT/'nt_confidence.csv',index=False);pd.DataFrame(distribution).to_csv(OUT/'annotation_distributions.csv',index=False)
# Reusable paper figures from verified inputs; preserve original analysis and thresholds.
figdir=OUT/'figures';figdir.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained')
m=pd.DataFrame(missing).pivot(index='field',columns='version',values='missing_pct');m.plot.barh(ax=axs[0],color=['#346b91','#ce7b42'])
axs[0].set(xlabel='Missing annotations (%)',ylabel='',title='Missingness (v630 known_nt not supplied)')
for version,color in [(630,'#346b91'),(783,'#ce7b42')]:
    v=pd.read_parquet(ROOT/f'data/processed/circuits/inventory_{version}.parquet',columns=['top_nt_conf'])
    x=np.sort(v.top_nt_conf.dropna().to_numpy());axs[1].plot(x,np.arange(1,len(x)+1)/len(x),label=f'v{version}, n={len(x):,}',color=color)
axs[1].set(xlabel='EM-predicted transmitter confidence',ylabel='Cumulative fraction of observed neurons',title='Confidence distribution (missing excluded)',xlim=(0,1));axs[1].legend()
fig.suptitle('Annotation quality • one biological specimen • releases are not independent samples')
for ext in ['png','svg']:fig.savefig(figdir/f'annotation_quality.{ext}')
plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(12,4),layout='constrained')
for key,label,color in [('in_degree','Incoming','#346b91'),('out_degree','Outgoing','#ce7b42')]:
    x=np.sort(a[key]);axs[0].plot(x,np.arange(1,len(x)+1)/len(x),label=label,color=color)
for key,label,color in [('in_synapses','Incoming','#346b91'),('out_synapses','Outgoing','#ce7b42')]:
    x=np.sort(a[key]);axs[1].plot(x,np.arange(1,len(x)+1)/len(x),label=label,color=color)
for ax,title,xlabel in zip(axs,['Unique partner count','Anatomical synaptic strength'],['Partner neurons','Reconstructed synapse count']):
    ax.set(xscale='symlog',xlabel=xlabel,ylabel='Cumulative fraction of neurons',title=title);ax.legend()
fig.suptitle('FAFB v783 • all 139,255 neurons, including zeros • descriptive EDA')
for ext in ['png','svg']:fig.savefig(figdir/f'degree_strength_ecdf.{ext}')
plt.close(fig)
r=pd.read_csv(OUT/'recomputed_trial_metrics.csv');r=r[(r.candidate=='C4')&(r.stage!='replay')]
fig,axs=plt.subplots(1,3,figsize=(13,4),layout='constrained');conditions=['sugar100','sugar200','water160']
for i,cond in enumerate(conditions):
    s=r[r.condition==cond];offset=np.linspace(-.12,.12,len(s))
    axs[0].scatter(i+offset,s.all_evaluation_rmse_hz,color='#346b91',label='All evaluation neurons' if i==0 else None)
    axs[0].scatter(i+offset,s.active_union_rmse_hz,color='#ce7b42',marker='x',label='Active union diagnostic' if i==0 else None)
    axs[1].scatter(i+offset,s.mn9_onset_mae_ms,color='#346b91')
    axs[2].bar(i,s.accuracy_pass.sum(),color='#346b91')
for ax in axs:ax.set_xticks(range(3),['Sugar 100\ncalibration','Sugar 200\nheld-out','Water 160\nheld-out'])
axs[0].set(ylabel='Rate RMSE (Hz)',title='Denominator changes apparent error');axs[0].legend(fontsize=8)
axs[1].axhline(5,color='#b52d36',linestyle='--',label='Existing 5 ms limit');axs[1].set(ylabel='MN9 onset MAE (ms)',title='Original onset criterion');axs[1].legend(fontsize=8)
axs[2].set(ylabel='Trials passing accuracy / 3',ylim=(0,3.5),title='Accuracy only; runtime also required',yticks=[0,1,2,3])
fig.suptitle('C4 remains ineligible • n=3 computational trials per condition • thresholds unchanged')
for ext in ['png','svg']:fig.savefig(figdir/f'c4_validation.{ext}')
plt.close(fig)
save('eda_verification.json',{'all_saved_eda_values_match':True,'node_table_exact':True,'core_edge_table_exact':True,'v630_graph_raw_rebuild_exact':True,'both_graph_summaries_match':True,'new_figures':['annotation_quality','degree_strength_ecdf','c4_validation'],'raw_table_dimensions':len(cards)})
print('EDA figures and tables complete',flush=True)
