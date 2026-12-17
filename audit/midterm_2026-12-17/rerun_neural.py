"""Rerun four existing trials in isolated audit folders; never overwrite saved baselines."""
from pathlib import Path
import hashlib,json,subprocess,time
import psutil
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
rows=[]
for stage,condition,seed in [('calibration','sugar100',0),('heldout','water160',11)]:
    for candidate in ['C0','C4']:
        name=f'{stage}_{candidate}_{condition}_{seed}'
        old=ROOT/'results/local/circuits'/name
        folder=OUT/'fresh_neural'/name;folder.mkdir(parents=True,exist_ok=True)
        case=json.loads((old/'case.json').read_text())
        if candidate=='C4':case['stimulus_plan']=str((folder.parent/f'{stage}_C0_{condition}_{seed}').relative_to(ROOT))
        (folder/'case.json').write_text(json.dumps(case,indent=2)+'\n')
        start=time.monotonic()
        with (folder/'worker.log').open('w') as log:
            proc=subprocess.Popen([str(ROOT/'configs/neural/.venv/bin/python'),str(ROOT/'experiments/circuit_neural.py'),str(folder/'case.json')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            while proc.poll() is None:
                try:
                    if time.monotonic()-start>180 or psutil.Process(proc.pid).memory_info().rss>6442450944:
                        proc.terminate();proc.wait(timeout=10);raise RuntimeError('Original worker budget exceeded')
                except psutil.NoSuchProcess:pass
                time.sleep(.5)
        assert proc.returncode==0,(name,proc.returncode)
        before=json.loads((old/'metadata.json').read_text()); after=json.loads((folder/'metadata.json').read_text())
        for artifact in ['spikes.npz','inputs.npz']:
            a=np.load(old/artifact);b=np.load(folder/artifact)
            for k in a.files:np.testing.assert_array_equal(a[k],b[k])
        assert before['event_hash']==after['event_hash'] and before['input_hash']==after['input_hash']
        rows.append({'case':name,'events':after['spike_events'],'input_arrays_equal':True,'spike_id_tick_arrays_equal':True,'event_hash':after['event_hash'],'total_s':after['total_s'],'peak_rss_bytes':after['peak_rss_bytes'],'status':'PASS'})
        print(name,'PASS exact input/event replay',flush=True)
(OUT/'fresh_neural_verification.json').write_text(json.dumps(rows,indent=2)+'\n')
