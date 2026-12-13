"""Fresh-process, 30-window seed 42/1 CPU checks before T13 full inference."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
from full_model_adapter import FullModelAdapter, postprocess, seed_all, sha256

ROOT=Path(__file__).resolve().parents[7]
CODE=Path(__file__).resolve().parent
OUT=ROOT/'revision/results/p2/full/determinism'
PYTHONS={'chronos2':'D:/soft/anaconda3/envs/energy-data/python.exe',
         'tirex':'D:/soft/anaconda3/envs/paper1-tirex/python.exe'}
KEYS=('point_raw','quantiles_raw','point','quantiles')


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');tmp.replace(path)


def signature():
    return dict(input_sha256=sha256(OUT/'input.npz'),adapter_sha256=sha256(CODE/'full_model_adapter.py'),
                checker_sha256=sha256(Path(__file__)),input_manifest_sha256=sha256(OUT.parent/'input/manifest.json'),
                environment_lock_sha256=sha256(ROOT/'revision/results/p2/environment_lock.json'),threads=8,device='cpu')


def worker(model,seed):
    folder=OUT/model;folder.mkdir(exist_ok=True)
    status_path=folder/f'seed_{seed}.json';output=folder/f'seed_{seed}.npz'
    sig=signature()
    if status_path.exists():
        old=json.loads(status_path.read_text(encoding='utf-8'))
        if old.get('status')=='completed':
            assert old['signature']==sig and old['output_sha256']==sha256(output),'Completed check differs; preserve and inspect.'
            print(f'{model} seed {seed}: existing completed check verified.');return
    start=time.perf_counter()
    state=dict(model=model,seed=seed,pid=os.getpid(),status='loading',started_at=datetime.now(timezone.utc).isoformat(),signature=sig)
    write_json(status_path,state)
    adapter=FullModelAdapter(model,device='cpu',threads=8)
    seed_all(seed)
    with np.load(OUT/'input.npz',allow_pickle=False) as f:
        ctxs=f['contexts'];series=f['series'];domains=f['domain'];ids=f['window_id']
    assert ctxs.shape==(30,168) and len(set(ids))==30
    arrays={key:[] for key in KEYS};timings=[]
    for i,(ctx,ser,domain) in enumerate(zip(ctxs,series,domains)):
        begin=time.perf_counter();raw=adapter.predict(ctx,str(domain));prediction=postprocess(raw,ctx,str(ser))
        timings.append(time.perf_counter()-begin)
        for key in KEYS:
            assert np.isfinite(prediction[key]).all()
            arrays[key].append(prediction[key])
        state.update(status='running',completed_windows=i+1,last_window=str(ids[i]),last_seconds=timings[-1])
        write_json(status_path,state)
    arrays={key:np.stack(value) for key,value in arrays.items()}
    arrays.update(window_ids=ids,seconds=np.asarray(timings))
    tmp=output.with_suffix('.npz.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
    tmp.replace(output)
    state.update(status='completed',completed_windows=30,output_sha256=sha256(output),metadata=adapter.metadata,
                 finished_at=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-start,
                 inference_seconds=sum(timings))
    write_json(status_path,state)
    print(json.dumps(dict(model=model,seed=seed,status='completed',windows=30,inference_seconds=sum(timings))),flush=True)


def compare():
    sig=signature();results={}
    for model in PYTHONS:
        folder=OUT/model
        states=[json.loads((folder/f'seed_{seed}.json').read_text(encoding='utf-8')) for seed in (42,1)]
        for state in states:
            assert state['status']=='completed' and state['completed_windows']==30 and state['signature']==sig
            assert state['output_sha256']==sha256(folder/f'seed_{state["seed"]}.npz')
        for key in ('checkpoint','versions','configuration','implementation_sha256','parameter_count','dtype','device','threads'):
            assert states[0]['metadata'][key]==states[1]['metadata'][key],key
        comparisons={}
        with np.load(folder/'seed_42.npz',allow_pickle=False) as a,np.load(folder/'seed_1.npz',allow_pickle=False) as b:
            assert np.array_equal(a['window_ids'],b['window_ids'])
            for key in KEYS:
                x,y=a[key],b[key]
                assert x.shape==y.shape and x.dtype==y.dtype
                comparisons[key]=dict(shape=list(x.shape),dtype=str(x.dtype),array_equal=bool(np.array_equal(x,y)),
                                      bytewise_equal=x.tobytes()==y.tobytes(),max_abs_diff=float(np.max(np.abs(x.astype(float)-y.astype(float)))))
        passed=all(item['bytewise_equal'] and item['array_equal'] for item in comparisons.values())
        results[model]=dict(status='passed' if passed else 'failed',all_bytewise_equal=passed,
                            comparisons=comparisons,seed_output_sha256={str(s['seed']):s['output_sha256'] for s in states},
                            inference_seconds={str(s['seed']):s['inference_seconds'] for s in states},
                            metadata=states[0]['metadata'])
    passed=all(x['status']=='passed' for x in results.values())
    result=dict(status='passed' if passed else 'failed',models=list(PYTHONS),seeds=[42,1],windows_per_seed=30,
                predictions_total=120,checked_at=datetime.now(timezone.utc).isoformat(),**sig,results=results,
                scope='Exactly these 30 stratified windows, CPU float32, eight threads and frozen package/checkpoint versions. No claim of cross-device determinism.')
    write_json(OUT/'summary.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='results'},indent=2))
    if not passed:raise RuntimeError('Dual-seed equality failed; full inference must not start.')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',action='store_true');parser.add_argument('--model',choices=PYTHONS);parser.add_argument('--seed',type=int,choices=[42,1]);args=parser.parse_args()
    if args.worker:
        try:worker(args.model,args.seed)
        except Exception as exc:
            write_json(OUT/args.model/f'seed_{args.seed}_failure.json',dict(error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc()))
            raise
        return
    for model,python in PYTHONS.items():
        folder=OUT/model;folder.mkdir(parents=True,exist_ok=True)
        for seed in (42,1):
            with (folder/f'seed_{seed}.log').open('w',encoding='utf-8') as log:
                run=subprocess.run([python,'-B',str(Path(__file__).resolve()),'--worker','--model',model,'--seed',str(seed)],
                                   stdout=log,stderr=subprocess.STDOUT,timeout=1800)
            if run.returncode:raise RuntimeError(f'{model} seed {seed} failed ({run.returncode}); inspect preserved log.')
    compare()


if __name__=='__main__':main()
