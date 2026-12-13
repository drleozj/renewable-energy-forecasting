import os,sys
from pathlib import Path
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from common import load_series,daily_windows,persistence_forecast
from run_baselines_elia import mstl_forecast
import numpy as np,pandas as pd,time,warnings
from concurrent.futures import ProcessPoolExecutor
Q=Path('revision/results/ER1/australia')
def work(job):
    task,year,batch=job
    dest=Q/f'{task}_{year}_{batch:02}.npz'
    if dest.exists():return
    s=load_series(task); arr=[]
    for d,ctx,tgt in list(daily_windows(s,year))[batch*14:(batch+1)*14]:
        hist=s.loc[d-pd.Timedelta(weeks=8):d-pd.Timedelta(hours=1)]
        assert hist.index[-1]<d
        err=''
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                forecast=mstl_forecast(hist.interpolate())
                assert np.isfinite(forecast).all()
        except Exception as ex:
            err=type(ex).__name__+' '+str(ex)[:90]
            forecast=persistence_forecast(ctx)
        two=np.maximum(np.stack([ctx[:24],forecast]).astype(float),0)
        if 'solar' in task:two[:,(ctx.reshape(-1,24)==0).all(0)]=0
        arr.append((d.isoformat(),two,tgt,ctx[-24:],len(hist),err))
    if arr:
        np.savez(dest,**dict(zip(['days','pred','target','pu','history_n','fallback'],map(np.array,zip(*arr)))))
    return len(arr)
if __name__=='__main__':
    Q.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    tasks=[('dkasc_solar',2025),('aemo_wind',2024),('aemo_wind',2025)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i,v in enumerate(pool.map(work,[(t,y,b) for b in range(27) for t,y in tasks])):
            if i%6==0:print('batches',i+1,'elapsed',round(time.monotonic()-start),flush=True)
    for t,y in tasks:
        records=[dict(np.load(f)) for f in sorted(Q.glob(f'{t}_{y}_??.npz'))]
        data={k:np.concatenate([b[k] for b in records]) for k in records[0]}
        assert len(data['days'])==(366 if y==2024 else 365)
        np.savez(Q/f'{t}_{y}.npz',**data)
        print(t,y,len(data['days']),np.sum(data['fallback']!=''),np.unique(data['history_n'],return_counts=True)[0][:8],flush=True)
