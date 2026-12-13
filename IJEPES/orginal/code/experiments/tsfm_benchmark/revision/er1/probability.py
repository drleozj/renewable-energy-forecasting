"""ER1. D2 calibration only. D8 paired circular bootstrap on archived deciles only."""
from pathlib import Path
import sys,itertools,hashlib,json
import pandas as pd,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'p2'))
from full_analysis_io import expected_zone,zone_metrics,nine_deciles,DECILES,SAMPLING,MODELS,sha256
D=Path('revision/results/ER1'); C=D/'calibration'; O=D/'tables';O.mkdir(exist_ok=True)
S=Path('revision/submission/supplement_data')
z=pd.read_csv(S/'gefcom_zone_seed.csv',float_precision='round_trip')
orig=pd.read_csv(C/'origins.csv')
r=json.loads((C/'receipt.json').read_text())
assert sha256(C/'quantiles_raw.npy')==r['raw_sha256']
l=np.load(C/'local_only.npz')
rerun=np.where(l['night'][:,None,:],0,np.maximum(np.load(C/'quantiles_raw.npy'),0))
def loss(y,q):
    e=y[:,None,:]-q
    return np.maximum(e*DECILES[None,:,None],e*(DECILES[None,:,None]-1)).mean((1,2))
def save(a,name):
    pd.DataFrame(a).to_csv(O/(name+'.csv'),index=False)
cal=[];pit=[];daily=[];delta=[];hashes={}
for (t,u),g in z.groupby(['track','zone']):
    y,b,idx,act=expected_zone(t,u)
    mask=((orig.track==t)&(orig.zone==u)).values
    np.testing.assert_array_equal(orig.day[mask],idx)
    np.testing.assert_array_equal(l['y'][mask],y)
    np.testing.assert_array_equal(~l['night'][mask],act)
    np.testing.assert_allclose(l['baseline'][mask],b,atol=1e-10)
    for a in g.itertuples():
        key=dict(track=t,zone=u,model=a.model,seed=a.seed)
        diag=a.model=='timesfm25'
        if diag:q=rerun[mask]
        else:
            f=Path(a.source);hashes[f.as_posix()]=sha256(f)
            with np.load(f) as p:
                assert bool(p['complete']) and int(p['seed'])==a.seed
                np.testing.assert_array_equal(p['targets'],y)
                q=nine_deciles(p['quantiles'],p['levels'])
            for day,v,bv,sv in zip(idx,loss(y,q),loss(y,b),loss(y,np.sort(q,axis=1))):
                daily.append(dict(key,day=day,loss=v,baseline=bv,sorted_loss=sv))
        m,h,edges=zone_metrics(y,q,b,act)
        if diag:
            delta.append(dict(key,n_days=len(y),primary=a.pinball_dec,check_loss=m['pinball_dec'],abs_difference=abs(m['pinball_dec']-a.pinball_dec)))
        else:
            for k in m:
                np.testing.assert_allclose(m[k],getattr(a,k),rtol=1e-9,atol=1e-12,err_msg=str(key)+k)
        cal.append(dict(key,n_days=len(y),n_hours=y.size,diagnostic_rerun=diag,
            **{k:v for k,v in m.items() if not k.startswith('pinball')}))
        for i,v in enumerate(h):
            pit.append(dict(key,bin_left=edges[i],bin_right=edges[i+1],count=int(v),fraction=v/y.size,n_hours=y.size))
assert len(daily)==24*440 and len(cal)==375 and sum(x['count'] for x in pit)==25*440*24
save(cal,'calibration_zone');save(pit,'calibration_pit')
ck=pd.DataFrame(delta)
assert ck.abs_difference.max()<1e-10
save(ck,'calibration_check')
ctr=pd.DataFrame(cal).drop(columns=['zone']).groupby(['model','seed','track']).mean(numeric_only=True).reset_index()
totals=['n_days','n_hours','n_active_hours','n_hours_with_quantile_crossing']
grp=pd.DataFrame(cal).groupby(['model','seed','track'])
ctr[totals]=grp[totals].sum().to_numpy()
ctr['n_zones']=grp.size().to_numpy()
ctr['max_adjacent_quantile_inversion']=grp.max_adjacent_quantile_inversion.max().to_numpy()
assert (ctr.groupby(['model','seed']).n_days.sum()==440).all()
save(ctr,'calibration_seed')
cm=ctr.drop(columns='seed').groupby(['model','track']).mean(numeric_only=True).reset_index()
cm['max_adjacent_quantile_inversion']=ctr.groupby(['model','track']).max_adjacent_quantile_inversion.max().to_numpy()
save(cm,'calibration_track')
print(ck.groupby('track')[['primary','check_loss']].mean().diff(axis=1),ck.abs_difference.max())
print(cm.query("model=='timesfm25'")[['track','coverage50','coverage80','width50_raw_signed','width80_raw_signed','median_bias','quantile_crossing_fraction']].to_string(index=False))
(D/'inputs/quantile_hashes.json').write_text(json.dumps(hashes,indent=1))
save(daily,'pinball_daily')
# D8 has no dependency on rerun scores or diagnostics.
df=pd.DataFrame(daily)
assert 'timesfm25' not in set(df.model)
heads=[m for m in MODELS if m not in SAMPLING and m!='timesfm25']
samp=sorted(SAMPLING)
models=heads+samp
B=10000
stored=[];reorder=[];rng=np.random.default_rng(20261213)
for t,g in df.groupby('track'):
    n=int(g.day.max())+1
    zones=[]
    for u,gu in g.groupby('zone'):
        p=gu.groupby(['day','model'])[['loss','sorted_loss','baseline']].mean().unstack()
        zones.append((p.index.values,p.loss[models].values,p.sorted_loss[models].values,p.baseline[models[0]].values))
    def calc(weights,sorted_q=False):
        result=[]
        for idx,raw,new,base in zones:
            w=weights[:,idx];w=w/w.sum(1,keepdims=True)
            m=w@(new if sorted_q else raw)
            result.append(np.stack([m,1-m/(w@base)[:,None]],axis=1))
        return np.mean(result,axis=0)
    point=calc(np.ones((1,n)))[0];sorted_point=calc(np.ones((1,n)),True)[0]
    for k,m in enumerate(models):
        ref=z.query('track==@t and model==@m')[['pinball_dec','pinball_skill']].mean().values
        np.testing.assert_allclose(point[:,k],ref,atol=1e-12)
        reorder.append(dict(track=t,model=m,loss=point[0,k],sorted_loss=sorted_point[0,k],loss_delta=sorted_point[0,k]-point[0,k],
            skill=point[1,k],sorted_skill=sorted_point[1,k],skill_delta=sorted_point[1,k]-point[1,k]))
    for block in [7,3,1]:
        w=[]
        while sum(len(a) for a in w)<B:
            start=rng.integers(0,n,(B,(n+block-1)//block))
            take=((start[:,:,None]+np.arange(block))%n).reshape(B,-1)[:,:n]
            weights=(np.arange(n)[None,None,:]==take[:,:,None]).sum(1)
            good=np.logical_and.reduce([weights[:,idx].sum(1)>0 for idx,*_ in zones])
            w.append(weights[good])
        sims=calc(np.vstack(w)[:B])
        for i,j in list(itertools.combinations(range(8),2))+[(i,None) for i in range(8)]+[(-1,-1)]:
            if i==-1:
                a,b='head_mean','sampling_mean'
                def diff(x):return x[...,:4].mean(-1)-x[...,4:].mean(-1)
            else:
                a,b=models[i],models[j] if j is not None else 'climatology'
                def diff(x):return x[...,i]-x[...,j] if j is not None else x[...,i]
            for k,metric in enumerate(['pinball','skill']):
                if j is None and k==0:continue
                lo,hi=np.percentile(diff(sims[:,k]),[2.5,97.5])
                stored.append(dict(track=t,block_days=block,replicates=B,model_a=a,model_b=b,metric=metric,delta=diff(point[k]),lo=lo,hi=hi))
re=pd.DataFrame(reorder)
for key,asc in [('loss',True),('skill',False)]:
    for prefix in ['','sorted_']:
        re[prefix+key+'_rank']=re.groupby('track')[prefix+key].rank(ascending=asc)
    print(key,re.loc[re[key+'_delta'].abs().idxmax(),['track','model',key+'_delta']].tolist(),(re[key+'_rank']!=re['sorted_'+key+'_rank']).sum())
save(re,'rearrangement');save(stored,'block_ci')
print(pd.DataFrame(stored).query('model_a=="head_mean" and block_days==7').to_string(index=False))
