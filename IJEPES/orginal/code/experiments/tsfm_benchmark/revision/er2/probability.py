"""Matched 7-day intervals and solar PIT from existing forecasts. Run from paper root."""
from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'p2'))
from full_analysis_io import MODELS,SAMPLING,DECILES,expected_zone,nine_deciles
from e2b_decomposition import approximate_pit
A=Path('revision/results/ER1');C=A/'calibration';S=A/'supplement/supplement_data'
D=Path('revision/results/ER2');O=D/'tables';O.mkdir(parents=True,exist_ok=True)
def read(n):return pd.read_csv(S/(n+'.csv'),float_precision='round_trip')
def save(rows,n):pd.DataFrame(rows).to_csv(O/(n+'.csv'),index=False)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def same(x,y):np.testing.assert_allclose(x,y,rtol=1e-11,atol=1e-13)
z=read('gefcom_zone_seed');orig=pd.read_csv(C/'origins.csv')
assert sha(C/'quantiles_raw.npy')==json.loads((C/'receipt.json').read_text())['raw_sha256']
local=np.load(C/'local_only.npz')
tf=np.where(local['night'][:,None,:],0.,np.maximum(np.load(C/'quantiles_raw.npy'),0.))
assert tf.shape==(440,9,24) and np.isfinite(tf).all()
oldhash=json.loads((A/'inputs/quantile_hashes.json').read_text())
heads=sorted(set(MODELS)-SAMPLING-{'timesfm25'})+['timesfm25']
models=heads+sorted(SAMPLING)
def loss(y,q):
    e=y[:,None,:]-q
    return np.maximum(DECILES[None,:,None]*e,(DECILES[None,:,None]-1)*e).mean((1,2))
daily=[];hist=[];audit=[]
edges=np.linspace(0,1,11);oldpit=read('calibration_pit').query('track=="solar"')
for (t,u),g in z.groupby(['track','zone']):
    y,base,idx,active=expected_zone(t,u)
    k=((orig.track==t)&(orig.zone==u)).values
    np.testing.assert_array_equal(orig.day[k],idx)
    np.testing.assert_array_equal(local['y'][k],y)
    np.testing.assert_array_equal(~local['night'][k],active)
    same(local['baseline'][k],base)
    for a in g.itertuples():
        if a.model=='timesfm25':q=tf[k]
        else:
            path=Path(a.source)
            assert sha(path)==oldhash[path.as_posix()]
            with np.load(path) as p:
                assert bool(p['complete']) and int(p['seed'])==a.seed
                np.testing.assert_array_equal(p['targets'],y)
                q=nine_deciles(p['quantiles'],p['levels'])
        vals,bl=loss(y,q),loss(y,base)
        same(vals.mean(),a.pinball_dec);same(bl.mean(),a.pinball_dec_baseline)
        tags=dict(track=t,zone=u,model=a.model,seed=a.seed)
        audit.append(dict(tags,n_days=len(y),abs_loss_gap=abs(vals.mean()-a.pinball_dec),scored_min=float(q.min()),negative_deciles=int((q<0).sum())))
        for day,v,b in zip(idx,vals,bl):daily.append(dict(tags,day=day,loss=v,baseline=b))
        if t!='solar':continue
        v=approximate_pit(y,np.sort(q,axis=1))[0].reshape(y.shape)
        idx0=oldpit[(oldpit.zone==u)&(oldpit.model==a.model)&(oldpit.seed==a.seed)].sort_values('bin_left')
        np.testing.assert_array_equal(np.histogram(v,edges)[0],idx0['count'].values)
        for scope,mask in [('all',np.ones_like(active)),('active',active),('inactive',~active)]:
            n=int(mask.sum());counts=np.histogram(v[mask],edges)[0]
            assert n==counts.sum() and n>0
            items=dict(tags,scope=scope,n_hours=n,n_zero=int((y[mask]==0).sum()),n_all_zero_deciles=int((q==0).all(1)[mask].sum()),n_midpoint=int(np.isclose(v[mask],.5,atol=1e-12,rtol=0).sum()))
            for j,count in enumerate(counts):
                hist.append(dict(items,bin=j+1,left=edges[j],right=edges[j+1],count=int(count),fraction=count/n))
h=pd.DataFrame(hist);a=pd.DataFrame(daily)
assert len(h)==2250 and len(a)==11000 and not a.duplicated(['model','seed','track','zone','day']).any()
old=read('pinball_daily')
key=['model','seed','track','zone','day']
same(old.set_index(key).sort_index()[['loss','baseline']],a[a.model!='timesfm25'].set_index(key).sort_index())
save(a,'pinball_nine_daily');save(h,'solar_pit_by_run');save(audit,'zone_reconciliation')
group=h.groupby(['model','scope','bin']).fraction.mean().unstack().rename(columns=lambda i:'bin_'+str(i))
check=h[h.bin==1].groupby(['model','scope','seed'])[['n_hours','n_zero','n_all_zero_deciles','n_midpoint']].sum()
summary=check.groupby(['model','scope']).mean().join(group).reset_index()
same(summary[[f'bin_{j}' for j in range(1,11)]].sum(axis=1),1.)
save(summary,'solar_pit_summary')
print(summary.groupby('scope')[['n_hours','n_zero','n_all_zero_deciles','n_midpoint','bin_5','bin_6']].mean().to_string())
print(summary.query('scope=="active"')[['model','bin_1','bin_5','bin_6','bin_10']].to_string(index=False))
rng=np.random.default_rng(20261213);B=10000
out=[];trials={}
prior=read('block_ci').query("block_days==7 and model_a=='head_mean'")
for t,g in a.groupby('track'):
    n=int(g.day.max())+1
    zones=[]
    for u,gu in g.groupby('zone'):
        p=gu.groupby(['day','model'])[['loss','baseline']].mean().unstack()
        zones.append((p.index.values,p.loss[models].values,p.baseline[models[0]].values))
    def calc(w):
        track=[]
        for idx,raw,base in zones:
            ww=w[:,idx];ww=ww/ww.sum(axis=1,keepdims=True)
            m=ww@raw
            track.append(np.stack([m,1-m/(ww@base)[:,None]],axis=1))
        return np.mean(track,axis=0)
    point=calc(np.ones((1,n)))[0]
    for i,m in enumerate(models):
        same(point[:,i],z[(z.model==m)&(z.track==t)][['pinball_dec','pinball_skill']].mean())
    # Consume the same random streams as the original 7/3/1 analysis to reproduce its 7-day draws.
    for block in (7,3,1):
        draws=[]
        while sum(len(x) for x in draws)<B:
            start=rng.integers(0,n,(B,(n+block-1)//block))
            indices=((start[:,:,None]+np.arange(block))%n).reshape(B,-1)[:,:n]
            w=(np.arange(n)[None,None,:]==indices[:,:,None]).sum(1)
            good=np.logical_and.reduce([w[:,idx].sum(1)>0 for idx,*_ in zones])
            draws.append(w[good])
        if block!=7:continue
        W=np.vstack(draws)[:B]
        trials[t]=W.astype('int8')
        assert (W.sum(1)==n).all()
        sims=calc(W)
        for metric,k in [('pinball',0),('skill',1)]:
            def ci(x):return np.percentile(x,[2.5,97.5])
            def diff(x,nh):return x[...,0:nh].mean(-1)-x[...,5:].mean(-1)
            match=prior[(prior.track==t)&(prior.metric==metric)].iloc[0]
            same([diff(point[k],4),*ci(diff(sims[:,k],4))],[match.delta,match.lo,match.hi])
            def add(m1,m2,val,vec):
                lo,hi=ci(vec)
                out.append(dict(track=t,metric=metric,model_a=m1,model_b=m2,block_days=7,replicates=B,delta=val,lo=lo,hi=hi))
            add('head_mean','sampling_mean',diff(point[k],5),diff(sims[:,k],5))
            for i,m in enumerate(models):
                add(m,'climatology',point[k,i] if k else point[k,i]-np.mean([b.mean() for _,_,b in zones]),sims[:,k,i] if k else sims[:,k,i]-np.mean([(W[:,idx]@b)/W[:,idx].sum(1) for idx,_,b in zones],axis=0))
                for j in range(i+1,len(models)):add(m,models[j],point[k,i]-point[k,j],sims[:,k,i]-sims[:,k,j])
np.savez_compressed(D/'draw_weights.npz',**trials)
f=pd.DataFrame(out)
assert len(f)==368
save(f,'block_ci_nine')
print(f.query("model_a=='head_mean'")[['track','metric','delta','lo','hi']].to_string(index=False))
print('Max TimesFM discrepancy',pd.DataFrame(audit).query("model=='timesfm25'").abs_loss_gap.max())
