"""Reconstruct daily paired MSE. Isolate HLN h from the Bartlett bandwidth."""
import numpy as np,pandas as pd,json,hashlib,sys
from scipy.stats import t
from pathlib import Path
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from common import load_series,RESULTS,dm_test
R=Path('revision/results');D=R/'ER1';O=D/'tables';O.mkdir(exist_ok=True)
S=Path('revision/submission/supplement_data')
def read(n):return pd.read_csv(S/(n+'.csv'),float_precision='round_trip')
def save(a,n):pd.DataFrame(a).to_csv(O/(n+'.csv'),index=False)
PU='persistence_unclipped'
M='mstl-autoarima'
alltests=[];metrics=[];model_cache={}
def rmse(a):return np.sqrt((a*a).mean())
@lru_cache(None)
def data(s,y):return dict(np.load(D/f'inputs/{s}_{y}.npz'))
def post(d,dt):return pd.to_datetime(d['dates'],utc=True)>pd.Timestamp(dt,tz='UTC')
def dm(a,b):
    x=(a*a).mean(axis=1)-(b*b).mean(axis=1)
    n=len(x);k=int(np.floor(1.5*n**(1/3)))
    m=x.mean();z=x-m
    cov=np.array([np.mean(z[i:]*z[:n-i]) for i in range(24)])
    def f(lag,h):
        v=cov[0]+2*np.dot(1-np.arange(1,lag+1)/(lag+1),cov[1:lag+1])
        if np.all(x==0):return 0.,1.
        if v<=0:return np.nan,np.nan
        value=m/np.sqrt(v/n)
        if n>2*h:value*=np.sqrt((n+1-2*h+h*(h-1)/n)/n)
        return value,2*t.sf(abs(value),n-1)
    out=dict(n=n,K=k,mean_mse_diff=m,delta_rmse=rmse(a)-rmse(b))
    for name,lag,h in [('24',k,24),('1',k,1),('1_k0',0,1),('24_k23',23,24)]:
        out['stat'+name],out['p'+name]=f(lag,h)
        if name!='24':out['flip'+name]=(out['p24']<.05)!=(out['p'+name]<.05) if np.isfinite(out['p'+name]) else None
    assert np.isfinite(out['p24'])
    return out
def test(group,s,y,a,b,u,v,seed=42,refseed=42,scope='',old=np.nan):
    assert u.shape==v.shape and u.shape[1]==24 and np.isfinite(u).all() and np.isfinite(v).all()
    ha,hb=[hashlib.sha256(x.tobytes()).hexdigest() for x in [u,v]]
    key=(ha,hb)
    if key not in model_cache:model_cache[key]=dm(u,v)
    res=model_cache[key]
    row=dict(group=group,series=s,year=y,model=a,reference=b,seed=seed,refseed=refseed,scope=scope,reported_p=old,**res,
        paired_key=hashlib.sha256((s+str(y)+''.join(sorted(key))).encode()).hexdigest()[:20])
    if pd.notna(old) and abs(old-res['p24'])>1.e-9:raise ValueError(str(row))
    alltests.append(row)
    return row
def point():
    for r in read('point_dm').itertuples():
        z=data(r.series,r.year); ref=r.reference
        if r.status!='available':continue
        fixed=r.reference_scope!='best_original_mean_single_run_RMSE_sensitivity'
        test('point',r.series,r.year,r.model,ref,z[f'{r.model}_{r.seed}'],z[ref if fixed else f'{ref}_{r.reference_seed}'],r.seed,r.reference_seed,r.reference_scope,r.dm_p)
    for r in read('point_dm_all_seeds').itertuples():
        z=data(r.series,r.year);ref=r.comparator;match=r.comparator_source=='revision_same_seed'
        test('seed_audit',r.series,r.year,r.model,ref,z[f'{r.model}_{r.seed}'],z[f'{ref}_{r.seed}' if match else ref],r.seed,r.seed if match else 42,r.comparator_source,r.dm_p)
    states=[]
    for r in read('dm_distinct_comparisons').itertuples():
        z=data(r.series,r.year);old=json.loads(r.states_by_seed);h1=[]
        for seed in [42,1,2,3,4]:
            def get(m):return z[f'{m}_{seed}'] if m in ('chronos-base','chronos-small') else z[m]
            v=test('distinct',r.series,r.year,r.model_a,r.model_b,get(r.model_a),get(r.model_b),seed,seed,'scenario')
            def state(p):return ('better' if v['delta_rmse']<0 else 'worse') if p<.05 else 'not_significant'
            assert state(v['p24'])==old[str(seed)],v
            h1.append(state(v['p1']))
        states.append(dict(model_a=r.model_a,model_b=r.model_b,series=r.series,year=r.year,h24_changed=r.significance_changes,h1_changed=len(set(h1))>1,reversal='better' in h1 and 'worse' in h1,**dict(zip(['s42','s1','s2','s3','s4'],h1))))
    save(states,'distinct_h1')
    for r in read('scale_point_seed').itertuples():
        z=data(r.series,r.year)
        test('scale',r.series,r.year,r.base,r.small,z[f'{r.base}_{r.seed}'],z[f'{r.small}_{r.seed}'],r.seed,r.seed,r.family,r.dm_p)
    for r in pd.read_csv(R/'e5_pairwise_dm.csv').itertuples():
        z=data(r.task,r.year)
        test('single_vs_mstl',r.task,r.year,r.model_a,r.model_b,z[r.model_a],z[r.model_b],old=r.dm_p)
    for r in pd.read_csv(R/'e5_metrics_recomputed.csv').itertuples():
        if 'summary_only' in r.evidence:continue
        z=data(r.task,r.year)
        if r.evidence=='recomputed_per_window':
            v=pd.read_csv(r.source_file);v.index=pd.to_datetime(v.origin,utc=True)
            a=v.loc[pd.to_datetime(z['dates'],utc=True),[f'h{k}' for k in range(24)]].to_numpy()-z['y']
        else:a=z[PU]
        test('single_vs_pu',r.task,r.year,r.model,PU,a,z[PU],scope=f'{r.variant}_{r.ctx}',old=r.dm_p)
def learning():
    for r in read('lstm_learning_curve').itertuples():
        z=data(r.series,r.year);a=z[f'L{r.train_len}_{r.seed}']
        test('learning_pu',r.series,r.year,'UnivarLSTM',PU,a,z[PU],r.seed,42,r.train_len,r.dm_p_vs_persistence)
        np.testing.assert_allclose([rmse(a),abs(a).mean(),1-rmse(a)/rmse(z[PU])],[r.rmse,r.mae,r.skill],atol=1e-10,rtol=0)
    for r in read('e4_seed_comparisons').itertuples():
        z=data(r.series,r.year)
        test('learning_best',r.series,r.year,'UnivarLSTM',r.best_tsfm,z[f'L{r.train_len}_{r.seed}'],z[f'{r.best_tsfm}_{r.reference_seed}'],r.seed,r.reference_seed,r.train_len,r.dm_p)
    for r in pd.read_csv(R/'lstm_learning_curve_comparisons.csv').itertuples():
        z=data(r.series,r.year)
        test('learning_single',r.series,r.year,'UnivarLSTM',r.reference,z[f'L{r.train_len}_{r.seed}'],z[r.reference],r.seed,42,r.train_len,r.dm_p_two_sided)
    p=read('lstm_learning_curve').query('train_months==36')
    g=p.groupby(['series','year'])
    assert (g.size()==5).all()
    s=g.agg(n_train=('n_train','first'),rmse=('rmse','mean'),rmse_sd=('rmse','std'),mae=('mae','mean'),mae_sd=('mae','std'),skill=('skill','mean'),skill_sd=('skill','std')).reset_index()
    save(s,'lstm36');print(s.to_string(index=False))
    for name in p.series.unique():
        a=load_series(name).loc['2020-01-01':'2022-12-31']
        valid=~np.isnan(np.lib.stride_tricks.sliding_window_view(a.values,192)[:-1]).any(1)
        assert valid.sum()==s[s.series==name].n_train.iloc[0]
        print(name,len(a),a.isna().sum(),a.index[a.isna()][:1],a.index[a.isna()][-1:],len(valid)-valid.sum())
def australia():
    for s,y in [('dkasc_solar',2025),('aemo_wind',2024),('aemo_wind',2025)]:
        z=data(s,y)
        for m in ['seasonal-naive-168h',M]:
            a=z[m];pu=z[PU]
            row=test('australia_pu',s,y,m,PU,a,pu)
            metrics.append(dict(series=s,year=y,model=m,n=len(a),rmse=rmse(a),mae=abs(a).mean(),skill=1-rmse(a)/rmse(pu),pu=rmse(pu),p24=row['p24'],p1=row['p1']))
            for r in read('point_seed').query('series==@s and year==@y').itertuples():
                test('australia_pair',s,y,r.model,m,z[f'{r.model}_{r.seed}'],a,r.seed)
    save(metrics,'australia');print(pd.DataFrame(metrics).to_string(index=False))
def release():
    for r in read('postrelease_seed_all9').itertuples():
        z=data(r.series,r.year);k=post(z,r.release_date)
        a=z[f'{r.model}_{r.seed}'][k];assert k.sum()==r.n_post and abs(r.rmse-rmse(a))<1e-9
        test('post_pu',r.series,r.year,r.model,PU,a,z[PU][k],r.seed,42,r.release_date,r.p_vs_persistence)
    for f in [S/'postrelease_seed.csv',*sorted(S.glob('postrelease_sensitivity_*_seed.csv'))]:
        for r in pd.read_csv(f).itertuples():
            if r.n_post<2:continue
            z=data(r.series,r.year);k=post(z,r.release_date);assert k.sum()==r.n_post
            a=z[f'{r.model}_{r.seed}'][k];b=r.best_original_full_sample_archived
            for ref,p in [(PU,r.p_vs_persistence),(b,r.p_vs_best_original)]:
                test('post_primary' if f.name=='postrelease_seed.csv' else 'post_alt',r.series,r.year,r.model,ref,a,z[ref][k],r.seed,42,f.stem+'_'+r.release_date,p)
    for r in read('postrelease_all_models').itertuples():
        z=data(r.series,r.year)
        for mode in ['full','postrelease']:
            k=post(z,r.cutoff_date) if mode!='full' else slice(None)
            if mode=='full' and r.cutoff_label!='official_release':continue
            test('timesfm_'+mode,r.series,r.year,'timesfm25',r.model,z['timesfm25'][k],z[r.model][k],scope=r.cutoff_date if mode!='full' else '',old=getattr(r,'timesfm_minus_model_dm_p_'+mode))
def export():
    df=pd.DataFrame(alltests);save(df,'daily_dm')
    save(df[df.flip1],'changed_h1')
    save(df[df.flip1_k0==True],'changed_h1_k0')
    summary=df.groupby('group').agg(n=('p1','size'),tested=('reported_p','count'),h24=('p24',lambda x:(x<.05).sum()),h1=('p1',lambda x:(x<.05).sum()),changes=('flip1','sum'),joint=('flip1_k0','sum'))
    save(summary.reset_index(),'daily_counts')
    print(summary.to_string())
    print('distinct arrays',df.drop_duplicates('paired_key').flip1.agg(['size','sum']))
if __name__=='__main__':
    from blend import blends
    learning();australia();point();release();blends(sys.modules[__name__]);export()
