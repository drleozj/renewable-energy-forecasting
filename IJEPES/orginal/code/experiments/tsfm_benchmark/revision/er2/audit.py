"""Read-only ER2 checks against original data and predictions, from the paper root."""
from pathlib import Path
import json,subprocess,hashlib
import numpy as np,pandas as pd
root=Path('revision/results')
A=root/'ER1'; S=A/'supplement/supplement_data';B=root/'ER2';O=B/'tables'
O.mkdir(exist_ok=True,parents=True)
repo=Path('IJEPES/orginal/code'); P=repo/'data/processed';D=repo/'data/results_extended'
raw=Path('D:/workspace/energy_data/raw')
def read(p,**kw):return pd.read_csv(p,float_precision='round_trip',**kw)
def put(n,rows):pd.DataFrame(rows).to_csv(O/(n+'.csv'),index=False)
def hourly(k):
    p=P/f'{k}_hourly.csv'
    if not p.exists():p=P/f'elia_{k}_hourly.csv'
    h=pd.read_csv(p,parse_dates=['timestamp_utc']).set_index('timestamp_utc').value_mw.asfreq('1h')
    return h,h.interpolate(limit=3)
def close(a,b):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
def rmse(e):return np.sqrt((e**2).mean())
def obj(s,y):return np.load(A/f'inputs/{s}_{y}.npz')
def vals(p,dates):
    f=pd.read_csv(p)
    assert pd.to_datetime(f.origin,utc=True).tolist()==list(dates)
    return f[[f'h{i}' for i in range(24)]].to_numpy()
def git(*args):return subprocess.check_output(['git','-C',str(repo),*args],text=True).strip()
facts=dict(code_commit=git('rev-parse','HEAD'),tag='v2.0-revision',exists_locally=bool(git('tag','--list','v2.0-revision')))
meta=read(root/'T15/B/tables/model_metadata.csv')
facts.update(timesfm=json.loads(meta[meta.model=='timesfm25'].to_json(orient='records'))[0])
# Identify interpolated samples and the first original observation to their right.
gaps=[];did=[];norm=[];aemo=[];vint=[];wcheck=[]
elia=pd.read_csv(raw/'elia/elia_load_2020_2025.csv',sep=';')
facts['load_columns']=elia.columns.tolist()
elia=elia.set_index(pd.to_datetime(elia.Datetime,utc=True)).sort_index()['Day-ahead 6PM forecast']
elia=elia[~elia.index.duplicated()].resample('1h').mean()
wa=read(A/'tables/weight_audit.csv')
did0=read(S/'annual_did_unchanged.csv')
fig7=read(A/'figures/Figure_7_source.csv')
for p in sorted((A/'inputs').glob('*.npz')):
    s,y=p.stem.rsplit('_',1);y=int(y); z=obj(s,y)
    orig,fin=hourly(s); days=pd.to_datetime(z['dates'],utc=True)
    assert len(days)==len(set(days))
    dates=pd.date_range(f'{y}-01-01',f'{y}-12-31',tz='UTC')
    loc=fin.index.get_indexer(dates)
    ok=(loc>=168)&(loc+24<=len(fin))
    good=ok.copy();good[ok]=fin.notna().to_numpy()[loc[ok,None]+np.arange(-168,24)].all(1)
    assert dates[good].equals(days)
    i=loc[good]; ci=i[:,None]+np.arange(-168,0);ti=i[:,None]+np.arange(24)
    close(fin.to_numpy()[ti],z['y'])
    close(fin.to_numpy()[ci[:,-24:]]-z['y'],z['persistence_unclipped'])
    filled=(orig.isna()&fin.notna()).values
    r=np.where(orig.notna(),np.arange(len(fin)),len(fin))
    right=np.minimum.accumulate(r[::-1])[::-1]
    cross=filled[ci]&(right[ci]>=i[:,None])&(right[ci]<len(fin))
    mi=i[:,None]+np.arange(-1344,0)
    assert mi.min()>=0
    cross_m=filled[mi]&(right[mi]>=i[:,None])&(right[mi]<len(fin))
    # Independent check: once all observations at and after the origin are removed, does any context value change?
    for row in np.where(filled[ci].any(1))[0]:
        close(orig.iloc[:i[row]].interpolate(limit=3).iloc[-168:].to_numpy(),fin.to_numpy()[ci[row]])
    gaps.append(dict(series=s,year=y,n_days=len(i),interpolated_history_windows=int(filled[ci].any(1).sum()),interpolated_target_windows=int(filled[ti].any(1).sum()),cross_midnight_windows=cross.any(1).sum(),cross_midnight_values=cross.sum(),unique_imputed_hours=len(np.unique(np.r_[ci[filled[ci]],ti[filled[ti]]])),imputed_timestamps='|'.join(str(fin.index[u]) for u in np.unique(np.r_[ci[filled[ci]],ti[filled[ti]]]))))
    gaps[-1].update(mstl_cross_midnight_windows=int(cross_m.any(1).sum()),mstl_histories_with_initial_fills=int(filled[mi].any(1).sum()),mstl_histories_requiring_local_fill=int(orig.isna().to_numpy()[mi].any(1).sum()))
    if s=='load':
        h=fin.index[ti.ravel()]
        raw6=elia.reindex(h).to_numpy().reshape(-1,24)
        close(raw6-z['y'],z['tso-da6pm'])
        local=h.tz_convert('Europe/Brussels')
        outside=(local.date!=h.date).reshape(-1,24)
        for k,d in enumerate(days):
            vint.append(dict(day=str(d.date()),hours_next_local_day=outside[k].sum(),utc_hours='|'.join(map(str,np.nonzero(outside[k])[0])),n_available=int(np.isfinite(raw6[k]).sum())))
        for m in ['timesfm25','bolt-base']:
            t=z['tso-da6pm'];u=z[m+'_matched'];wh=wa[(wa.model==m)&wa.origin.str.startswith(str(y))&(wa['mode']=='strict')].sort_values('origin')
            assert pd.to_datetime(wh.origin,utc=True).tolist()==list(days)
            for j,row in enumerate(wh.itertuples()):
                j0=max(0,j-30)*24;j1=max(0,24*j-8)
                delta=(u-t).ravel()[j0:j1];target=-t.ravel()[j0:j1]
                pre=(delta*target).sum()/(delta*delta).sum() if np.any(delta) else 0.
                close(np.clip(pre,0,1),row.weight)
                assert len(delta)==row.n_labels and not row.after_or_at_cut
                wcheck.append(dict(origin=row.origin,model=m,n=len(delta),before_clip=pre,weight=row.weight))
    if s=='aemo_wind' and y==2024:
        for m in ['bolt-small','timesfm25']:
            e=rmse(z[m]);close(z[m],z[m+'_42'])
            aemo.append(dict(model=m,rmse=e,skill=1-e/rmse(z['persistence_unclipped'])))
    for m in ['chronos-small','chronos-base']:
        f=D/f'{m}_{s}_{y}_raw.csv'
        e=vals(f,days)-z['y'];close(e,z[m]);close(z[m],z[m+'_42'])
        sc=1-rmse(e)/rmse(z['persistence_unclipped'])
        if s!='dkasc_solar':
            d=did0[(did0.series==s)&(did0.comparator==m)].iloc[0]
            close(sc,d[f'comparator_skill_{y}'])
            close(1-rmse(z['timesfm25'])/rmse(z['persistence_unclipped']),d[f'timesfm_skill_{y}'])
            did.append(dict(model=m,series=s,year=y,seed=42,raw_skill=sc,annual_did=d.did_skill,source=f.as_posix()))
        if s not in ('aemo_wind','dkasc_solar'):
            g=D/f'{m}_{s}_{y}_instnorm.csv'; val=1-rmse(vals(g,days)-z['y'])/rmse(z['persistence_unclipped'])
            r7=fig7[(fig7.task==s)&(fig7.year==y)&(fig7.model==m)].iloc[0]
            close([sc,val],[r7.raw_skill,r7.instnorm_skill])
            norm.append(dict(model=m,series=s,year=y,seed=42,raw=sc,instnorm=val,file=g.as_posix()))
assert sum(k['n_days'] for k in gaps)==4016 and len(norm)==16 and len(did)==20
for n,rows in [('interpolation',gaps),('load_local_day',vint),('strict_weights',wcheck),('annual_control',did),('fig7_normalization',norm),('aemo_precision',aemo)]:
    put(n,rows)
print(pd.DataFrame(gaps).drop(columns='imputed_timestamps').to_string(index=False),flush=True)
print(pd.DataFrame(vint).hours_next_local_day.value_counts(),aemo,flush=True)
# Price: parse source row dates, independently match all 744 values, including source date order.
price=raw/'gefcom2014/GEFCom2014 Data/GEFCom2014-P_V2/Price'
tr=read(price/'Task 15/Task15_P.csv').dropna(subset=['Zonal Price']).tail(720)
so=read(price/'Solution to Task15/Solution to Task15_P.csv')
stack=pd.concat([tr,so],ignore_index=True)
stamp=pd.to_datetime(stack.timestamp,format='%m%d%Y %H:%M')
assert pd.date_range('2013-11-17',periods=744,freq='h').equals(pd.DatetimeIndex(stamp))
y=stack['Zonal Price'].values;close(y,read(P/'gefcom/price_zone1.csv').value.iloc[-744:])
price_rows=[]; C=A/'calibration'
for r in read(S/'gefcom_zone_seed.csv').query('track=="price"').itertuples():
    if r.model=='timesfm25':
        mask=read(C/'origins.csv').track=='price'
        target=np.load(C/'local_only.npz')['y'][mask]
        prior=np.load(C/'quantiles_raw.npy')[mask];q=np.maximum(prior,0)
    else:
        a=np.load(r.source);target=a['targets'];q=a['quantiles']
        prior=a['quantiles_raw'] if 'quantiles_raw' in a else None
    close(target.ravel(),y)
    if prior is not None:close(q,np.maximum(prior,0))
    price_rows.append(dict(model=r.model,seed=r.seed,raw_available=prior is not None,raw_min=prior.min() if prior is not None else None,stored_min=q.min(),stored_zeros=(q==0).sum(),n_stored=q.size))
facts['price']=dict(start=str(stamp.iloc[0]),end=str(stamp.iloc[-1]),hours=len(y),min=y.min(),max=y.max(),negatives=int((y<0).sum()))
put('price_check',price_rows)
# Effective GHI calibration sample, boundary inclusion and archived 2025 prediction identity.
ghi0,ghi=hourly('dkasc_ghi');pv0,pv=hourly('dkasc_solar')
rad='101_DKA_WeatherStation_Global_Horizontal_Radiation'
frames=pd.concat([pd.read_csv(raw/f'dkasc/Alice_Springs_{yr}.csv',usecols=['timestamp',rad],parse_dates=['timestamp']) for yr in [2024,2025]]).set_index('timestamp').sort_index()
radrow=frames[~frames.index.duplicated()][rad].tz_localize('UTC')
clean=radrow.where(radrow.between(0,1500))
close(clean.resample('1h').mean().values,ghi0.values)
facts['irradiance_raw']={str(yr):dict(n=int(radrow.loc[str(yr)].size),kept=int(clean.loc[str(yr)].count()),high=int((radrow.loc[str(yr)]>1500).sum()),low=int((radrow.loc[str(yr)]<0).sum())) for yr in [2024,2025]}
ix=pd.date_range('2024-01-01','2025-01-01',freq='h',tz='UTC')
x=ghi[ix];v=pv[ix]
m=x.notna()&v.notna()&(x>200);alpha=float((v[m]/x[m]).median())
z=obj('dkasc_solar',2025);days=pd.to_datetime(z['dates'],utc=True)
test=ghi.reindex(pd.date_range('2025-01-01',periods=365*24,freq='h',tz='UTC'))
pred=vals(D/'physics-ghi_dkasc_solar_2025.csv',days)
close(pred.ravel(),alpha*test.fillna(0).to_numpy())
r=read(root/'T15/B/tables/baselines_unclipped.csv').query('model=="physics-ghi"').iloc[0]
close(r.rmse,rmse(pred-z['y']))
facts['ghi']=dict(raw_hourly_ghi_2024=int(ghi0.loc['2024'].count()),valid_hourly_ghi_2024=int(ghi.loc['2024'].count()),paired_2024=int((v.notna()&x.notna()).iloc[:-1].sum()),fit_hours=int(m.sum()),boundary_in_fit=bool(m.iloc[-1]),interpolated_fit=int(((ghi0[ix].isna()|pv0[ix].isna())&m).sum()),slope=alpha,test_missing_ghi=int(test.isna().sum()),test_rmse=r.rmse)
tidx=pd.DatetimeIndex(pd.to_datetime(read(P/'era5_time_index.csv').timestamp_utc,utc=True))
full=np.stack([hourly(t)[1].reindex(tidx).to_numpy() for t in ['solar','wind','wind_total','load']])
ok=np.isfinite(full).all(0)
accepted=np.flatnonzero(np.convolve(ok.astype(int),np.ones(48,dtype=int),'valid')==48)+24
ts=tidx[accepted]
train=ts[(ts>='2020-06-01')&(ts<'2023-01-01')]
valid=ts[(ts>='2023-01-01')&(ts<'2024-01-01')&(ts.hour==0)]
facts['era5_origins']=dict(first=str(train.min()),last=str(train.max()),n_train=len(train),n_validation=len(valid),train_origins_touching_validation=int((train+pd.Timedelta(hours=23)>=valid[0]).sum()),hours_in_first_validation_target_used_in_training=int((train.max()+pd.Timedelta(hours=24)-valid.min())/pd.Timedelta(hours=1)))
print(facts)
(O/'audit.json').write_text(json.dumps(facts,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
