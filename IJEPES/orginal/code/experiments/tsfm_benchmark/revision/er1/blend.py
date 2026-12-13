"""Forecast errors are sufficient for fitting convex weights. Yearly reset as in primary analysis."""
import numpy as np,pandas as pd
def fit(a,b,dates,mode,logs=None,model=''):
    out=[];weights=[]
    for i,d in enumerate(dates):
        end=i if mode!='complete' else max(0,i-1)
        lo=max(0,end-30)
        cut=d-pd.Timedelta(hours=0 if mode=='midnight' else 8)
        times=dates[lo:end].values[:,None]+np.arange(24).astype('timedelta64[h]')
        past=times<cut.to_datetime64()
        keep=np.ones_like(past) if mode=='uncensored' else past
        diff=(a[lo:end]-b[lo:end])[keep];target=-b[lo:end][keep]
        den=diff@diff
        w=float(np.clip((diff@target)/den,0,1)) if den else 0.
        if mode=='strict':
            assert keep.sum()==max(0,min(i,30)*24-8) and (times[keep]<cut.to_datetime64()).all()
            if i:assert times[keep][-1]==cut.to_datetime64()-np.timedelta64(1,'h')
        if logs is not None:
            logs.append(dict(model=model,origin=d.isoformat(),mode=mode,cutoff=cut.isoformat(),last_target=str(times[keep][-1])[:19] if keep.any() else '',n_labels=keep.sum(),after_or_at_cut=(keep&~past).sum(),weight=w))
        weights.append(w);out.append(w*a[i]+(1-w)*b[i])
    return np.stack(out),np.mean(weights)
def blends(x):
    old=pd.read_csv(x.RESULTS/'summary_blend.csv')
    matched=pd.read_csv(x.RESULTS/'summary_blend_matched16.csv')
    rows=[];logs=[]
    def score(s,y,m,u,v,mode,ww=np.nan,ref='TSO',prev=None):
        t=x.test('blend',s,y,m,ref,u,v,scope=mode)
        g=100*(1-x.rmse(u)/x.rmse(v))
        out=dict(series=s,year=y,component=m,reference=ref,mode=mode,n=len(u),mean_w=ww,rmse=x.rmse(u),ref_rmse=x.rmse(v),gain=g,skill=1-x.rmse(u)/x.rmse(x.data(s,y)[x.PU]),**{k:t[k] for k in ['p24','p1','p1_k0']})
        if prev is not None:
            assert abs(prev.dm_p-t['p24'])<.000051 and abs(prev.impr_vs_tso_pct-g)<.0051 and abs(prev.rmse_blend-x.rmse(u))<.051,(prev,out)
        rows.append(out)
    for r in old.itertuples():
        s,y,m=r.task,r.year,r.model;z=x.data(s,y);a=z[m];b=z['tso-da6pm']
        u,w=fit(a,b,pd.to_datetime(z['dates'],utc=True),'midnight') if r.blend=='fitted-w' else ((a+b)/2,.5)
        score(s,y,m,u,b,'midnight_'+r.blend,w,prev=r)
    for y in [2024,2025]:
        z=x.data('load',y);b=z['tso-da6pm'];dates=pd.to_datetime(z['dates'],utc=True)
        assert (np.diff(dates.asi8)==86400*10**9).all()
        for m in ['bolt-base','timesfm25']:
            a=z[m+'_matched']
            for mode in ['uncensored','strict','complete','fixed']:
                u,w=fit(a,b,dates,mode,logs,m) if mode!='fixed' else ((a+b)/2,.5)
                prev=None
                if mode in ['uncensored','fixed']:
                    c='fitted-w' if mode=='uncensored' else '50/50'
                    prev=matched.query('model==@m and year==@y and blend==@c').iloc[0]
                score('load',y,m,u,b,mode,w,prev=prev)
        Fb=fit(z['bolt-base'],b,dates,'midnight')[0]
        for m in [x.PU,x.M]:
            Fc,w=fit(z[m],b,dates,'midnight')
            score('load',y,m,Fc,b,'control',w)
            score('load',y,'bolt-base',Fb,Fc,'blend_pair',ref=m)
        corrected=np.stack([b[i]-b[max(0,i-30):i].mean(axis=0) if i else b[i] for i in range(len(b))])
        score('load',y,'TSO-bias',corrected,b,'control')
    frame=pd.DataFrame(rows)
    for mode in ['strict','midnight_fitted-w']:
        for p in ['p24','p1','p1_k0']:
            f=frame.query('series=="load" and mode==@mode').sort_values(p)
            assert len(f)==4
            frame.loc[f.index,'holm_'+p]=np.minimum(1,np.maximum.accumulate(f[p].values*np.arange(4,0,-1)))
    x.save(frame,'blend');x.save(logs,'weight_audit')
    print(frame.query("series=='load' and mode in ['strict','uncensored','midnight_fitted-w','blend_pair','complete']")[['year','component','mode','reference','rmse','gain','p24','p1','holm_p24']].to_string(index=False))
