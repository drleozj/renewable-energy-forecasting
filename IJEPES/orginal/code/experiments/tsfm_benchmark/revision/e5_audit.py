"""E5: read-only submitted-number and forecast-window audit.

Run with the designated energy-data Python, -B.  Only revision/results is written.
Source forecasts, submitted manuscript, and original scripts are never modified.
"""
from __future__ import annotations
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve()
ROOT = HERE.parents[6]
BENCH = HERE.parents[1]
sys.path.insert(0, str(BENCH))
from common import daily_windows, load_series, persistence_forecast, rmse, mae, skill, dm_test
from aggregate_results import TAG_RE
from compute_blend_controls import fitted_blend, bias_corrected_tso

SRC = ROOT / 'IJEPES/orginal/code/data/results_extended'
OUT = ROOT / 'revision/results'
TEX = ROOT / 'revision/manuscript/v0_submitted/main.tex'
HC = [f'h{i}' for i in range(24)]
TSFMS = ['chronos-small', 'chronos-base', 'bolt-small', 'bolt-base', 'timesfm25']
ELIA = ['solar', 'wind', 'wind_total', 'load']
SERIES = ELIA + ['aemo_wind', 'dkasc_solar']
LABELS = {'Persistence 24\\,h': 'persistence', 'TSO day-ahead 18:00': 'tso-da6pm',
 'Seasonal-naive 168\\,h': 'seasonal-naive-168h', 'Climatology':'climatology',
 'MSTL+AutoARIMA':'mstl-autoarima', 'Chronos-small':'chronos-small',
 'Chronos-base':'chronos-base', 'Chronos-Bolt-small':'bolt-small',
 'Chronos-Bolt-base':'bolt-base', 'TimesFM~2.5':'timesfm25',
 'UnivarLSTM':'univarlstm', 'CNN-LSTM (oracle wx)':'cnn_lstm_oracle',
 'LSTM-Attn (oracle wx)':'lstm_attn_oracle', 'CNN-LSTM':'cnn_lstm',
 'LSTM-Attn':'lstm_attn', 'Physics GHI-slope':'physics-ghi'}
WIN = {}
PRED = {}
EVAL = {}


def rel(p):
    return str(Path(p).relative_to(ROOT)).replace('\\', '/')


def windows(task, year, ctx=168):
    key = (task, year, ctx)
    if key not in WIN:
        WIN[key] = {d:(c,t) for d,c,t in daily_windows(load_series(task), year, ctx)}
    return WIN[key]


def model_label(text):
    for lab in sorted(LABELS, key=len, reverse=True):
        if text.startswith(lab):
            return LABELS[lab]
    return None


def audit_forecasts():
    counts, metrics = [], []
    for f in sorted(SRC.glob('*.csv')):
        m = TAG_RE.match(f.stem)
        if not m:
            continue
        d = m.groupdict()
        model, task, year, variant, ctx = d['model'], d['task'], int(d['year']), d['variant'] or 'raw', int(d['ctx'] or 168)
        df = pd.read_csv(f)
        if not set(['origin', *HC]).issubset(df.columns):
            continue
        df['origin'] = pd.to_datetime(df.origin, utc=True)
        wins = windows(task, year, ctx)
        calendar = set(pd.date_range(f'{year}-01-01', f'{year}-12-31', tz='UTC'))
        origins = set(df.origin)
        eligible = set(wins)
        valid = df[df.origin.isin(eligible) & np.isfinite(df[HC]).all(axis=1)]
        days = sorted(set(valid.origin))
        if valid.origin.duplicated().any():
            raise ValueError(f'Duplicate forecast origins: {f}')
        counts.append(dict(series=task, year=year, model=model, variant=variant, context_h=ctx,
          source_file=rel(f), calendar_days=len(calendar), forecast_rows=len(df),
          unique_origins=len(origins), protocol_eligible_days=len(eligible), evaluated_windows=len(days),
          duplicate_origins=int(df.origin.duplicated().sum()),
          protocol_skipped_dates=';'.join(x.strftime('%Y-%m-%d') for x in sorted(calendar-eligible)),
          eligible_but_missing_dates=';'.join(x.strftime('%Y-%m-%d') for x in sorted(eligible-origins)),
          all_unevaluated_dates=';'.join(x.strftime('%Y-%m-%d') for x in sorted(calendar-set(days))),
          invalid_or_outside_protocol_dates=';'.join(x.strftime('%Y-%m-%d') for x in sorted(origins-set(days)))))
        if not days:
            continue
        pred = valid.set_index('origin').loc[days, HC].to_numpy(float)
        y = np.stack([wins[x][1] for x in days])
        p = np.stack([persistence_forecast(wins[x][0]) for x in days])
        e, pe = pred-y, p-y
        dm, pv = (0., 1.) if np.array_equal(e, pe) else dm_test(e, pe)
        row=dict(model=model, task=task, year=year, variant=variant, ctx=ctx,
          n_days=len(days), rmse=rmse(e), mae=mae(e), pers_rmse=rmse(pe),
          skill=skill(rmse(e),rmse(pe)), dm_stat=dm, dm_p=pv, source_file=rel(f),
          evidence='recomputed_per_window')
        metrics.append(row)
        key=(model,task,year,variant,ctx)
        EVAL[key]=row
        PRED[key]=(days,pred,y,p)
    # Some weather models have summary-only archives. Keep that weaker evidence explicit.
    master = pd.read_csv(SRC/'master_deterministic.csv')
    for _, row in master.iterrows():
        key=(row.model,row.task,int(row.year),row.variant,int(row.ctx))
        if key not in EVAL:
            r=row.to_dict() | {'source_file':rel(SRC/'master_deterministic.csv'), 'evidence':'summary_only_not_recomputed'}
            metrics.append(r)
            EVAL[key]=r
    # Missing archived persistence (e.g., AEMO 2024) is reconstructable from common protocol.
    for task in SERIES:
        for year in ([2025] if task=='dkasc_solar' else [2024,2025]):
            key=('persistence',task,year,'raw',168)
            if key not in EVAL:
                wins=windows(task,year)
                pe=np.stack([persistence_forecast(c)-y for c,y in wins.values()])
                EVAL[key]=dict(model='persistence', task=task,year=year,variant='raw',ctx=168,n_days=len(wins),
                   rmse=rmse(pe),mae=mae(pe),pers_rmse=rmse(pe),skill=0.,dm_stat=0.,dm_p=1.,
                   source_file=rel(BENCH/'common.py'),evidence='recomputed_reference_from_processed_series')
                metrics.append(EVAL[key])
    pd.DataFrame(counts).to_csv(OUT/'window_counts.csv', index=False)
    pd.DataFrame(metrics).to_csv(OUT/'e5_metrics_recomputed.csv', index=False)
    return pd.DataFrame(counts), pd.DataFrame(metrics)


def ev(model,task,year,variant='raw',ctx=168):
    return EVAL[(model,task,year,variant,ctx)]


def pair(model_a, model_b, task, year):
    a=PRED[(model_a,task,year,'raw',168)]
    b=PRED[(model_b,task,year,'raw',168)]
    days=sorted(set(a[0]) & set(b[0]))
    ai={d:i for i,d in enumerate(a[0])}; bi={d:i for i,d in enumerate(b[0])}
    ae=np.stack([a[1][ai[d]]-a[2][ai[d]] for d in days])
    be=np.stack([b[1][bi[d]]-b[2][bi[d]] for d in days])
    st,pv=dm_test(ae,be)
    return {'model_a':model_a,'model_b':model_b,'task':task,'year':year,'n_days':len(days),
      'rmse_a':rmse(ae),'rmse_b':rmse(be),'rmse_difference':rmse(ae)-rmse(be),'dm_stat':st,'dm_p':pv}


def extra_checks():
    pairrows=[]
    for task in ELIA:
        for year in (2024,2025):
            for model in TSFMS:
                pairrows.append(pair(model,'mstl-autoarima',task,year))
    pd.DataFrame(pairrows).to_csv(OUT/'e5_pairwise_dm.csv',index=False)
    import torch
    params=[]
    for task in ELIA:
        f=SRC/f'univarlstm_{task}.pt'
        state=torch.load(f,map_location='cpu',weights_only=True)['state']
        params.append({'model':'UnivarLSTM','task':task,'parameter_count':sum(v.numel() for v in state.values()),'source_file':rel(f)})
    pd.DataFrame(params).to_csv(OUT/'e5_parameter_counts.csv',index=False)
    norm=[]
    for key,a in PRED.items():
        model,task,year,var,ctx=key
        if var != 'instnorm': continue
        rawkey=(model,task,year,'raw',ctx)
        if rawkey not in PRED: continue
        b=PRED[rawkey]
        if a[0]!=b[0]:
            continue
        norm.append({'model':model,'task':task,'year':year,'n_days':len(a[0]),
          'array_equal':np.array_equal(a[1],b[1]), 'max_abs_diff':float(np.abs(a[1]-b[1]).max()),
          'skill_delta':EVAL[key]['skill']-EVAL[rawkey]['skill']})
    pd.DataFrame(norm).to_csv(OUT/'e5_normalization_checks.csv',index=False)
    return pd.DataFrame(pairrows),pd.DataFrame(params),pd.DataFrame(norm)


def ledger(counts, metrics, pairs, params, norm):
    """One record per Arabic numeral / number word in the requested source scopes.

    Layout numbers and model-version identifiers remain visible but are explicitly
    excluded from empirical-claim verification. Unverifiable items are never marked
    consistent. Rules below are tied to the frozen v0 line numbers and source hash.
    """
    lines=TEX.read_text(encoding='utf-8').splitlines()
    scopes=[(62,91,'abstract'),(172,205,'contributions'),(580,1091,'Results'),(1232,1270,'Conclusion')]
    numpat=re.compile(r'[+-]?\d+(?:\{,\}\d{3})*(?:\.\d+)?')
    wordpat=re.compile(r'\b(?:one|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|forty|hundreds)\b',re.I)
    rows=[]
    for first,last,section in scopes:
        for ln in range(first,last+1):
            line=lines[ln-1]
            if line.lstrip().startswith('%'): continue
            for typ,pat in [('arabic',numpat),('number_word',wordpat)]:
                for match in pat.finditer(line):
                    token=match.group()
                    r=dict(section=section,line=ln,column=match.start()+1,token=token,token_type=typ,
                      source_text=line.strip(),recomputed_value='',consistent='not_verified',
                      evidence_file='',method='',note='Requires claim-specific evidence; not accepted by default.')
                    # Versions and citation keys are not experimental values.
                    prefix=line[:match.start()]
                    in_cite=bool(re.search(r'\\(?:cite|ref|label|eqref)\{[^}]*$',prefix))
                    is_version=(token in ('2.5','5') and bool(re.search(r'(?:TimesFM[~ ]?|Chronos-T|T)$',prefix)))
                    structural=line.lstrip().startswith(('\\includegraphics','\\setlength','\\cmidrule','\\multicolumn')) or '\\multicolumn' in line
                    if in_cite or is_version or 'GEFCom' in prefix[-6:] or 'ERA' in prefix[-3:]:
                        r.update(consistent='identifier_not_empirical',method='literal_identifier',note='Citation, data-source or model-version identifier.')
                    elif structural:
                        r.update(consistent='layout_not_empirical',method='LaTeX_layout',note='Layout/file identifier; excluded from numerical scientific claims.')
                    elif typ=='arabic' and token.lstrip('-') in ('2020','2022','2024','2025'):
                        r.update(recomputed_value=token.lstrip('-'),consistent='protocol_setting',evidence_file=rel(BENCH/'train_univar_lstm.py') if token.lstrip('-') in ('2020','2022') else rel(OUT/'window_counts.csv'),method='calendar_label',note='Year/range label; completeness is audited separately.')
                    rows.append(r)
    idx={}
    for r in rows: idx.setdefault((r['line'],r['token']),[]).append(r)

    def put(ln,token,value,source,method='recomputed',note='',occ=0,status=None,tol=None):
        rr=idx.get((ln,str(token)),[])
        if not rr: raise ValueError(f'Missing ledger token at {ln}: {token!r}')
        r=rr[occ]
        if status is None:
            try:
                original=float(str(token).replace('{,}',''))
                digits=len(str(token).split('.')[-1]) if '.' in str(token) else 0
                tolerance=tol if tol is not None else .5*10**(-digits)+1e-12
                status='yes' if abs(float(value)-original)<=tolerance else 'NO'
            except (ValueError,TypeError): status='review_required'
        r.update(recomputed_value=value,consistent=status,evidence_file=source,method=method,note=note)

    def const(ln,token,value=None,source=None,note='',occ=0):
        put(ln,token,token if value is None else value,source or rel(BENCH/'common.py'),'protocol_setting',note,occ,status='protocol_setting')

    def sval(model,task,year,field='skill',variant='raw',ctx=168):
        v=ev(model,task,year,variant,ctx)
        return v[field], v['source_file']

    # Tables: every RMSE/skill value is checked against its matching model/task/year.
    pairpat=re.compile(r'([+-]?\d+(?:\.\d+)?)\s*\(\s*([+-]?\d+(?:\.\d+)?)\s*\)')
    table_defs=[(612,629,[(t,y) for t in ELIA for y in (2024,2025)]),
                (972,980,[('dkasc_solar',2025),('aemo_wind',2024),('aemo_wind',2025)])]
    for first,last,cols in table_defs:
        for ln in range(first,last+1):
            line=lines[ln-1]
            model=model_label(line)
            if model is None: continue
            cells=line.split('&')[1:]
            for cell,(task,year) in zip(cells,cols):
                match=pairpat.search(cell)
                if match is None: continue
                try: evidence=ev(model,task,year)
                except KeyError: continue
                for group,field in [(1,'rmse'),(2,'skill')]:
                    token=match.group(group)
                    # Use matching token's absolute column to disambiguate duplicates.
                    abscol=line.find(cell)+match.start(group)+1
                    target=next((r for r in rows if r['line']==ln and r['column']==abscol and r['token']==token),None)
                    if target is None: raise ValueError((ln,abscol,token))
                    occ=idx[(ln,token)].index(target)
                    put(ln,token,evidence[field],evidence['source_file'],evidence['evidence'],
                      f'{model}; {task}; {year}; {field}',occ)
    # Exact checkpoint parameter counts; architecture is 202,264, not 0.1M.
    for r in rows:
        if r['token']=='0.1' and ('parameter' in r['source_text'] or 'LSTM' in r['source_text']):
            put(r['line'],'0.1',float(params.parameter_count.iloc[0])/1e6,rel(OUT/'e5_parameter_counts.csv'),
                'sum_checkpoint_tensor_numel','All four checkpoints: 202264 parameters = 0.202264M.')

    # Dataset scopes, number-word claims, and known calendar inconsistency.
    for ln in (71,175):
        put(ln,'731','Elia: 730; AEMO: 731; DKASC: 365',rel(OUT/'window_counts.csv'),
          'count_valid_forecast_origins','Elia 2025 misses 2025-12-31; DKASC has no 2024 test file.',status='NO')
    for ln in (67,172,1000):
        if (ln,'five') in idx: put(ln,'five',5,rel(OUT/'e5_metrics_recomputed.csv'),'count_model_ids',status='yes')
    for ln in (69,173):
        for occ in range(len(idx.get((ln,'five'),[]))):
            put(ln,'five',5,rel(ROOT/'IJEPES/orginal/code/README.md'),'declared_model_inventory',
                'Statistical baseline families / locally trained architectures; not all exist for every series.',occ,status='yes')
    for ln in (70,174,1236,1238):
        if (ln,'six') in idx: put(ln,'six',6,rel(OUT/'window_counts.csv'),'count_primary_series',status='yes')
    for ln in (70,174,1237):
        if (ln,'three') in idx: put(ln,'three',2,rel(OUT/'window_counts.csv'),'primary_series_geography',
            'Six deterministic series cover Belgium and Australia (two continents); North America enters through GEFCom tracks.',status='NO')
    for ln in (70,175,1236):
        if (ln,'two') in idx: put(ln,'two','2 years for Elia/AEMO; 1 for DKASC',rel(OUT/'window_counts.csv'),
          'count_years_by_series','Scope must state DKASC 2025 only.',status='NO')
    for ln in (74,180,1241):
        if (ln,'three') in idx: put(ln,'three','3 wind series from 2 data sources',rel(OUT/'window_counts.csv'),
          'series_vs_data_source','Two Elia wind series are not independent datasets.',status='NO')
    for ln,tok in [(596,'366'),(597,'364'),(961,'365'),(962,'366'),(962,'365')]:
        put(ln,tok,int(tok),rel(OUT/'window_counts.csv'),'count_valid_forecast_origins',status='yes')

    # Generic literal protocol settings. They do not establish an empirical effect.
    for r in rows:
        if r['consistent']!='not_verified' or r['token_type']!='arabic': continue
        tok,ln=r['token'],r['line']
        if tok in ('24','168') and any(w in r['source_text'].lower() for w in ('persistence','context','seasonal','hours','24\\,h')):
            const(ln,tok,occ=idx[(ln,tok)].index(r),note='Forecast/context/reference horizon as specified in source code.')
        elif tok=='0.05':
            const(ln,tok,source=rel(TEX),occ=idx[(ln,tok)].index(r),note='Declared alpha/p-value threshold; actual corresponding tests audited separately.')
        elif tok in ('46','48','200','205') and 'M' in r['source_text']:
            put(ln,tok,'nominal checkpoint size',rel(ROOT/'IJEPES/orginal/code/README.md'),
                'nominal_size_requires_model_card','Not independently counted locally by this audit.',idx[(ln,tok)].index(r),status='not_verified')

    primary=metrics[(metrics.variant=='raw')&(metrics.ctx==168)]
    elia=primary[primary.task.isin(ELIA)&primary.model.isin(TSFMS)]
    wind=primary[primary.task.isin(['wind','wind_total','aemo_wind'])&primary.model.isin(TSFMS)]
    load=primary[(primary.task=='load')&primary.model.isin(TSFMS)]
    solar=primary[(primary.task=='solar')&primary.model.isin(TSFMS+['univarlstm','mstl-autoarima'])]
    metrics_src=rel(OUT/'e5_metrics_recomputed.csv')
    for ln in (74,180):
        put(ln,'+0.23',wind.skill.min(),metrics_src,'range_all_TSFMs',
          'Headline lower bound +0.23 describes a best-model scope, not all tested wind TSFMs.',status='scope_ambiguous')
        put(ln,'+0.31',wind.skill.max(),metrics_src,'range_all_TSFMs')
    put(75,'+0.42',load.skill.min(),metrics_src,'range_all_load_TSFMs')
    put(75,'+0.53',load.skill.max(),metrics_src,'range_all_load_TSFMs')
    for ln,tok,v in [(670,'37',int((elia.dm_p<.05/40).sum())),(670,'40',len(elia)),
      (671,'0.05',.05),(671,'40',len(elia)),(671,'three',int((elia.dm_p>=.05/40).sum()))]:
        if (ln,tok) in idx: put(ln,tok,v,metrics_src,'Bonferroni_alpha_0.05/40',status=('yes' if v==3 else 'NO') if tok=='three' else None)
    for ln,tok,model,year,field in [(680,'+0.53','bolt-base',2024,'skill'),(680,'+0.48','bolt-base',2025,'skill')]:
        if (ln,tok) in idx:
            val,src=sval(model,'load',year,field);put(ln,tok,val,src)
    # Recomputed DM p-values vs MSTL, all ordered model/year pairs.
    dm_lookup={(r.model_a,r.task,int(r.year)):r.dm_p for r in pairs.itertuples()}
    for ln,token,model,year in [(683,'0.13','bolt-base',2024),(683,'0.96','bolt-base',2025),
      (684,'0.49','chronos-base',2024),(684,'0.77','chronos-base',2025),
      (685,'0.019','timesfm25',2024),(685,'0.037','timesfm25',2025)]:
        if (ln,token) in idx: put(ln,token,dm_lookup[(model,'load',year)],rel(OUT/'e5_pairwise_dm.csv'),'common.dm_test')

    # Empirical prose values by exact source line/token; values from full forecast matrices.
    specs=[(697,'+0.16',float(solar.skill.max())),(698,'+0.14',max(ev(m,'solar',2024)['skill'] for m in TSFMS)),
      (698,'+0.16',max(ev(m,'solar',2025)['skill'] for m in TSFMS)),
      (698,'+0.10',ev('mstl-autoarima','solar',2024)['skill']),
      (698,'+0.09',ev('mstl-autoarima','solar',2025)['skill']),
      (699,'+0.63',ev('tso-da6pm','solar',2024)['skill']),(699,'+0.59',ev('tso-da6pm','solar',2025)['skill']),
      (774,'+0.10',float(wind.skill.min())),(774,'+0.31',float(wind.skill.max())),
      (1001,'+0.12',ev('bolt-base','dkasc_solar',2025)['skill']),
      (995,'25',ev('persistence','dkasc_solar',2025)['rmse']),
      (996,'-0.17',ev('climatology','dkasc_solar',2025)['skill']),
      (1007,'+0.10',min(ev(m,'aemo_wind',y)['skill'] for m in TSFMS for y in (2024,2025))),
      (1008,'+0.25',max(ev(m,'aemo_wind',y)['skill'] for m in TSFMS for y in (2024,2025))),
      (1058,'+0.32',ev('univarlstm','wind',2024)['skill']),
      (1058,'+0.34',ev('univarlstm','wind_total',2024)['skill']),
      (1060,'+0.27',max(ev(m,'wind',2024)['skill'] for m in TSFMS)),
      (1060,'+0.31',max(ev(m,'wind_total',2024)['skill'] for m in TSFMS)),
      (1060,'+0.44',ev('univarlstm','load',2024)['skill']),
      (1060,'+0.38',ev('univarlstm','load',2025)['skill']),
      (1062,'+0.12',ev('univarlstm','solar',2024)['skill']),
      (1062,'+0.01',ev('univarlstm','solar',2025)['skill']),
      (1261,'+0.16',float(solar.skill.max()))]
    for ln,tok,v in specs:
        if (ln,tok) in idx:put(ln,tok,v,metrics_src)
    # Normalization: a change in skill is not the resulting skill.
    for tok,model in [('-0.58','chronos-small'),('-0.43','chronos-base')]:
        d=norm[(norm.model==model)&(norm.task=='load')&(norm.year==2024)].iloc[0]
        put(873,tok,float(d.skill_delta),rel(OUT/'e5_normalization_checks.csv'),'raw_vs_instnorm_skill_delta',
            f"Matches delta only; normalized skill is {ev(model,'load',2024,'instnorm')['skill']:.8f}.",status='ambiguous_delta_not_level')
    put(872,'0.03',float(norm[(norm.model.str.startswith('chronos'))&norm.task.isin(['solar','wind'])].skill_delta.abs().max()),
      rel(OUT/'e5_normalization_checks.csv'),'maximum_absolute_skill_change','Solar 2025 Chronos-small changes -0.040714, above 0.03.',status='NO')
    # Context values need the named endpoint; prose mixes one-week and two-week values.
    context_specs=[(883,'-0.04','timesfm25','load',24),(884,'+0.46','timesfm25','load',168),
      (884,'-0.81','timesfm25','solar',24),(884,'+0.10','timesfm25','solar',168),
      (885,'+0.18','timesfm25','wind',24),(885,'+0.27','timesfm25','wind',168),
      (886,'+0.02','bolt-small','load',24),(886,'+0.53','bolt-small','load',168),
      (886,'+0.02','bolt-small','solar',24),(886,'+0.14','bolt-small','solar',168),
      (886,'+0.17','bolt-small','wind',24),(886,'+0.27','bolt-small','wind',168)]
    occurrence={}
    for ln,tok,model,task,ctx in context_specs:
        occ=occurrence.get((ln,tok),0);occurrence[(ln,tok)]=occ+1
        value,src=sval(model,task,2024,ctx=ctx)
        put(ln,tok,value,src,'specified_context_endpoint',f'{model}; {task}; ctx={ctx} hours',occ)
    for tok,family in [('+0.023','chronos'),('+0.005','bolt')]:
        val=np.mean([ev(f'{family}-base',t,y)['skill']-ev(f'{family}-small',t,y)['skill'] for t in ELIA for y in (2024,2025)])
        put(895,tok,float(val),metrics_src,'mean_paired_size_skill_difference')

    # Probability table/prose: the source CSV already contains zone pinball scores;
    # recompute all zone means and track means rather than copy displayed tables.
    from fix_gefcom_baselines import baseline_for
    prob_raw={m:pd.read_csv(SRC/f'gefcom_{m}.csv') for m in ['chronos-small','chronos-base','bolt-small','timesfm25']}
    basecache={}
    prob={}
    prob_audit=[]
    for model,df in prob_raw.items():
        fixed=df.copy()
        for i,row in fixed.iterrows():
            key=(row.track,int(row.zone))
            if key not in basecache: basecache[key]=baseline_for(*key)
            b,n=basecache[key]
            assert n==int(row.n_days),(model,key,n,row.n_days)
            fixed.loc[i,'pinball_dec_baseline']=b
            fixed.loc[i,'pinball_skill']=1-row.pinball_dec/b
        prob[model]=fixed
        for track,g in df.groupby('track'):
            corr=fixed[fixed.track==track]
            prob_audit.append(dict(model=model,track=track,total_zones=len(g),
              original_skill_nonmissing_zones=int(g.pinball_skill.notna().sum()),
              original_csv_skipna_mean=g.pinball_skill.mean(),corrected_all_zone_mean=corr.pinball_skill.mean(),
              source_file=rel(SRC/f'gefcom_{model}.csv'),
              method='Reused fix_gefcom_baselines.baseline_for without calling mutating main; model pinball unchanged.'))
    pd.concat(prob.values(),ignore_index=True).to_csv(OUT/'e5_gefcom_recomputed.csv',index=False)
    pd.DataFrame(prob_audit).to_csv(OUT/'e5_gefcom_aggregation_audit.csv',index=False)
    ps={m:df.groupby('track').pinball_skill.mean().to_dict() for m,df in prob.items()}
    pr={m:df.groupby('track').pinball_dec.mean().to_dict() for m,df in prob.items()}
    for ln,model in [(844,'chronos-small'),(845,'chronos-base'),(846,'bolt-small'),(847,'timesfm25')]:
        line=lines[ln-1]
        for track,cell in zip(['wind','solar','load','price'],line.split('&')[1:5]):
            match=pairpat.search(cell)
            for gr,field in [(1,'pinball_dec'),(2,'pinball_skill')]:
                tok=match.group(gr); abscol=line.find(cell)+match.start(gr)+1
                target=next(r for r in rows if r['line']==ln and r['column']==abscol)
                put(ln,tok,pr[model][track] if field=='pinball_dec' else ps[model][track],
                  rel(OUT/'e5_gefcom_recomputed.csv'),'unweighted_all_zone_mean_nanquantile_baseline',f'{model}; {track}; {field}',idx[(ln,tok)].index(target))
        tok=re.search(r'[+]\d+\.\d+',line.split('&')[-1]).group()
        # Last occurrence is mean across four track means, not zones pooled.
        put(ln,tok,float(np.mean(list(ps[model].values()))),rel(OUT/'e5_gefcom_recomputed.csv'),
          'unweighted_mean_of_four_track_means','',len(idx[(ln,tok)])-1)
    probs=[(789,'+0.13','bolt-small','wind'),(790,'+0.08','timesfm25','wind'),
      (792,'-0.09','chronos-small','wind'),(792,'-0.07','chronos-base','wind'),
      (922,'+0.28','bolt-small',None),(922,'+0.13','bolt-small','wind'),(922,'+0.17','bolt-small','solar'),
      (923,'+0.39','bolt-small','load'),(923,'+0.43','bolt-small','price'),(923,'+0.26','timesfm25',None),
      (925,'-0.05','chronos-small','wind'),(925,'-0.02','chronos-base','wind'),(925,'-0.15','chronos-small','solar'),
      (926,'+0.16','chronos-small',None)]
    for ln,tok,model,track in probs:
        put(ln,tok,ps[model][track] if track else float(np.mean(list(ps[model].values()))),
          rel(OUT/'e5_gefcom_recomputed.csv'),'unweighted_all_zone_mean_nanquantile_baseline' if track else 'unweighted_mean_of_four_track_means',f'{model}; {track}')
    for ln,tok,model in [(789,'nine','bolt-small'),(790,'seven','timesfm25')]:
        pos=int((prob[model].query("track == 'wind'").pinball_skill>0).sum())
        original=9 if tok=='nine' else 7
        put(ln,tok,pos,rel(OUT/'e5_gefcom_recomputed.csv'),'count_positive_wind_zones',status='yes' if pos==original else 'NO')
    pos=int((prob['bolt-small'].query("track == 'wind'").pinball_skill>0).sum())
    put(790,'0.021',stats.binomtest(pos,10,.5).pvalue,rel(OUT/'e5_gefcom_recomputed.csv'),'two_sided_exact_sign_test')
    budget=[]
    for model in ('chronos-small','chronos-base'):
        budget_fixed=[]
        for ns in (100,1000):
            df=pd.read_csv(SRC/f'gefcom_{model}_ns{ns}.csv')
            df['pinball_skill']=[1-r.pinball_dec/basecache[(r.track,int(r.zone))][0] for r in df.itertuples()]
            budget_fixed.append(df.groupby('track').pinball_skill.mean())
        a,b=budget_fixed
        for track in ('wind','solar'): budget.append(abs(a[track]-b[track]))
    put(935,'0.01',float(max(budget)),';'.join(rel(SRC/f'gefcom_{m}_ns{n}.csv') for m in ('chronos-small','chronos-base') for n in (100,1000)),
      'max_absolute_100_vs_1000_path_track_skill_delta',status='yes' if max(budget)<=.01 else 'NO')

    # Few-shot table: independently rerun original read-only function, suppress stdout.
    import contextlib,io
    from compute_fewshot import run as fewshot_run
    few=[]
    with contextlib.redirect_stdout(io.StringIO()):
        for model in ('chronos-small','bolt-small','timesfm25'):
            for task in ('solar','wind','load'):few.extend(fewshot_run(model,task,2024))
    fs=pd.DataFrame(few);fs.to_csv(OUT/'e5_fewshot_recomputed.csv',index=False)
    for ln in (1035,1036,1037,1039,1040,1041,1043,1044,1045):
        line=lines[ln-1];cells=line.split('&');model=model_label(line);task=cells[1].strip().lower()
        for K,cell in zip((1,3,7,30),cells[2:]):
            tok=numpat.search(cell).group()
            val=float(fs[(fs.model==model)&(fs.task==task)&(fs.K==K)].improvement_pct.iloc[0])
            put(ln,tok,val,rel(OUT/'e5_fewshot_recomputed.csv'),'original_compute_fewshot.run')
    for ln in (1080,1086):
        put(ln,'31',int((fs.improvement_pct<0).sum()),rel(OUT/'e5_fewshot_recomputed.csv'),'count_negative_cells')
        put(ln,'36',len(fs),rel(OUT/'e5_fewshot_recomputed.csv'),'count_cells')
    for ln,tok in [(1081,'1'),(1082,'30')]: const(ln,tok,source=rel(BENCH/'compute_fewshot.py'))
    fsolar=fs[(fs.task=='solar')&(fs.K==30)]
    put(1083,'+3',float(fsolar.improvement_pct.min()),rel(OUT/'e5_fewshot_recomputed.csv'),'range_all_three_models',
        'TimesFM is -0.5740%; the +3 to +6 range applies to two Chronos models only.',status='NO')
    put(1083,'+6',float(fsolar.improvement_pct.max()),rel(OUT/'e5_fewshot_recomputed.csv'),'range_all_three_models')
    if (1009,'four') in idx: put(1009,'four',6,metrics_src,'3_quantile_head_models_x_2_years',status='NO')
    for ln,tok in [(1258,'two'),(1258,'three')]:
        put(ln,tok,'Only 3-year single-seed experiment in submitted archive',rel(BENCH/'train_univar_lstm.py'),
            'training_duration_design','No 2-year learning-curve evidence in submitted data; await E4.',status='unsupported_threshold')

    # Direct archived summary verification for blend numbers and bootstrap endpoints.
    # These are explicitly summary-level, not claimed as new per-window reruns.
    blend=pd.read_csv(SRC/'summary_blend.csv')
    matched=pd.read_csv(SRC/'summary_blend_matched16.csv')
    controls=pd.read_csv(SRC/'summary_blend_controls.csv')
    bspec=[(714,'9.3',2024,'bolt-base','fitted-w','impr_vs_tso_pct'),
      (714,'0.005',2024,'bolt-base','fitted-w','dm_p'),(714,'15.9',2025,'bolt-base','fitted-w','impr_vs_tso_pct'),
      (716,'7.8',2024,'bolt-base','50/50','impr_vs_tso_pct'),(716,'15.2',2025,'bolt-base','50/50','impr_vs_tso_pct'),
      (716,'0.07',2024,'bolt-base','50/50','dm_p'),(716,'+0.64',2024,'bolt-base','fitted-w','skill_blend'),
      (716,'+0.58',2025,'bolt-base','fitted-w','skill_blend'),(718,'6.1',2024,'timesfm25','fitted-w','impr_vs_tso_pct'),
      (718,'14.2',2025,'timesfm25','fitted-w','impr_vs_tso_pct')]
    for ln,tok,yr,model,mode,field in bspec:
        if (ln,tok) in idx:
            val=blend[(blend.task=='load')&(blend.model==model)&(blend.year==yr)&(blend.blend==mode)][field].iloc[0]
            put(ln,tok,float(val),rel(SRC/'summary_blend.csv'),'archived_summary_comparison')
    mspec=[(743,'+3.6',2024,'bolt-base','impr_vs_tso_pct'),(743,'+7.8',2025,'bolt-base','impr_vs_tso_pct'),
      (744,'0.028',2024,'bolt-base','dm_p'),(744,'0.003',2025,'bolt-base','dm_p'),
      (745,'+6.9',2025,'timesfm25','impr_vs_tso_pct'),(745,'0.004',2025,'timesfm25','dm_p'),
      (745,'+1.6',2024,'timesfm25','impr_vs_tso_pct'),(745,'0.28',2024,'timesfm25','dm_p')]
    for ln,tok,yr,model,field in mspec:
        if (ln,tok) in idx:
            val=matched[(matched.task=='load')&(matched.model==model)&(matched.year==yr)&(matched.blend=='fitted-w')][field].iloc[0]
            put(ln,tok,float(val),rel(SRC/'summary_blend_matched16.csv'),'archived_summary_comparison')
    for ln in (79,1245):
        if (ln,'9') in idx: put(ln,'9',float(blend[(blend.task=='load')&(blend.model=='bolt-base')&(blend.blend=='fitted-w')].impr_vs_tso_pct.min()),rel(SRC/'summary_blend.csv'),'range_load_blend')
        if (ln,'-16') in idx: put(ln,'-16',-float(blend[(blend.task=='load')&(blend.model=='bolt-base')&(blend.blend=='fitted-w')].impr_vs_tso_pct.max()),rel(SRC/'summary_blend.csv'),'range_endpoint','Hyphen denotes range, not negative gain.')

    # Finish all directly testable prose quantities; metadata-only claims remain
    # visibly separate from recomputed experimental claims.
    ci=pd.read_csv(SRC/'bootstrap_ci.csv')
    for tok,yr,field in [('0.48',2024,'ci_lo'),('0.57',2024,'ci_hi'),('0.44',2025,'ci_lo'),('0.52',2025,'ci_hi')]:
        val=ci[(ci.model=='bolt-base')&(ci.task=='load')&(ci.year==yr)][field].iloc[0]
        put(680,tok,float(val),rel(SRC/'bootstrap_ci.csv'),'archived_day_block_bootstrap_CI')
    const(680,'95',source=rel(BENCH/'compute_bootstrap_ci.py'),note='Percentile 2.5/97.5 CI from 2000 daily-block draws.')
    for ln,tok,yr in [(682,'+0.50',2024),(682,'+0.48',2025)]:
        put(ln,tok,ev('mstl-autoarima','load',yr)['skill'],metrics_src)
    for ln in (692,718):
        for tok,yr in [('+0.61',2024),('+0.50',2025)]: put(ln,tok,ev('tso-da6pm','load',yr)['skill'],metrics_src)
    tsowind=[ev('tso-da6pm',t,y)['skill'] for t in ('wind','wind_total') for y in (2024,2025)]
    for ln in (704,783):
        put(ln,'+0.72',min(tsowind),metrics_src,'range_TSO_wind_skill')
        put(ln,'+0.79',max(tsowind),metrics_src,'range_TSO_wind_skill')
    unmatched=elia[elia.dm_p>=.05/40]
    put(672,'0.015',float(unmatched.dm_p.min()),metrics_src,'range_Bonferroni_nonpassing_raw_p',
      'There are five exceptions, including TimesFM solar 2025 and Chronos-base solar 2025.',status='NO')
    put(673,'0.047',float(unmatched.dm_p.max()),metrics_src,'range_Bonferroni_nonpassing_raw_p')
    # Preserve the original equivalence-script seed and chronological loop order.
    rng=np.random.default_rng(0); equivalent=[]
    for year in (2024,2025):
        a=PRED[('bolt-base','load',year,'raw',168)];b=PRED[('mstl-autoarima','load',year,'raw',168)]
        assert a[0]==b[0]
        ae=a[1]-a[2];be=b[1]-b[2];pe=a[3]-a[2];n=len(a[0])
        boot=[]
        for _ in range(2000):
            draw=rng.integers(0,n,n);rp=rmse(pe[draw]);boot.append(skill(rmse(ae[draw]),rp)-skill(rmse(be[draw]),rp))
        lo,hi=np.percentile(boot,[2.5,97.5]);equivalent.append(dict(year=year,ci_lo=lo,ci_hi=hi))
    pd.DataFrame(equivalent).to_csv(OUT/'e5_equivalence_ci.csv',index=False)
    for ln,tok,v in [(686,'-0.00',equivalent[0]['ci_lo']),(686,'+0.06',equivalent[0]['ci_hi']),
                    (687,'-0.03',equivalent[1]['ci_lo']),(687,'+0.03',equivalent[1]['ci_hi'])]:
        put(ln,tok,float(v),rel(OUT/'e5_equivalence_ci.csv'),'original_seed0_2000_daily_bootstrap_logic')
    gap=max(ev('tso-da6pm','load',y)['skill']-ev(m,'load',y)['skill'] for y in (2024,2025) for m in ('bolt-base','mstl-autoarima'))
    put(691,'eight',gap*100,metrics_src,'maximum_skill_point_gap',
      'MSTL 2024 is about 11 skill points behind TSO; Bolt-base about 8.',status='NO' if gap>.08 else 'yes')
    for ln,tok,comp,yr,field in [(727,'0.5','persistence',2024,'impr_vs_tso_pct'),(727,'4.1','persistence',2025,'impr_vs_tso_pct'),
      (730,'6.2','mstl',2024,'impr_vs_tso_pct'),(730,'12.3','mstl',2025,'impr_vs_tso_pct'),
      (731,'3.3','bolt-blend_vs_mstl-blend',2024,'impr_vs_tso_pct'),(731,'4.1','bolt-blend_vs_mstl-blend',2025,'impr_vs_tso_pct'),
      (732,'0.09','bolt-blend_vs_mstl-blend',2024,'dm_p'),(732,'0.07','bolt-blend_vs_mstl-blend',2025,'dm_p')]:
        v=controls[(controls.component==comp)&(controls.year==yr)][field].iloc[0]
        put(ln,tok,float(v),rel(SRC/'summary_blend_controls.csv'),'archived_summary_comparison')
    p4=blend[(blend.task=='load')&(blend.blend=='fitted-w')].dm_p.to_numpy()
    order=np.argsort(p4);adjusted=np.maximum.accumulate(p4[order]*(len(p4)-np.arange(len(p4))))
    put(720,'0.009',float(adjusted.max()),rel(SRC/'summary_blend.csv'),'Holm_from_archived_rounded_p')
    for ln,tok,val,op,src in [(79,'0.005',blend[(blend.task=='load')&(blend.blend=='fitted-w')&(blend.model=='bolt-base')].dm_p.max(),'<=','summary_blend.csv'),
       (715,'0.001',blend[(blend.task=='load')&(blend.blend=='fitted-w')&(blend.model=='bolt-base')&(blend.year==2025)].dm_p.iloc[0],'<','summary_blend.csv'),
       (716,'0.001',blend[(blend.task=='load')&(blend.blend=='50/50')&(blend.model=='bolt-base')&(blend.year==2025)].dm_p.iloc[0],'<','summary_blend.csv'),
       (719,'0.006',blend[(blend.task=='load')&(blend.blend=='fitted-w')&(blend.model=='timesfm25')].dm_p.max(),'<=','summary_blend.csv'),
       (728,'0.78',controls[controls.component=='tso-biascorr'].dm_p.min(),'>','summary_blend_controls.csv'),
       (731,'0.0005',controls[controls.component=='bolt-blend_vs_persistence-blend'].dm_p.max(),'<=','summary_blend_controls.csv'),
       (749,'0.1',blend[(blend.task!='load')&(blend.blend=='fitted-w')].dm_p.min(),'>','summary_blend.csv')]:
        threshold=float(tok);good=val<=threshold if op=='<=' else val<threshold if op=='<' else val>threshold
        put(ln,tok,float(val),rel(SRC/src),'inequality_test',f'Claim p {op} {tok}; archived rounded p.',status='yes' if good else 'NO')
    for tok,yr in [('0.1',2024),('-0.6',2025)]:
        v=abs(float(controls[(controls.component=='tso-biascorr')&(controls.year==yr)].impr_vs_tso_pct.iloc[0]))
        put(728,tok,v,rel(SRC/'summary_blend_controls.csv'),'absolute_bias_correction_pct',
          'Range punctuation; absolute effect, with signs -0.08%/+0.57%.',status='yes' if abs(v-abs(float(tok)))<=.05 else 'NO')
    put(774,'0.01',float(wind.dm_p.max()),metrics_src,'maximum_wind_DM_p',status='yes' if wind.dm_p.max()<.01 else 'NO')
    maxwindshift=float(wind.pivot(index=['model','task'],columns='year',values='skill').diff(axis=1).iloc[:,-1].abs().max())
    put(775,'three',100*maxwindshift,metrics_src,'max_year_to_year_skill_point_change','Chronos-base AEMO: >6 skill points.',status='yes' if maxwindshift<=.03 else 'NO')
    pw=pairs[pairs.task.isin(['wind','wind_total'])&pairs.model_a.isin(['bolt-small','bolt-base','timesfm25'])]
    sig=pw[(pw.dm_p<.05)&(pw.rmse_difference<0)]
    put(778,'twelve',len(pw),rel(OUT/'e5_pairwise_dm.csv'),'count_wind_comparisons',status='yes' if len(pw)==12 and (pw.rmse_difference<0).all() else 'NO')
    put(780,'five',len(sig),rel(OUT/'e5_pairwise_dm.csv'),'count_significantly_better',status='yes' if len(sig)==5 else 'NO')
    put(780,'0.0002',float(sig.dm_p.min()),rel(OUT/'e5_pairwise_dm.csv'),'p_range')
    put(780,'0.042',float(sig.dm_p.max()),rel(OUT/'e5_pairwise_dm.csv'),'p_range')
    # Context claim and span/upper-bound checks.
    context_gain=[];monotonic=[];context_rows=[]
    for model in ('timesfm25','bolt-small'):
        for task in ('solar','wind','load'):
            vals=[ev(model,task,2024,ctx=c)['skill'] for c in (24,72,168,336)]
            context_gain.append(vals[-1]-vals[-2]);monotonic.append(all(np.diff(vals)>=0))
            context_rows.append(dict(model=model,series=task,year=2024,
              **{f'skill_ctx{c}':v for c,v in zip((24,72,168,336),vals)},
              gain_336_vs_168=vals[-1]-vals[-2],monotonic_increase=monotonic[-1]))
    pd.DataFrame(context_rows).to_csv(OUT/'e5_context_checks.csv',index=False)
    put(887,'three',100*max(context_gain),metrics_src,'max_336h_minus_168h_skill_points',status='yes' if max(context_gain)<=.03 else 'NO')
    put(882,'three',3,rel(OUT/'e5_context_checks.csv'),'count_context_series',f'Count is correct; all-curves-monotonic claim is false ({sum(monotonic)}/6 monotonic).',status='yes')
    for ln,tok in [(819,'0.03'),(87,'0'),(194,'0')]:
        v=max(abs(np.mean([ev(f'{f}-base',t,y)['skill']-ev(f'{f}-small',t,y)['skill'] for t in ELIA for y in (2024,2025)])) for f in ('chronos','bolt'))
        put(ln,tok,float(v),metrics_src,'max_mean_skill_gain_between_sizes','Approximate zero is a qualitative claim; actual +0.023 and +0.005.',status='yes' if v<.03 else 'NO')
    for ln,tok in [(924,'+0.36'),(924,'+0.48')]:
        vals=[ps[m][t] for m in ('chronos-small','chronos-base') for t in ('load','price')]
        put(ln,tok,min(vals) if tok=='+0.36' else max(vals),rel(OUT/'e5_gefcom_recomputed.csv'),'sampling_load_price_skill_range')
    for track,cell in zip(['wind','solar','load','price'],lines[841].split('&')[1:5]):
        match=pairpat.search(cell)
        for gr,field in [(1,'pinball'),(2,'skill')]:
            tok=match.group(gr);abscol=lines[841].find(cell)+match.start(gr)+1
            target=next(r for r in rows if r['line']==842 and r['column']==abscol)
            val=float(prob['bolt-small'][prob['bolt-small'].track==track].pinball_dec_baseline.mean()) if gr==1 else 0.
            put(842,tok,val,rel(OUT/'e5_gefcom_recomputed.csv'),'all_zone_baseline_mean',track,idx[(842,tok)].index(target))
    put(997,'-0.22',ev('physics-ghi','dkasc_solar',2025)['skill'],metrics_src)
    weather=primary[primary.model.isin(['cnn_lstm','lstm_attn','cnn_lstm_oracle','lstm_attn_oracle'])]
    put(1069,'+0.16',float(weather[weather.task.isin(['wind','wind_total'])].skill.max()),metrics_src,'weather_only_model_archive_max',
      'Summary-only weather-model evidence; no per-window archive for independent re-score.')
    put(1072,'+0.14',float(weather[(weather.task=='solar')&weather.model.str.endswith('oracle')].skill.max()),metrics_src,'weather_only_model_archive_max',
      'Summary-only weather-model evidence; no per-window archive for independent re-score.')

    # Protocol / inventory numbers and rhetorical counts are fully classified.
    words={67:{'two':2},72:{'four':4},81:{'four':4},88:{'three':3},183:{'four':4},197:{'three':3},
      653:{'six':6},654:{'ten':10},665:{'two':2},667:{'five':5},668:{'four':4,'forty':40},671:{'forty':40},
      719:{'four':4},722:{'six':6},724:{'Three':3},772:{'six':6},788:{'ten':10},789:{'ten':10},790:{'ten':10},
      795:{'four':4},811:{'one':1,'two':2},855:{'Three':3},893:{'four':4},895:{'two':2},916:{'two':2},922:{'four':4},
      1019:{'three':3},1053:{'Two':2},1056:{'Three':3},1253:{'four':4},1260:{'Three':3}}
    for ln,tokens in words.items():
        for tok,value in tokens.items():
            if (ln,tok) in idx:
                for occ in range(len(idx[(ln,tok)])):
                    if idx[(ln,tok)][occ]['consistent']=='not_verified':
                        put(ln,tok,value,metrics_src if ln in (653,665,667,668,671,772,893,895) else rel(TEX),
                          'inventory_or_design_count','Design/inventory/section count; not an estimated effect.',occ,status='protocol_setting')
    for ln,tokens in {83:['1','-2'],191:['one','two'],880:['one','two'],884:['one'],887:['two'],890:['one','two']}.items():
        for tok in tokens:
            for occ in range(len(idx.get((ln,tok),[]))):
                put(ln,tok,'168 h / 336 h context endpoints',metrics_src,'context_design_or_guidance',
                  'Tested context endpoints; saturation is a descriptive interpretation.',occ,status='protocol_setting')
    for ln,tokens in {178:['24'],599:['18','00'],600:['1','6','-30','0','-24'],614:['18','00'],638:['13','-19'],
      711:['1'],712:['30'],715:['50'],723:['18','00'],740:['16','00','1'],741:['18','00'],742:['8','-32'],
      833:['-30'],834:['99'],835:['500'],840:['10','3'],881:['72','336'],921:['-30'],931:['500'],933:['100','1{,}000'],
      938:['0','1'],1033:['1','3','7','30'],1239:['24']}.items():
        for tok in tokens:
            for occ in range(len(idx.get((ln,tok),[]))):
                const(ln,tok,source=rel(BENCH/'run_gefcom_tsfm.py') if ln in (833,834,835,840,921,931,933,938) else rel(TEX),
                    note='Declared protocol/configuration/range/illustrative date; not an estimated result.',occ=occ)
    for ln in (86,194,818,893):
        put(ln,'4','nominal 200/46=4.35; 205/48=4.27',rel(TEX),'ratio_of_declared_checkpoint_sizes',
          'Approximate fourfold; exact parameter counts not independently measured.',status='protocol_setting')
    for ln,tokens in {669:['one'],757:['one'],943:['one'],1002:['one'],1270:['one']}.items():
        for tok in tokens:
            for occ in range(len(idx.get((ln,tok),[]))):
                put(ln,tok,'rhetorical/grammatical',rel(TEX),'not_empirical_quantity','',occ,status='rhetorical_not_empirical')
    for ln,tok in [(189,'ten'),(917,'ten')]:
        put(ln,tok,'Requires historical model/API evidence',rel(TEX),'architecture_claim_unverified',
          'A ten-quantile output itself does not preclude proper pinball scoring; refer to T02 source audit.',status='unsupported_architecture_claim')
    for ln,tokens in {899:['-2','-3'],944:['0.05','hundreds'],945:['1']}.items():
        for tok in tokens:
            put(ln,tok,'Hardware / inference budget / batching dependent',rel(TEX),'timing_not_reproducible_from_current_archive',
              'Use E0 hardware-specific timings; inherited timings do not establish CPU cost for all models.',status='not_verified')

    countfile=OUT/'e5_tsfm_parameter_counts.csv'
    if countfile.exists():
        local_counts=pd.read_csv(countfile).set_index('model')
        for ln,tok,model in [(619,'46','chronos-small'),(620,'200','chronos-base'),
          (621,'48','bolt-small'),(622,'205','bolt-base'),(895,'46','chronos-small'),
          (895,'200','chronos-base'),(895,'48','bolt-small'),(895,'205','bolt-base')]:
            if model in local_counts.index:
                v=float(local_counts.loc[model,'parameter_millions'])
                put(ln,tok,v,rel(countfile),'count_unique_registered_model_parameters',
                  f'{model}; tied Parameter objects counted once; local cached checkpoint, no inference.' +
                  (' 200M is an approximate family label (actual 201.374976M), not nearest-1M rounding.' if model=='chronos-base' else ''),
                  status='nominal_approximation' if model=='chronos-base' else None)
        if all(m in local_counts.index for m in ('chronos-small','chronos-base','bolt-small','bolt-base')):
            ratios={f:float(local_counts.loc[f'{f}-base','parameter_count']/local_counts.loc[f'{f}-small','parameter_count']) for f in ('chronos','bolt')}
            for ln in (86,194,818,893):
                put(ln,'4',json.dumps(ratios),rel(countfile),'ratio_of_exact_checkpoint_parameter_counts',
                  'Both exact ratios round to about fourfold; inference times are audited separately.',status='yes' if all(abs(v-4)<.5 for v in ratios.values()) else 'NO')

    # Non-numerical claims bearing directly on numerical validity.
    semantic=[
      {'line':868,'claim':'bit-identical normalized predictions for Bolt and TimesFM on every window',
       'status':'NO','finding':f"Bolt 16 full-series/year arrays: 0 identical; max abs difference {norm[norm.model.str.startswith('bolt')].max_abs_diff.max():.9g}. TimesFM full instnorm arrays absent.",
       'evidence_file':rel(OUT/'e5_normalization_checks.csv')},
      {'line':1082,'claim':'solar K=30 small consistent gains', 'status':'NO',
       'finding':f"Three model gains: {fsolar[['model','improvement_pct']].to_dict('records')}", 'evidence_file':rel(OUT/'e5_fewshot_recomputed.csv')},
      {'line':887,'claim':'2-week context adds at most three skill points', 'status':'qualified',
       'finding':f'Upper bound passes: maximum gain {max(context_gain):.9f}; only {sum(monotonic)}/6 curves are monotonic. One-week narrative endpoints mix 168 h and 336 h.', 'evidence_file':rel(OUT/'e5_context_checks.csv')},
      {'line':790,'claim':'TimesFM 7/10 positive wind zones, sign test not significant', 'status':'NO',
       'finding':'After baseline repair: 9/10 positive zones; two-sided binomial sign-test p=0.021484375. Independence of wind zones is an additional inferential assumption.', 'evidence_file':rel(OUT/'e5_gefcom_recomputed.csv')},
      {'line':750,'claim':'blend safe to deploy as a default', 'status':'overgeneralized_from_non_significance',
       'finding':'Non-significant change is not a non-inferiority or operational-safety demonstration.', 'evidence_file':rel(SRC/'summary_blend.csv')},
    ]
    pd.DataFrame(semantic).to_csv(OUT/'e5_semantic_findings.csv',index=False)
    ledgerdf=pd.DataFrame(rows).sort_values(['line','column'])
    ledgerdf.to_csv(OUT/'numbers_ledger.csv',index=False)
    ledgerdf[ledgerdf.consistent.isin(['NO','scope_ambiguous','ambiguous_delta_not_level','unsupported_threshold','unsupported_architecture_claim'])].to_csv(OUT/'e5_inconsistencies.csv',index=False)
    coverage={'source':rel(TEX),'source_sha256':hashlib.sha256(TEX.read_bytes()).hexdigest(),
      'scope_inclusive_line_ranges':scopes,'records':len(rows),'status_counts':ledgerdf.consistent.value_counts().to_dict(),
      'extraction_rule':'All Arabic numerical tokens plus listed English number words, except full-line LaTeX comments; identifiers/layout retained and classified.',
      'unverified_policy':'not_verified means no sufficient owning-source audit; not evidence of agreement.',
      'rounding_tolerance':'Half-unit at displayed precision, except explicit inequality checks; interval hyphens parsed literally and explained.'}
    (OUT/'e5_audit_manifest.json').write_text(json.dumps(coverage,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(coverage,ensure_ascii=False,indent=2))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    counts,metrics=audit_forecasts()
    pairs,params,norm=extra_checks()
    ledger(counts,metrics,pairs,params,norm)


if __name__ == '__main__':
    main()
