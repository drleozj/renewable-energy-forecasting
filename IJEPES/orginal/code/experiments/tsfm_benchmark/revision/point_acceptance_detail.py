"""Independent E2 audit from forecasts, without importing the E2 aggregator.

Only this checker's own artifacts under revision/results/point_acceptance_detail
are written. No inference, training, package installation, or existing report
modification. An incomplete run returns 2, never a full-experiment pass.

Run with the designated energy-data Python and -B. The evaluator reuses original
common.py metrics/HLN-DM, but independently enumerates cases, model paths, same-
seed pairs, summaries, stability, and the 40-comparison Bonferroni family.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[5]
BENCH=HERE.parent
sys.path.insert(0,str(BENCH))
from common import load_series,daily_windows,persistence_forecast,rmse,mae,skill,dm_test

OUT=ROOT/'revision/results'
AUDIT=OUT/'point_acceptance_detail'
ARCHIVE=ROOT/'IJEPES/orginal/code/data/results_extended'
SEEDS=(42,1,2,3,4)
MODELS=('chronos-small','chronos-base')
FIXED=('bolt-small','bolt-base','timesfm25')
ELIA=('solar','wind','wind_total','load')
SERIES=ELIA+('aemo_wind','dkasc_solar')
CASES=tuple((s,y) for s in SERIES for y in ((2025,) if s=='dkasc_solar' else (2024,2025)))
ARCHIVE_MODELS=MODELS+FIXED+('persistence','seasonal-naive-168h','climatology','mstl-autoarima','univarlstm','tso-da6pm','physics-ghi')
HC=[f'h{i}' for i in range(24)]
FILENAME=re.compile(r'^(chronos-small|chronos-base)_seed(42|[1-4])_(solar|wind|wind_total|load|aemo_wind|dkasc_solar)_(2024|2025)_raw\.csv$')
TABLE_KEYS={
 'point_multiseed_raw.csv':['model','seed','series','year'],
 'point_multiseed_summary.csv':['model','series','year'],
 'point_dm_all_seeds.csv':['model','comparator','series','year','seed'],
 'point_dm_stability.csv':['model','comparator','series','year'],
 'point_dm_unstable.csv':['model','comparator','series','year'],
 'point_elia_40_test_family.csv':['seed'],
}
INPUT_HASHES={}
SNAPSHOT_BYTES={}


def relative(p):return str(Path(p).relative_to(ROOT)).replace('\\','/')


def read_bytes(p):
    p=Path(p)
    if p not in SNAPSHOT_BYTES:
        raw=p.read_bytes();SNAPSHOT_BYTES[p]=raw
        INPUT_HASHES[relative(p)]=hashlib.sha256(raw).hexdigest()
    return SNAPSHOT_BYTES[p]


def read_csv(p):return pd.read_csv(io.BytesIO(read_bytes(p)))


def csv_write(df,name):
    path=AUDIT/name;tmp=path.with_suffix(path.suffix+'.tmp')
    df.to_csv(tmp,index=False);tmp.replace(path)


def dm(a,b):
    if np.array_equal(a,b):return 0.,1.
    stat,p=dm_test(a,b)
    if not np.isfinite([stat,p]).all():raise ValueError('Nonfinite original common.dm_test output')
    return stat,p


def read_prediction(path,dates):
    d=read_csv(path)
    if not set(['origin',*HC]).issubset(d):raise ValueError(f'Bad schema: {path}')
    d['origin']=pd.to_datetime(d.origin,utc=True)
    if d.origin.duplicated().any() or len(d)!=len(dates) or set(d.origin)!=set(dates):
        raise ValueError(f'Prediction date mismatch: {path}')
    values=d.set_index('origin').loc[dates,HC].to_numpy(float)
    if not np.isfinite(values).all():raise ValueError(f'Nonfinite predictions: {path}')
    return values


def archived_paths(series,year):
    found={}
    for model in ARCHIVE_MODELS:
        names=[f'{model}_{series}_{year}{suffix}.csv' for suffix in ('_raw_ctx168','_raw','')]
        choices=[ARCHIVE/n for n in names if (ARCHIVE/n).is_file()]
        if len(choices)>1:raise ValueError(f'Ambiguous archive {series}/{year}/{model}: {choices}')
        if choices:found[model]=choices[0]
    if not set(MODELS+FIXED).issubset(found):raise ValueError(f'Missing primary TSFM archive {series}/{year}')
    return found


def build_expected():
    """Return independent recomputations for all available complete CSV files."""
    paths={}
    excluded=[]
    inventory=sorted((OUT/'point_predictions').glob('*.csv'))
    for p in inventory:
        m=FILENAME.fullmatch(p.name)
        if not m:
            excluded.append(relative(p));continue
        model,seed,series,year=m.groups();key=(model,int(seed),series,int(year))
        if (series,int(year)) not in CASES:raise ValueError(f'Unexpected requested case: {p}')
        if key in paths:raise ValueError(f'Duplicate complete forecast case {key}')
        paths[key]=p
    raw=[];comparisons=[];all_errors={};archives={};family=[];coverage=[];fixed_checks=[]
    master=read_csv(ARCHIVE/'master_deterministic.csv')
    for series,year in CASES:
        source=ROOT/f'IJEPES/orginal/code/data/processed/elia_{series}_hourly.csv'
        if not source.exists():source=ROOT/f'IJEPES/orginal/code/data/processed/{series}_hourly.csv'
        read_bytes(source)
        wins=list(daily_windows(load_series(series),year))
        dates=pd.DatetimeIndex([w[0] for w in wins]);truth=np.stack([w[2] for w in wins])
        pe=np.stack([persistence_forecast(w[1])-w[2] for w in wins]);pr=rmse(pe)
        archived={m:read_prediction(p,dates)-truth for m,p in archived_paths(series,year).items()}
        archived['persistence_unclipped']=pe
        archives[(series,year)]=archived
        for model in FIXED:
            stat,pv=dm(archived[model],pe)
            original=master[(master.model==model)&(master.task==series)&(master.year==year)&(master.variant=='raw')&(master.ctx==168)]
            if len(original)!=1:raise ValueError(f'Original fixed row absent/duplicate {(model,series,year)}')
            fixed_checks.append(dict(model=model,series=series,year=year,n_days=len(wins),
              dm_stat=stat,dm_p=pv,master_dm_p=float(original.dm_p.iloc[0]),
              master_matches=bool(np.isclose(pv,float(original.dm_p.iloc[0]),rtol=1e-10,atol=1e-12))))
        errors={}
        for model in MODELS:
            for seed in SEEDS:
                key=(model,seed,series,year)
                if key not in paths:continue
                p=paths[key];err=read_prediction(p,dates)-truth;errors[(model,seed)]=err;all_errors[key]=err
                stat,pv=dm(err,pe)
                raw.append(dict(model=model,seed=seed,series=series,year=year,n_days=len(wins),
                  rmse=rmse(err),mae=mae(err),skill=skill(rmse(err),pr),pers_rmse=pr,
                  dm_vs_persistence=stat,p_vs_persistence=pv,significant_05=pv<.05,
                  significant_bonferroni40=pv<.05/40))
        for model in MODELS:
            for other in sorted(archived):
                if other==model:continue
                available=[]
                for seed in SEEDS:
                    if (model,seed) not in errors:continue
                    if other in MODELS and (other,seed) not in errors:continue
                    available.append(seed)
                    a=errors[(model,seed)]
                    b=errors[(other,seed)] if other in MODELS else archived[other]
                    st,pv=dm(a,b);_,oldp=dm(archived[model],archived[other])
                    delta=rmse(a)-rmse(b);old_delta=rmse(archived[model])-rmse(archived[other])
                    current_state=('better' if delta<0 else 'worse') if pv<.05 else 'not_significant'
                    old_state=('better' if old_delta<0 else 'worse') if oldp<.05 else 'not_significant'
                    comparisons.append(dict(model=model,comparator=other,series=series,year=year,seed=seed,
                      n_days=len(wins),rmse_difference=delta,dm_stat=st,dm_p=pv,significant_05=pv<.05,
                      old_seed42_dm_p=oldp,old_seed42_rmse_difference=old_delta,
                      same_sign=np.sign(delta)==np.sign(old_delta),same_significance=(pv<.05)==(oldp<.05),
                      same_conclusion=current_state==old_state,
                      comparator_source='revision_same_seed' if other in MODELS else 'archived_fixed_forecast'))
                coverage.append(dict(model=model,comparator=other,series=series,year=year,
                  available_seeds=';'.join(map(str,sorted(available))),missing_seeds=';'.join(map(str,sorted(set(SEEDS)-set(available)))),
                  n_available=len(available),five_seed_complete=set(available)==set(SEEDS),
                  comparison_design='both T5 models at same seed' if other in MODELS else 'vary T5 seed; comparator fixed'))
    rd=pd.DataFrame(raw);cd=pd.DataFrame(comparisons);fixed=pd.DataFrame(fixed_checks)
    summary=[]
    for (model,series,year),group in rd.groupby(['model','series','year']):
        seeds=set(group.seed)
        row=dict(model=model,series=series,year=year,n_seeds=len(seeds),seeds=';'.join(map(str,sorted(seeds))),
                 expected_seeds=5,complete_5_seeds=seeds==set(SEEDS))
        for field in ('rmse','mae','skill'):
            values=group[field].to_numpy(float)
            row.update({f'{field}_mean':np.mean(values),f'{field}_sd':np.std(values,ddof=1) if len(values)>1 else np.nan,
                        f'{field}_min':np.min(values),f'{field}_max':np.max(values)})
        row['skill_range']=row['skill_max']-row['skill_min'];summary.append(row)
    stability=[]
    for (model,other,series,year),group in cd.groupby(['model','comparator','series','year']):
        seeds=set(group.seed)
        stability.append(dict(model=model,comparator=other,series=series,year=year,n_seeds=len(seeds),
          complete_5_seeds=seeds==set(SEEDS),all_same_conclusion=bool(group.same_conclusion.all()),
          all_same_sign=bool(group.same_sign.all()),changed_seeds=';'.join(map(str,sorted(group.loc[~group.same_conclusion,'seed']))),
          min_p=group.dm_p.min(),max_p=group.dm_p.max(),
          min_rmse_difference=group.rmse_difference.min(),max_rmse_difference=group.rmse_difference.max()))
    sd=pd.DataFrame(stability)
    family_detail=[]
    expected_elia={(model,series,year) for model in MODELS for series in ELIA for year in (2024,2025)}
    for seed in SEEDS:
        subset=rd[(rd.seed==seed)&rd.series.isin(ELIA)]
        observed={(r.model,r.series,r.year) for r in subset.itertuples()}
        if observed!=expected_elia:continue
        vals=[]
        for r in subset.itertuples():
            vals.append(r.p_vs_persistence)
            family_detail.append(dict(seed=seed,model=r.model,series=r.series,year=r.year,p=r.p_vs_persistence,
              kind='current_T5_seed',passes_05=r.p_vs_persistence<.05,passes_bonferroni40=r.p_vs_persistence<.05/40))
        for r in fixed[fixed.series.isin(ELIA)].itertuples():
            vals.append(r.dm_p)
            family_detail.append(dict(seed=seed,model=r.model,series=r.series,year=r.year,p=r.dm_p,
              kind='fixed_archived_forecast',passes_05=r.dm_p<.05,passes_bonferroni40=r.dm_p<.05/40))
        assert len(vals)==40
        vals=np.array(vals)
        family.append(dict(seed=seed,n_tests=40,n_significant_05=int(np.sum(vals<.05)),
          n_significant_bonferroni40=int(np.sum(vals<.05/40)),min_p=float(vals.min()),max_p=float(vals.max())))
    tables={'point_multiseed_raw.csv':rd,'point_multiseed_summary.csv':pd.DataFrame(summary),
      'point_dm_all_seeds.csv':cd,'point_dm_stability.csv':sd,
      'point_dm_unstable.csv':sd[~sd.all_same_conclusion].copy(),
      'point_elia_40_test_family.csv':pd.DataFrame(family)}
    extra={'comparison_coverage.csv':pd.DataFrame(coverage),'fixed_family_recomputed.csv':fixed,
      'family_test_detail.csv':pd.DataFrame(family_detail)}
    return tables,extra,paths,archives,all_errors,excluded


def as_bool(x):
    if isinstance(x,str):
        if x.strip().lower() in ('true','false'):return x.strip().lower()=='true'
        raise ValueError(f'Invalid boolean {x!r}')
    if pd.isna(x):raise ValueError('Missing boolean')
    return bool(x)


def seed_set(x):
    if pd.isna(x) or str(x).strip()=='':return set()
    return {int(float(t)) for t in str(x).split(';')}


def compare_table(name,expected):
    path=OUT/name;keys=TABLE_KEYS[name];issues=[];checks=[]
    if not path.exists():
        return [dict(table=name,issue='missing_table',key='',field='',expected_rows=len(expected))],checks
    actual=read_csv(path)
    if any(k not in actual for k in keys):
        return [dict(table=name,issue='key_columns_absent',key='',field=';'.join(keys))],checks
    if actual.duplicated(keys).any():issues.append(dict(table=name,issue='duplicate_keys',key='',field=''))
    if expected.empty:
        if len(actual):issues.append(dict(table=name,issue='expected_empty_table',key='',field='',actual_rows=len(actual)))
        return issues,checks
    exp=expected.set_index(keys);obs=actual.set_index(keys)
    for key in exp.index.difference(obs.index):issues.append(dict(table=name,issue='missing_row',key=str(key),field=''))
    for key in obs.index.difference(exp.index):issues.append(dict(table=name,issue='unexpected_row',key=str(key),field=''))
    if actual.duplicated(keys).any():return issues,checks
    for key in exp.index.intersection(obs.index):
        for field in exp.columns:
            if field not in obs.columns:
                issues.append(dict(table=name,issue='missing_column',key=str(key),field=field));continue
            a,b=obs.at[key,field],exp.at[key,field]
            if field in ('seeds','changed_seeds'):
                equal=seed_set(a)==seed_set(b);difference=np.nan
            elif isinstance(b,(bool,np.bool_)):
                equal=as_bool(a)==bool(b);difference=np.nan
            elif isinstance(b,(int,float,np.integer,np.floating)):
                equal=bool(np.isclose(float(a),float(b),rtol=1e-10,atol=1e-9,equal_nan=True))
                difference=abs(float(a)-float(b)) if np.isfinite([a,b]).all() else np.nan
            else:equal=str(a)==str(b);difference=np.nan
            checks.append(dict(table=name,key=str(key),field=field,match=equal,abs_diff=difference))
            if not equal:issues.append(dict(table=name,issue='value_mismatch',key=str(key),field=field,actual=a,expected=b))
    return issues,checks


def claim_mapping(tables,archives,errors,family_detail):
    """Map actual manuscript claims to E2 keys, without promoting sign to DM."""
    tex=ROOT/'revision/manuscript/v0_submitted/main.tex'
    lines=read_bytes(tex).decode('utf-8').splitlines()
    cmp=tables['point_dm_all_seeds.csv'];family=tables['point_elia_40_test_family.csv']
    specs=[]
    def add(cid,lo,hi,model,other,series,year,criterion,alpha=None,note=''):
        specs.append(dict(claim_id=cid,source_file=relative(tex),source_line=lo,source_end_line=hi,
          source_excerpt=' '.join(lines[lo-1:hi]),model=model,comparator=other,series=series,year=year,
          claim_criterion=criterion,alpha=alpha,note=note))
    for model in MODELS:
        for series in ELIA:
            for year in (2024,2025):
                add('elia_all_T5_significantly_beat_persistence',667,670,model,'persistence_unclipped',series,year,'significantly_better',.05,
                    'Also maps table 3 dagger on T5 rows 619–620. Raw common.py persistence, not clipped archive.')
        for series in ('wind','wind_total','aemo_wind'):
            for year in (2024,2025):
                add('all_wind_T5_significant_p001',771,774,model,'persistence_unclipped',series,year,'significantly_better',.01)
        for year in (2024,2025):
            add('aemo_T5_table_dagger_and_significant',976 if model=='chronos-small' else 977,
                976 if model=='chronos-small' else 977,model,'persistence_unclipped','aemo_wind',year,'significantly_better',.05,
                'Same substantive claim appears at lines 1007–1008.')
        add('dkasc_T5_table_no_dagger',976 if model=='chronos-small' else 977,
            976 if model=='chronos-small' else 977,model,'persistence_unclipped','dkasc_solar',2025,'not_significant',.05,
            'Absence of dagger is a reported table result, not a claim of equivalence.')
        add('dkasc_T5_positive_skill',1000,1001,model,'persistence_unclipped','dkasc_solar',2025,'numerically_better',
            note='The p<.05 at line1001 belongs to Bolt-base; do not impose it on T5.')
        add('aemo_T5_below_climatology',781,782,model,'climatology','aemo_wind',2025,'numerically_worse',
            note='Text does not assert a pairwise DM threshold; test numerical direction only.')
        for series in ('wind','wind_total'):
            for year in (2024,2025):
                add('original_LSTM_ahead_of_every_T5_on_wind',1056,1060,model,'univarlstm',series,year,'numerically_worse',
                    note='Original single-seed LSTM fixed; E4 LSTM training-seed uncertainty is separate. No pairwise p threshold claimed here.')
    for year in (2024,2025):
        add('T5_base_load_vs_MSTL_not_significant',681,685,'chronos-base','mstl-autoarima','load',year,'not_significant',.05,
            'Original reported p=.49/.77; absence of rejection is not equivalence.')
    def holds(criterion,delta,p,alpha):
        if criterion=='significantly_better':return delta<0 and p<alpha
        if criterion=='not_significant':return p>=alpha
        if criterion=='numerically_better':return delta<0
        if criterion=='numerically_worse':return delta>0
        raise ValueError(criterion)
    rows=[]
    for spec in specs:
        model,other,series,year=spec['model'],spec['comparator'],spec['series'],spec['year']
        ar=archives[(series,year)];_,oldp=dm(ar[model],ar[other]);olddelta=rmse(ar[model])-rmse(ar[other])
        oldholds=holds(spec['claim_criterion'],olddelta,oldp,spec['alpha'])
        group=cmp[(cmp.model==model)&(cmp.comparator==other)&(cmp.series==series)&(cmp.year==year)]
        available=set(group.seed);broken=[];outcomes={}
        for r in group.itertuples():
            good=holds(spec['claim_criterion'],r.rmse_difference,r.dm_p,spec['alpha'])
            outcomes[str(r.seed)]={'claim_holds':bool(good),'rmse_difference':r.rmse_difference,'dm_p':r.dm_p}
            if not good:broken.append(int(r.seed))
        complete=available==set(SEEDS)
        rows.append(spec|dict(archive_seed42_claim_holds=oldholds,archive_seed42_p=oldp,
          archive_seed42_rmse_difference=olddelta,n_available_seeds=len(available),five_seed_complete=complete,
          observed_seed_results=json.dumps(outcomes,sort_keys=True),broken_available_seeds=';'.join(map(str,sorted(broken))),
          all_available_seeds_support_claim=bool(len(available)>0 and not broken),
          five_seed_verdict=('supported_all_5' if not broken else 'not_robust_all_5') if complete else 'incomplete',
          origin_of_failure='pre_existing_archive_mismatch' if not oldholds else 'new_seed_changes_original_claim' if broken else 'none_observed'))
    mapping=pd.DataFrame(rows)
    summaries=[]
    for cid,g in mapping.groupby('claim_id'):
        bad=g[g.broken_available_seeds!='']
        summaries.append(dict(claim_id=cid,n_comparison_keys=len(g),
          source_lines=';'.join(map(str,sorted(set(g.source_line)))),
          all_keys_have_5_seeds=bool(g.five_seed_complete.all()),
          n_keys_archive_claim_already_false=int((~g.archive_seed42_claim_holds).sum()),
          n_keys_with_available_seed_failure=len(bad),
          failed_keys=';'.join(f'{r.model}/{r.comparator}/{r.series}/{r.year}/seeds={r.broken_available_seeds}' for r in bad.itertuples()),
          verdict='incomplete' if not g.five_seed_complete.all() else 'supported_all_5' if len(bad)==0 else 'not_robust_all_5'))
    family_claims=[]
    for r in family.itertuples():
        failed=family_detail[(family_detail.seed==r.seed)&(~family_detail.passes_bonferroni40)]
        family_claims.append(dict(claim_id='elia_40_Bonferroni_count',source_line=670,seed=r.seed,
          original_claimed_count=37,actual_count=r.n_significant_bonferroni40,n_tests=r.n_tests,
          original_claim_holds=r.n_significant_bonferroni40==37,
          original_claimed_exceptions=3,actual_exceptions=len(failed),
          exception_keys=';'.join(f'{x.model}/{x.series}/{x.year}' for x in failed.itertuples()),
          original_claimed_exceptions_only_T5_solar=True,
          exceptions_only_T5_solar=bool(failed.model.isin(MODELS).all() and failed.series.eq('solar').all()),
          non_T5_exception_count=int((~failed.model.isin(MODELS)).sum()),
          min_exception_p=float(failed.p.min()) if len(failed) else np.nan,
          max_exception_p=float(failed.p.max()) if len(failed) else np.nan,
          note='E5 already corrected original seed42 37/40 to 35/40; differences from 37 alone are not new-seed instability.'))
    return {'point_claim_mapping.csv':mapping,'point_claim_summary.csv':pd.DataFrame(summaries),
            'point_family_claim_mapping.csv':pd.DataFrame(family_claims)}


def audit():
    # A caller may import audit() and invoke it again after the next worker job.
    # Each invocation must take a fresh input snapshot, never reuse stale tables.
    INPUT_HASHES.clear()
    SNAPSHOT_BYTES.clear()
    AUDIT.mkdir(parents=True,exist_ok=True)
    read_bytes(BENCH/'common.py')
    tables,extra,paths,archives,errors,excluded=build_expected()
    issues=[];checks=[];observed_counts={}
    for name,expected in tables.items():
        csv_write(expected,'recomputed_'+name)
        new_issues,new_checks=compare_table(name,expected);issues.extend(new_issues);checks.extend(new_checks)
        observed_counts[name]={'expected_from_available_predictions':len(expected),
          'actual_output_rows':len(read_csv(OUT/name)) if (OUT/name).exists() else None}
    for r in extra['fixed_family_recomputed.csv'].itertuples():
        if not r.master_matches:
            issues.append(dict(table='original_master_fixed_DM',issue='value_mismatch',
              key=f'{r.model}/{r.series}/{r.year}',field='dm_p',actual=r.master_dm_p,expected=r.dm_p))
    claims=claim_mapping(tables,archives,errors,extra['family_test_detail.csv'])
    for name,frame in (extra|claims).items():csv_write(frame,name)
    csv_write(pd.DataFrame(checks), 'field_checks.csv')
    csv_write(pd.DataFrame(issues,columns=['table','issue','key','field','actual','expected','actual_rows','expected_rows']), 'issues.csv')
    complete_keys={(m,s,series,y) for m in MODELS for s in SEEDS for series,y in CASES}
    missing=sorted(complete_keys-set(paths))
    csv_write(pd.DataFrame(missing,columns=['model','seed','series','year']),'missing_forecast_cases.csv')
    coverage=extra['comparison_coverage.csv']
    assert len(coverage)==len(coverage.drop_duplicates(['model','comparator','series','year']))
    max_diff=pd.DataFrame(checks).groupby('table').abs_diff.max().fillna(0).to_dict() if checks else {}
    changed=[p for p,h in INPUT_HASHES.items() if not (ROOT/p).exists() or hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
    new_inventory=sorted(relative(p) for p in (OUT/'point_predictions').glob('*.csv') if FILENAME.fullmatch(p.name) and p not in paths.values())
    full=not missing and not excluded and coverage.five_seed_complete.all() and len(tables['point_elia_40_test_family.csv'])==5
    status=('snapshot_changed_retry' if changed else 'output_mismatch' if issues else 'full_E2_verified' if full else 'available_data_verified_incomplete')
    report=dict(status=status,full_experiment_pass=bool(full and not issues and not changed),
      checked_at_utc=pd.Timestamp.now(tz='UTC').isoformat(),expected_prediction_cases=110,
      available_prediction_cases=len(paths),missing_prediction_cases=len(missing),
      expected_comparison_keys=len(coverage),expected_full_DM_rows=len(coverage)*5,
      available_DM_rows=len(tables['point_dm_all_seeds.csv']),
      complete_comparison_keys=int(coverage.five_seed_complete.sum()),
      available_complete_40_test_families=len(tables['point_elia_40_test_family.csv']),
      table_row_counts=observed_counts,checked_fields=len(checks),issues=len(issues),maximum_abs_difference_by_table=max_diff,
      fixed_archive_DM_matches_master=bool(extra['fixed_family_recomputed.csv'].master_matches.all()),
      changed_inputs_during_audit=changed,new_complete_predictions_since_snapshot=new_inventory,
      excluded_unrecognized_prediction_csvs=excluded,input_sha256=INPUT_HASHES,
      limits=['No new inference; seed42 provenance may be archived reuse.',
              'all_same_conclusion means unchanged two-sided DM decision/direction when significant; nonsignificant sign flips are reported separately.',
              'Original numerical superiority claims are checked by sign, not silently upgraded to significance.',
              'Partial seed support is not a five-seed robustness finding.'])
    path=AUDIT/'acceptance.json';tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)
    return report


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    report=audit()
    print(json.dumps({k:v for k,v in report.items() if k!='input_sha256'},ensure_ascii=False,indent=2))
    return 0 if report['full_experiment_pass'] else 2 if report['status']=='available_data_verified_incomplete' else 1


if __name__=='__main__':sys.exit(main())
