"""Freeze the original T13-2 windows and a predeclared 30-window determinism sample."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

BENCH = Path(__file__).resolve().parents[2]
ROOT = BENCH.parents[4]
OUT = ROOT / 'revision/results/p2/full'
sys.path.insert(0, str(BENCH))
from common import PROCESSED, daily_windows, load_series, persistence_forecast
from run_gefcom_tsfm import GEF, ZONES, DECILES, load_track_zone, baseline_quantiles


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    folder = OUT/'input'
    folder.mkdir(parents=True, exist_ok=True)
    destination=folder/'manifest.json'
    if destination.exists():
        old=json.loads(destination.read_text(encoding='utf-8'))
        for job in old['jobs']: assert digest(ROOT/job['npz']) == job['sha256'], job['id']
        for path,sha in old['source_sha256'].items(): assert digest(ROOT/path) == sha,path
        assert digest(OUT/'determinism/input.npz') == old['determinism_input_sha256']
        print('Frozen inputs already exist and hashes match; preserved without rewriting.')
        return
    sources={}; jobs=[]; cache={}
    for script in ('common.py','run_chronos_elia.py','run_gefcom_tsfm.py'):
        p=BENCH/script;sources[p.relative_to(ROOT).as_posix()]=digest(p)
    sources[(GEF/'gefcom_meta.json').relative_to(ROOT).as_posix()]=digest(GEF/'gefcom_meta.json')

    def save(domain,series,year,zone,contexts,targets,origins,indices,extra):
        jobid=f'point__{series}__{year}' if domain=='point' else f'gefcom__{series}__zone{zone}'
        ids=np.asarray([f'{jobid}__{i:04d}' for i in range(len(contexts))])
        arrays=dict(contexts=np.stack(contexts),targets=np.stack(targets),origins=np.asarray(origins),
                    window_ids=ids,source_indices=np.asarray(indices,dtype=np.int64),**extra)
        assert arrays['contexts'].shape==(len(contexts),168) and arrays['targets'].shape==(len(contexts),24)
        assert np.isfinite(arrays['contexts']).all() and np.isfinite(arrays['targets']).all()
        path=folder/f'{jobid}.npz';np.savez_compressed(path,**arrays)
        job=dict(id=jobid,domain=domain,series=series,year=year,zone=zone,
                 npz=path.relative_to(ROOT).as_posix(),sha256=digest(path),n_windows=len(contexts))
        jobs.append(job);cache[jobid]=arrays

    for series in ('solar','wind','wind_total','load','aemo_wind','dkasc_solar'):
        p=PROCESSED/f'elia_{series}_hourly.csv'
        if not p.exists():p=PROCESSED/f'{series}_hourly.csv'
        sources[p.relative_to(ROOT).as_posix()]=digest(p)
        s=load_series(series)
        for year in ((2025,) if series=='dkasc_solar' else (2024,2025)):
            wins=list(daily_windows(s,year,168))
            save('point',series,year,0,[w[1] for w in wins],[w[2] for w in wins],
                 [w[0].isoformat() for w in wins],[-1]*len(wins),
                 {'persistence':np.stack([persistence_forecast(w[1]) for w in wins])})
    for track,zones in ZONES.items():
        for zone in zones:
            p=GEF/f'{track}_zone{zone}.csv';sources[p.relative_to(ROOT).as_posix()]=digest(p)
            values,start,days=load_track_zone(track,zone)
            ctxs=[];targets=[];indices=[];base=[]
            for k in range(days):
                t=start+24*k;ctx=values[t-168:t];target=values[t:t+24]
                if np.isnan(ctx).any() or np.isnan(target).any():continue
                ctxs.append(ctx);targets.append(target);indices.append(t)
                base.append(baseline_quantiles(values,t,DECILES))
            assert np.isfinite(np.stack(base)).all()
            save('gefcom',track,0,zone,ctxs,targets,[str(t) for t in indices],indices,
                 {'baseline_deciles':np.stack(base)})
    assert sum(j['n_windows'] for j in jobs if j['domain']=='point')==4016
    assert sum(j['n_windows'] for j in jobs if j['domain']=='gefcom')==440
    # One midpoint from every job (11 point + 15 GEFCom), plus the last eligible
    # 2025 Elia window of each of the four series. Selection is outcome-independent.
    selected=[(j,j['n_windows']//2) for j in jobs]
    selected += [(j,j['n_windows']-1) for j in jobs if j['domain']=='point' and j['year']==2025 and j['series'] in ('solar','wind','wind_total','load')]
    assert len(selected)==30 and len({(j['id'],i) for j,i in selected})==30
    ddir=OUT/'determinism';ddir.mkdir(exist_ok=True)
    selected_rows=[dict(selection_order=k,job_id=j['id'],window_index=i,domain=j['domain'],series=j['series'],year=j['year'],zone=j['zone'],window_id=str(cache[j['id']]['window_ids'][i]),origin=str(cache[j['id']]['origins'][i])) for k,(j,i) in enumerate(selected)]
    np.savez_compressed(ddir/'input.npz',contexts=np.stack([cache[j['id']]['contexts'][i] for j,i in selected]),
                        targets=np.stack([cache[j['id']]['targets'][i] for j,i in selected]),
                        **{key:np.asarray([row[key] for row in selected_rows]) for key in ('job_id','window_index','domain','series','year','zone','window_id','origin')})
    with (ddir/'windows.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(selected_rows[0]));w.writeheader();w.writerows(selected_rows)
    protocol=dict(context=168,horizon=24,univariate=True,covariates=False,finetuning=False,
                  batch_size=1,point_samples=20,probability_samples=500,quantiles=list(DECILES),
                  moirai_seeds=[42,1,2,3,4],determinism_seeds=[42,1],point_seed_scope='series/year',
                  gefcom_seed_scope='track; continuous across zones',seed_reset='after model initialization',
                  point_postprocess='nonnegative, then solar hours zero on all seven context days',
                  probability_postprocess='original nonnegative rule for every track; solar nighttime mask',
                  persistence='unchanged common.persistence_forecast (unclipped); archived alias differences remain separately identified')
    result=dict(schema_version=1,created_at=datetime.now(timezone.utc).isoformat(),jobs=jobs,protocol=protocol,
                point_windows=4016,gefcom_windows=440,source_sha256=sources,
                manuscript_sha256=digest(ROOT/'revision/manuscript/main.tex'),
                determinism_selection='Midpoint of all 26 original jobs + last 2025 window for four Elia series; 15 point + 15 GEFCom.',
                determinism_input_sha256=digest(ddir/'input.npz'))
    destination.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    with (folder/'jobs.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(jobs[0]));w.writeheader();w.writerows(jobs)
    print(json.dumps({k:result[k] for k in ('point_windows','gefcom_windows','manuscript_sha256','determinism_input_sha256')},indent=2))


if __name__=='__main__':main()
