"""Rebuild E1/E2 tables exclusively from complete revision forecast artifacts."""
import json
import re
from t01_support import *
from e3_contamination import files_for, safe_dm
from fix_gefcom_baselines import baseline_for

H = [f"h{i}" for i in range(24)]
SEEDS = (42,1,2,3,4)
MODELS = ("chronos-small","chronos-base")


def summarize(frame, keys, metrics):
    rows=[]
    for values,g in frame.groupby(keys):
        if not isinstance(values,tuple): values=(values,)
        row=dict(zip(keys,values))
        row.update(n_seeds=g.seed.nunique(),seeds=";".join(map(str,sorted(g.seed.unique()))),
                   expected_seeds=5,complete_5_seeds=set(g.seed)==set(SEEDS))
        for metric in metrics:
            for stat in ("mean","std","min","max"):
                row[f"{metric}_{'sd' if stat=='std' else stat}"]=getattr(g[metric],stat)()
        if "skill" in metrics:
            row["skill_range"]=g.skill.max()-g.skill.min()
        if "pinball_skill" in metrics:
            row["n_negative_skill_seeds"]=int((g.pinball_skill<0).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_gefcom():
    rows=[]
    for p in sorted((OUT/"gefcom_quantiles").glob("chronos*.npz")):
        match=re.fullmatch(r"(.+)_seed(\d+)_(\w+)_zone(\d+)",p.stem)
        model,seed,track,zone=match.groups()
        with np.load(p,allow_pickle=False) as z:
            if not bool(z["complete"]): continue
            di=[np.abs(z["levels"]-q).argmin() for q in DECILES]
            pb=pinball(z["targets"],z["quantiles"][:,di,:],DECILES)
            base=pinball(z["targets"],z["baseline_dec"],DECILES)
            assert np.isfinite([pb,base]).all() and base>0
            rows.append(dict(model=model,seed=int(seed),track=track,zone=int(zone),n_days=len(z["targets"]),
                             pinball_dec=pb,pinball_dec_baseline=base,pinball_skill=1-pb/base,
                             pinball_99=pinball(z["targets"],z["quantiles"],Q99),source=str(p.relative_to(ROOT))))
    cols=["model","seed","track","zone","n_days","pinball_dec","pinball_dec_baseline","pinball_skill","pinball_99","source"]
    raw=pd.DataFrame(rows,columns=cols)
    atomic_csv(raw,OUT/"gefcom_multiseed_raw.csv")
    tracks=[]
    for (model,seed,track),g in raw.groupby(["model","seed","track"]):
        if set(g.zone)!=set(ZONES[track]): continue
        tracks.append(dict(model=model,seed=seed,track=track,n_zones=len(g),
                           **g[["pinball_dec","pinball_skill","pinball_99"]].mean().to_dict()))
    tr=pd.DataFrame(tracks)
    if len(tr):
        atomic_csv(tr,OUT/"gefcom_multiseed_track_seed.csv")
        atomic_csv(summarize(tr,["model","track"],["pinball_dec","pinball_skill","pinball_99"]),OUT/"gefcom_multiseed_summary.csv")
    checks=[]
    master=pd.read_csv(CODE/"data/results_extended/master_probabilistic.csv")
    for model in MODELS:
        archived=pd.read_csv(CODE/"data/results_extended"/f"gefcom_{model}.csv")
        for _,r in raw[(raw.model==model)&(raw.seed==42)].iterrows():
            a=archived[(archived.track==r.track)&(archived.zone==r.zone)].iloc[0]
            m=master[(master.src==f"gefcom_{model}")&(master.track==r.track)&(master.zone==r.zone)].iloc[0]
            baseline,_=baseline_for(r.track,int(r.zone))
            for field in ("pinball_dec","pinball_99","pinball_skill","pinball_dec_baseline"):
                new=float(r[field]); old=float(a[field]); master_old=float(m[field])
                corrected=baseline if field=="pinball_dec_baseline" else (1-float(a.pinball_dec)/baseline if field=="pinball_skill" else old)
                checks.append(dict(model=model,track=r.track,zone=r.zone,metric=field,
                                   revision_value=new,archive_value=old,archive_master_value=master_old,
                                   recomputed_archive_reference=corrected,
                                   reference_rule="original_model_pinball_with_recomputed_complete_baseline" if field in ("pinball_skill","pinball_dec_baseline") else "original_model_pinball",
                                   archive_abs_diff=abs(new-old),reference_abs_diff=abs(new-corrected),
                                   archive_missing=bool(pd.isna(old)),
                                   archive_direct_comparison="not_comparable_missing" if pd.isna(old) else "available",
                                   within_1e_6=bool(np.isclose(new,corrected,rtol=1e-6,atol=1e-8))))
    if checks: atomic_csv(pd.DataFrame(checks),OUT/"gefcom_seed42_reproduction.csv")


def read_prediction(p,dates):
    f=pd.read_csv(p)
    f["origin"]=pd.to_datetime(f.origin,utc=True)
    assert not f.origin.duplicated().any()
    assert set(f.origin)==set(dates), f"Incomplete/mismatched date set: {p}"
    v=f.set_index("origin").loc[dates,H].to_numpy(float)
    assert np.isfinite(v).all()
    return v


def aggregate_point():
    rows=[]; comparisons=[]; reproduction=[]
    for task in ("wind","load","solar","wind_total","aemo_wind","dkasc_solar"):
        for year in ((2025,) if task=="dkasc_solar" else (2024,2025)):
            paths=[]
            for p in (OUT/"point_predictions").glob("*_raw.csv"):
                parsed=re.fullmatch(r"(.+)_seed(\d+)_(.+)_(\d+)_raw",p.stem)
                if parsed and parsed.group(3)==task and int(parsed.group(4))==year:
                    paths.append(p)
            if not paths: continue
            wins=list(daily_windows(load_series(task),year)); dates=pd.DatetimeIndex([w[0] for w in wins])
            Y=np.stack([w[2] for w in wins]); PE=np.stack([persistence_forecast(w[1])-w[2] for w in wins])
            pr=rmse(PE)
            archive={m:read_prediction(p,dates)-Y for m,p in files_for(task,year).items()}
            archive["persistence_unclipped"]=PE
            errors={}
            for p in paths:
                m=re.fullmatch(r"(.+)_seed(\d+)_(.+)_(\d+)_raw",p.stem)
                model,seed,parsed_task,parsed_year=m.groups(); seed=int(seed)
                assert parsed_task==task and int(parsed_year)==year
                E=read_prediction(p,dates)-Y
                errors[(model,seed)]=E
                stat,pval=safe_dm(E,PE)
                rows.append(dict(model=model,seed=seed,series=task,year=year,n_days=len(wins),
                                 rmse=rmse(E),mae=mae(E),skill=skill(rmse(E),pr),pers_rmse=pr,
                                 dm_vs_persistence=stat,p_vs_persistence=pval,
                                 significant_05=pval<.05,significant_bonferroni40=pval<.05/40,
                                 source=str(p.relative_to(ROOT))))
                if seed==42 and model in archive:
                    old=archive[model]
                    reproduction.append(dict(model=model,series=task,year=year,n_days=len(wins),
                                             comparison_status="archived_seed42_reused_not_independent_reproduction" if p.with_suffix(".provenance.json").exists() else "fresh_seed42_vs_archive",
                                             max_abs_prediction_diff=float(np.max(np.abs(E-old))),
                                             array_equal_float32=np.array_equal((E+Y).astype(np.float32),(old+Y).astype(np.float32)),
                                             skill_old=skill(rmse(old),pr),skill_new=skill(rmse(E),pr),
                                             skill_difference=skill(rmse(E),pr)-skill(rmse(old),pr)))
            for (model,seed),E in errors.items():
                for other,archived in archive.items():
                    if other==model: continue
                    if other in MODELS:
                        if (other,seed) not in errors: continue
                        comparator=errors[(other,seed)]
                        comparator_source="revision_same_seed"
                    else:
                        comparator=archived; comparator_source="archived_fixed_forecast"
                    stat,pval=safe_dm(E,comparator)
                    oldstat,oldp=safe_dm(archive[model],archived)
                    delta=rmse(E)-rmse(comparator); olddelta=rmse(archive[model])-rmse(archived)
                    comparisons.append(dict(model=model,comparator=other,series=task,year=year,seed=seed,
                                            n_days=len(wins),rmse_difference=delta,dm_stat=stat,dm_p=pval,
                                            significant_05=pval<.05,old_seed42_dm_p=oldp,
                                            old_seed42_rmse_difference=olddelta,
                                            same_sign=np.sign(delta)==np.sign(olddelta),
                                            same_significance=(pval<.05)==(oldp<.05),
                                            same_conclusion=(pval<.05)==(oldp<.05) and (pval>=.05 or np.sign(delta)==np.sign(olddelta)),
                                            comparator_source=comparator_source))
    if not rows: return
    raw=pd.DataFrame(rows)
    atomic_csv(raw,OUT/"point_multiseed_raw.csv")
    atomic_csv(summarize(raw,["model","series","year"],["rmse","mae","skill"]),OUT/"point_multiseed_summary.csv")
    atomic_csv(pd.DataFrame(reproduction),OUT/"point_seed42_reproduction.csv")
    cmp=pd.DataFrame(comparisons)
    atomic_csv(cmp,OUT/"point_dm_all_seeds.csv")
    if len(cmp):
        stability=[]
        for vals,g in cmp.groupby(["model","comparator","series","year"]):
            stability.append(dict(zip(["model","comparator","series","year"],vals),
                                  n_seeds=g.seed.nunique(),complete_5_seeds=set(g.seed)==set(SEEDS),
                                  all_same_conclusion=bool(g.same_conclusion.all()),
                                  all_same_sign=bool(g.same_sign.all()),
                                  changed_seeds=";".join(map(str,g.loc[~g.same_conclusion,"seed"])),
                                  min_p=g.dm_p.min(),max_p=g.dm_p.max(),
                                  min_rmse_difference=g.rmse_difference.min(),max_rmse_difference=g.rmse_difference.max()))
        st=pd.DataFrame(stability)
        atomic_csv(st,OUT/"point_dm_stability.csv")
        atomic_csv(st[~st.all_same_conclusion],OUT/"point_dm_unstable.csv")
    # Manuscript's 40 Elia persistence tests: explicitly Bonferroni, not FDR.
    family=[]
    for seed in SEEDS:
        g=raw[(raw.seed==seed)&(raw.series.isin(("solar","wind","wind_total","load")))]
        if len(g)!=16: continue
        master=pd.read_csv(CODE/"data/results_extended/master_deterministic.csv")
        fixed=master[(master.model.isin(("bolt-small","bolt-base","timesfm25")))&
                     (master.task.isin(("solar","wind","wind_total","load")))&
                     (master.variant=="raw")&(master.ctx==168)]
        assert len(fixed)==24
        allp=np.r_[g.p_vs_persistence.to_numpy(),fixed.dm_p.to_numpy()]
        family.append(dict(seed=seed,n_tests=40,n_significant_05=int((allp<.05).sum()),
                           n_significant_bonferroni40=int((allp<.05/40).sum()),
                           min_p=float(allp.min()),max_p=float(allp.max())))
    if family: atomic_csv(pd.DataFrame(family),OUT/"point_elia_40_test_family.csv")


if __name__=="__main__":
    aggregate_gefcom()
    aggregate_point()
    print("Aggregated complete artifacts; partial seed counts are explicitly marked.",flush=True)
