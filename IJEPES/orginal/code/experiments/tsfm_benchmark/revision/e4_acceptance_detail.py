"""Independent E4 acceptance, including every TSFM comparison and crossing.

Read-only with respect to training jobs and published tables. Partial snapshots
are supported; --require-complete exits 2 until the full prescribed grid exists.
Only acceptance_* outputs under revision/results/e4 are written. No inference,
training, package installation, or mutation of the frozen runner is performed.
"""
import argparse
import hashlib
import io
import itertools
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
CODE = BENCH.parents[1]
ROOT = CODE.parents[2]
OUT = ROOT/"revision/results"
E4 = OUT/"e4"
OLD = CODE/"data/results_extended"
sys.path.insert(0,str(BENCH))

import numpy as np
import pandas as pd
import torch
from common import daily_windows, load_series, persistence_forecast, rmse, mae, skill, dm_test
from train_univar_lstm import hourly_origin_samples, UnivarLSTM

TASKS = ("wind","wind_total","load","solar")
STARTS = {"3m":"2022-10-01","6m":"2022-07-01","1y":"2022-01-01","2y":"2021-01-01","3y":"2020-01-01"}
MONTHS = {"3m":3,"6m":6,"1y":12,"2y":24,"3y":36}
SEEDS = {42,1,2,3,4}
YEARS = (2024,2025)
MODELS = ("chronos-small","chronos-base","bolt-small","bolt-base","timesfm25")
H = [f"h{i}" for i in range(24)]
KEY = ["series","train_len","seed","year"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(obj,path):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def write_csv(rows,path):
    tmp=path.with_suffix(path.suffix+".tmp")
    pd.DataFrame(rows).to_csv(tmp,index=False)
    tmp.replace(path)


class Checks:
    def __init__(self):
        self.n=0
        self.failures=[]

    def check(self,condition,label):
        self.n+=1
        if not bool(condition):
            self.failures.append(label)

    def same(self,actual,expected,label,atol=1e-9):
        self.check(np.allclose(actual,expected,rtol=1e-10,atol=atol,equal_nan=True),
                   f"{label}: actual={actual}, expected={expected}")


def snapshot():
    names=("lstm_learning_curve.csv","lstm_learning_curve_comparisons.csv",
           "lstm_learning_curve_summary.csv","lstm_learning_curve_crossings.csv")
    # The worker writes the four aggregate CSVs sequentially and atomically.
    # Retry only if file hashes show that this read crossed an active update.
    for attempt in range(3):
        blobs={name:(OUT/name).read_bytes() for name in names}
        hashes={name:hashlib.sha256(blob).hexdigest() for name,blob in blobs.items()}
        if all(digest(OUT/name)==h for name,h in hashes.items()):
            return {name:pd.read_csv(io.BytesIO(blob)) for name,blob in blobs.items()},hashes
        if attempt<2:
            time.sleep(0.1)
    raise RuntimeError("Aggregate tables changed during snapshot read; rerun after the update")


def predictions(path,origins):
    frame=pd.read_csv(path)
    d=pd.to_datetime(frame.origin,utc=True)
    if len(frame)!=len(origins) or d.duplicated().any() or set(d)!=set(origins):
        raise ValueError(f"Forecast date coverage does not match common.daily_windows: {path}")
    frame.index=d
    p=frame.loc[origins,H].to_numpy(dtype=float)
    if not np.isfinite(p).all():
        raise ValueError(f"Nonfinite predictions: {path}")
    return p


def verify_e4(require_complete=False):
    torch.set_num_threads(1)
    tables,source_hashes=snapshot()
    raw=tables["lstm_learning_curve.csv"]
    comp=tables["lstm_learning_curve_comparisons.csv"]
    summary=tables["lstm_learning_curve_summary.csv"]
    crosses=tables["lstm_learning_curve_crossings.csv"]
    v=Checks()
    expected=set(itertools.product(TASKS,STARTS,SEEDS,YEARS))
    seen=set(raw[KEY].itertuples(index=False,name=None))
    v.check(not raw.duplicated(KEY).any(),"No duplicate E4 metric keys")
    v.check(seen<=expected,"Metric keys are a subset of the prescribed grid")
    v.check(not comp.duplicated(KEY+["reference"]).any(),"No duplicate TSFM comparison keys")
    expected_comp={(*k,m) for k in seen for m in MODELS}
    v.check(set(comp[KEY+["reference"]].itertuples(index=False,name=None))==expected_comp,
            "Exactly five TSFM comparison rows for every metric cell")
    v.check(not summary.duplicated(["series","train_len","year"]).any(),"No duplicate summary keys")
    v.check(set(summary[["series","train_len","year"]].itertuples(index=False,name=None))==
            {(k[0],k[1],k[3]) for k in seen},"Summary covers exactly the metric groups")
    v.check(not crosses.duplicated(["series","year"]).any(),"No duplicate crossing keys")
    v.check(set(crosses[["series","year"]].itertuples(index=False,name=None))==
            {(k[0],k[3]) for k in seen},"Crossing table covers exactly the evaluated series-years")
    ri=raw.set_index(KEY)
    ci=comp.set_index(KEY+["reference"])
    si=summary.set_index(["series","train_len","year"])
    xi=crosses.set_index(["series","year"])
    cases={}
    series_data={}
    training={}
    independent=[]
    recomputed_metrics=[]
    jobs=[]
    constructor=UnivarLSTM()
    shapes={k:tuple(a.shape) for k,a in constructor.state_dict().items()}
    v.check(sum(p.numel() for p in constructor.parameters())==202264,"Original constructor parameter count")
    del constructor
    for task,length,seed in sorted({k[:3] for k in seen}):
        job=E4/f"{task}_{length}_seed{seed}"
        done=json.loads((job/"completed.json").read_text(encoding="utf-8"))
        cfg=done["config"]
        for field,value in dict(series=task,train_len=length,seed=seed,train_start=STARTS[length],
            train_end="2022-12-31",validation_year=2023,test_years=[2024,2025],device="cpu",
            hidden=128,layers=2,dropout=0.2,batch_size=256,optimizer="Adam",learning_rate=0.001,
            max_epochs=60,early_stop_patience=6,early_stop_min_delta=1e-5).items():
            v.check(cfg[field]==value,f"{job.name}: config.{field}")
        sources={"e4_learning_curve.py":HERE/"e4_learning_curve.py","common.py":BENCH/"common.py",
                 "train_univar_lstm.py":BENCH/"train_univar_lstm.py",
                 f"elia_{task}_hourly.csv":CODE/f"data/processed/elia_{task}_hourly.csv"}
        v.check(set(cfg["source_sha256"])==set(sources),f"{job.name}: source hash keys")
        for name,path in sources.items():
            v.check(digest(path)==cfg["source_sha256"][name],f"{job.name}: source SHA256 {name}")
        for name,h in done["output_sha256"].items():
            v.check(digest(job/name)==h,f"{job.name}: output SHA256 {name}")
        local_m=pd.read_csv(job/"metrics.csv")
        local_c=pd.read_csv(job/"comparisons.csv")
        v.check(set(local_m.year)==set(YEARS) and len(local_m)==2,f"{job.name}: both yearly metric rows")
        v.check(len(local_c)==10,f"{job.name}: all ten yearly TSFM comparisons")
        if task not in series_data:
            series_data[task]=load_series(task)
        series=series_data[task]
        if (task,length) not in training:
            train_x,train_y=hourly_origin_samples(series,STARTS[length],"2022-12-31")
            training[(task,length)]=(len(train_x),float(train_x.mean()),float(train_x.std()))
            del train_x,train_y
        n_train,mu,sd=training[(task,length)]
        v.check(done["n_train"]==n_train,f"{job.name}: effective training sample count")
        best_model=torch.load(job/"best_model.pt",map_location="cpu",weights_only=False)
        v.check(best_model["config"]==cfg,f"{job.name}: model checkpoint config")
        v.same([best_model["mu"],best_model["sd"]],[mu,sd],f"{job.name}: train-only normalization",atol=0)
        v.check({k:tuple(a.shape) for k,a in best_model["state"].items()}==shapes,f"{job.name}: model tensor shapes")
        v.check(sum(a.numel() for a in best_model["state"].values())==202264,f"{job.name}: checkpoint parameter count")
        v.check(all(torch.isfinite(a).all() for a in best_model["state"].values()),f"{job.name}: finite model weights")
        epochs=pd.read_csv(job/"epochs.csv")
        v.check(1<=len(epochs)<=60 and list(epochs.epoch)==list(range(1,len(epochs)+1)),f"{job.name}: epoch sequence")
        best,patience=np.inf,0
        for e in epochs.itertuples():
            if e.validation_mse<best-1e-5:
                best,patience=e.validation_mse,0
            else:
                patience+=1
            v.same(e.best_validation_mse,best,f"{job.name}: epoch {e.epoch} best validation")
            v.check(e.patience==patience,f"{job.name}: epoch {e.epoch} patience")
            if patience>=6:
                v.check(e.epoch==len(epochs),f"{job.name}: stopped when patience reached six")
        v.check(len(epochs)==60 or patience>=6,f"{job.name}: stopped only at max epochs or patience")
        v.same(done["best_validation_mse"],best,f"{job.name}: completion best validation")
        v.check(done["epochs"]==len(epochs),f"{job.name}: recorded epoch count")
        cp=torch.load(job/"checkpoint.pt",map_location="cpu",weights_only=False)
        v.check(cp["config"]==cfg and cp["next_epoch"]==len(epochs),f"{job.name}: final resume checkpoint")
        v.check(all(torch.equal(a,cp["best_state"][k]) for k,a in best_model["state"].items()),f"{job.name}: evaluated state is the selected best state")
        v.check(all(g["lr"]==0.001 for g in cp["optimizer"]["param_groups"]),f"{job.name}: saved Adam learning rate")
        del cp,best_model
        for year in YEARS:
            key=(task,length,seed,year)
            if key not in seen:
                v.check(False,f"{job.name}: expected both held-out years in aggregate")
                continue
            if (task,year) not in cases:
                wins=list(daily_windows(series,year))
                origins=pd.DatetimeIndex([d for d,_,_ in wins])
                y=np.stack([t for _,_,t in wins])
                pe=np.stack([persistence_forecast(c)-t for _,c,t in wins])
                refs={}
                for model in MODELS:
                    tag="_raw_ctx168" if model=="timesfm25" else "_raw"
                    path=OLD/f"{model}_{task}_{year}{tag}.csv"
                    error=predictions(path,origins)-y
                    refs[model]=(error,rmse(error),skill(rmse(error),rmse(pe)),str(path.relative_to(ROOT)))
                cases[(task,year)]=(wins,origins,y,pe,refs)
            wins,origins,y,pe,refs=cases[(task,year)]
            pred=predictions(job/f"predictions_{year}.csv",origins)
            v.check((pred>=0).all(),f"{job.name}/{year}: non-negativity")
            if task=="solar":
                night=np.stack([(c.reshape(7,24)==0).all(axis=0) for _,c,_ in wins])
                v.check((pred[night]==0).all(),f"{job.name}/{year}: context-only nighttime zeros")
            err=pred-y
            stat,p=dm_test(err,pe)
            r=ri.loc[key]
            metrics=dict(rmse=rmse(err),mae=mae(err),pers_rmse=rmse(pe),skill=skill(rmse(err),rmse(pe)),
                         dm_vs_persistence=stat,dm_p_vs_persistence=p)
            for field,value in metrics.items():
                v.same(r[field],value,f"{job.name}/{year}: metric {field}")
                v.same(local_m.set_index("year").loc[year,field],value,f"{job.name}/{year}: local metric {field}")
            v.check(r.n_days==len(wins) and r.n_train==n_train and r.train_months==MONTHS[length],f"{job.name}/{year}: counts and duration")
            v.check(r.parameter_count==202264 and r.epochs==len(epochs),f"{job.name}/{year}: reported model and epochs")
            recomputed_metrics.append(dict(zip(KEY,key))|metrics)
            best_ref=min(MODELS,key=lambda m:(refs[m][1],m))
            for model,(other,other_rmse,other_skill,source) in refs.items():
                dms,pval=dm_test(err,other)
                actual=dict(lstm_rmse=metrics["rmse"],tsfm_rmse=other_rmse,
                    rmse_difference_lstm_minus_tsfm=metrics["rmse"]-other_rmse,
                    skill_difference_lstm_minus_tsfm=metrics["skill"]-other_skill,
                    dm_stat_lstm_minus_tsfm=dms,dm_p_two_sided=pval)
                c=ci.loc[(*key,model)]
                lc=local_c.set_index(["year","reference"]).loc[(year,model)]
                for field,value in actual.items():
                    v.same(c[field],value,f"{job.name}/{year}/{model}: aggregate {field}")
                    v.same(lc[field],value,f"{job.name}/{year}/{model}: local {field}")
                v.check(bool(c.is_best_tsfm)==(model==best_ref) and bool(lc.is_best_tsfm)==(model==best_ref),f"{job.name}/{year}/{model}: best TSFM flag")
                v.check(c.reference_source==source and lc.reference_source==source,f"{job.name}/{year}/{model}: source path")
                independent.append(dict(zip(KEY,key))|dict(reference=model,is_best_tsfm=model==best_ref)|actual)
        jobs.append(dict(series=task,train_len=length,seed=seed,epochs=len(epochs),n_train=n_train,
                         threads=cfg["threads"],complete_years=2,all_reference_comparisons=10))
    metric_frame=pd.DataFrame(recomputed_metrics)
    comparison_frame=pd.DataFrame(independent)
    recomputed_summary=[]
    for (task,length,year),f in metric_frame.groupby(["series","train_len","year"]):
        best=comparison_frame[(comparison_frame.series==task)&(comparison_frame.train_len==length)&
                              (comparison_frame.year==year)&comparison_frame.is_best_tsfm]
        row=dict(series=task,train_len=length,train_months=MONTHS[length],year=int(year),n_seeds=f.seed.nunique(),
                 rmse_mean=f.rmse.mean(),rmse_sd=f.rmse.std(ddof=1),skill_mean=f.skill.mean(),skill_sd=f.skill.std(ddof=1),
                 skill_min=f.skill.min(),skill_max=f.skill.max(),best_tsfm=best.reference.iloc[0],
                 delta_skill_mean=best.skill_difference_lstm_minus_tsfm.mean(),
                 delta_skill_min=best.skill_difference_lstm_minus_tsfm.min(),
                 n_lstm_better=int((best.skill_difference_lstm_minus_tsfm>0).sum()),
                 n_dm_significant_better=int(((best.dm_stat_lstm_minus_tsfm<0)&(best.dm_p_two_sided<0.05)).sum()),
                 five_seed_complete=set(f.seed)==SEEDS)
        stored=si.loc[(task,length,year)]
        for field,value in row.items():
            if field in ("series","train_len","year"):
                continue
            if field in ("best_tsfm","five_seed_complete"):
                v.check(stored[field]==value,f"summary {task}/{length}/{year}: {field}")
            else:
                v.same(stored[field],value,f"summary {task}/{length}/{year}: {field}")
        recomputed_summary.append(row)
    sf=pd.DataFrame(recomputed_summary)
    recomputed_crosses=[]
    for (task,year),g in sf.groupby(["series","year"]):
        complete=g[g.five_seed_complete].sort_values("train_months")
        positive=complete[complete.delta_skill_mean>0]
        three=complete[complete.train_len=="3y"]
        row=dict(series=task,year=int(year),crossing_train_len=(positive.iloc[0].train_len if len(positive)
                   else ("not_observed" if len(complete)==5 else "pending")),
                 crossing_months=int(positive.iloc[0].train_months) if len(positive) else np.nan,
                 n_complete_lengths=len(complete),all_five_lengths_complete=len(complete)==5,
                 crossing_status="complete_grid" if len(complete)==5 else "provisional_completed_lengths_only",
                 three_year_five_seed_complete=bool(len(three)),
                 three_year_all_seeds_better=bool(three.iloc[0].n_lstm_better==5) if len(three) else np.nan,
                 three_year_all_seeds_dm_significant=bool(three.iloc[0].n_dm_significant_better==5) if len(three) else np.nan)
        stored=xi.loc[(task,year)]
        for field,value in row.items():
            if field in ("series","year"):
                continue
            if isinstance(value,str):
                v.check(stored[field]==value,f"crossing {task}/{year}: {field}")
            else:
                v.same(stored[field],value,f"crossing {task}/{year}: {field}")
        recomputed_crosses.append(row)
    for rows,name in ((jobs,"jobs"),(recomputed_metrics,"metrics"),(independent,"comparisons"),
                      (recomputed_summary,"summary"),(recomputed_crosses,"crossings")):
        write_csv(rows,E4/f"acceptance_{name}.csv")
    complete=seen==expected
    result=dict(status="failed" if v.failures else ("passed_complete" if complete else "passed_partial"),
                checked_at_utc=pd.Timestamp.now(tz="UTC").isoformat(),checks=v.n,failures=v.failures,
                snapshot_cells=len(seen),expected_cells=200,completed_jobs_in_snapshot=len(jobs),
                reference_comparisons_recomputed=len(independent),summary_groups_recomputed=len(recomputed_summary),
                five_seed_groups_recomputed=int(sf.five_seed_complete.sum()),
                full_grid_complete=complete,require_complete=require_complete,aggregate_source_sha256=source_hashes,
                aggregates_advanced_during_check=any(digest(OUT/n)!=h for n,h in source_hashes.items()),
                protocol="Imported original common.py metrics/HLN-DM and hourly_origin_samples; all per-reference comparisons independently recalculated from forecasts; no new training or inference.",
                limitations=["This is a point-in-time immutable table snapshot; new jobs completed during the check are checked on the next invocation.",
                             "Test-year best TSFM is a descriptive comparator; no multiplicity correction added.",
                             "A positive result at the shortest three-month duration is not an estimated exact threshold below three months."])
    write_json(result,E4/"acceptance_detail.json")
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--require-complete",action="store_true")
    args=ap.parse_args()
    result=verify_e4(args.require_complete)
    print(json.dumps(result,indent=2,ensure_ascii=False),flush=True)
    if result["failures"]:
        return 1
    return 2 if args.require_complete and not result["full_grid_complete"] else 0


if __name__=="__main__":
    raise SystemExit(main())
