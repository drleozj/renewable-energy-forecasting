"""E1/E2/Bolt verification. One-window checkpoints preserve the RNG stream.

No model batching or sample-count changes: original inference ordering is retained.
Completed zones restore RNG before continuing the next zone in the same track.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import shutil
import time
from t01_support import *

SEEDS = (42,1,2,3,4)
MODELS = ("chronos-small","chronos-base")
TASKS = ("wind","load","solar","wind_total","aemo_wind","dkasc_solar")


def guard_protocol():
    inputs=[BENCH/"common.py",BENCH/"run_chronos_elia.py",BENCH/"run_gefcom_tsfm.py"]
    inputs+=list((CODE/"data/processed").glob("*.csv"))+list((CODE/"data/processed/gefcom").glob("*"))
    config=dict(protocol_version=1,device="cpu",dtype="float32",threads=THREADS,
                point_samples=20,probability_samples=500,context=168,horizon=24,
                versions={p:importlib.metadata.version(p) for p in ("torch","chronos-forecasting","transformers","numpy","pandas")},
                checkpoint_revisions={m:snapshot(m).name for m in MODEL_IDS},
                inputs={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs if p.is_file()})
    p=OUT/"inference_protocol.json"
    if p.exists():
        if json.loads(p.read_text(encoding="utf-8"))!=config:
            raise RuntimeError("Inference input/config changed; preserve existing run and resolve provenance before resume")
    else:
        p.write_text(json.dumps(config,indent=2),encoding="utf-8")


def progress(phase, **kw):
    row = dict(phase=phase, utc=pd.Timestamp.now(tz="UTC").isoformat(), **kw)
    (OUT/os.environ.get("T01_PROGRESS_NAME","inference_status.json")).write_text(json.dumps(row,indent=2),encoding="utf-8")
    print(json.dumps(row),flush=True)


def gef_zone(model, seed, track, zone, tfm):
    path = OUT/"gefcom_quantiles"/f"{model}_seed{seed}_{track}_zone{zone}.npz"
    wins = list(gef_windows(track, zone))
    levels = Q99 if model.startswith("chronos") else DECILES
    start, qs = 0, []
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            assert np.array_equal(z["levels"], levels)
            assert int(z["seed"]) == seed
            assert str(z["checkpoint"])==str(snapshot(model))
            qs = list(z["quantiles"])
            start = len(qs)
            assert np.array_equal(z["window_index"], np.array([w[0] for w in wins[:start]]))
            assert np.array_equal(z["targets"],np.stack([w[3] for w in wins[:start]]))
            torch.set_rng_state(torch.from_numpy(z["torch_rng"].copy()))
    for i in range(start,len(wins)):
        k,t,ctx,y,base = wins[i]
        tick = time.perf_counter()
        qp = postprocess(tfm.quantiles(ctx,levels),ctx,track)
        if not np.isfinite(qp).all():
            raise ValueError(f"Nonfinite quantiles {path} window {k}")
        qs.append(qp)
        atomic_npz(path, quantiles=np.stack(qs),levels=levels,
                   targets=np.stack([w[3] for w in wins[:i+1]]),
                   baseline_dec=np.stack([w[4] for w in wins[:i+1]]),
                   window_index=np.array([w[0] for w in wins[:i+1]]),
                   start_index=np.array([w[1] for w in wins[:i+1]]),
                   seed=np.array(seed),torch_rng=torch.get_rng_state().numpy(),
                   complete=np.array(i+1==len(wins)),checkpoint=np.array(str(snapshot(model))))
        progress("E1" if model.startswith("chronos") else "E2b_Bolt",model=model,seed=seed,
                 track=track,zone=zone,completed=i+1,total=len(wins),seconds=time.perf_counter()-tick)


def gef_track(model,seed,track):
    paths = [OUT/"gefcom_quantiles"/f"{model}_seed{seed}_{track}_zone{z}.npz" for z in ZONES[track]]
    if all(p.exists() and bool(np.load(p)["complete"]) for p in paths):
        return
    seed_all(seed) # As in original run(): seed precedes checkpoint construction.
    pipe = load_pipe(model)
    tfm = quantile_wrapper(model,pipe)
    for zone in ZONES[track]:
        gef_zone(model,seed,track,zone,tfm)
    del tfm,pipe
    gc.collect()


def point_run(model,seed,task,year):
    stem = f"{model}_seed{seed}_{task}_{year}_raw"
    path = OUT/"point_predictions"/f"{stem}.csv"
    ckpt = path.with_suffix(".npz")
    wins = list(daily_windows(load_series(task),year))
    if path.exists():
        frame = pd.read_csv(path)
        assert len(frame)==len(wins) and not frame.origin.duplicated().any()
        return
    if seed==42:
        # T01 reuses the archived point-prediction seed. Fresh first-three-window
        # checks reproduced exactly after restoring the CSV's float32 values.
        source=CODE/"data/results_extended"/f"{model}_{task}_{year}_raw.csv"
        path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,path)
        path.with_suffix(".provenance.json").write_text(json.dumps(dict(
            source=str(source.relative_to(ROOT)),kind="archived_seed42_reused_not_rerun",
            reason="T01 E2 specifies seeds 1-4, with seed42 already archived"),indent=2),encoding="utf-8")
        progress("E2_archive_reuse",model=model,seed=seed,series=task,year=year,completed=len(wins),total=len(wins))
        return
    seed_all(seed)
    pipe = load_pipe(model)
    preds=[]
    if ckpt.exists():
        with np.load(ckpt,allow_pickle=False) as z:
            preds=list(z["predictions"])
            assert np.array_equal(z["origins"], np.array([w[0].isoformat() for w in wins[:len(preds)]]))
            torch.set_rng_state(torch.from_numpy(z["torch_rng"].copy()))
    for i in range(len(preds),len(wins)):
        d,ctx,tgt=wins[i]
        pred=postprocess(predict_median(pipe,model,ctx),ctx,task)
        assert np.isfinite(pred).all()
        preds.append(pred)
        atomic_npz(ckpt,predictions=np.stack(preds),torch_rng=torch.get_rng_state().numpy(),
                   origins=np.array([w[0].isoformat() for w in wins[:i+1]]),seed=np.array(seed))
        if (i+1)%20==0 or i+1==len(wins):
            progress("E2",model=model,seed=seed,series=task,year=year,completed=i+1,total=len(wins))
    atomic_csv(point_rows(wins,preds),path)
    del pipe
    gc.collect()


def validation():
    """Independent seed reset + model reload, compare full arrays for Bolt."""
    wins=list(daily_windows(load_series("wind"),2024))[:30]
    rows=[]
    for model in ("bolt-small","bolt-base"):
        arrays=[]
        for seed in (42,1):
            seed_all(seed)
            pipe=load_pipe(model)
            arr=np.stack([predict_median(pipe,model,c) for _,c,_ in wins])
            arrays.append(arr)
            atomic_npz(OUT/"determinism"/f"{model}_seed{seed}.npz",predictions=arr,
                       origins=np.array([w[0].isoformat() for w in wins]))
            del pipe
            gc.collect()
        rows.append(dict(model=model,series="wind",year=2024,n_windows=30,seeds="42;1",
                         array_equal=np.array_equal(*arrays),max_abs_diff=float(np.max(np.abs(arrays[0]-arrays[1])))))
        atomic_csv(pd.DataFrame(rows),OUT/"bolt_determinism.csv")
        progress("Bolt_determinism",**rows[-1])
    # For T5, fresh seed-42 first 3 windows compared to archived same origins.
    reproduction=[]
    for model in MODELS:
        seed_all(42)
        pipe=load_pipe(model)
        pred=np.stack([postprocess(predict_median(pipe,model,c),c,"wind") for _,c,_ in wins[:3]])
        old=pd.read_csv(CODE/"data/results_extended"/f"{model}_wind_2024_raw.csv").iloc[:3]
        expected=old[[f"h{i}" for i in range(24)]].to_numpy(float)
        reproduction.append(dict(model=model,series="wind",year=2024,n_windows=3,
                                  array_equal=np.array_equal(pred,expected),
                                  array_equal_float32=np.array_equal(pred.astype(np.float32),expected.astype(np.float32)),
                                  max_abs_diff=float(np.max(np.abs(pred-expected))),
                                  rmse_between_predictions=rmse(pred-expected)))
        atomic_npz(OUT/"determinism"/f"{model}_seed42_archive_check.npz",new=pred,archived=expected)
        del pipe
        gc.collect()
    atomic_csv(pd.DataFrame(reproduction),OUT/"t5_seed42_point_reproduction_pilot.csv")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("phase",choices=["validation","bolt","gefcom","point","queue"])
    ap.add_argument("--model",choices=MODELS)
    ap.add_argument("--seed",type=int)
    ap.add_argument("--tasks",nargs="+",choices=TASKS,help="Optional exact series subset for point forecasting")
    ap.add_argument("--years",nargs="+",type=int,choices=(2024,2025),default=[2024,2025])
    args=ap.parse_args()
    from t01_runtime_lock import acquire_lock
    lock_path=OUT/f"inference_{args.phase}_{args.model or 'all'}_{args.seed if args.seed is not None else 'all'}.lock"
    # The supplementary point worker and primary queue may meet at a seed.
    # Serialize that exact model/seed, then reuse its finished series cells.
    run_lock=acquire_lock(lock_path,wait=args.phase=="point")
    guard_protocol()
    models=(args.model,) if args.model else MODELS
    seeds=(args.seed,) if args.seed is not None else SEEDS
    if args.phase in ("validation","queue"):
        validation()
    if args.phase in ("bolt","queue"):
        for model in ("bolt-small","bolt-base"):
            for track in ZONES:
                gef_track(model,42,track)
    if args.phase in ("gefcom","queue"):
        for seed in seeds:
            for model in models:
                for track in ZONES:
                    gef_track(model,seed,track)
    if args.phase in ("point","queue"):
        estimate=json.loads((OUT/"cpu_estimate.json").read_text())
        tasks=TASKS[:3] if estimate["E2_downgrade"] else TASKS
        if args.tasks:
            tasks=tuple(t for t in tasks if t in args.tasks)
        # Reuse archived seed42; infer the four new seeds in this environment.
        for task in tasks:
            for year in ((2025,) if task=="dkasc_solar" else (2024,2025)):
                if year not in args.years: continue
                for model in models:
                    for seed in seeds:
                        point_run(model,seed,task,year)
    progress("complete",requested=args.phase)


if __name__ == "__main__":
    main()
