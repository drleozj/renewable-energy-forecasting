"""T01 E4: CPU LSTM learning curves with epoch-level resumability.

No original file is modified. Model, hourly sample generation, windows, and
metrics are imported from the submitted benchmark. Training retains its Adam,
batch size, early-stopping rule, normalization and inference postprocessing.
Run with the task's energy-data Python and -B. --pilot is NOT a paper result.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
CODE = BENCH.parents[1]
ROOT = CODE.parents[2]
OUT = ROOT / "revision/results"
E4 = OUT / "e4"
sys.path.insert(0, str(BENCH))

import numpy as np
import pandas as pd
import torch
from common import (daily_windows, load_series, persistence_forecast, rmse,
                    mae, skill, dm_test)
from train_univar_lstm import UnivarLSTM, hourly_origin_samples

STARTS = {"3m": "2022-10-01", "6m": "2022-07-01", "1y": "2022-01-01",
          "2y": "2021-01-01", "3y": "2020-01-01"}
MONTHS = {"3m": 3, "6m": 6, "1y": 12, "2y": 24, "3y": 36}
TASKS = ("wind", "wind_total", "load", "solar")
SEEDS = (42, 1, 2, 3, 4)
MODELS = ("chronos-small", "chronos-base", "bolt-small", "bolt-base", "timesfm25")
HS = [f"h{i}" for i in range(24)]
OLD = CODE / "data/results_extended"


def atomic_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def atomic_csv(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def atomic_torch(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def config(task, train_len, seed, threads):
    return dict(protocol_version=1, series=task, train_len=train_len, seed=seed,
                train_start=STARTS[train_len], train_end="2022-12-31",
                validation_year=2023, test_years=[2024, 2025], device="cpu",
                hidden=128, layers=2, dropout=0.2, batch_size=256,
                optimizer="Adam", learning_rate=0.001, max_epochs=60,
                early_stop_patience=6, early_stop_min_delta=1e-5, threads=threads,
                versions={p: importlib.metadata.version(p) for p in ("torch", "numpy", "pandas")},
                source_sha256={p.name: sha(p) for p in [Path(__file__), BENCH/"common.py", BENCH/"train_univar_lstm.py",
                                       CODE/f"data/processed/elia_{task}_hourly.csv"]})


def data(task, train_len):
    s = load_series(task)
    x, y = hourly_origin_samples(s, STARTS[train_len], "2022-12-31")
    mu, sd = float(x.mean()), float(x.std())
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("Nonpositive training standard deviation")
    val = list(daily_windows(s, 2023))
    xv = torch.tensor((np.stack([c for _, c, _ in val])-mu)/sd, dtype=torch.float32)
    yv = torch.tensor((np.stack([t for _, _, t in val])-mu)/sd, dtype=torch.float32)
    ds = torch.utils.data.TensorDataset(torch.tensor((x-mu)/sd, dtype=torch.float32),
                                        torch.tensor((y-mu)/sd, dtype=torch.float32))
    return s, ds, xv, yv, mu, sd


def forecasts(path):
    df = pd.read_csv(path)
    df["origin"] = pd.to_datetime(df.origin, utc=True)
    if df.origin.duplicated().any():
        raise ValueError(f"Duplicate forecast origins: {path}")
    return df.set_index("origin")[HS]


def reference_scores(task, year, wins):
    origins = pd.DatetimeIndex([d for d, _, _ in wins])
    truth = np.stack([t for _, _, t in wins])
    pers = np.stack([persistence_forecast(c)-t for _, c, t in wins])
    refs = []
    for model in MODELS:
        tag = "_raw_ctx168" if model == "timesfm25" else "_raw"
        path = OLD / f"{model}_{task}_{year}{tag}.csv"
        df = forecasts(path)
        if not origins.isin(df.index).all():
            raise ValueError(f"Missing reference origins in {path}")
        e = df.loc[origins].to_numpy()-truth
        refs.append(dict(model=model, rmse=rmse(e), skill=skill(rmse(e), rmse(pers)),
                         errors=e, source=str(path.relative_to(ROOT))))
    return sorted(refs, key=lambda r: (r["rmse"], r["model"]))


def reference_tables():
    refs, archived = [], []
    for task in TASKS:
        s = load_series(task)
        for year in (2024, 2025):
            wins = list(daily_windows(s, year))
            for i, ref in enumerate(reference_scores(task, year, wins)):
                refs.append(dict(series=task, year=year, n_days=len(wins), model=ref["model"],
                                 rmse=ref["rmse"], skill=ref["skill"], is_best_tsfm=i==0, source=ref["source"]))
            origins = pd.DatetimeIndex([d for d,_,_ in wins])
            # The original runner wrote float32 columns using their short decimal
            # representation. Restore float32 before reproducing its metrics.
            pred = forecasts(OLD/f"univarlstm_{task}_{year}.csv").loc[origins].to_numpy(dtype=np.float32)
            truth = np.stack([t for _,_,t in wins])
            pe = np.stack([persistence_forecast(c)-t for _,c,t in wins])
            error = pred-truth
            archived.append(dict(series=task, seed=42, year=year, n_days=len(wins),
                                 rmse=rmse(error), mae=mae(error), skill=skill(rmse(error),rmse(pe)),
                                 run_origin="archived_original_not_combined_with_new_seeds"))
    atomic_csv(pd.DataFrame(refs), OUT/"lstm_learning_curve_references.csv")
    atomic_csv(pd.DataFrame(archived), OUT/"lstm_archived_seed42_metrics.csv")


def evaluate(model, s, mu, sd, cfg, job, epochs, best_val, elapsed_s, n_train):
    rows, comparisons = [], []
    model.eval()
    for year in (2024, 2025):
        wins = list(daily_windows(s, year))
        with torch.no_grad():
            x = torch.tensor((np.stack([c for _, c, _ in wins])-mu)/sd, dtype=torch.float32)
            preds = model(x).numpy()*sd+mu
        predrows, errors, pers = [], [], []
        for (d, ctx, tgt), pred in zip(wins, preds):
            pred = np.maximum(pred, 0.0)
            if "solar" in cfg["series"]:
                pred[(ctx.reshape(7, 24) == 0.0).all(axis=0)] = 0.0
            errors.append(pred-tgt)
            pers.append(persistence_forecast(ctx)-tgt)
            # Python floats preserve the exact float32 value in the CSV roundtrip.
            predrows.append({"origin": d.isoformat(), **dict(zip(HS, map(float, pred)))})
        e, pe = np.stack(errors), np.stack(pers)
        dm, p = dm_test(e, pe)
        r = dict(series=cfg["series"], train_len=cfg["train_len"], train_months=MONTHS[cfg["train_len"]],
                 seed=cfg["seed"], year=year, n_days=len(wins), n_train=n_train,
                 rmse=rmse(e), mae=mae(e), pers_rmse=rmse(pe), skill=skill(rmse(e), rmse(pe)),
                 dm_vs_persistence=dm, dm_p_vs_persistence=p, epochs=epochs,
                 best_validation_mse=best_val, training_seconds=elapsed_s,
                 parameter_count=sum(q.numel() for q in model.parameters()))
        rows.append(r)
        atomic_csv(pd.DataFrame(predrows), job/f"predictions_{year}.csv")
        refs = reference_scores(cfg["series"], year, wins)
        for i, ref in enumerate(refs):
            dms, pv = dm_test(e, ref["errors"])
            comparisons.append({**{k:r[k] for k in ("series", "train_len", "train_months", "seed", "year", "n_days")},
                                "reference":ref["model"], "is_best_tsfm":i == 0,
                                "lstm_rmse":r["rmse"], "tsfm_rmse":ref["rmse"],
                                "rmse_difference_lstm_minus_tsfm":r["rmse"]-ref["rmse"],
                                "skill_difference_lstm_minus_tsfm":r["skill"]-ref["skill"],
                                "dm_stat_lstm_minus_tsfm":dms, "dm_p_two_sided":pv,
                                "reference_source":ref["source"]})
        print(f"EVAL {cfg['series']} {cfg['train_len']} seed={cfg['seed']} year={year} skill={r['skill']:.8f}", flush=True)
    atomic_csv(pd.DataFrame(rows), job/"metrics.csv")
    atomic_csv(pd.DataFrame(comparisons), job/"comparisons.csv")
    return rows


def train_one(task, train_len, seed, threads):
    job = E4 / f"{task}_{train_len}_seed{seed}"
    cfg = config(task, train_len, seed, threads)
    done = job / "completed.json"
    checkpoint = job / "checkpoint.pt"
    if done.exists():
        previous = json.loads(done.read_text(encoding="utf-8"))
        if previous["config"] != cfg:
            raise RuntimeError(f"Completed run config changed: {job}; keep old run and use a separate output tree")
        if not all((job/f).is_file() for f in ("metrics.csv", "comparisons.csv", "predictions_2024.csv", "predictions_2025.csv")):
            raise RuntimeError(f"Incomplete completed run: {job}")
        for name, expected in previous["output_sha256"].items():
            if sha(job/name) != expected:
                raise RuntimeError(f"Completed artifact hash changed: {job/name}")
        print(f"SKIP complete {job.name}", flush=True)
        return
    torch.manual_seed(seed)
    np.random.seed(seed)
    s, ds, xv, yv, mu, sd = data(task, train_len)
    model = UnivarLSTM().to("cpu")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = torch.nn.MSELoss()
    dl = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=True)
    best, best_state, patience, first_epoch, prior_s = np.inf, None, 0, 0, 0.0
    epoch_rows = []
    if checkpoint.exists():
        # Our own local checkpoint contains NumPy RNG state, hence weights_only=False.
        cp = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if cp["config"] != cfg:
            raise RuntimeError(f"Resume config changed: {job}")
        model.load_state_dict(cp["state"])
        opt.load_state_dict(cp["optimizer"])
        best, best_state, patience = cp["best"], cp["best_state"], cp["patience"]
        first_epoch, prior_s, epoch_rows = cp["next_epoch"], cp["training_seconds"], cp["epoch_rows"]
        torch.set_rng_state(cp["torch_rng"])
        np.random.set_state(cp["numpy_rng"])
        if cp["mu"] != mu or cp["sd"] != sd:
            raise RuntimeError("Training normalization differs from saved checkpoint")
        print(f"RESUME {job.name} epoch={first_epoch} patience={patience}", flush=True)
    started = time.perf_counter()
    for epoch in range(first_epoch, 60):
        if patience >= 6:
            break
        et = time.perf_counter()
        model.train()
        train_loss_sum = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
            train_loss_sum += float(loss.detach())*len(xb)
        model.eval()
        with torch.no_grad():
            vloss = float(lossf(model(xv), yv))
        if not np.isfinite(vloss):
            raise FloatingPointError(f"Nonfinite validation loss: {job.name} epoch {epoch}")
        if vloss < best-1e-5:
            best, patience = vloss, 0
            best_state = {k:v.clone() for k,v in model.state_dict().items()}
        else:
            patience += 1
        elapsed = prior_s + time.perf_counter()-started
        epoch_rows.append(dict(epoch=epoch+1, train_mse=train_loss_sum/len(ds), validation_mse=vloss,
                               best_validation_mse=best, patience=patience,
                               epoch_seconds=time.perf_counter()-et, total_training_seconds=elapsed))
        atomic_torch(dict(config=cfg, state=model.state_dict(), optimizer=opt.state_dict(),
                          best=best, best_state=best_state, patience=patience, next_epoch=epoch+1,
                          mu=mu, sd=sd, torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(),
                          training_seconds=elapsed, epoch_rows=epoch_rows), checkpoint)
        atomic_csv(pd.DataFrame(epoch_rows), job/"epochs.csv")
        print(f"EPOCH {job.name} {epoch+1}/60 val={vloss:.7f} best={best:.7f} patience={patience} sec={epoch_rows[-1]['epoch_seconds']:.2f}", flush=True)
    if best_state is None:
        raise RuntimeError("No finite trained model")
    model.load_state_dict(best_state)
    elapsed = prior_s+time.perf_counter()-started
    atomic_torch(dict(config=cfg, state=best_state, mu=mu, sd=sd), job/"best_model.pt")
    evaluate(model, s, mu, sd, cfg, job, len(epoch_rows), best, elapsed, len(ds))
    atomic_json(dict(config=cfg, epochs=len(epoch_rows), best_validation_mse=best,
                     training_seconds=elapsed, n_train=len(ds),
                     output_sha256={f:sha(job/f) for f in ("metrics.csv", "comparisons.csv", "predictions_2024.csv", "predictions_2025.csv", "best_model.pt")}), done)
    aggregate()
    del model, opt, ds, dl, xv, yv
    gc.collect()


def aggregate():
    metrics, comparisons = [], []
    for done in sorted(E4.glob("*/completed.json")):
        metrics.append(pd.read_csv(done.parent/"metrics.csv"))
        comparisons.append(pd.read_csv(done.parent/"comparisons.csv"))
    if not metrics:
        return
    frame, comp = pd.concat(metrics, ignore_index=True), pd.concat(comparisons, ignore_index=True)
    atomic_csv(frame, OUT/"lstm_learning_curve.csv")
    atomic_csv(comp, OUT/"lstm_learning_curve_comparisons.csv")
    summary = frame.groupby(["series", "train_len", "train_months", "year"]).agg(
        n_seeds=("seed", "nunique"), rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
        skill_mean=("skill", "mean"), skill_sd=("skill", "std"),
        skill_min=("skill", "min"), skill_max=("skill", "max")).reset_index()
    best = comp[comp.is_best_tsfm].groupby(["series", "train_len", "train_months", "year"]).agg(
        best_tsfm=("reference", "first"), delta_skill_mean=("skill_difference_lstm_minus_tsfm", "mean"),
        delta_skill_min=("skill_difference_lstm_minus_tsfm", "min"),
        n_lstm_better=("skill_difference_lstm_minus_tsfm", lambda x:int((x>0).sum())),
        n_dm_significant_better=("dm_stat_lstm_minus_tsfm", lambda _:0)).reset_index()
    # This count requires paired columns; do not infer significance from sign alone.
    n_sig = comp[comp.is_best_tsfm].assign(sig=lambda x:(x.dm_stat_lstm_minus_tsfm<0)&(x.dm_p_two_sided<0.05))
    n_sig = n_sig.groupby(["series", "train_len", "train_months", "year"]).sig.sum().reset_index(name="n_sig")
    best = best.merge(n_sig).drop(columns="n_dm_significant_better").rename(columns={"n_sig":"n_dm_significant_better"})
    summary = summary.merge(best)
    summary["five_seed_complete"] = summary.n_seeds == len(SEEDS)
    atomic_csv(summary, OUT/"lstm_learning_curve_summary.csv")
    crosses = []
    for (task,year), group in summary.groupby(["series", "year"]):
        ordered = group.sort_values("train_months")
        complete = ordered[ordered.five_seed_complete]
        positive = complete[complete.delta_skill_mean > 0]
        three = complete[complete.train_len == "3y"]
        crosses.append(dict(series=task, year=int(year),
                            crossing_train_len=positive.iloc[0].train_len if len(positive) else ("not_observed" if len(complete)==5 else "pending"),
                            crossing_months=int(positive.iloc[0].train_months) if len(positive) else None,
                            n_complete_lengths=len(complete), all_five_lengths_complete=len(complete)==5,
                            crossing_status="complete_grid" if len(complete)==5 else "provisional_completed_lengths_only",
                            three_year_five_seed_complete=bool(len(three)),
                            three_year_all_seeds_better=bool((three.n_lstm_better == 5).iloc[0]) if len(three) else None,
                            three_year_all_seeds_dm_significant=bool((three.n_dm_significant_better == 5).iloc[0]) if len(three) else None))
    atomic_csv(pd.DataFrame(crosses), OUT/"lstm_learning_curve_crossings.csv")


def pilot(threads):
    """Warm original-size batches; no fitted result is an experiment output."""
    import psutil
    torch.set_num_threads(threads)
    torch.manual_seed(42)
    np.random.seed(42)
    s, ds, xv, yv, mu, sd = data("wind", "3m")
    model = UnivarLSTM()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    dl = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=True)
    batches = iter(dl)
    times = []
    for batch_id in range(4):
        xb,yb = next(batches)
        started = time.perf_counter()
        opt.zero_grad()
        loss = torch.nn.MSELoss()(model(xb),yb)
        loss.backward()
        opt.step()
        times.append(time.perf_counter()-started)
    batch_s = float(np.mean(times[1:]))
    model.eval()
    started = time.perf_counter()
    with torch.no_grad():
        vloss = float(torch.nn.MSELoss()(model(xv), yv))
    val_s = time.perf_counter()-started
    counts = []
    for task in TASKS:
        series = load_series(task)
        for length in STARTS:
            x,y = hourly_origin_samples(series, STARTS[length], "2022-12-31")
            counts.append(dict(series=task, train_len=length, n_train=len(x), batches=math.ceil(len(x)/256)))
    atomic_csv(pd.DataFrame(counts), E4/"pilot_sample_counts.csv")
    result = dict(status="pilot_only_not_a_learning_curve_result", threads=threads, batch_size=len(xb),
                  cold_batch_seconds=times[0], warm_batch_seconds=times[1:],
                  mean_warm_batch_seconds=batch_s, full_2023_validation_seconds=val_s,
                  parameter_count=sum(p.numel() for p in model.parameters()),
                  model_parameter_shapes={k:list(v.shape) for k,v in model.state_dict().items()},
                  rss_mb=psutil.Process().memory_info().rss/2**20,
                  estimate_20_epochs_100_jobs_hours=sum(r["batches"]*batch_s+val_s for r in counts)*20*5/3600,
                  estimate_60_epochs_100_jobs_hours=sum(r["batches"]*batch_s+val_s for r in counts)*60*5/3600,
                  estimate_caveat="Three warm batches, with 20/60 epochs as scenarios. CPU contention and variable early stopping can materially change runtime.")
    atomic_json(result,E4/f"pilot_threads{threads}.json")
    print(json.dumps(result,indent=2),flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    ap.add_argument("--lengths", nargs="+", choices=STARTS, default=list(STARTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--solar-reduced", action="store_true", help="Task-authorized solar 1y/3y only")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--reference-only", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()
    if args.threads < 1:
        ap.error("threads must be positive")
    torch.set_num_threads(args.threads)
    if args.pilot:
        pilot(args.threads)
    elif args.reference_only:
        reference_tables()
    elif args.aggregate_only:
        aggregate()
    else:
        for task in args.tasks:
            for length in args.lengths:
                if args.solar_reduced and task == "solar" and length not in ("1y", "3y"):
                    continue
                for seed in args.seeds:
                    train_one(task, length, seed, args.threads)
        aggregate()


if __name__ == "__main__":
    main()
