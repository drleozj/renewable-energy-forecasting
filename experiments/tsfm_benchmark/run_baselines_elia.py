"""Statistical baselines on the extended Elia benchmark (CPU).

Models: persistence-24h, seasonal-naive-168h, climatology (train-period hourly
profile), MSTL+AutoARIMA (seasonal decomposition 24h+168h, refit per origin on
trailing 8 weeks -- matching the paper's protocol).

Usage: python run_baselines_elia.py --tasks solar wind wind_total load --year 2024
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (RESULTS, daily_windows, dm_test, load_series,
                    persistence_forecast, rmse, skill)

TRAIN_END = pd.Timestamp("2023-01-01", tz="UTC")


def climatology_profile(s: pd.Series) -> np.ndarray:
    train = s[s.index < TRAIN_END]
    prof = train.groupby(train.index.hour).mean()
    return prof.reindex(range(24)).to_numpy()


def mstl_forecast(history: pd.Series) -> np.ndarray:
    from statsforecast import StatsForecast
    from statsforecast.models import MSTL, AutoARIMA

    df = pd.DataFrame({"unique_id": "s", "ds": history.index.tz_localize(None),
                       "y": history.to_numpy()})
    sf = StatsForecast(models=[MSTL(season_length=[24, 168],
                                    trend_forecaster=AutoARIMA())], freq="h", n_jobs=1)
    fc = sf.forecast(df=df, h=24)
    return fc.iloc[:, -1].to_numpy()


def run(model: str, task: str, year: int) -> dict:
    s = load_series(task)
    clim = climatology_profile(s) if model == "climatology" else None
    rows, errs, pers_errs = [], [], []
    t0 = time.time()
    for d, ctx, tgt in daily_windows(s, year):
        if model == "persistence":
            pred = persistence_forecast(ctx)
        elif model == "seasonal-naive-168h":
            pred = ctx[:24].copy()
        elif model == "climatology":
            pred = clim.copy()
        elif model == "mstl-autoarima":
            hist = s.loc[d - pd.Timedelta(weeks=8): d - pd.Timedelta(hours=1)]
            try:
                pred = mstl_forecast(hist.interpolate())
            except Exception:
                pred = persistence_forecast(ctx)
        pred = np.maximum(np.asarray(pred, dtype=np.float64), 0.0)
        if "solar" in task:
            night = (ctx.reshape(-1, 24) == 0.0).all(axis=0)
            pred[night] = 0.0
        errs.append(pred - tgt)
        pers_errs.append(persistence_forecast(ctx) - tgt)
        rows.append({"origin": d.isoformat(), **{f"h{i}": v for i, v in enumerate(pred)}})

    E, PE = np.stack(errs), np.stack(pers_errs)
    tag = f"{model}_{task}_{year}"
    pd.DataFrame(rows).to_csv(RESULTS / f"{tag}.csv", index=False)
    stat, p = dm_test(E, PE)
    out = {"tag": tag, "n_days": len(E), "rmse": rmse(E), "mae": float(np.mean(np.abs(E))),
           "pers_rmse": rmse(PE), "skill": skill(rmse(E), rmse(PE)),
           "dm_stat": stat, "dm_p": p,
           "sec_per_window": (time.time() - t0) / max(len(E), 1)}
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()},
          flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["persistence", "seasonal-naive-168h", "climatology",
                             "mstl-autoarima"])
    ap.add_argument("--tasks", nargs="+",
                    default=["solar", "wind", "wind_total", "load"])
    ap.add_argument("--year", type=int, default=2024)
    args = ap.parse_args()

    summary = [run(m, t, args.year) for m in args.models for t in args.tasks]
    pd.DataFrame(summary).to_csv(RESULTS / f"summary_baselines_{args.year}.csv",
                                 index=False)
