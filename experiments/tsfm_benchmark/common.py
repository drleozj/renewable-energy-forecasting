"""Shared utilities for the extended TSFM benchmark: data, windows, metrics, DM test."""
from pathlib import Path

import numpy as np
import pandas as pd

PROCESSED = Path(__file__).resolve().parents[2] / "data" / "processed"
RESULTS = Path(__file__).resolve().parents[2] / "data" / "results_extended"
RESULTS.mkdir(parents=True, exist_ok=True)

CONTEXT_H = 168   # 7-day context for TSFMs (paper protocol)
HORIZON_H = 24    # day-ahead


def load_series(task: str) -> pd.Series:
    path = PROCESSED / f"elia_{task}_hourly.csv"
    if not path.exists():
        path = PROCESSED / f"{task}_hourly.csv"   # cross-continental series
    df = pd.read_csv(path, parse_dates=["timestamp_utc"])
    s = df.set_index("timestamp_utc")["value_mw"].asfreq("1h")
    return s.interpolate(limit=3)


def daily_windows(s: pd.Series, year: int, context_h: int = CONTEXT_H):
    """Yield (context, target) pairs: one forecast origin per day at 00:00 UTC."""
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D", tz="UTC")
    for d in days:
        ctx = s.loc[d - pd.Timedelta(hours=context_h): d - pd.Timedelta(hours=1)]
        tgt = s.loc[d: d + pd.Timedelta(hours=HORIZON_H - 1)]
        if len(ctx) == context_h and len(tgt) == HORIZON_H \
                and not ctx.isna().any() and not tgt.isna().any():
            yield d, ctx.to_numpy(), tgt.to_numpy()


def persistence_forecast(ctx: np.ndarray) -> np.ndarray:
    return ctx[-24:].copy()


def rmse(err_matrix: np.ndarray) -> float:
    return float(np.sqrt(np.mean(err_matrix ** 2)))


def mae(err_matrix: np.ndarray) -> float:
    return float(np.mean(np.abs(err_matrix)))


def skill(model_rmse: float, pers_rmse: float) -> float:
    return 1.0 - model_rmse / pers_rmse


def dm_test(err_a: np.ndarray, err_b: np.ndarray) -> tuple[float, float]:
    """Diebold-Mariano test on daily squared-error differentials with HAC (Newey-West) SE.

    err_a, err_b: (n_days, 24) forecast error matrices. Returns (DM stat, two-sided p).
    """
    from scipy import stats

    d = (err_a ** 2).mean(axis=1) - (err_b ** 2).mean(axis=1)
    n = len(d)
    dbar = d.mean()
    lag = int(np.floor(1.5 * n ** (1 / 3)))
    gamma0 = np.mean((d - dbar) ** 2)
    var = gamma0
    for k in range(1, lag + 1):
        cov = np.mean((d[k:] - dbar) * (d[:-k] - dbar))
        var += 2 * (1 - k / (lag + 1)) * cov
    dm = dbar / np.sqrt(var / n)
    # Harvey-Leybourne-Newbold small-sample correction, h = 24-step horizon
    h = 24
    hln = dm * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n) if n > 2 * h else dm
    p = 2 * (1 - stats.t.cdf(abs(hln), df=n - 1))
    return float(hln), float(p)


def instnorm(ctx: np.ndarray, eps: float = 1e-6):
    mu, sigma = ctx.mean(), ctx.std()
    return (ctx - mu) / (sigma + eps), (mu, sigma)


def instnorm_inverse(pred: np.ndarray, stats_: tuple[float, float]) -> np.ndarray:
    mu, sigma = stats_
    return pred * (sigma + 1e-6) + mu
