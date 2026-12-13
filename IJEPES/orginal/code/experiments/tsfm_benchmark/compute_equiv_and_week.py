"""Two triage checks requested by external review.

1. Equivalence-style CI: day-block bootstrap 95% CI for the SKILL DIFFERENCE
   (Bolt-base minus MSTL) on Elia load, both years. If the CI lies within
   +/-0.02 skill points, "no significant difference" can be upgraded to
   "equivalent within two skill points" (reviewer-requested equivalence bound).
2. Fig 5 selection rule: is 13-19 Jan 2025 the week containing the largest
   3-h upward+downward ramp of Elia offshore wind in 2025?
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, daily_windows, load_series, persistence_forecast, rmse

HC = [f"h{i}" for i in range(24)]
rng = np.random.default_rng(0)


def preds_from(file, wins):
    fc = pd.read_csv(RESULTS / file, parse_dates=["origin"])
    return {r["origin"]: r[HC].to_numpy(dtype=float)
            for _, r in fc.iterrows() if r["origin"] in wins}


for year in (2024, 2025):
    s = load_series("load")
    wins = {d: (c, t) for d, c, t in daily_windows(s, year)}
    pb = preds_from(f"bolt-base_load_{year}_raw.csv", wins)
    pm = preds_from(f"mstl-autoarima_load_{year}.csv", wins)
    days = sorted(set(pb) & set(pm))
    Y = np.stack([wins[d][1] for d in days])
    B = np.stack([pb[d] for d in days])
    M = np.stack([pm[d] for d in days])
    P = np.stack([persistence_forecast(wins[d][0]) for d in days])
    n = len(days)
    diffs = []
    for _ in range(2000):
        idx = rng.integers(0, n, n)
        rp = rmse(P[idx] - Y[idx])
        sb = 1 - rmse(B[idx] - Y[idx]) / rp
        sm = 1 - rmse(M[idx] - Y[idx]) / rp
        diffs.append(sb - sm)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    point = (1 - rmse(B - Y) / rmse(P - Y)) - (1 - rmse(M - Y) / rmse(P - Y))
    print(f"load {year}: skill(Bolt)-skill(MSTL) = {point:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]"
          f"  within +/-0.02: {lo >= -0.02 and hi <= 0.02}")

w = load_series("wind")
w25 = w[(w.index >= "2025-01-01") & (w.index < "2026-01-01")]
ramp3 = (w25.rolling(3).max() - w25.rolling(3).min()).dropna()
top = ramp3.sort_values(ascending=False).head(8)
print("\nlargest 3-h offshore ramps 2025 (MW):")
for ts, v in top.items():
    in_week = pd.Timestamp("2025-01-13", tz="UTC") <= ts <= pd.Timestamp("2025-01-20", tz="UTC")
    print(f"  {ts}  {v:7.0f}  {'<-- Fig5 week' if in_week else ''}")
