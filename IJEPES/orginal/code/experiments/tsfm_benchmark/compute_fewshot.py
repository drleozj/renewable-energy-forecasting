"""Few-shot domain adaptation, computed offline from saved per-window forecasts.

Corrections (paper protocol, no gradient training):
  bias  - subtract mean forecast error of the trailing K adaptation days
  scale - multiplicative factor fit by least squares on the trailing K days
  pens  - persistence ensemble: w*model + (1-w)*persistence, w fit on K days
For each (model, task, K) the correction with the lowest adaptation RMSE on the
trailing window is applied out-of-sample day by day (rolling, no leakage).

Usage: python compute_fewshot.py --models chronos-small bolt-small timesfm25 --year 2024
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, daily_windows, load_series, persistence_forecast, rmse

KS = (1, 3, 7, 30)


def load_forecasts(model: str, task: str, year: int) -> pd.DataFrame:
    for suffix in ("raw_ctx168", "raw"):
        f = RESULTS / f"{model}_{task}_{year}_{suffix}.csv"
        if f.exists():
            return pd.read_csv(f, parse_dates=["origin"])
    raise FileNotFoundError(f"{model}_{task}_{year}")


def run(model: str, task: str, year: int) -> list[dict]:
    fc = load_forecasts(model, task, year)
    s = load_series(task)
    wins = {d: (ctx, tgt) for d, ctx, tgt in daily_windows(s, year)}
    days = [d for d in fc["origin"] if d in wins]
    H = np.array([fc.set_index("origin").loc[d, [f"h{i}" for i in range(24)]]
                  .to_numpy(dtype=float) for d in days])          # model preds
    Y = np.stack([wins[d][1] for d in days])                       # targets
    P = np.stack([persistence_forecast(wins[d][0]) for d in days])  # persistence

    out = []
    zero_rmse = rmse(H - Y)
    for K in KS:
        preds = []
        for i in range(K, len(days)):
            h_ad, y_ad, p_ad = H[i - K:i], Y[i - K:i], P[i - K:i]
            cands = {
                "bias": H[i] - (h_ad - y_ad).mean(),
                "scale": H[i] * (float((h_ad * y_ad).sum() / (h_ad ** 2).sum())
                                 if (h_ad ** 2).sum() > 0 else 1.0),
            }
            num = ((y_ad - p_ad) * (h_ad - p_ad)).sum()
            den = ((h_ad - p_ad) ** 2).sum()
            w = float(np.clip(num / den, 0, 1)) if den > 0 else 0.0
            cands["pens"] = w * H[i] + (1 - w) * P[i]
            ad_rmse = {n: rmse((
                {"bias": h_ad - (h_ad - y_ad).mean(),
                 "scale": h_ad * (float((h_ad * y_ad).sum() / (h_ad ** 2).sum())
                                  if (h_ad ** 2).sum() > 0 else 1.0),
                 "pens": w * h_ad + (1 - w) * p_ad}[n]) - y_ad)
                for n in cands}
            best = min(ad_rmse, key=ad_rmse.get)
            preds.append(np.maximum(cands[best], 0.0))
        E = np.stack(preds) - Y[K:]
        r = rmse(E)
        base = rmse(H[K:] - Y[K:])
        out.append({"model": model, "task": task, "year": year, "K": K,
                    "rmse": r, "zero_shot_rmse": base,
                    "improvement_pct": 100 * (1 - r / base)})
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in out[-1].items()},
              flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["chronos-small", "bolt-small"])
    ap.add_argument("--tasks", nargs="+", default=["solar", "wind", "load"])
    ap.add_argument("--year", type=int, default=2024)
    args = ap.parse_args()
    rows = []
    for m in args.models:
        for t in args.tasks:
            try:
                rows += run(m, t, args.year)
            except FileNotFoundError as e:
                print("skip:", e)
    pd.DataFrame(rows).to_csv(RESULTS / f"summary_fewshot_{args.year}.csv", index=False)
