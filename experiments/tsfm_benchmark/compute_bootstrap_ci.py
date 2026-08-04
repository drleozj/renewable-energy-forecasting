"""S1: daily-block bootstrap 95% CIs for skill, all Elia model-task-year cells.

Resamples test days with replacement (B=2000), recomputing skill vs the
persistence errors of the same resampled days. Outputs bootstrap_ci.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, daily_windows, load_series, persistence_forecast

B = 2000
MODELS = ["chronos-small", "chronos-base", "bolt-small", "bolt-base",
          "timesfm25", "univarlstm", "mstl-autoarima", "tso-da6pm"]
TASKS = ["solar", "wind", "wind_total", "load"]


def file_for(model, task, year):
    if model == "timesfm25":
        return f"timesfm25_{task}_{year}_raw_ctx168.csv"
    if model in ("mstl-autoarima", "univarlstm", "tso-da6pm"):
        return f"{model}_{task}_{year}.csv"
    return f"{model}_{task}_{year}_raw.csv"


def main() -> None:
    rng = np.random.default_rng(42)
    rows = []
    for task in TASKS:
        s = load_series(task)
        for year in (2024, 2025):
            wins = {d: (c, t) for d, c, t in daily_windows(s, year)}
            pers = {d: persistence_forecast(c) - t for d, (c, t) in wins.items()}
            for model in MODELS:
                f = RESULTS / file_for(model, task, year)
                if not f.exists():
                    continue
                fc = pd.read_csv(f, parse_dates=["origin"])
                hc = [f"h{i}" for i in range(24)]
                days, E, P = [], [], []
                for _, r in fc.iterrows():
                    d = r["origin"]
                    if d in wins:
                        E.append(r[hc].to_numpy(dtype=float) - wins[d][1])
                        P.append(pers[d])
                E, P = np.stack(E), np.stack(P)
                n = len(E)
                se = (E ** 2).mean(axis=1)   # daily MSE, model
                sp = (P ** 2).mean(axis=1)   # daily MSE, persistence
                point = 1 - np.sqrt(se.mean() / sp.mean())
                idx = rng.integers(0, n, size=(B, n))
                boot = 1 - np.sqrt(se[idx].mean(axis=1) / sp[idx].mean(axis=1))
                lo, hi = np.percentile(boot, [2.5, 97.5])
                rows.append({"model": model, "task": task, "year": year,
                             "n_days": n, "skill": round(point, 4),
                             "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})
                print(f"{model:14s} {task:10s} {year} skill={point:+.3f} "
                      f"[{lo:+.3f}, {hi:+.3f}]", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "bootstrap_ci.csv", index=False)


if __name__ == "__main__":
    main()
