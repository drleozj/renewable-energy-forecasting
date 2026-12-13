"""S2: does a zero-shot TSFM add information to the TSO's operational forecast?

Rolling convex blend: y_hat = w * TSFM + (1-w) * TSO, with w fit by least
squares on the trailing 30 days (clipped to [0,1]); plus a fixed 50/50 blend.
Evaluated on the same daily windows; DM test blend vs TSO alone.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, daily_windows, dm_test, load_series, persistence_forecast, rmse, skill

PAIRS = [("load", "bolt-base"), ("load", "timesfm25"),
         ("wind", "timesfm25"), ("wind", "bolt-base"),
         ("solar", "bolt-base"), ("wind_total", "timesfm25")]


def preds_from(file, wins):
    fc = pd.read_csv(RESULTS / file, parse_dates=["origin"])
    hc = [f"h{i}" for i in range(24)]
    return {r["origin"]: r[hc].to_numpy(dtype=float)
            for _, r in fc.iterrows() if r["origin"] in wins}


def main() -> None:
    rows = []
    for task, model in PAIRS:
        s = load_series(task)
        for year in (2024, 2025):
            wins = {d: (c, t) for d, c, t in daily_windows(s, year)}
            mf = (f"timesfm25_{task}_{year}_raw_ctx168.csv" if model == "timesfm25"
                  else f"{model}_{task}_{year}_raw.csv")
            pm = preds_from(mf, wins)
            pt = preds_from(f"tso-da6pm_{task}_{year}.csv", wins)
            days = sorted(set(pm) & set(pt))
            Y = np.stack([wins[d][1] for d in days])
            M = np.stack([pm[d] for d in days])
            T = np.stack([pt[d] for d in days])
            P = np.stack([persistence_forecast(wins[d][0]) for d in days])
            n = len(days)

            fifty = 0.5 * M + 0.5 * T
            fitted = np.empty_like(M)
            K = 30
            for i in range(n):
                lo = max(0, i - K)
                if i == 0:
                    w = 0.0
                else:
                    a = (M[lo:i] - T[lo:i]).ravel()
                    b = (Y[lo:i] - T[lo:i]).ravel()
                    den = (a * a).sum()
                    w = float(np.clip(a.dot(b) / den, 0, 1)) if den > 0 else 0.0
                fitted[i] = w * M[i] + (1 - w) * T[i]

            r_t = rmse(T - Y)
            for name, F in (("50/50", fifty), ("fitted-w", fitted)):
                r_f = rmse(F - Y)
                stat, p = dm_test(F - Y, T - Y)
                rows.append({"task": task, "model": model, "year": year,
                             "blend": name, "rmse_blend": round(r_f, 1),
                             "rmse_tso": round(r_t, 1),
                             "impr_vs_tso_pct": round(100 * (1 - r_f / r_t), 2),
                             "skill_blend": round(skill(r_f, rmse(P - Y)), 3),
                             "dm_p": round(p, 4)})
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "summary_blend.csv", index=False)


if __name__ == "__main__":
    main()
