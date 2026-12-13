"""Issuance-matched blend analysis (external-review P1, decisive test).

Question: does the TSO+TSFM load blend survive when the TSFM's context is
truncated at 16:00 UTC on D-1 (at or before the operator's 18:00 local
publication in both DST regimes), i.e. with the recency channel closed?

Also reports, for all four Elia tasks, the matched-origin TSFM RMSE next to
the TSO RMSE and the midnight-origin TSFM RMSE, quantifying how much of the
midnight-origin performance was recency and how the operational lead widens
at matched issuance (the Section 5.3 direction claim, now empirical).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, daily_windows, dm_test, load_series, persistence_forecast, rmse, skill

HC = [f"h{i}" for i in range(24)]


def preds_from(file, wins):
    fc = pd.read_csv(RESULTS / file, parse_dates=["origin"])
    return {r["origin"]: r[HC].to_numpy(dtype=float)
            for _, r in fc.iterrows() if r["origin"] in wins}


def fitted_blend(M, T, Y, K=30):
    out = np.empty_like(M)
    for i in range(len(Y)):
        lo = max(0, i - K)
        if i == 0:
            w = 0.0
        else:
            a = (M[lo:i] - T[lo:i]).ravel()
            b = (Y[lo:i] - T[lo:i]).ravel()
            den = (a * a).sum()
            w = float(np.clip(a.dot(b) / den, 0, 1)) if den > 0 else 0.0
        out[i] = w * M[i] + (1 - w) * T[i]
    return out


def main() -> None:
    gap_rows, blend_rows = [], []
    for task in ("solar", "wind", "wind_total", "load"):
        s = load_series(task)
        for year in (2024, 2025):
            wins = {d: (c, t) for d, c, t in daily_windows(s, year)}
            pt = preds_from(f"tso-da6pm_{task}_{year}.csv", wins)
            for model in ("bolt-base", "timesfm25"):
                mid_file = (f"timesfm25_{task}_{year}_raw_ctx168.csv"
                            if model == "timesfm25" else f"{model}_{task}_{year}_raw.csv")
                pmid = preds_from(mid_file, wins)
                pmat = preds_from(f"{model}_{task}_{year}_matched16.csv", wins)
                days = sorted(set(pt) & set(pmid) & set(pmat))
                Y = np.stack([wins[d][1] for d in days])
                T = np.stack([pt[d] for d in days])
                Mm = np.stack([pmid[d] for d in days])
                Mx = np.stack([pmat[d] for d in days])
                gap_rows.append({
                    "task": task, "model": model, "year": year, "n": len(days),
                    "rmse_tso": round(rmse(T - Y), 1),
                    "rmse_midnight": round(rmse(Mm - Y), 1),
                    "rmse_matched16": round(rmse(Mx - Y), 1),
                    "tso_lead_mid_pct": round(100 * (rmse(Mm - Y) / rmse(T - Y) - 1), 1),
                    "tso_lead_matched_pct": round(100 * (rmse(Mx - Y) / rmse(T - Y) - 1), 1)})
                print(gap_rows[-1], flush=True)

                if task == "load":
                    P = np.stack([persistence_forecast(wins[d][0]) for d in days])
                    fifty = 0.5 * Mx + 0.5 * T
                    fitted = fitted_blend(Mx, T, Y)
                    for name, F in (("50/50", fifty), ("fitted-w", fitted)):
                        stat, p = dm_test(F - Y, T - Y)
                        blend_rows.append({
                            "task": task, "model": model, "year": year, "blend": name,
                            "rmse_blend": round(rmse(F - Y), 1),
                            "rmse_tso": round(rmse(T - Y), 1),
                            "impr_vs_tso_pct": round(100 * (1 - rmse(F - Y) / rmse(T - Y)), 2),
                            "skill_blend": round(skill(rmse(F - Y), rmse(P - Y)), 3),
                            "dm_p": round(p, 4)})
                        print(blend_rows[-1], flush=True)

    pd.DataFrame(gap_rows).to_csv(RESULTS / "summary_matched16_gaps.csv", index=False)
    pd.DataFrame(blend_rows).to_csv(RESULTS / "summary_blend_matched16.csv", index=False)
    print("saved summary_matched16_gaps.csv, summary_blend_matched16.csv")


if __name__ == "__main__":
    main()
