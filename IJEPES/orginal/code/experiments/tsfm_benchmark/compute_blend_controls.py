"""Blend controls: is the TSO+TSFM gain unique to the TSFM, or generic?

External reviewers (all four reports) asked whether the 9-16% blend gain is
(a) mere information recency (midnight origin sees 6 h more data than the
TSO's 18:00 D-1 issuance), or (b) generic forecast-combination shrinkage.

Controls, identical protocol to compute_blend.py (rolling convex blend,
w fit by least squares on the strictly preceding 30 days, clipped [0,1]):
  tso+persistence : component = 24-h persistence at the same midnight origin
                    (pure recency: the most recent 24 h, no model at all)
  tso+mstl        : component = MSTL+AutoARIMA (tuned local statistical model)
  tso+biascorr    : no second forecast; TSO minus its own trailing-30-day
                    mean hourly error (rolling additive bias correction)
Also re-reports tso+bolt-base / tso+timesfm25 from the same code path so all
rows are directly comparable.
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
    n = len(Y)
    out = np.empty_like(M)
    for i in range(n):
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


def bias_corrected_tso(T, Y, K=30):
    n = len(Y)
    out = np.empty_like(T)
    for i in range(n):
        lo = max(0, i - K)
        corr = (T[lo:i] - Y[lo:i]).mean(axis=0) if i > 0 else 0.0
        out[i] = T[i] - corr
    return out


def main() -> None:
    rows = []
    for year in (2024, 2025):
        s = load_series("load")
        wins = {d: (c, t) for d, c, t in daily_windows(s, year)}
        pt = preds_from(f"tso-da6pm_load_{year}.csv", wins)
        comp_files = {
            "bolt-base": f"bolt-base_load_{year}_raw.csv",
            "timesfm25": f"timesfm25_load_{year}_raw_ctx168.csv",
            "mstl": f"mstl-autoarima_load_{year}.csv",
        }
        comps = {k: preds_from(f, wins) for k, f in comp_files.items()}
        days = sorted(set(pt).intersection(*[set(v) for v in comps.values()]))
        Y = np.stack([wins[d][1] for d in days])
        T = np.stack([pt[d] for d in days])
        P = np.stack([persistence_forecast(wins[d][0]) for d in days])
        comps["persistence"] = {d: persistence_forecast(wins[d][0]) for d in days}

        r_t = rmse(T - Y)
        r_p = rmse(P - Y)

        for name in ("persistence", "mstl", "bolt-base", "timesfm25"):
            M = np.stack([comps[name][d] for d in days])
            F = fitted_blend(M, T, Y)
            stat, p = dm_test(F - Y, T - Y)
            rows.append({"year": year, "component": name, "blend": "fitted-w",
                         "rmse_blend": round(rmse(F - Y), 1), "rmse_tso": round(r_t, 1),
                         "impr_vs_tso_pct": round(100 * (1 - rmse(F - Y) / r_t), 2),
                         "skill_blend": round(skill(rmse(F - Y), r_p), 3),
                         "dm_p": round(p, 4)})
            print(rows[-1], flush=True)

        B = bias_corrected_tso(T, Y)
        stat, p = dm_test(B - Y, T - Y)
        rows.append({"year": year, "component": "tso-biascorr", "blend": "rolling-bias",
                     "rmse_blend": round(rmse(B - Y), 1), "rmse_tso": round(r_t, 1),
                     "impr_vs_tso_pct": round(100 * (1 - rmse(B - Y) / r_t), 2),
                     "skill_blend": round(skill(rmse(B - Y), r_p), 3),
                     "dm_p": round(p, 4)})
        print(rows[-1], flush=True)

        # head-to-head: is the TSFM blend significantly better than each control blend?
        Fb = fitted_blend(np.stack([comps["bolt-base"][d] for d in days]), T, Y)
        for name in ("persistence", "mstl"):
            M = np.stack([comps[name][d] for d in days])
            Fc = fitted_blend(M, T, Y)
            stat, p = dm_test(Fb - Y, Fc - Y)
            rows.append({"year": year, "component": f"bolt-blend_vs_{name}-blend",
                         "blend": "head2head",
                         "rmse_blend": round(rmse(Fb - Y), 1), "rmse_tso": round(rmse(Fc - Y), 1),
                         "impr_vs_tso_pct": round(100 * (1 - rmse(Fb - Y) / rmse(Fc - Y)), 2),
                         "skill_blend": np.nan, "dm_p": round(p, 4)})
            print(rows[-1], flush=True)

    pd.DataFrame(rows).to_csv(RESULTS / "summary_blend_controls.csv", index=False)
    print("saved summary_blend_controls.csv")


if __name__ == "__main__":
    main()
