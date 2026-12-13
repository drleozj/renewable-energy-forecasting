"""Elia TSO operational day-ahead forecast as a reference line.

Uses the operator's 'Day-ahead 6PM' forecast (issued ~18:00 on D-1, i.e., a
6-30h lead; note our models forecast from midnight with 0-24h lead, an easier
setting -- disclosed in the manuscript). Aggregation mirrors the measured
series exactly. Skill computed on the identical daily windows.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, daily_windows, dm_test, load_series, persistence_forecast, rmse, skill

RAW = Path("D:/workspace/energy_data/raw/elia")


def hourly(df, col):
    s = df.set_index("Datetime")[col].sort_index()
    s = s[~s.index.duplicated()]
    return s.resample("1h").mean()


def tso_series(task: str) -> pd.Series:
    if task == "load":
        df = pd.read_csv(RAW / "elia_load_2020_2025.csv", sep=";",
                         usecols=["Datetime", "Day-ahead 6PM forecast"])
        df["Datetime"] = pd.to_datetime(df["Datetime"], utc=True)
        return hourly(df, "Day-ahead 6PM forecast")
    if task == "solar":
        df = pd.read_csv(RAW / "elia_solar_2020_2025.csv", sep=";",
                         usecols=["Datetime", "Region", "Day-ahead 6PM forecast"])
        df["Datetime"] = pd.to_datetime(df["Datetime"], utc=True)
        df = df[df["Region"] == "Belgium"]
        return hourly(df, "Day-ahead 6PM forecast")
    df = pd.read_csv(RAW / "elia_wind_2020_2025.csv", sep=";",
                     usecols=["Datetime", "Offshore/onshore",
                              "Day-ahead 6PM forecast"])
    df["Datetime"] = pd.to_datetime(df["Datetime"], utc=True)
    if task == "wind":
        df = df[df["Offshore/onshore"] == "Offshore"]
    g = df.groupby("Datetime")["Day-ahead 6PM forecast"].sum(min_count=1)
    return g.sort_index().resample("1h").mean()


def main() -> None:
    rows = []
    for task in ("solar", "wind", "wind_total", "load"):
        ts = tso_series(task)
        s = load_series(task)
        for year in (2024, 2025):
            errs, pers, rowsf = [], [], []
            for d, ctx, tgt in daily_windows(s, year):
                f = ts.loc[d: d + pd.Timedelta(hours=23)]
                if len(f) != 24 or f.isna().any():
                    continue
                pred = np.maximum(f.to_numpy(dtype=float), 0.0)
                errs.append(pred - tgt)
                pers.append(persistence_forecast(ctx) - tgt)
                rowsf.append({"origin": d.isoformat(),
                              **{f"h{i}": v for i, v in enumerate(pred)}})
            E, P = np.stack(errs), np.stack(pers)
            stat, p = dm_test(E, P)
            tag = f"tso-da6pm_{task}_{year}"
            pd.DataFrame(rowsf).to_csv(RESULTS / f"{tag}.csv", index=False)
            r = {"tag": tag, "n_days": len(E), "rmse": rmse(E),
                 "pers_rmse": rmse(P), "skill": skill(rmse(E), rmse(P)),
                 "dm_stat": stat, "dm_p": p}
            rows.append(r)
            print({k: (round(v, 3) if isinstance(v, float) else v)
                   for k, v in r.items()})
    pd.DataFrame(rows).to_csv(RESULTS / "summary_tso_reference.csv", index=False)


if __name__ == "__main__":
    main()
