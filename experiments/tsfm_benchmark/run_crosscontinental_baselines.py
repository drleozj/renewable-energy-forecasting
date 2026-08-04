"""Cross-continental local baselines: DKASC physics (alpha*GHI) and climatology.

Physics: P = alpha * GHI with alpha fit by least squares on 2024 (train year);
evaluated on 2025 daily windows. Climatology: hour-of-day mean over the train
year. Persistence comes from run_baselines_elia.py (generic).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, daily_windows, dm_test, load_series, persistence_forecast, rmse, skill

TRAIN = ("2024-01-01", "2025-01-01")


def eval_model(task: str, year: int, name: str, predict) -> dict:
    s = load_series(task)
    rows, errs, pers = [], [], []
    for d, ctx, tgt in daily_windows(s, year):
        pred = np.maximum(predict(d, ctx), 0.0)
        errs.append(pred - tgt)
        pers.append(persistence_forecast(ctx) - tgt)
        rows.append({"origin": d.isoformat(), **{f"h{i}": v for i, v in enumerate(pred)}})
    E, P = np.stack(errs), np.stack(pers)
    tag = f"{name}_{task}_{year}"
    pd.DataFrame(rows).to_csv(RESULTS / f"{tag}.csv", index=False)
    stat, p = dm_test(E, P)
    out = {"tag": tag, "n_days": len(E), "rmse": rmse(E),
           "pers_rmse": rmse(P), "skill": skill(rmse(E), rmse(P)),
           "dm_stat": stat, "dm_p": p}
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()},
          flush=True)
    return out


def main() -> None:
    res = []

    # DKASC physics: alpha fit on train year
    pv, ghi = load_series("dkasc_solar"), load_series("dkasc_ghi")
    tr = slice(pd.Timestamp(TRAIN[0], tz="UTC"), pd.Timestamp(TRAIN[1], tz="UTC"))
    x, y = ghi.loc[tr], pv.loc[tr]
    m = x.notna() & y.notna() & (x > 200)   # daytime, robust to inverter clipping
    alpha = float((y[m] / x[m]).median())
    print(f"physics alpha (median ratio, GHI>200) = {alpha:.4f} kW per W/m2")
    ghi_full = ghi

    def physics(d, ctx):
        g = ghi_full.loc[d: d + pd.Timedelta(hours=23)].to_numpy()
        return alpha * np.nan_to_num(g)

    res.append(eval_model("dkasc_solar", 2025, "physics-ghi", physics))

    # Climatology (train-year hourly profile) for both sites
    for task in ("dkasc_solar", "aemo_wind"):
        s = load_series(task)
        train = s.loc[tr] if task == "dkasc_solar" else s.loc[:pd.Timestamp("2024-01-01", tz="UTC")]
        prof = train.groupby(train.index.hour).mean().reindex(range(24)).to_numpy()
        years = (2025,) if task == "dkasc_solar" else (2024, 2025)
        for yr in years:
            res.append(eval_model(task, yr, "climatology", lambda d, ctx: prof.copy()))

    pd.DataFrame(res).to_csv(RESULTS / "summary_crosscontinental_baselines.csv", index=False)


if __name__ == "__main__":
    main()
