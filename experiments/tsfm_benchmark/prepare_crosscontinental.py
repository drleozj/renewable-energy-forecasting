"""Prepare cross-continental series: DKASC Alice Springs solar and AEMO wind.

DKASC: site PV total (241_DKA_Totals_PV_Active_Power, kW) and weather-station GHI
(for the physics baseline), 5-min -> hourly mean, 2023-2025.
AEMO: one utility wind farm from DISPATCH_UNIT_SCADA (MW), chosen from known wind
DUIDs by data completeness x mean output over 2020-2021; the chosen DUID is
recorded in the output header and printed for the paper's protocol section.

Outputs: dkasc_solar_hourly.csv, dkasc_ghi_hourly.csv, aemo_wind_hourly.csv
(value column named value_mw for pipeline compatibility; DKASC values are kW).
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("D:/workspace/energy_data/raw")
OUT = Path(__file__).resolve().parents[2] / "data" / "processed"

PV_COL = "241_DKA_Totals_PV_Active_Power"
GHI_COL = "101_DKA_WeatherStation_Global_Horizontal_Radiation"
WIND_DUIDS = ["MACARTH1", "ARWF1", "SAPHWF1", "HALLWF1", "HALLWF2", "HDWF1",
              "HDWF2", "HDWF3", "SNOWNTH1", "SNOWSTH1", "BALDHWF1", "LGAPWF1",
              "COOPGWF1", "CROWLWF1", "MTGELWF1", "WATERLWF"]


def save(name: str, s: pd.Series) -> None:
    out = s.rename("value_mw").to_frame()
    out.index.name = "timestamp_utc"
    out.to_csv(OUT / f"{name}_hourly.csv")
    print(f"{name:12s} {out.index.min()} -> {out.index.max()}  n={len(out)}  "
          f"NaN={int(out['value_mw'].isna().sum())}")


def dkasc() -> None:
    # Site PV totals exist from 2024 onward only -> train/fit on 2024, test 2025.
    frames = []
    for year in (2024, 2025):
        f = RAW / "dkasc" / f"Alice_Springs_{year}.csv"
        if f.exists():
            frames.append(pd.read_csv(f, usecols=["timestamp", PV_COL, GHI_COL],
                                      parse_dates=["timestamp"]))
    df = pd.concat(frames).set_index("timestamp").sort_index()
    df = df[~df.index.duplicated()]
    # DKASC timestamps are local (ACST, no DST); treat as naive-UTC-like fixed clock
    df.index = df.index.tz_localize("UTC")
    pv = df[PV_COL].clip(lower=0).resample("1h").mean()
    # GHI sensor glitches reach 6e4 W/m2; mask beyond the physical ceiling
    ghi_raw = df[GHI_COL].where(df[GHI_COL].between(0, 1500))
    ghi = ghi_raw.resample("1h").mean()
    save("dkasc_solar", pv)
    save("dkasc_ghi", ghi)


def aemo() -> None:
    files = sorted((RAW / "aemo").glob("DISPATCH_UNIT_SCADA_20*.parquet"))
    parts = []
    for f in files:
        df = pd.read_parquet(f)
        parts.append(df[df["DUID"].isin(WIND_DUIDS)])
    df = pd.concat(parts)
    stats = df.groupby("DUID")["SCADAVALUE"].agg(["count", "mean"])
    stats["score"] = stats["count"] * stats["mean"]
    duid = stats["score"].idxmax()
    print("AEMO wind farm selection stats (top 5):")
    print(stats.sort_values("score", ascending=False).head(5))
    print(f"-> selected DUID: {duid}")
    s = (df[df["DUID"] == duid].set_index("SETTLEMENTDATE")["SCADAVALUE"]
         .sort_index())
    s = s[~s.index.duplicated()].clip(lower=0)
    s.index = s.index.tz_localize("UTC")   # NEM time, fixed offset; treated as UTC-like
    save("aemo_wind", s.resample("1h").mean())


if __name__ == "__main__":
    dkasc()
    aemo()
