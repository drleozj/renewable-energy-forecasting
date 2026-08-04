"""Prepare hourly national-level Elia series (load / solar / wind) from raw 15-min CSVs.

Raw files: D:/workspace/energy_data/raw/elia/elia_{task}_2020_2025.csv (semicolon-separated).
Output:    data/processed/elia_{task}_hourly.csv with columns [timestamp_utc, value_mw]

Aggregation rules (matching the paper's protocol):
  load  - column 'Total Load' (already national), hourly mean
  solar - rows with Region == 'Belgium' (national aggregate), 'Measured & Upscaled', hourly mean
  wind  - sum of 'Measured & Upscaled' over all rows (onshore + offshore, all regions,
          both Elia and DSO connections) per timestamp, then hourly mean
"""
import pandas as pd
from pathlib import Path

RAW = Path("D:/workspace/energy_data/raw/elia")
OUT = Path(__file__).resolve().parents[2] / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)


def load_raw(name: str, usecols: list[str]) -> pd.DataFrame:
    df = pd.read_csv(RAW / f"elia_{name}_2020_2025.csv", sep=";", usecols=usecols)
    df["Datetime"] = pd.to_datetime(df["Datetime"], utc=True)
    return df


def to_hourly(s: pd.Series) -> pd.Series:
    s = s.sort_index()
    s = s[~s.index.duplicated(keep="first")]
    return s.resample("1h").mean()


def main() -> None:
    # Load
    df = load_raw("load", ["Datetime", "Total Load"])
    load = to_hourly(df.set_index("Datetime")["Total Load"])

    # Solar: national aggregate row
    df = load_raw("solar", ["Datetime", "Region", "Measured & Upscaled"])
    df = df[df["Region"] == "Belgium"]
    solar = to_hourly(df.set_index("Datetime")["Measured & Upscaled"])

    # Wind: offshore-only (paper protocol, validated against published persistence
    # baselines: offshore 955 vs paper 960 on the 2024-01-14 test window) plus the
    # national total as an additional series for the extended benchmark.
    df = load_raw("wind", ["Datetime", "Offshore/onshore", "Measured & Upscaled"])
    off = df[df["Offshore/onshore"] == "Offshore"]
    wind_off = to_hourly(off.groupby("Datetime")["Measured & Upscaled"].sum())
    wind_tot = to_hourly(df.groupby("Datetime")["Measured & Upscaled"].sum())

    for name, s in [("load", load), ("solar", solar),
                    ("wind", wind_off), ("wind_total", wind_tot)]:
        out = s.rename("value_mw").to_frame()
        out.index.name = "timestamp_utc"
        path = OUT / f"elia_{name}_hourly.csv"
        out.to_csv(path)
        n_nan = int(out["value_mw"].isna().sum())
        print(f"{name:6s} {out.index.min()} -> {out.index.max()}  n={len(out)}  NaN={n_nan}")


if __name__ == "__main__":
    main()
