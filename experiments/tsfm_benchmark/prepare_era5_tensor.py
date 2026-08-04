"""Build the ERA5 Belgium feature tensor for covariate-armed DL baselines.

Channels (11): u10, v10, u100, v100, t2m, tcc, sp, d2m, ssrd (W/m2), ws10, ws100.
Grid 9x16, hourly 2020-2025. Outputs:
  data/processed/era5_belgium_tensor.npy   (T, 11, 9, 16) float32
  data/processed/era5_time_index.csv       timestamp_utc per row
"""
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

RAW = Path("D:/workspace/energy_data/raw/era5")
OUT = Path(__file__).resolve().parents[2] / "data" / "processed"
INSTANT = ["u10", "v10", "u100", "v100", "t2m", "tcc", "sp", "d2m"]


def month_block(year: int, month: int) -> tuple[np.ndarray, pd.DatetimeIndex]:
    di = xr.open_dataset(RAW / f"era5_belgium_{year}_{month:02d}_instant.nc")
    da = xr.open_dataset(RAW / f"era5_belgium_{year}_{month:02d}_accum.nc")
    t = pd.DatetimeIndex(di["valid_time"].values, tz="UTC")
    chans = [di[v].values.astype(np.float32) for v in INSTANT]
    ssrd = (da["ssrd"].values.astype(np.float32) / 3600.0)  # J/m2 per hour -> W/m2
    chans.append(ssrd)
    ws10 = np.sqrt(chans[0] ** 2 + chans[1] ** 2)
    ws100 = np.sqrt(chans[2] ** 2 + chans[3] ** 2)
    chans += [ws10, ws100]
    di.close()
    da.close()
    return np.stack(chans, axis=1), t  # (T, 11, 9, 16)


def main() -> None:
    blocks, times = [], []
    for year in range(2020, 2026):
        for month in range(1, 13):
            f = RAW / f"era5_belgium_{year}_{month:02d}_instant.nc"
            if not f.exists():
                print(f"missing {year}-{month:02d}, stopping")
                break
            x, t = month_block(year, month)
            blocks.append(x)
            times.append(t)
        print(f"{year} done", flush=True)
    X = np.concatenate(blocks)
    T = times[0].append(times[1:])
    assert (pd.Series(T).diff().dropna() == pd.Timedelta(hours=1)).all(), "time gaps!"
    np.save(OUT / "era5_belgium_tensor.npy", X)
    pd.DataFrame({"timestamp_utc": T}).to_csv(OUT / "era5_time_index.csv", index=False)
    print("tensor:", X.shape, X.dtype, f"{X.nbytes/1e6:.0f} MB",
          "span:", T.min(), "->", T.max())


if __name__ == "__main__":
    main()
