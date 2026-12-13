"""Prepare GEFCom2014 track series for the probabilistic TSFM benchmark.

Protocol (documented for the paper): for each track, the evaluation period is the
Task-15 solution window; context/history comes from the Task-15 training file.
All series are stored as contiguous hourly rows; forecast origins are row-index
multiples of 24 relative to the verified test-start boundary, which sidesteps the
ambiguous unpadded date formats of the load/price tracks entirely.

Outputs (data/processed/gefcom/):
  {track}_zone{z}.csv  columns [row, value], plus gefcom_meta.json with
  test_start row index and n_test_days per track/zone.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

GEF = Path("D:/workspace/energy_data/raw/gefcom2014/GEFCom2014 Data")
OUT = Path(__file__).resolve().parents[2] / "data" / "processed" / "gefcom"
OUT.mkdir(parents=True, exist_ok=True)

META: dict = {}


def save(track: str, zone: int, history: np.ndarray, test: np.ndarray) -> None:
    """history = training tail (context source), test = solution values."""
    full = np.concatenate([history, test])
    df = pd.DataFrame({"row": np.arange(len(full)), "value": full})
    df.to_csv(OUT / f"{track}_zone{zone}.csv", index=False)
    META[f"{track}_zone{zone}"] = {
        "test_start": int(len(history)),
        "n_test_days": int(len(test) // 24),
        "n_total": int(len(full)),
    }
    assert len(test) % 24 == 0, f"{track} z{zone}: test not day-aligned ({len(test)})"


def wind() -> None:
    sol = pd.read_csv(GEF / "GEFCom2014-W_V2/Wind/Solution to Task 15/solution15_W.csv")
    base = GEF / "GEFCom2014-W_V2/Wind/Task 15/Task15_W_Zone1_10/Task15_W_Zone1_10"
    for z in range(1, 11):
        tr = pd.read_csv(base / f"Task15_W_Zone{z}.csv")
        hist = tr["TARGETVAR"].to_numpy(dtype=float)
        # training file ends where the solution begins; NaN tail (if any) trimmed
        n_nan_tail = np.isnan(hist[::-1]).argmin()
        hist = hist[: len(hist) - n_nan_tail] if n_nan_tail else hist
        test = sol[sol["ZONEID"] == z]["TARGETVAR"].to_numpy(dtype=float)
        save("wind", z, hist, test)


def solar() -> None:
    tr = pd.read_csv(GEF / "GEFCom2014-S_V2/Solar/Task 15/train15.csv")
    sol = pd.read_csv(GEF / "GEFCom2014-S_V2/Solar/Solution to Task 15/Solution to Task 15.csv")
    for z in (1, 2, 3):
        hist = tr[tr["ZONEID"] == z]["POWER"].to_numpy(dtype=float)
        test = sol[sol["ZONEID"] == z]["POWER"].to_numpy(dtype=float)
        save("solar", z, hist, test)


def load() -> None:
    tr = pd.read_csv(GEF / "GEFCom2014-L_V2/Load/Task 15/L15-train.csv")
    sol = pd.read_csv(GEF / "GEFCom2014-L_V2/Load/Solution to Task 15/solution15_L.csv")
    save("load", 1, tr["LOAD"].dropna().to_numpy(dtype=float),
         sol["LOAD"].to_numpy(dtype=float))


def price() -> None:
    # GEFCom price tasks target a single day each; a 1-day test set is too thin.
    # The Task-15 training file carries actual zonal prices through the eve of the
    # solution day, so we evaluate rolling day-ahead over the final 30 days of
    # actuals plus the solution day (31 test days total).
    tr = pd.read_csv(GEF / "GEFCom2014-P_V2/Price/Task 15/Task15_P.csv")
    sol = pd.read_csv(GEF / "GEFCom2014-P_V2/Price/Solution to Task15/Solution to Task15_P.csv")
    full = np.concatenate([tr["Zonal Price"].dropna().to_numpy(dtype=float),
                           sol["Zonal Price"].to_numpy(dtype=float)])
    boundary = len(full) - 31 * 24
    save("price", 1, full[:boundary], full[boundary:])


if __name__ == "__main__":
    wind()
    solar()
    load()
    price()
    (OUT / "gefcom_meta.json").write_text(json.dumps(META, indent=1))
    for k, v in META.items():
        print(k, v)
