"""Recompute GEFCom baseline pinball with nanquantile and patch the result CSVs.

Model pinball values are untouched; only pinball_dec_baseline and pinball_skill
are rewritten. The window-keep rule replicates the model runs exactly (skip when
the 168h context or the 24h target contains NaN), so day sets match.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_gefcom_tsfm import (CONTEXT_H, DECILES, ZONES, baseline_quantiles,
                             load_track_zone, pinball)
from common import RESULTS


def baseline_for(track: str, zone: int) -> tuple[float, int]:
    series, test_start, n_days = load_track_zone(track, zone)
    ys, bqs = [], []
    for k in range(n_days):
        t = test_start + 24 * k
        ctx, y = series[t - CONTEXT_H: t], series[t: t + 24]
        if np.isnan(ctx).any() or np.isnan(y).any():
            continue
        bq = baseline_quantiles(series, t, DECILES)
        if np.isnan(bq).any():
            continue
        ys.append(y)
        bqs.append(bq)
    return pinball(np.stack(ys), np.stack(bqs), DECILES), len(ys)


if __name__ == "__main__":
    base = {}
    for track, zones in ZONES.items():
        for z in zones:
            pb, n = baseline_for(track, z)
            base[(track, z)] = pb
            print(f"{track} zone{z}: baseline pinball={pb:.4f} over n={n} days")

    for f in sorted(RESULTS.glob("gefcom_*.csv")):
        if "fixed" in f.name:
            continue
        df = pd.read_csv(f)
        df["pinball_dec_baseline"] = [base[(t, z)] for t, z in zip(df["track"], df["zone"])]
        df["pinball_skill"] = 1 - df["pinball_dec"] / df["pinball_dec_baseline"]
        df.to_csv(f, index=False)
        agg = df.groupby("track")["pinball_skill"].mean().round(4)
        print(f.name, agg.to_dict())
