"""Freeze six pilot inputs using the unchanged original window selectors."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

BENCH = Path(__file__).resolve().parents[2]
ROOT = BENCH.parents[4]
sys.path.insert(0, str(BENCH))
from common import daily_windows, load_series
from run_gefcom_tsfm import ZONES, load_track_zone, baseline_quantiles, DECILES


def main():
    out = ROOT / 'revision/results/p2'
    out.mkdir(parents=True, exist_ok=True)
    counts, metadata, contexts, targets = [], [], [], []
    for series in ('solar', 'wind', 'wind_total', 'load', 'aemo_wind', 'dkasc_solar'):
        for year in ((2025,) if series == 'dkasc_solar' else (2024, 2025)):
            wins = list(daily_windows(load_series(series), year, 168))
            counts.append(dict(domain='point', series=series, year=year, zone=0, n_windows=len(wins)))
            if series in ('solar', 'wind', 'load') and year == 2024:
                d, c, t = wins[0]
                contexts.append(c); targets.append(t)
                metadata.append(dict(id=f'elia_{series}_2024_first', domain='point', series=series,
                                     year=year, zone=0, origin=d.isoformat(), source_index=-1,
                                     context_hours=168, horizon_hours=24))
    for track, zones in ZONES.items():
        for zone in zones:
            values, start, days = load_track_zone(track, zone)
            eligible = []
            for day in range(days):
                t = start + 24 * day
                c, y = values[t-168:t], values[t:t+24]
                if not np.isnan(c).any() and not np.isnan(y).any():
                    eligible.append((t, c, y))
            counts.append(dict(domain='gefcom', series=track, year=0, zone=zone, n_windows=len(eligible)))
            if zone == 1 and track in ('wind', 'solar', 'load'):
                t, c, y = eligible[0]
                contexts.append(c); targets.append(y)
                metadata.append(dict(id=f'gefcom_{track}_zone1_first', domain='gefcom', series=track,
                                     year=0, zone=1, origin=str(t), source_index=t,
                                     context_hours=168, horizon_hours=24))
                assert np.isfinite(baseline_quantiles(values, t, DECILES)).all()
    np.savez_compressed(out / 'pilot_input.npz', contexts=np.stack(contexts), targets=np.stack(targets))
    pd.DataFrame(metadata).to_csv(out / 'pilot_windows.csv', index=False)
    pd.DataFrame(counts).to_csv(out / 'workload_counts.csv', index=False)
    summary = dict(point_windows=sum(r['n_windows'] for r in counts if r['domain']=='point'),
                   gefcom_windows=sum(r['n_windows'] for r in counts if r['domain']=='gefcom'),
                   pilot_design='First eligible 2024 Elia solar/wind/load window; first eligible GEFCom solar/wind/load zone1 window.',
                   input_sha256=hashlib.sha256((out/'pilot_input.npz').read_bytes()).hexdigest(),
                   context_shape=list(np.stack(contexts).shape), target_shape=list(np.stack(targets).shape),
                   strict_no_covariates=True, smoke_results_are_not_benchmark_results=True)
    (out/'pilot_input_manifest.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
