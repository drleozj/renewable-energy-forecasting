"""Required 3 x (GEFCom 500 paths + Elia 20 paths) CPU timing per T5 model."""
import gc
import json
import time
import importlib.metadata
from t01_support import *


def main():
    rows = []
    for model in ("chronos-small", "chronos-base"):
        seed_all(42)
        t = time.perf_counter()
        pipe = load_pipe(model)
        load_s = time.perf_counter()-t
        tfm = quantile_wrapper(model, pipe)
        print(f"LOADED {model} {load_s:.2f}s threads={THREADS}", flush=True)
        for protocol, wins in [("GEFCom_500", list(gef_windows("wind", 1))[:3]),
                               ("Elia_20", list(daily_windows(load_series("wind"), 2024))[:3])]:
            for j,w in enumerate(wins):
                t = time.perf_counter()
                p = tfm.quantiles(w[2], Q99) if protocol == "GEFCom_500" else predict_median(pipe, model, w[1])
                sec = time.perf_counter()-t
                rows.append(dict(model=model, protocol=protocol, window=j, seconds=sec,
                                 load_seconds=load_s, threads=THREADS, seed=42,
                                 finite=bool(np.isfinite(p).all()), checkpoint=str(snapshot(model))))
                atomic_csv(pd.DataFrame(rows), OUT/"cpu_pilot.csv")
                print(rows[-1], flush=True)
        del pipe, tfm
        gc.collect()
    tasks = [(s,y) for s in ("wind","load","solar","wind_total","aemo_wind") for y in (2024,2025)] + [("dkasc_solar",2025)]
    counts = {f"{s}_{y}":len(list(daily_windows(load_series(s),y))) for s,y in tasks}
    ngef = sum(len(list(gef_windows(tr,z))) for tr,zs in ZONES.items() for z in zs)
    frame = pd.DataFrame(rows)
    est = {"gef_windows_per_seed_model":ngef,"point_counts":counts,"threads":THREADS,
           "versions":{x:importlib.metadata.version(x) for x in ["torch","chronos-forecasting","transformers","numpy","pandas"]}}
    est["E1_hours"] = float(sum(frame.query("protocol == 'GEFCom_500'").groupby("model").seconds.mean())*ngef*5/3600)
    est["E2_full_hours"] = float(sum(frame.query("protocol == 'Elia_20'").groupby("model").seconds.mean())*sum(counts.values())*4/3600)
    est["E2_first_three_hours"] = float(sum(frame.query("protocol == 'Elia_20'").groupby("model").seconds.mean())*sum(n for k,n in counts.items() if k.startswith(("wind_202","load_202","solar_202")))*4/3600)
    est["E2_downgrade"] = est["E2_full_hours"] > 30
    (OUT/"cpu_estimate.json").write_text(json.dumps(est,indent=2),encoding="utf-8")
    print(json.dumps(est,indent=2),flush=True)


if __name__ == "__main__":
    main()
