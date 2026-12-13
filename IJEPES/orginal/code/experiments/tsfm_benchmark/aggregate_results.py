"""Consolidate every experiment into master tables for the paper.

Metrics are recomputed from the per-window forecast CSVs (the canonical artifacts),
not from the summary files (some of which were overwritten by later runs sharing a
filename). Outputs (data/results_extended/):
  master_deterministic.csv  one row per (model, task, year, variant, ctx)
  master_probabilistic.csv  GEFCom pinball rows
  pivot_skill.csv           model x (task, year) skill matrix (raw, ctx168)
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, daily_windows, dm_test, load_series, persistence_forecast, rmse, skill

TAG_RE = re.compile(
    r"^(?P<model>[A-Za-z0-9.+-]+(?:_lstm|_attn)?(?:_oracle)?)"
    r"_(?P<task>dkasc_solar|aemo_wind|wind_total|solar|wind|load)"
    r"_(?P<year>\d{4})(?:_(?P<variant>raw|instnorm|builtin))?(?:_ctx(?P<ctx>\d+))?$")

_SERIES_CACHE: dict = {}
_WINS_CACHE: dict = {}


def windows_for(task: str, year: int, ctx_h: int):
    key = (task, year, ctx_h)
    if key not in _WINS_CACHE:
        if task not in _SERIES_CACHE:
            _SERIES_CACHE[task] = load_series(task)
        _WINS_CACHE[key] = {d: (c, t) for d, c, t
                            in daily_windows(_SERIES_CACHE[task], year, ctx_h)}
    return _WINS_CACHE[key]


def evaluate(f: Path, model: str, task: str, year: int, variant: str, ctx: int) -> dict | None:
    fc = pd.read_csv(f, parse_dates=["origin"])
    wins = windows_for(task, year, ctx)
    hcols = [f"h{i}" for i in range(24)]
    errs, pers = [], []
    for _, row in fc.iterrows():
        w = wins.get(row["origin"])
        if w is None:
            continue
        c, t = w
        errs.append(row[hcols].to_numpy(dtype=float) - t)
        pers.append(persistence_forecast(c) - t)
    if len(errs) < 300:
        return None
    E, P = np.stack(errs), np.stack(pers)
    stat, p = dm_test(E, P)
    return {"model": model, "task": task, "year": year, "variant": variant,
            "ctx": ctx, "n_days": len(E), "rmse": rmse(E),
            "mae": float(np.mean(np.abs(E))), "pers_rmse": rmse(P),
            "skill": skill(rmse(E), rmse(P)), "dm_stat": stat, "dm_p": p}


def main() -> None:
    rows = []
    for f in sorted(RESULTS.glob("*.csv")):
        if f.name.startswith(("summary_", "gefcom_", "master_", "pivot_")):
            continue
        m = TAG_RE.match(f.stem)
        if not m or f.stem.endswith("_smoke"):
            continue
        d = m.groupdict()
        r = evaluate(f, d["model"], d["task"], int(d["year"]),
                     d["variant"] or "raw", int(d["ctx"] or 168))
        if r:
            rows.append(r)
    # DL models saved summaries only (unique filenames, never clobbered)
    for g in RESULTS.glob("summary_*lstm*.csv"):
        for _, r in pd.read_csv(g).iterrows():
            m = TAG_RE.match(str(r["tag"]))
            if not m:
                continue
            d = m.groupdict()
            rows.append({"model": d["model"], "task": d["task"], "year": int(d["year"]),
                         "variant": d["variant"] or "raw", "ctx": int(d["ctx"] or 168),
                         **{c: r[c] for c in ("n_days", "rmse", "mae", "pers_rmse",
                                              "skill", "dm_stat", "dm_p") if c in r}})
    det = pd.DataFrame(rows).drop_duplicates(
        subset=["model", "task", "year", "variant", "ctx"], keep="first")
    det = det.sort_values(["task", "year", "variant", "model"])
    det.to_csv(RESULTS / "master_deterministic.csv", index=False)

    prob = pd.concat([pd.read_csv(g).assign(src=g.stem)
                      for g in RESULTS.glob("gefcom_*.csv")], ignore_index=True)
    prob.to_csv(RESULTS / "master_probabilistic.csv", index=False)

    base = det[(det["variant"] == "raw") & (det["ctx"] == 168)]
    piv = base.pivot_table(index="model", columns=["task", "year"],
                           values="skill", aggfunc="first").round(3)
    piv.to_csv(RESULTS / "pivot_skill.csv")
    print(piv.to_string(max_cols=20))
    print(f"\nrows: deterministic={len(det)}, probabilistic={len(prob)}")


if __name__ == "__main__":
    main()
