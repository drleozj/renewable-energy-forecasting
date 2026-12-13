"""TimesFM 2.5 (200M) runner for the extended Elia benchmark. Requires GPU server.

Variants:
  raw      - normalize_inputs=False (faithful to the paper's zero-shot protocol)
  instnorm - per-window z-score wrapper (paper's InstNorm, Eq. 4)
  builtin  - TimesFM's own normalize_inputs=True

Usage:
  python run_timesfm_elia.py --tasks solar wind load --year 2024 --variants raw instnorm builtin
  python run_timesfm_elia.py --tasks load --context-scan 24 72 168 336 --variants raw --smoke
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (RESULTS, daily_windows, dm_test, instnorm, instnorm_inverse,
                    load_series, persistence_forecast, rmse, skill)

_MODEL_CACHE: dict = {}


def get_model(normalize_inputs: bool, context_h: int):
    import timesfm
    max_ctx = ((context_h + 31) // 32) * 32
    key = (normalize_inputs, max_ctx)
    if key not in _MODEL_CACHE:
        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            "google/timesfm-2.5-200m-pytorch")
        model.compile(timesfm.ForecastConfig(
            max_context=max(max_ctx, 64), max_horizon=64,
            normalize_inputs=normalize_inputs,
            use_continuous_quantile_head=False,
            force_flip_invariance=True, infer_is_positive=True,
            fix_quantile_crossing=True, per_core_batch_size=32))
        _MODEL_CACHE[key] = model
    return _MODEL_CACHE[key]


def run(task: str, year: int, variant: str, context_h: int, smoke: bool) -> dict:
    torch.manual_seed(42)
    np.random.seed(42)
    s = load_series(task)
    wins = list(daily_windows(s, year, context_h))
    if smoke:
        wins = [w for w in wins if w[0] >= pd.Timestamp(f"{year}-01-14", tz="UTC")][:30]

    model = get_model(normalize_inputs=(variant == "builtin"), context_h=context_h)
    ctxs, stats_list = [], []
    for _, ctx, _t in wins:
        if variant == "instnorm":
            nctx, st = instnorm(ctx)
            ctxs.append(nctx.astype(np.float32))
            stats_list.append(st)
        else:
            ctxs.append(ctx.astype(np.float32))

    t0 = time.time()
    preds = []
    for i in range(0, len(ctxs), 32):
        point, _q = model.forecast(horizon=24, inputs=ctxs[i:i + 32])
        preds.append(np.asarray(point)[:, :24])
    P = np.concatenate(preds).astype(np.float64)
    if variant == "instnorm":
        P = np.stack([instnorm_inverse(p, st) for p, st in zip(P, stats_list)])

    rows, errs, pers_errs = [], [], []
    for (d, ctx, tgt), pred in zip(wins, P):
        pred = np.maximum(pred, 0.0)
        if "solar" in task and context_h % 24 == 0:
            night = (ctx.reshape(context_h // 24, 24) == 0.0).all(axis=0)
            pred[night] = 0.0
        errs.append(pred - tgt)
        pers_errs.append(persistence_forecast(ctx) - tgt)
        rows.append({"origin": d.isoformat(), **{f"h{i}": v for i, v in enumerate(pred)}})

    E, PE = np.stack(errs), np.stack(pers_errs)
    tag = (f"timesfm25_{task}_{year}_{variant}_ctx{context_h}"
           f"{'_smoke' if smoke else ''}")
    pd.DataFrame(rows).to_csv(RESULTS / f"{tag}.csv", index=False)
    stat, p = dm_test(E, PE)
    out = {"tag": tag, "n_days": len(E), "rmse": rmse(E), "mae": float(np.mean(np.abs(E))),
           "pers_rmse": rmse(PE), "skill": skill(rmse(E), rmse(PE)),
           "dm_stat": stat, "dm_p": p,
           "sec_per_window": (time.time() - t0) / max(len(E), 1)}
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()},
          flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["solar", "wind", "load"])
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--variants", nargs="+", default=["raw"],
                    choices=["raw", "instnorm", "builtin"])
    ap.add_argument("--context-scan", nargs="+", type=int, default=[168])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    summary = []
    for ctx_h in args.context_scan:
        for task in args.tasks:
            for v in args.variants:
                summary.append(run(task, args.year, v, ctx_h, args.smoke))
    out = RESULTS / (f"summary_timesfm25_{args.year}{'_smoke' if args.smoke else ''}.csv")
    pd.DataFrame(summary).to_csv(out, index=False)
