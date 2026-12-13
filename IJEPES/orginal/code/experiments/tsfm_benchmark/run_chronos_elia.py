"""Run Chronos-family models on the extended Elia benchmark (CPU-friendly).

Usage:
  python run_chronos_elia.py --model chronos-small --tasks solar wind load --year 2024
  python run_chronos_elia.py --model chronos-small --smoke   # 30-day paper window, validates vs Table 3

Outputs one CSV per (model, task, variant) into data/results_extended/:
  columns [origin, h0..h23 forecast], plus a summary line printed at the end.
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

MODEL_IDS = {
    "chronos-small": "amazon/chronos-t5-small",
    "chronos-base": "amazon/chronos-t5-base",
    "bolt-small": "amazon/chronos-bolt-small",
    "bolt-base": "amazon/chronos-bolt-base",
}


def load_pipeline(model: str):
    if model.startswith("bolt"):
        from chronos import BaseChronosPipeline
        return BaseChronosPipeline.from_pretrained(MODEL_IDS[model], device_map="cpu",
                                                   torch_dtype=torch.float32)
    from chronos import ChronosPipeline
    return ChronosPipeline.from_pretrained(MODEL_IDS[model], device_map="cpu",
                                           torch_dtype=torch.float32)


def predict_median(pipe, model: str, ctx: np.ndarray, horizon: int = 24) -> np.ndarray:
    t = torch.tensor(ctx, dtype=torch.float32).unsqueeze(0)
    if model.startswith("bolt"):
        q, _ = pipe.predict_quantiles(t, prediction_length=horizon, quantile_levels=[0.5])
        return q[0, :, 0].numpy()
    samples = pipe.predict(t, prediction_length=horizon, num_samples=20)
    return np.quantile(samples[0].numpy(), 0.5, axis=0)


def run(model: str, task: str, year: int, use_instnorm: bool, smoke: bool, context_h: int = 168) -> dict:
    torch.manual_seed(42)
    np.random.seed(42)
    s = load_series(task)
    pipe = load_pipeline(model)
    wins = list(daily_windows(s, year, context_h))
    if smoke:
        wins = [w for w in wins if w[0] >= pd.Timestamp(f"{year}-01-14", tz="UTC")][:30]

    rows, errs, pers_errs = [], [], []
    t0 = time.time()
    for d, ctx, tgt in wins:
        if use_instnorm:
            nctx, st = instnorm(ctx)
            pred = instnorm_inverse(predict_median(pipe, model, nctx), st)
        else:
            pred = predict_median(pipe, model, ctx)
        pred = np.maximum(pred, 0.0)          # non-negativity clip (paper protocol)
        if "solar" in task:
            # Nighttime zeroing without GHI: an hour-of-day that was zero on all 7
            # context days is astronomically dark; leakage-free proxy for GHI < 1 W/m2.
            night = (ctx.reshape(-1, 24) == 0.0).all(axis=0)
            pred[night] = 0.0
        errs.append(pred - tgt)
        pers_errs.append(persistence_forecast(ctx) - tgt)
        rows.append({"origin": d.isoformat(), **{f"h{i}": v for i, v in enumerate(pred)}})

    E, P = np.stack(errs), np.stack(pers_errs)
    variant = "instnorm" if use_instnorm else "raw"
    ctxtag = "" if context_h == 168 else f"_ctx{context_h}"
    tag = f"{model}_{task}_{year}_{variant}{ctxtag}{'_smoke' if smoke else ''}"
    pd.DataFrame(rows).to_csv(RESULTS / f"{tag}.csv", index=False)
    stat, p = dm_test(E, P)
    out = {"tag": tag, "n_days": len(E), "rmse": rmse(E), "mae": float(np.mean(np.abs(E))),
           "pers_rmse": rmse(P), "skill": skill(rmse(E), rmse(P)),
           "dm_stat": stat, "dm_p": p, "sec_per_window": (time.time() - t0) / len(E)}
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODEL_IDS))
    ap.add_argument("--tasks", nargs="+", default=["solar", "wind", "load"])
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--instnorm", action="store_true")
    ap.add_argument("--both-variants", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--context", type=int, default=168)
    args = ap.parse_args()

    summary = []
    for task in args.tasks:
        variants = [False, True] if args.both_variants else [args.instnorm]
        for v in variants:
            summary.append(run(args.model, task, args.year, v, args.smoke, args.context))
    pd.DataFrame(summary).to_csv(RESULTS / f"summary_{args.model}_{args.year}"
                                 f"{'_smoke' if args.smoke else ''}.csv", index=False)
