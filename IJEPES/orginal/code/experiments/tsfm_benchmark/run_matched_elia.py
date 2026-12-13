"""Issuance-matched rerun (external-review P1): TSFM context truncated at
16:00 UTC on D-1 -- at or before the Elia TSO's 18:00 local-time day-ahead
publication under both winter (CET, 17:00 UTC) and summer (CEST, 16:00 UTC)
time -- so the zero-shot model never sees data unavailable at the operator's
issuance. Forecast horizon 32 h from the 16:00 origin; hours h8..h31 are the
target day's 00:00-23:00 UTC, i.e. an 8-32 h lead versus the TSO's 6-30 h
(the TSFM is, if anything, slightly disadvantaged).

Outputs {model}_{task}_{year}_matched16.csv with the same schema as the
midnight-origin files (origin = target day 00:00 UTC, h0..h23), so the
existing blend machinery applies unchanged.

Usage (GPU server):
  python run_matched_elia.py --model bolt-base --tasks solar wind wind_total load --year 2024
  python run_matched_elia.py --model timesfm25 --tasks solar wind wind_total load --year 2025
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, load_series, rmse

CONTEXT_H = 168
CUT_HOUR = 16          # UTC; conservative vs 18:00 Brussels in both DST regimes
HORIZON = 32           # 16:00 D-1 -> 24:00 D
SLICE = slice(8, 32)   # target-day hours 00-23 UTC


def matched_windows(s: pd.Series, year: int):
    """Yield (day, ctx_series, tgt_array): context 168h ending 16:00 UTC D-1."""
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D", tz="UTC")
    for d in days:
        origin = d - pd.Timedelta(hours=24 - CUT_HOUR)          # 16:00 on D-1
        ctx = s.loc[origin - pd.Timedelta(hours=CONTEXT_H):
                    origin - pd.Timedelta(hours=1)]
        tgt = s.loc[d: d + pd.Timedelta(hours=23)]
        if len(ctx) == CONTEXT_H and len(tgt) == 24 \
                and not ctx.isna().any() and not tgt.isna().any():
            yield d, ctx, tgt.to_numpy()


def night_mask(ctx: pd.Series) -> np.ndarray:
    """Hour-of-day dark mask from the 7 context days (timestamp-based, since
    the context is not aligned to 00:00)."""
    by_hour = ctx.groupby(ctx.index.hour).apply(lambda v: (v == 0.0).all())
    return np.array([bool(by_hour.get(h, False)) for h in range(24)])


def predict_bolt(ctxs: list[np.ndarray], device: str) -> np.ndarray:
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained(
        "amazon/chronos-bolt-base", device_map=device, torch_dtype=torch.float32)
    preds = []
    for i in range(0, len(ctxs), 64):
        batch = [torch.tensor(c, dtype=torch.float32) for c in ctxs[i:i + 64]]
        q, _ = pipe.predict_quantiles(batch, prediction_length=HORIZON,
                                      quantile_levels=[0.5])
        preds.append(q[:, :, 0].cpu().numpy())
    return np.concatenate(preds)


def predict_timesfm(ctxs: list[np.ndarray]) -> np.ndarray:
    import timesfm
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
        "google/timesfm-2.5-200m-pytorch")
    model.compile(timesfm.ForecastConfig(
        max_context=192, max_horizon=64, normalize_inputs=False,
        use_continuous_quantile_head=False, force_flip_invariance=True,
        infer_is_positive=True, fix_quantile_crossing=True,
        per_core_batch_size=32))
    preds = []
    for i in range(0, len(ctxs), 32):
        point, _q = model.forecast(horizon=HORIZON,
                                   inputs=[c.astype(np.float32) for c in ctxs[i:i + 32]])
        preds.append(np.asarray(point)[:, :HORIZON])
    return np.concatenate(preds).astype(np.float64)


def run(model: str, task: str, year: int, device: str) -> dict:
    torch.manual_seed(42)
    np.random.seed(42)
    s = load_series(task)
    wins = list(matched_windows(s, year))
    ctxs = [c.to_numpy() for _, c, _t in wins]

    t0 = time.time()
    P = predict_bolt(ctxs, device) if model == "bolt-base" else predict_timesfm(ctxs)
    P = np.maximum(P[:, SLICE], 0.0)

    rows, errs = [], []
    for (d, ctx, tgt), pred in zip(wins, P):
        if "solar" in task:
            pred = pred.copy()
            pred[night_mask(ctx)] = 0.0
        errs.append(pred - tgt)
        rows.append({"origin": d.isoformat(), **{f"h{i}": v for i, v in enumerate(pred)}})

    tag = f"{model}_{task}_{year}_matched16"
    pd.DataFrame(rows).to_csv(RESULTS / f"{tag}.csv", index=False)
    out = {"tag": tag, "n_days": len(errs), "rmse": rmse(np.stack(errs)),
           "sec_total": round(time.time() - t0, 1)}
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()},
          flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["bolt-base", "timesfm25"])
    ap.add_argument("--tasks", nargs="+",
                    default=["solar", "wind", "wind_total", "load"])
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    summary = [run(args.model, t, args.year, args.device) for t in args.tasks]
    pd.DataFrame(summary).to_csv(
        RESULTS / f"summary_matched16_{args.model}_{args.year}.csv", index=False)
