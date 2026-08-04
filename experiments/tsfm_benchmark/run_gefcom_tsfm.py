"""GEFCom2014 probabilistic benchmark for TSFMs (chronos sampling / bolt & timesfm quantiles).

Protocol: rolling day-ahead over the Task-15 evaluation window (see prepare_gefcom.py),
168h context, quantile forecasts scored by Pinball Loss. Chronos T5 models emit 99
empirical quantiles from 500 MC samples; Bolt and TimesFM 2.5 emit native deciles
(0.1..0.9). We therefore report pinball at deciles for every model (primary,
comparable across models) and pinball@99 for sampling models (secondary).

Baseline: hour-of-day empirical quantiles over the trailing 30 days ("climatological
persistence quantiles"), the standard benchmark of the GEFCom2014 competition.

Usage:
  python run_gefcom_tsfm.py --model chronos-small --tracks wind solar load price
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS

GEF = Path(__file__).resolve().parents[2] / "data" / "processed" / "gefcom"
META = json.loads((GEF / "gefcom_meta.json").read_text())
CONTEXT_H, HORIZON_H = 168, 24
DECILES = np.arange(0.1, 0.91, 0.1).round(2)
Q99 = (np.arange(1, 100) / 100.0).round(2)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ZONES = {"wind": range(1, 11), "solar": (1, 2, 3), "load": (1,), "price": (1,)}


def load_track_zone(track: str, zone: int) -> tuple[np.ndarray, int, int]:
    df = pd.read_csv(GEF / f"{track}_zone{zone}.csv")
    m = META[f"{track}_zone{zone}"]
    return df["value"].to_numpy(dtype=float), m["test_start"], m["n_test_days"]


def pinball(y: np.ndarray, qpred: np.ndarray, levels: np.ndarray) -> float:
    """y: (n,24); qpred: (n, Q, 24); levels: (Q,)"""
    diff = y[:, None, :] - qpred
    q = levels[None, :, None]
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def baseline_quantiles(series: np.ndarray, t0: int, levels: np.ndarray) -> np.ndarray:
    """Trailing-30-day same-hour empirical quantiles for the 24h starting at t0.

    nanquantile: GEFCom wind training tails contain interior NaNs; hours with at
    least one valid observation in the trailing window still yield a quantile.
    """
    hist = series[t0 - 30 * 24: t0].reshape(30, 24)
    return np.nanquantile(hist, levels, axis=0)  # (Q, 24)


class TSFMQuantiles:
    def __init__(self, model: str, num_samples: int = 500):
        self.name = model
        self.num_samples = num_samples
        if model.startswith("chronos"):
            from chronos import ChronosPipeline
            self.pipe = ChronosPipeline.from_pretrained(
                f"amazon/chronos-t5-{model.split('-')[1]}",
                device_map=DEVICE, torch_dtype=torch.float32)
        elif model.startswith("bolt"):
            from chronos import BaseChronosPipeline
            self.pipe = BaseChronosPipeline.from_pretrained(
                f"amazon/chronos-bolt-{model.split('-')[1]}",
                device_map=DEVICE, torch_dtype=torch.float32)
        elif model == "timesfm25":
            import timesfm
            self.tfm = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
                "google/timesfm-2.5-200m-pytorch")
            self.tfm.compile(timesfm.ForecastConfig(
                max_context=192, max_horizon=64, normalize_inputs=False,
                use_continuous_quantile_head=True, force_flip_invariance=True,
                infer_is_positive=True, fix_quantile_crossing=True,
                per_core_batch_size=32))

    def quantiles(self, ctx: np.ndarray, levels: np.ndarray) -> np.ndarray:
        """Return (Q, 24) quantile forecasts."""
        if self.name.startswith("chronos"):
            t = torch.tensor(ctx, dtype=torch.float32).unsqueeze(0)
            s = self.pipe.predict(t, prediction_length=HORIZON_H,
                                  num_samples=self.num_samples)
            return np.quantile(s[0].cpu().numpy(), levels, axis=0)
        if self.name.startswith("bolt"):
            t = torch.tensor(ctx, dtype=torch.float32).unsqueeze(0)
            q, _ = self.pipe.predict_quantiles(
                t, prediction_length=HORIZON_H, quantile_levels=list(levels))
            return q[0].cpu().numpy().T  # (24,Q)->(Q,24)
        point, q = self.tfm.forecast(horizon=HORIZON_H, inputs=[ctx.astype(np.float32)])
        qf = np.asarray(q)[0, :HORIZON_H, 1:10]  # cols 1..9 = deciles
        return qf.T  # (9,24)


def run(model: str, track: str, num_samples: int = 500) -> list[dict]:
    torch.manual_seed(42)
    np.random.seed(42)
    tsfm = TSFMQuantiles(model, num_samples)
    levels = Q99 if model.startswith("chronos") else DECILES
    out = []
    for zone in ZONES[track]:
        series, test_start, n_days = load_track_zone(track, zone)
        ys, qs, qs_dec, base_dec = [], [], [], []
        t0 = time.time()
        for k in range(n_days):
            t = test_start + 24 * k
            ctx, y = series[t - CONTEXT_H: t], series[t: t + 24]
            if np.isnan(ctx).any() or np.isnan(y).any():
                continue
            qp = np.maximum(tsfm.quantiles(ctx, levels), 0.0)
            if track == "solar":
                night = (ctx[-168:].reshape(7, 24) == 0.0).all(axis=0)
                qp[:, night] = 0.0
            ys.append(y)
            qs.append(qp)
            di = [np.abs(levels - d).argmin() for d in DECILES]
            qs_dec.append(qp[di])
            base_dec.append(baseline_quantiles(series, t, DECILES))
        Y, QD, BD = np.stack(ys), np.stack(qs_dec), np.stack(base_dec)
        pb_dec = pinball(Y, QD, DECILES)
        pb_base = pinball(Y, BD, DECILES)
        row = {"model": model, "track": track, "zone": zone, "n_days": len(Y),
               "pinball_dec": pb_dec, "pinball_dec_baseline": pb_base,
               "pinball_skill": 1 - pb_dec / pb_base,
               "sec_per_window": (time.time() - t0) / max(len(Y), 1)}
        if model.startswith("chronos"):
            row["pinball_99"] = pinball(Y, np.stack(qs), Q99)
        out.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()},
              flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["chronos-small", "chronos-base", "bolt-small",
                             "bolt-base", "timesfm25"])
    ap.add_argument("--tracks", nargs="+", default=["wind", "solar", "load", "price"])
    ap.add_argument("--num-samples", type=int, default=500,
                    help="MC sample count for chronos T5 models (ablation)")
    args = ap.parse_args()

    rows = []
    for tr in args.tracks:
        rows += run(args.model, tr, args.num_samples)
    df = pd.DataFrame(rows)
    df["num_samples"] = args.num_samples
    ns_tag = "" if args.num_samples == 500 else f"_ns{args.num_samples}"
    df.to_csv(RESULTS / f"gefcom_{args.model}{ns_tag}.csv", index=False)
    agg = df.groupby("track")[["pinball_skill"]].mean()
    print("track-mean pinball skill:", agg.to_dict()["pinball_skill"], flush=True)
