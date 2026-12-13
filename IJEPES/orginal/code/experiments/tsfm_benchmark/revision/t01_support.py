"""T01-only paths and execution helpers; original benchmark remains read-only."""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
CODE = BENCH.parents[1]
ROOT = CODE.parents[2]
OUT = ROOT / "revision" / "results"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BENCH))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np
import pandas as pd
import torch
from common import daily_windows, load_series, persistence_forecast, rmse, mae, skill, dm_test
from run_chronos_elia import MODEL_IDS, predict_median
from run_gefcom_tsfm import TSFMQuantiles, ZONES, Q99, DECILES, load_track_zone, baseline_quantiles, pinball

THREADS = int(os.environ.get("T01_THREADS", "8"))
torch.set_num_threads(THREADS)


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def snapshot(model):
    base = Path.home() / ".cache/huggingface/hub" / ("models--" + MODEL_IDS[model].replace("/", "--"))
    ref = base / "refs/main"
    rev = ref.read_text().strip() if ref.exists() else sorted((base / "snapshots").iterdir())[0].name
    p = base / "snapshots" / rev
    if not p.exists():
        raise FileNotFoundError(f"No cached checkpoint for {model}: {p}")
    return p


def load_pipe(model):
    from chronos import BaseChronosPipeline, ChronosPipeline
    cls = ChronosPipeline if model.startswith("chronos") else BaseChronosPipeline
    return cls.from_pretrained(str(snapshot(model)), device_map="cpu", torch_dtype=torch.float32,
                               local_files_only=True)


def quantile_wrapper(model, pipe, samples=500):
    obj = TSFMQuantiles.__new__(TSFMQuantiles)
    obj.name, obj.pipe, obj.num_samples = model, pipe, samples
    return obj


def gef_windows(track, zone):
    series, start, days = load_track_zone(track, zone)
    for k in range(days):
        t = start + 24*k
        ctx, y = series[t-168:t], series[t:t+24]
        if not np.isnan(ctx).any() and not np.isnan(y).any():
            yield k, t, ctx, y, baseline_quantiles(series, t, DECILES)


def postprocess(pred, ctx, task):
    pred = np.maximum(pred, 0.0)
    if "solar" in task:
        pred[..., (ctx.reshape(-1, 24) == 0.0).all(axis=0)] = 0.0
    return pred


def atomic_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def point_rows(wins, preds):
    return pd.DataFrame([{"origin": d.isoformat(), **{f"h{i}": v for i,v in enumerate(p)}}
                         for (d,_,_),p in zip(wins, preds)])
