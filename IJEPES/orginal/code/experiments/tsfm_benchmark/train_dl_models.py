"""Train covariate-armed DL baselines (CNN-LSTM, LSTM-Attention) on ERA5 grids.

Protocol: input = past 24h of ERA5 Belgium grids (11ch, 9x16, z-scored per channel
on train), output = next 24h of 4 targets (solar, wind offshore, wind_total, load;
z-scored per target). Train 2020-2022 hourly origins, val 2023 daily (early stop),
test 2024/2025 daily windows identical to the TSFM runners. GPU recommended.

Usage: python train_dl_models.py --models cnn_lstm lstm_attn
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (PROCESSED, RESULTS, daily_windows, dm_test, load_series,
                    persistence_forecast, rmse, skill)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TASKS = ["solar", "wind", "wind_total", "load"]
IN_H, OUT_H = 24, 24


class CNNLSTM(nn.Module):
    def __init__(self, in_ch: int = 11, n_targets: int = 4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True))
        self.pool = nn.AdaptiveAvgPool2d((4, 8))
        self.fc = nn.Linear(256 * 4 * 8, 256)
        self.lstm = nn.LSTM(256, 128, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Linear(128, OUT_H * n_targets)
        self.n_targets = n_targets

    def forward(self, x):                       # (B, T, C, H, W)
        B, T = x.shape[:2]
        z = self.conv(x.flatten(0, 1))
        z = self.fc(self.pool(z).flatten(1)).reshape(B, T, -1)
        out, _ = self.lstm(z)
        return self.head(out[:, -1]).reshape(B, OUT_H, self.n_targets)


class LSTMAttn(nn.Module):
    def __init__(self, in_ch: int = 11, n_targets: int = 4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True))
        self.pool = nn.AdaptiveAvgPool2d((4, 8))
        self.fc = nn.Linear(128 * 4 * 8, 256)
        self.lstm = nn.LSTM(256, 128, num_layers=2, batch_first=True,
                            dropout=0.1, bidirectional=True)
        self.attn = nn.MultiheadAttention(256, num_heads=4, batch_first=True)
        self.head = nn.Linear(256, OUT_H * n_targets)
        self.n_targets = n_targets

    def forward(self, x):
        B, T = x.shape[:2]
        z = self.conv(x.flatten(0, 1))
        z = self.fc(self.pool(z).flatten(1)).reshape(B, T, -1)
        h, _ = self.lstm(z)
        a, _ = self.attn(h, h, h)
        return self.head(a[:, -1]).reshape(B, OUT_H, self.n_targets)


class GridDataset(torch.utils.data.Dataset):
    """Lazy windows over the big ERA5 tensor + target matrix.

    oracle=False: input = ERA5 over [t-24h, t)   (weather history)
    oracle=True:  input = ERA5 over [t, t+24h)   (perfect day-ahead NWP upper bound)
    """

    def __init__(self, era5, targets, origins, oracle: bool = False):
        self.era5, self.targets, self.origins, self.oracle = era5, targets, origins, oracle

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, i):
        t = self.origins[i]
        lo, hi = (t, t + OUT_H) if self.oracle else (t - IN_H, t)
        return (torch.from_numpy(self.era5[lo: hi]),
                torch.from_numpy(self.targets[t: t + OUT_H]))


def main(models: list[str]) -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    era5 = np.load(PROCESSED / "era5_belgium_tensor.npy", mmap_mode="r")
    tidx = pd.DatetimeIndex(pd.to_datetime(
        pd.read_csv(PROCESSED / "era5_time_index.csv")["timestamp_utc"], utc=True))
    tpos = {ts: i for i, ts in enumerate(tidx)}

    series = {t: load_series(t).reindex(tidx) for t in TASKS}
    Y = np.stack([series[t].to_numpy(dtype=np.float32) for t in TASKS], axis=1)

    def year_origins(lo: str, hi: str, daily: bool):
        sel = []
        for i, ts in enumerate(tidx):
            if not (lo <= str(ts) < hi):
                continue
            if daily and ts.hour != 0:
                continue
            if i < IN_H or i + OUT_H > len(tidx):
                continue
            if np.isnan(Y[i - IN_H: i + OUT_H]).any():
                continue
            sel.append(i)
        return sel

    tr_o = year_origins("2020-06-01", "2023-01-01", daily=False)
    va_o = year_origins("2023-01-01", "2024-01-01", daily=True)

    ch_mu = era5[tr_o[0]: tr_o[-1]: 24].mean(axis=(0, 2, 3), keepdims=True)
    ch_sd = era5[tr_o[0]: tr_o[-1]: 24].std(axis=(0, 2, 3), keepdims=True) + 1e-6
    split = tpos[pd.Timestamp("2023-01-01", tz="UTC")]
    y_mu = np.nanmean(Y[:split], axis=0)
    y_sd = np.nanstd(Y[:split], axis=0) + 1e-6

    era5_n = ((era5 - ch_mu) / ch_sd).astype(np.float32)   # materialized once (~333MB)
    Yn = ((Y - y_mu) / y_sd).astype(np.float32)

    for name in models:
        oracle = name.endswith("_oracle")
        arch = name.replace("_oracle", "")
        model = (CNNLSTM() if arch == "cnn_lstm" else LSTMAttn()).to(DEVICE)
        n_par = sum(p.numel() for p in model.parameters()) / 1e6
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        lossf = nn.MSELoss()
        dl = torch.utils.data.DataLoader(GridDataset(era5_n, Yn, tr_o, oracle),
                                         batch_size=64, shuffle=True, num_workers=2)

        def in_slice(i):
            return era5_n[i: i + OUT_H] if oracle else era5_n[i - IN_H: i]

        Xva = torch.stack([torch.from_numpy(in_slice(i)) for i in va_o]).to(DEVICE)
        Yva = torch.stack([torch.from_numpy(Yn[i: i + OUT_H]) for i in va_o]).to(DEVICE)

        best, best_state, patience = np.inf, None, 0
        t0 = time.time()
        for epoch in range(40):
            model.train()
            for xb, yb in dl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                opt.zero_grad()
                lossf(model(xb), yb).backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                v = float(lossf(model(Xva), Yva))
            if v < best - 1e-5:
                best, patience = v, 0
                best_state = {k: p.clone() for k, p in model.state_dict().items()}
            else:
                patience += 1
                if patience >= 5:
                    break
        model.load_state_dict(best_state)
        torch.save(best_state, RESULTS / f"{name}.pt")
        print(f"{name} ({n_par:.2f}M): {epoch+1} epochs, val {best:.4f}, "
              f"{(time.time()-t0)/60:.1f} min", flush=True)

        rows = []
        for year in (2024, 2025):
            te_o = year_origins(f"{year}-01-01", f"{year+1}-01-01", daily=True)
            with torch.no_grad():
                preds = []
                for i in range(0, len(te_o), 128):
                    xb = torch.stack([torch.from_numpy(in_slice(j))
                                      for j in te_o[i: i + 128]]).to(DEVICE)
                    preds.append(model(xb).cpu().numpy())
            P = np.concatenate(preds) * y_sd + y_mu          # (n, 24, 4)
            for k, task in enumerate(TASKS):
                s = series[task]
                errs, pers = [], []
                for j, i0 in enumerate(te_o):
                    tgt = Y[i0: i0 + OUT_H, k]
                    ctx = Y[i0 - 168: i0, k]
                    if np.isnan(ctx).any():
                        continue
                    pred = np.maximum(P[j, :, k], 0.0)
                    if "solar" in task:
                        night = (ctx.reshape(7, 24) == 0.0).all(axis=0)
                        pred[night] = 0.0
                    errs.append(pred - tgt)
                    pers.append(ctx[-24:] - tgt)
                E, PE = np.stack(errs), np.stack(pers)
                stat, p = dm_test(E, PE)
                r = {"tag": f"{name}_{task}_{year}", "n_days": len(E),
                     "rmse": rmse(E), "mae": float(np.mean(np.abs(E))),
                     "pers_rmse": rmse(PE), "skill": skill(rmse(E), rmse(PE)),
                     "dm_stat": stat, "dm_p": p}
                print({k2: (round(v2, 3) if isinstance(v2, float) else v2)
                       for k2, v2 in r.items()}, flush=True)
                rows.append(r)
        pd.DataFrame(rows).to_csv(RESULTS / f"summary_{name}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["cnn_lstm", "lstm_attn"])
    args = ap.parse_args()
    main(args.models)
