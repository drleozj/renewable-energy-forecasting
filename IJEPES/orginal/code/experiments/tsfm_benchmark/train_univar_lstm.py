"""Train the univariate LSTM (fair-input local baseline) and evaluate it.

Architecture (paper protocol): 2-layer LSTM, hidden 128, dropout 0.2, input =
168h history (z-scored by train stats), output = 24h forecast. Train 2020-2022
(hourly origins), validate 2023 (daily origins, early stopping), test 2024+2025
(daily origins, identical protocol to the TSFM runners).

Usage: python train_univar_lstm.py --tasks solar wind wind_total load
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
from common import (RESULTS, daily_windows, dm_test, load_series,
                    persistence_forecast, rmse, skill)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CTX, HOR = 168, 24


class UnivarLSTM(nn.Module):
    def __init__(self, hidden: int = 128):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Linear(hidden, HOR)

    def forward(self, x):                    # x: (B, 168)
        out, _ = self.lstm(x.unsqueeze(-1))
        return self.head(out[:, -1, :])      # (B, 24)


def hourly_origin_samples(s: pd.Series, start: str, end: str):
    arr = s.loc[start:end].to_numpy(dtype=np.float32)
    X, Y = [], []
    for i in range(CTX, len(arr) - HOR):
        x, y = arr[i - CTX: i], arr[i: i + HOR]
        if np.isnan(x).any() or np.isnan(y).any():
            continue
        X.append(x)
        Y.append(y)
    return np.stack(X), np.stack(Y)


def run(task: str) -> list[dict]:
    torch.manual_seed(42)
    np.random.seed(42)
    s = load_series(task)
    Xtr, Ytr = hourly_origin_samples(s, "2020-01-01", "2022-12-31")
    mu, sd = float(Xtr.mean()), float(Xtr.std())
    norm = lambda a: (a - mu) / sd

    model = UnivarLSTM().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.MSELoss()

    val = list(daily_windows(s, 2023))
    Xva = torch.tensor(norm(np.stack([c for _, c, _ in val])), dtype=torch.float32).to(DEVICE)
    Yva = torch.tensor(norm(np.stack([t for _, _, t in val])), dtype=torch.float32).to(DEVICE)

    ds = torch.utils.data.TensorDataset(
        torch.tensor(norm(Xtr), dtype=torch.float32),
        torch.tensor(norm(Ytr), dtype=torch.float32))
    dl = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=True)

    best, best_state, patience = np.inf, None, 0
    t0 = time.time()
    for epoch in range(60):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = float(lossf(model(Xva), Yva))
        if vloss < best - 1e-5:
            best, patience = vloss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 6:
                break
    model.load_state_dict(best_state)
    print(f"{task}: trained {epoch+1} epochs, val {best:.4f}, "
          f"{time.time()-t0:.0f}s", flush=True)
    torch.save({"state": best_state, "mu": mu, "sd": sd},
               RESULTS / f"univarlstm_{task}.pt")

    out = []
    model.eval()
    for year in (2024, 2025):
        wins = list(daily_windows(s, year))
        rows, errs, pers = [], [], []
        with torch.no_grad():
            X = torch.tensor(norm(np.stack([c for _, c, _ in wins])),
                             dtype=torch.float32).to(DEVICE)
            P = model(X).cpu().numpy() * sd + mu
        for (d, ctx, tgt), pred in zip(wins, P):
            pred = np.maximum(pred, 0.0)
            if "solar" in task:
                night = (ctx.reshape(7, 24) == 0.0).all(axis=0)
                pred[night] = 0.0
            errs.append(pred - tgt)
            pers.append(persistence_forecast(ctx) - tgt)
            rows.append({"origin": d.isoformat(), **{f"h{i}": v for i, v in enumerate(pred)}})
        E, PE = np.stack(errs), np.stack(pers)
        tag = f"univarlstm_{task}_{year}"
        pd.DataFrame(rows).to_csv(RESULTS / f"{tag}.csv", index=False)
        stat, p = dm_test(E, PE)
        r = {"tag": tag, "n_days": len(E), "rmse": rmse(E),
             "mae": float(np.mean(np.abs(E))), "pers_rmse": rmse(PE),
             "skill": skill(rmse(E), rmse(PE)), "dm_stat": stat, "dm_p": p}
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()},
              flush=True)
        out.append(r)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["solar", "wind", "wind_total", "load"])
    args = ap.parse_args()
    res = []
    for t in args.tasks:
        res += run(t)
    pd.DataFrame(res).to_csv(RESULTS / "summary_univarlstm.csv", index=False)
