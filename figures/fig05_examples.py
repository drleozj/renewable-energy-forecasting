"""Figure 5 - what the forecasts look like: example weeks and monthly skill."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "tsfm_benchmark"))
from common import RESULTS, daily_windows, load_series, persistence_forecast
from figstyle import C, W_FULL, apply_style, panel_label, save

WEEK = pd.date_range("2025-01-13", periods=7, freq="D", tz="UTC")


def preds(file):
    fc = pd.read_csv(RESULTS / file, parse_dates=["origin"])
    hc = [f"h{i}" for i in range(24)]
    return {r["origin"]: r[hc].to_numpy(dtype=float) for _, r in fc.iterrows()}


def week_series(pred_map):
    vals = []
    for d in WEEK:
        vals.append(pred_map.get(d, np.full(24, np.nan)))
    return np.concatenate(vals)


def monthly_skill(err_map, pers_map):
    idx = sorted(set(err_map) & set(pers_map))
    df = pd.DataFrame({"d": idx,
                       "se": [np.mean(err_map[d] ** 2) for d in idx],
                       "sp": [np.mean(pers_map[d] ** 2) for d in idx]})
    df["m"] = pd.to_datetime(df["d"]).dt.to_period("M")
    g = df.groupby("m")
    return 1 - np.sqrt(g["se"].mean() / g["sp"].mean())


def errmap(file, wins):
    pm = preds(file)
    return {d: pm[d] - t for d, (c, t) in wins.items() if d in pm}


def main() -> None:
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(W_FULL, 4.4),
                             gridspec_kw={"hspace": 0.52, "wspace": 0.24})
    (a, b), (c_, d_) = axes

    specs = [
        (a, c_, "load", "bolt-base_load", "bolt-base", "Chronos-Bolt-base", 1e-3, "Load (GW)"),
        (b, d_, "wind", "timesfm25_wind", "timesfm25", "TimesFM 2.5", 1.0, "Wind offshore (MW)"),
    ]
    for ax_w, ax_m, task, stem, mkey, mlab, scale, ylab in specs:
        s = load_series(task)
        tsfm_file = (f"{stem}_2025_raw.csv" if "timesfm" not in stem
                     else f"{stem}_2025_raw_ctx168.csv")
        pm = preds(tsfm_file)
        pmstl = preds(f"mstl-autoarima_{task}_2025.csv")
        ptso = preds(f"tso-da6pm_{task}_2025.csv")
        t0, t1 = WEEK[0], WEEK[-1] + pd.Timedelta(hours=23)
        actual = s.loc[t0:t1].to_numpy() * scale
        x = np.arange(len(actual))
        ax_w.plot(x, actual, color="#272727", lw=1.3, label="actual")
        ax_w.plot(x, week_series(pm) * scale, color=C[mkey], lw=1.0,
                  label=f"{mlab} (zero-shot)")
        ax_w.plot(x, week_series(pmstl) * scale, color="#767676", lw=0.9,
                  ls="--", label="MSTL+AutoARIMA")
        ax_w.plot(x, week_series(ptso) * scale, color=C["univarlstm"], lw=0.9,
                  ls=(0, (3, 1, 1, 1)), label="TSO day-ahead 18:00")
        ax_w.set_xticks(range(0, 169, 24))
        ax_w.set_xticklabels([f"{(WEEK[0]+pd.Timedelta(days=k)).strftime('%b %d')}"
                              for k in range(0, 8)], fontsize=5.6, rotation=0)
        ax_w.set_ylabel(ylab, fontsize=6.5)
        ax_w.legend(fontsize=5.3, ncol=2, loc="upper right",
                    columnspacing=0.8, handlelength=1.5)

        # monthly skill
        wins24 = {d: (c2, t2) for d, c2, t2 in daily_windows(s, 2024)}
        wins25 = {d: (c2, t2) for d, c2, t2 in daily_windows(s, 2025)}
        wins = {**wins24, **wins25}
        pers = {d: persistence_forecast(c2) - t2 for d, (c2, t2) in wins.items()}
        for f, col, ls, lab in [
                ((f"{stem}_2024_raw.csv" if "timesfm" not in stem
                  else f"{stem}_2024_raw_ctx168.csv"), C[mkey], "-", mlab),
                (tsfm_file, C[mkey], "-", None),
                (f"mstl-autoarima_{task}_2024.csv", "#767676", "--", "MSTL"),
                (f"mstl-autoarima_{task}_2025.csv", "#767676", "--", None),
                (f"tso-da6pm_{task}_2024.csv", C["univarlstm"], ":", "TSO"),
                (f"tso-da6pm_{task}_2025.csv", C["univarlstm"], ":", None)]:
            ms = monthly_skill(errmap(f, wins), pers)
            xs = [p.to_timestamp() for p in ms.index]
            ax_m.plot(xs, ms.values, color=col, ls=ls, lw=1.1,
                      label=lab, marker="o", ms=2.0)
        ax_m.axhline(0, color="#272727", lw=0.8)
        ax_m.set_ylabel("Monthly skill", fontsize=6.5)
        ax_m.legend(fontsize=5.3, ncol=3, loc="lower center",
                    columnspacing=0.8, handlelength=1.5)
        ax_m.tick_params(axis="x", labelsize=5.4)

    panel_label(a, "a", x=-0.10)
    panel_label(b, "b", x=-0.10)
    panel_label(c_, "c", x=-0.10)
    panel_label(d_, "d", x=-0.10)
    a.set_title("Example week, load (Jan 2025)", fontsize=7)
    b.set_title("Example week, wind offshore (Jan 2025)", fontsize=7)
    c_.set_title("Monthly skill, load (2024-2025)", fontsize=7)
    d_.set_title("Monthly skill, wind offshore (2024-2025)", fontsize=7)
    save(fig, "Figure_5")


if __name__ == "__main__":
    main()
