"""Figure 5 - what the forecasts look like: example weeks and monthly skill."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments" / "tsfm_benchmark"))
from common import RESULTS, daily_windows, load_series, persistence_forecast
from figstyle import C, PREVIEW, W_FULL, apply_style, panel_label, save
import matplotlib.dates as mdates
sys.path.insert(0, str(Path.home()/".codex/skills/nature-figure/scripts"))
from audit_panel_alignment import require_matplotlib_panel_alignment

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
    apply_style(8)
    fig, axes = plt.subplots(2, 2, figsize=(W_FULL, 155/25.4),
                             gridspec_kw={"left": .10, "right": .98, "bottom": .16, "top": .80, "hspace": .55, "wspace": .26})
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
        ax_w.plot(x, actual, color="#272727", lw=1.3, label="Actual")
        ax_w.plot(x, week_series(pm) * scale, color=C[mkey], lw=1.0,
                  label=f"{mlab} (zero-shot)")
        ax_w.plot(x, week_series(pmstl) * scale, color="#767676", lw=0.9,
                  ls="--", label="MSTL+AutoARIMA")
        ax_w.plot(x, week_series(ptso) * scale, color=C["univarlstm"], lw=0.9,
                  ls=(0, (3, 1, 1, 1)), label="TSO day-ahead 18:00")
        ax_w.set_xticks(range(0, 169, 24))
        ax_w.set_xticklabels([f"{(WEEK[0]+pd.Timedelta(days=k)).strftime('%b %d')}"
                              for k in range(0, 8)], fontsize=7.0, rotation=0)
        ax_w.set_ylabel(ylab, fontsize=7.0)
        ax_w.legend(fontsize=7.0, ncol=2, loc="lower center", bbox_to_anchor=(.5,1.02),
                    columnspacing=0.8, handlelength=1.5)

        # monthly skill
        wins24 = {d: (c2, t2) for d, c2, t2 in daily_windows(s, 2024)}
        wins25 = {d: (c2, t2) for d, c2, t2 in daily_windows(s, 2025)}
        wins = {**wins24, **wins25}
        pers = {d: persistence_forecast(c2) - t2 for d, (c2, t2) in wins.items()}
        yearly=[]
        for f, col, ls, lab in [
                ((f"{stem}_2024_raw.csv" if "timesfm" not in stem
                  else f"{stem}_2024_raw_ctx168.csv"), C[mkey], "-", mlab),
                (tsfm_file, C[mkey], "-", None),
                (f"mstl-autoarima_{task}_2024.csv", "#767676", "--", "MSTL"),
                (f"mstl-autoarima_{task}_2025.csv", "#767676", "--", None),
                (f"tso-da6pm_{task}_2024.csv", C["univarlstm"], ":", "TSO"),
                (f"tso-da6pm_{task}_2025.csv", C["univarlstm"], ":", None)]:
            ms = monthly_skill(errmap(f, wins), pers)
            if lab is not None:
                first, label = ms, lab
                continue
            ms=pd.concat([first,ms]).sort_index()
            assert len(ms)==24 and ms.index.is_unique
            lab=label
            yearly.append(ms.rename(label))
            xs = [p.to_timestamp() for p in ms.index]
            ax_m.plot(xs, ms.values, color=col, ls=ls, lw=1.1,
                      label=lab, marker="o", ms=2.0)
        pd.concat(yearly,axis=1).to_csv(PREVIEW/f'Figure_5_{task}_monthly.csv')
        ax_m.axhline(0, color="#272727", lw=0.8)
        ax_m.set_ylabel("Monthly skill", fontsize=7.0)
        ax_m.legend(fontsize=7.0, ncol=3, loc="upper center", bbox_to_anchor=(.5,-.25),
                    columnspacing=0.8, handlelength=1.5)
        ax_m.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]))
        ax_m.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
        ax_m.tick_params(axis="x", labelsize=7)

    panel_label(a, "a", x=-.17, y=1.40)
    panel_label(b, "b", x=-.17, y=1.40)
    panel_label(c_, "c", x=-.17)
    panel_label(d_, "d", x=-.17)
    a.set_title("Example week, load (Jan 2025)", fontsize=8, pad=46)
    b.set_title("Example week, offshore wind (Jan 2025)", fontsize=8, pad=46)
    c_.set_title("Monthly skill, load (2024–2025)", fontsize=7.0)
    d_.set_title("Monthly skill, offshore wind (2024–2025)", fontsize=7.0)
    require_matplotlib_panel_alignment(fig,json_out=PREVIEW/"Figure_5.alignment.json",tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    save(fig, "Figure_5")


if __name__ == "__main__":
    main()
