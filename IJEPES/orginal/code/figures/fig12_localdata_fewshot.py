"""Figure 11 - the value of local data, and the futility of cheap corrections."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from figstyle import C, LABEL, RESULTS, W_FULL, apply_style, master, panel_label, save

KS = [1, 3, 7, 30]


def main() -> None:
    apply_style()
    df = master()
    df = df[(df["variant"] == "raw") & (df["ctx"] == 168)]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W_FULL, 2.7),
                                 gridspec_kw={"width_ratios": [1.25, 1.0],
                                              "wspace": 0.34})
    # panel a: UnivarLSTM vs best TSFM vs MSTL on the four Elia series
    tasks = ["solar", "wind", "wind_total", "load"]
    task_t = ["Solar", "Wind offshore", "Wind total", "Load"]
    x = np.arange(len(tasks))
    w = 0.26
    groups = [("univarlstm", "UnivarLSTM, 3y local data (0.1M)", C["univarlstm"]),
              ("best_tsfm", "Best zero-shot TSFM", C["bolt-base"]),
              ("mstl-autoarima", "MSTL+AutoARIMA", C["mstl-autoarima"])]
    for k, (key, lab, col) in enumerate(groups):
        vals = []
        for t in tasks:
            if key == "best_tsfm":
                sub = df[(df["task"] == t) & (df["model"].isin(
                    ["chronos-small", "chronos-base", "bolt-small",
                     "bolt-base", "timesfm25"]))]
                v = sub.groupby("model")["skill"].mean().max()
            else:
                sub = df[(df["task"] == t) & (df["model"] == key)]
                v = sub["skill"].mean()
            vals.append(v)
        a1.bar(x + (k - 1) * w, vals, width=w * 0.9, color=col,
               edgecolor="white", lw=0.4, label=lab)
        for xi, v in zip(x + (k - 1) * w, vals):
            a1.text(xi, v + 0.008, f"{v:+.2f}", ha="center", va="bottom",
                    fontsize=5.6)
    a1.axhline(0, color="#272727", lw=0.9)
    a1.set_xticks(x)
    a1.set_xticklabels(task_t, fontsize=6.8)
    a1.set_ylabel("Skill vs. 24-h persistence\n(mean of 2024 and 2025)")
    a1.set_ylim(-0.02, 0.60)
    a1.legend(loc="upper left", fontsize=6.0)
    a1.annotate("local data wins wind", xy=(0.74, 0.335), xytext=(1.15, 0.44),
                fontsize=6.3, color=C["univarlstm"],
                arrowprops=dict(arrowstyle="->", lw=0.8,
                                color=C["univarlstm"]))
    panel_label(a1, "a", x=-0.14)

    # panel b: few-shot corrections rarely help
    fs = pd.read_csv(RESULTS / "summary_fewshot_2024.csv")
    task_color = {"solar": "#E28E2C", "wind": "#2B8A94", "load": "#9A4D8E"}
    model_ls = {"chronos-small": "-", "bolt-small": "--", "timesfm25": ":"}
    for (m, t), g in fs.groupby(["model", "task"]):
        g = g.sort_values("K")
        a2.plot(range(len(KS)), g["improvement_pct"], color=task_color[t],
                ls=model_ls[m], lw=1.2, marker="o", ms=2.6, alpha=0.9)
    a2.axhline(0, color="#272727", lw=0.9)
    a2.axhspan(-35, 0, color="#FBEAE8", zorder=0)
    a2.text(0.03, -32.5, "correction hurts", fontsize=6.2, color=C["neg"],
            va="bottom")
    a2.set_xticks(range(len(KS)))
    a2.set_xticklabels([f"K={k}" for k in KS])
    a2.set_xlabel("Adaptation window (days)")
    a2.set_ylabel("RMSE improvement over zero-shot (%)")
    a2.set_ylim(-35, 12)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, lw=1.4, label=t.capitalize())
               for t, c in task_color.items()]
    handles += [Line2D([], [], color="#4D4D4D", ls=ls, lw=1.2,
                       label=LABEL[m].split(" (")[0])
                for m, ls in model_ls.items()]
    a2.legend(handles=handles, ncol=2, fontsize=5.6, loc="upper left",
              columnspacing=0.9, handlelength=1.6)
    panel_label(a2, "b", x=-0.20)

    save(fig, "Figure_12")


if __name__ == "__main__":
    main()
