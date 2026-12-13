"""Figure 5 - hero: the wind sweet spot replicates across datasets, continents, years."""
import numpy as np
import matplotlib.pyplot as plt

from figstyle import C, LABEL, W_FULL, apply_style, master, master_prob, panel_label, save

TSFMS = ["chronos-small", "chronos-base", "bolt-small", "bolt-base", "timesfm25"]
GROUPS = [("wind", 2024, "Elia offshore\n2024"), ("wind", 2025, "Elia offshore\n2025"),
          ("wind_total", 2024, "Elia total\n2024"), ("wind_total", 2025, "Elia total\n2025"),
          ("aemo_wind", 2024, "AEMO farm\n2024"), ("aemo_wind", 2025, "AEMO farm\n2025")]
BEST_STAT = {"wind": "mstl-autoarima", "wind_total": "mstl-autoarima",
             "aemo_wind": "climatology"}


def main() -> None:
    apply_style()
    df = master()
    df = df[(df["variant"] == "raw") & (df["ctx"] == 168)]

    fig, (ax, axp) = plt.subplots(
        1, 2, figsize=(W_FULL, 2.7), gridspec_kw={"width_ratios": [3.1, 1.0],
                                                  "wspace": 0.24})
    x = np.arange(len(GROUPS))
    w = 0.15
    for k, m in enumerate(TSFMS):
        vals, sig = [], []
        for t, y, _ in GROUPS:
            r = df[(df["model"] == m) & (df["task"] == t) & (df["year"] == y)]
            vals.append(r["skill"].iloc[0] if len(r) else np.nan)
            sig.append(len(r) and r["dm_p"].iloc[0] < 0.01)
        b = ax.bar(x + (k - 2) * w, vals, width=w * 0.92, color=C[m],
                   edgecolor="white", linewidth=0.4, label=LABEL[m])
        for xi, v, s in zip(x + (k - 2) * w, vals, sig):
            if s:
                ax.text(xi, v + 0.008, "*", ha="center", va="bottom", fontsize=6.5)

    for j, (t, y, _) in enumerate(GROUPS):
        r = df[(df["model"] == BEST_STAT[t]) & (df["task"] == t) & (df["year"] == y)]
        if len(r):
            ax.plot([j - 0.38, j + 0.38], [r["skill"].iloc[0]] * 2,
                    color="#4D4D4D", lw=1.1, ls=(0, (4, 2)),
                    label="Best statistical baseline" if j == 0 else None)
    ax.axhline(0, color="#272727", lw=0.9)
    ax.text(len(GROUPS) - 0.42, 0.006, "persistence", fontsize=6,
            color="#272727", ha="right", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels([g[2] for g in GROUPS], fontsize=6.8)
    ax.set_ylabel("Skill vs. 24-h persistence")
    ax.set_ylim(-0.02, 0.40)
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0.0, 1.16),
              columnspacing=1.0, handlelength=1.2, handletextpad=0.5)
    panel_label(ax, "a", x=-0.075)

    # panel b: GEFCom wind zones, probabilistic replication
    pr = master_prob()
    pr = pr[pr["track"] == "wind"]
    models = ["chronos-small", "chronos-base", "bolt-small", "timesfm25"]
    src_map = {"gefcom_chronos-small": "chronos-small",
               "gefcom_chronos-base": "chronos-base",
               "gefcom_bolt-small": "bolt-small",
               "gefcom_timesfm25": "timesfm25"}
    pr["model_key"] = pr["src"].map(src_map)
    rng = np.random.default_rng(0)
    for k, m in enumerate(models):
        z = pr[pr["model_key"] == m]["pinball_skill"].to_numpy()
        xj = k + rng.uniform(-0.10, 0.10, len(z))
        axp.scatter(xj, z, s=9, color=C[m], alpha=0.85, linewidths=0)
        axp.plot([k - 0.22, k + 0.22], [np.nanmean(z)] * 2, color="#272727", lw=1.2)
    axp.axhline(0, color="#272727", lw=0.9)
    axp.set_xticks(range(len(models)))
    axp.set_xticklabels(["Chr-S", "Chr-B", "Bolt-S", "TFM2.5"], fontsize=6.5)
    axp.set_ylabel("Pinball skill (GEFCom wind, 10 zones)", fontsize=6.6)
    panel_label(axp, "b", x=-0.30)
    axp.set_title("Probabilistic replication", fontsize=7, pad=3)

    save(fig, "Figure_6")


if __name__ == "__main__":
    main()
