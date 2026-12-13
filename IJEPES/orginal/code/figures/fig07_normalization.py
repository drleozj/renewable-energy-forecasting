"""Figure 6 - instance normalization is a solved problem in modern TSFMs."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from figstyle import C, W_COL, apply_style, master, save

TASKS = ["solar", "wind", "wind_total", "load"]
TASK_T = ["Solar", "Wind\noffshore", "Wind\ntotal", "Load"]


def delta(df, model, task, year):
    r = df[(df["model"] == model) & (df["task"] == task) & (df["year"] == year)
           & (df["ctx"] == 168)]
    raw = r[r["variant"] == "raw"]["skill"]
    inn = r[r["variant"] == "instnorm"]["skill"]
    if len(raw) and len(inn):
        return inn.iloc[0] - raw.iloc[0]
    return np.nan


def main() -> None:
    apply_style()
    df = master()
    fig, ax = plt.subplots(figsize=(W_COL, 2.7))

    x = np.arange(len(TASKS))
    w = 0.34
    for k, (m, hatch) in enumerate([("chronos-small", None),
                                    ("chronos-base", "////")]):
        d24 = [delta(df, m, t, 2024) for t in TASKS]
        d25 = [delta(df, m, t, 2025) for t in TASKS]
        xs = x + (k - 0.5) * w
        colors = [C["neg"] if v < -0.02 else (C["pos"] if v > 0.02 else "#9E9E9E")
                  for v in d24]
        ax.bar(xs, d24, width=w * 0.9, color=colors, edgecolor="white",
               lw=0.4, hatch=hatch)
        ax.scatter(xs, d25, marker="o", s=13, facecolor="white",
                   edgecolor="#272727", linewidth=0.7, zorder=5)
        for xi, v, v25 in zip(xs, d24, d25):
            extreme = [v] if np.isnan(v25) else [v, v25]
            if v >= 0:
                ax.text(xi, max(extreme) + 0.018, f"{v:+.2f}", ha="center",
                        va="bottom", fontsize=5.6)
            else:
                ax.text(xi, min(extreme) - 0.018, f"{v:+.2f}", ha="center",
                        va="top", fontsize=5.6)

    ax.axhline(0, color="#272727", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(TASK_T, fontsize=6.8)
    ax.set_ylabel(r"$\Delta$ skill  (InstNorm $-$ raw)")
    ax.set_ylim(-0.68, 0.15)

    handles = [
        Patch(facecolor="#9E9E9E", label="Chronos-small"),
        Patch(facecolor="#9E9E9E", hatch="////", label="Chronos-base"),
        Line2D([], [], marker="o", ls="none", markerfacecolor="white",
               markeredgecolor="#272727", ms=4.5, label="2025 held-out year"),
    ]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(0.005, 0.55),
              fontsize=5.9, handlelength=1.3)
    ax.text(0.03, -0.44,
            "Bolt & TimesFM 2.5:\noutputs bit-identical under InstNorm\n"
            r"($\Delta \equiv 0$, affine-invariant by design)",
            fontsize=6.1, va="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#EAF2EA",
                      edgecolor=C["pos"], lw=0.7))
    ax.set_title("Per-window z-score normalization on Elia (bars: 2024)",
                 fontsize=7.3)
    save(fig, "Figure_7")


if __name__ == "__main__":
    main()
