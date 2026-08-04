"""Figure 2 - the unified rolling evaluation protocol (with a real data window)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from figstyle import C, REPO, W_FULL, apply_style, panel_label, save


def pipeline_box(ax, x, w, title, sub, accent="#767676"):
    ax.add_patch(FancyBboxPatch((x, 0.06), w, 0.80,
                                boxstyle="round,pad=0.006,rounding_size=0.015",
                                edgecolor=accent, facecolor="#FBFBFB", lw=0.9))
    ax.text(x + w / 2, 0.70, title, ha="center", va="center", fontsize=5.5,
            fontweight="bold", color="#272727")
    ax.text(x + w / 2, 0.33, sub, ha="center", va="center", fontsize=5.1,
            color="#3A3A3A")


def main() -> None:
    apply_style()
    fig, (ax, axp) = plt.subplots(
        2, 1, figsize=(W_FULL, 2.9),
        gridspec_kw={"height_ratios": [1.35, 1.0], "hspace": 0.42})

    # --- panel a: rolling window on real data --------------------------------
    s = pd.read_csv(REPO / "data" / "processed" / "elia_load_hourly.csv",
                    parse_dates=["timestamp_utc"])
    s = s.set_index("timestamp_utc")["value_mw"]
    seg = s.loc["2024-03-04":"2024-03-14"] / 1000.0
    t = np.arange(len(seg))
    ax.plot(t, seg.to_numpy(), color="#4D4D4D", lw=0.8)

    o = 168
    # window of day d, drawn on the series
    ax.axvspan(0, o, ymax=0.70, color="#0F4D92", alpha=0.10)
    ax.axvspan(o, o + 24, ymax=0.70, color=C["univarlstm"], alpha=0.32)
    # window of day d+1: same shape, shifted exactly +24 h (thin strip above)
    ax.axvspan(24, o + 24, ymin=0.735, ymax=0.795, color="#0F4D92", alpha=0.18)
    ax.axvspan(o + 24, o + 48, ymin=0.735, ymax=0.795, color=C["univarlstm"],
               alpha=0.45)
    for xg in (24, o + 24):   # alignment guides make the +24 h shift explicit
        ax.axvline(xg, ymax=0.795, color="#9E9E9E", lw=0.6, ls=(0, (2, 2)))
    ax.annotate("", xy=(24, 10.94), xytext=(0, 10.94),
                arrowprops=dict(arrowstyle="->", lw=0.8, color="#4D4D4D",
                                shrinkA=0, shrinkB=0))
    ax.text(12, 11.13, "+24 h", ha="center", fontsize=5.8, color="#4D4D4D")
    ax.text(164, 10.94, "window of day d+1 (shifted +24 h)", fontsize=5.6,
            ha="right", va="center", color="#33424D",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white",
                      edgecolor="none", alpha=0.75))
    ax.annotate("", xy=(o, 11.55), xytext=(0, 11.55),
                arrowprops=dict(arrowstyle="<->", lw=0.8, color="#0F4D92"))
    ax.text(o / 2, 11.62, "context: 168 h (7 days)", ha="center", fontsize=6.2,
            color="#0F4D92")
    ax.annotate("", xy=(o + 24, 11.55), xytext=(o, 11.55),
                arrowprops=dict(arrowstyle="<->", lw=0.8,
                                color=C["univarlstm"]))
    ax.text(o + 12, 11.62, "24 h", ha="center", fontsize=6.2,
            color=C["univarlstm"])
    ax.text(o - 4, 8.05, "window of day d", fontsize=5.8, ha="right",
            color="#4D4D4D")
    ax.set_xlim(0, len(seg))
    ax.set_ylim(7.8, 11.9)
    ax.set_yticks([8, 9, 10, 11])
    ax.set_ylabel("Load (GW)", fontsize=6.5)
    ax.set_xticks([0, 48, 96, 144, 192, 240])
    ax.set_xticklabels(["0", "48", "96", "144", "192", "240"], fontsize=6)
    ax.set_xlabel("hours (Elia load, March 2024)  -  origins roll daily at "
                  "00:00 UTC  $\\to$  731 test days per series (2024+2025)",
                  fontsize=6.3)
    panel_label(ax, "a", x=-0.055)

    # --- panel b: pipeline ----------------------------------------------------
    axp.set_xlim(0, 3.30)
    axp.set_ylim(0, 1.0)
    axp.axis("off")
    steps = [
        (0.02, "Hourly series", "national aggregation;\nUTC; gaps $\\leq$3 h filled", "#4D4D4D"),
        (0.57, "Rolling windows", "168 h context $\\to$ 24 h;\nidentical for all models", "#0F4D92"),
        (1.12, "Seeded inference", "zero-shot TSFMs; local\nmodels; baselines", "#2B8A94"),
        (1.67, "Post-processing", "non-negativity clip;\nsolar night zeroing", "#9A4D8E"),
        (2.22, "Deterministic scores", "RMSE, MAE, skill vs.\n24-h persistence", C["univarlstm"]),
        (2.77, "Significance", "DM test vs. persistence\n(HLN-corrected)", "#272727"),
    ]
    xs = [s[0] for s in steps]
    for x, t1, t2, acc in steps:
        pipeline_box(axp, x, 0.46, t1, t2, acc)
    for x0, x1 in zip(xs[:-1], xs[1:]):
        axp.annotate("", xy=(x1 - 0.012, 0.46), xytext=(x0 + 0.472, 0.46),
                     arrowprops=dict(arrowstyle="-|>", mutation_scale=5,
                                     lw=0.9, color="#767676",
                                     shrinkA=0, shrinkB=0))
    panel_label(axp, "b", x=-0.019, y=0.95)

    save(fig, "Figure_2")


if __name__ == "__main__":
    main()
