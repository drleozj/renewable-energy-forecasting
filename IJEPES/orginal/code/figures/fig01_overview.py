"""Figure 1 - benchmark structure: datasets x models x protocols at a glance."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

from figstyle import C, W_FULL, apply_style, save


def card(ax, x, y, w, h, title, lines, accent, line_fs=6.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.008,rounding_size=0.018",
                                edgecolor="#D5D5D5", facecolor="#FBFBFB", lw=0.7))
    ax.add_patch(Rectangle((x, y), 0.022, h, facecolor=accent, edgecolor="none"))
    ax.text(x + 0.05, y + h - 0.045, title, ha="left", va="top",
            fontsize=6.9, fontweight="bold", color="#272727")
    for i, ln in enumerate(lines):
        ax.text(x + 0.05, y + h - 0.135 - i * 0.078, ln, ha="left", va="top",
                fontsize=line_fs, color="#3A3A3A")


def band_label(ax, y, text):
    ax.text(0.015, y, text, ha="center", va="center", fontsize=7.6,
            fontweight="bold", color="#767676", rotation=90)


def main() -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(W_FULL, 3.3))
    ax.set_xlim(-0.03, 3.30)
    ax.set_ylim(-0.02, 1.55)
    ax.axis("off")

    # Band 1: data
    band_label(ax, 1.285, "Data")
    card(ax, 0.07, 1.07, 1.00, 0.43, "Elia - Belgian grid (EU)",
         ["solar | wind offshore | wind total | load",
          "hourly 2020-2025; train 20-22, val 23",
          "held-out test: full 2024 and full 2025"], accent="#0F4D92")
    card(ax, 1.14, 1.07, 1.00, 0.43, "GEFCom2014 (US / EU / AU)",
         ["wind 10 zones | solar 3 plants | load | price",
          "Task-15 windows, rolling day-ahead",
          "probabilistic scoring (pinball loss)"], accent="#2B8A94")
    card(ax, 2.21, 1.07, 1.00, 0.43, "Australia - zero-shot transfer",
         ["DKASC Alice Springs desert PV site",
          "Coopers Gap wind farm (~450 MW)",
          "no target-domain training data"], accent="#9A4D8E")

    # Band 2: models
    band_label(ax, 0.74, "Models")
    card(ax, 0.07, 0.525, 1.00, 0.43, "Statistical baselines (5)",
         ["persistence 24h | seasonal-naive 168h",
          "climatology | MSTL+AutoARIMA",
          "physics GHI-slope (solar transfer)"], accent="#767676")
    card(ax, 1.14, 0.525, 1.00, 0.43, "TSFMs, zero-shot (5)",
         ["Chronos-T5 46M / 200M - token sampling",
          "Chronos-Bolt 48M / 205M - quantile head",
          "TimesFM 2.5 200M - quantile head"], accent="#0F4D92")
    card(ax, 2.21, 0.525, 1.00, 0.43, "Local deep learning (5)",
         ["UnivarLSTM 0.1M - 168h history only",
          "CNN-LSTM / LSTM-Attn - ERA5 grids",
          "+ oracle-weather variants"], accent=C["univarlstm"])

    # Band 3: evaluation
    band_label(ax, 0.20, "Evaluation")
    card(ax, 0.07, 0.0, 1.53, 0.40, "Deterministic protocol",
         ["identical rolling windows: 168h context, 24h horizon",
          "731 test days per series (2024+2025); skill vs. persistence",
          "Diebold-Mariano, HLN small-sample correction"], accent="#272727")
    card(ax, 1.68, 0.0, 1.53, 0.40, "Probabilistic + mechanism analyses",
         ["pinball skill at deciles (all models) and 99 quantiles",
          "context scan 24-336h | normalization | scale",
          "few-shot corrections | cross-year stability"], accent="#272727")

    for x0 in (0.57, 1.64, 2.71):
        ax.add_patch(FancyArrowPatch((x0, 1.062), (x0, 0.968),
                                     arrowstyle="-|>", mutation_scale=8,
                                     color="#9E9E9E", lw=1.0))
        ax.add_patch(FancyArrowPatch((x0, 0.517), (x0, 0.423),
                                     arrowstyle="-|>", mutation_scale=8,
                                     color="#9E9E9E", lw=1.0))

    ax.set_title("A two-year, three-continent benchmark of time series foundation "
                 "models for day-ahead energy forecasting",
                 fontsize=8.3, pad=4)
    save(fig, "Figure_1")


if __name__ == "__main__":
    main()
