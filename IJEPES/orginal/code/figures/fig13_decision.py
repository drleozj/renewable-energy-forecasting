"""Figure 13 - practitioner decision aid, benchmark-scoped."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

from figstyle import C, W_FULL, apply_style, save

TEAL, ORANGE, GRAY, VIOLET = "#2B8A94", "#E28E2C", "#767676", "#9A4D8E"


def rbox(ax, x, y, w, h, text, face, tc="white", fs=6.1, weight="bold",
         edge="none"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.006,rounding_size=0.02",
                                facecolor=face, edgecolor=edge, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=tc, fontweight=weight)


def diamond(ax, cx, cy, w, h, text, fs=6.0):
    ax.add_patch(Polygon([(cx - w / 2, cy), (cx, cy + h / 2),
                          (cx + w / 2, cy), (cx, cy - h / 2)],
                         closed=True, facecolor="#FFFFFF", edgecolor="#4D4D4D",
                         lw=0.9))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
            color="#272727", fontweight="bold")


def arrow(ax, x0, y0, x1, y1, label=None, lx=0, ly=0, color="#767676"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                 mutation_scale=8, color=color, lw=1.0))
    if label:
        ax.text((x0 + x1) / 2 + lx, (y0 + y1) / 2 + ly, label, fontsize=5.9,
                color="#4D4D4D", ha="center",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                          edgecolor="none"))


def main() -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(W_FULL, 3.85))
    ax.set_xlim(0, 3.3)
    ax.set_ylim(0, 2.02)
    ax.axis("off")

    rbox(ax, 1.16, 1.88, 0.98, 0.13, "Day-ahead energy forecasting task",
         "#272727", fs=6.6)
    diamond(ax, 1.65, 1.60, 1.02, 0.28,
            "operational day-ahead forecast\navailable (TSO / vendor)?")
    arrow(ax, 1.65, 1.875, 1.65, 1.745)
    rbox(ax, 0.06, 1.48, 0.82, 0.24,
         "use it as the operating reference;\nrun challengers against it (it leads\n"
         "all history-only methods on all 4\ntasks, narrowly on load; Table 3)",
         "#FFFFFF", tc="#272727", fs=5.6, weight="normal", edge="#4D4D4D")
    arrow(ax, 1.13, 1.60, 0.90, 1.60, label="yes", ly=0.035)
    diamond(ax, 1.65, 1.175, 0.86, 0.30, "$\\geq$ 2-3 years of local\ntarget history?")
    arrow(ax, 1.65, 1.455, 1.65, 1.335, label="no", lx=0.09)

    # ---- left: yes, local data available ------------------------------------
    diamond(ax, 0.72, 1.175, 0.56, 0.26, "task?")
    arrow(ax, 1.215, 1.175, 1.005, 1.175, label="yes", ly=0.035)
    rbox(ax, 0.06, 0.78, 0.62, 0.235,
         "Wind\ntrain a local model; add\nNWP where available\n(0.1M LSTM beats zero-shot)",
         "#FFFFFF", tc="#272727", fs=5.7, weight="normal", edge=ORANGE)
    rbox(ax, 0.74, 0.78, 0.62, 0.235,
         "Load\nMSTL or quantile-head\nTSFM (no sig. difference;\nTSFM needs no tuning)",
         "#FFFFFF", tc="#272727", fs=5.7, weight="normal", edge=GRAY)
    rbox(ax, 0.40, 0.46, 0.62, 0.235,
         "Solar\nunivariate methods plateau;\nuse NWP irradiance\ncovariates",
         "#FFFFFF", tc="#272727", fs=5.7, weight="normal", edge="#C4A46A")
    arrow(ax, 0.55, 1.09, 0.37, 1.02)
    arrow(ax, 0.89, 1.09, 1.05, 1.02)
    arrow(ax, 0.72, 1.045, 0.71, 0.70)

    # ---- right: no local data ------------------------------------------------
    diamond(ax, 2.58, 1.175, 0.56, 0.26, "task?")
    arrow(ax, 2.085, 1.175, 2.295, 1.175, label="no", ly=0.035)
    rbox(ax, 1.92, 0.78, 0.62, 0.235,
         "Wind / Load / Price\nquantile-head TSFM\nzero-shot (Bolt or\nTimesFM 2.5)",
         "#FFFFFF", tc="#272727", fs=5.7, weight="normal", edge=TEAL)
    rbox(ax, 2.60, 0.78, 0.62, 0.235,
         "Solar\nTSFM zero-shot; expect\nmodest skill; only tested\nmethod above persistence",
         "#FFFFFF", tc="#272727", fs=5.7, weight="normal", edge=VIOLET)
    arrow(ax, 2.41, 1.09, 2.25, 1.02)
    arrow(ax, 2.75, 1.09, 2.90, 1.02)

    diamond(ax, 2.58, 0.545, 0.72, 0.24, "probabilistic\nforecast needed?")
    arrow(ax, 2.58, 0.775, 2.58, 0.67)
    rbox(ax, 1.92, 0.10, 0.62, 0.235,
         "yes: use native quantile\nhead (positive pinball skill\non all four GEFCom tracks;\navoid slow T5 sampling)",
         "#FFFFFF", tc="#272727", fs=5.7, weight="normal", edge=TEAL)
    rbox(ax, 2.60, 0.10, 0.62, 0.235,
         "no: point forecast =\nquantile 0.5; small model\nsuffices (small $\\approx$ base,\n2-3x cheaper)",
         "#FFFFFF", tc="#272727", fs=5.7, weight="normal", edge=TEAL)
    arrow(ax, 2.41, 0.475, 2.25, 0.34)
    arrow(ax, 2.75, 0.475, 2.90, 0.34)

    # ---- operational guidance strip -----------------------------------------
    rbox(ax, 0.06, 0.10, 1.30, 0.28, "", "#F5F7F5", edge=C["pos"])
    ax.text(0.115, 0.335, "Operational guidance (benchmark-scoped)", fontsize=6.3,
            fontweight="bold", color="#272727", va="center")
    for i, ln in enumerate([
            "context $\\geq$ 1 week (skill saturates at 1-2 weeks)",
            "no input normalization needed (built into Bolt / TimesFM 2.5)",
            "skip cheap few-shot corrections (they usually hurt)"]):
        ax.text(0.115, 0.278 - i * 0.062, "-  " + ln, fontsize=5.8,
                color="#3A3A3A", va="center")

    save(fig, "Figure_13")


if __name__ == "__main__":
    main()
