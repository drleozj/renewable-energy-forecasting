"""Figure 3 - three forecast mechanisms: token sampling, quantile head, local supervised."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

from figstyle import C, W_FULL, apply_style, save

rng = np.random.default_rng(3)


def squiggle(ax, x0, x1, y, amp=0.055, color="#4D4D4D", n=60, lw=0.9):
    t = np.linspace(0, 1, n)
    yy = y + amp * (np.sin(t * 12.6) * 0.6 + np.sin(t * 4.4 + 1.2) * 0.4)
    ax.plot(x0 + t * (x1 - x0), yy, color=color, lw=lw)


def block(ax, x, y, w, h, label, face, fs=6.0, edge="none", tc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.004,rounding_size=0.012",
                                facecolor=face, edgecolor=edge, lw=0.8))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
            fontsize=fs, color=tc, fontweight="bold")


def arrow(ax, x0, y0, x1, y1, color="#767676"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=5.5, lw=0.85,
                                color=color, shrinkA=0, shrinkB=0))


def fan(ax, x0, y0, x1, color, n=7, spread=0.16, lw=0.7, alpha=0.8):
    for k in range(n):
        y1 = y0 + (k - (n - 1) / 2) * spread / (n - 1) * 2
        t = np.linspace(0, 1, 30)
        # wiggle ramps in with t so every line shares the exact same origin
        yy = y0 + (y1 - y0) * t + 0.012 * np.sin(t * 9 + k) * t
        ax.plot(x0 + t * (x1 - x0), yy, color=color, lw=lw, alpha=alpha)


def panel(ax, title, tag, tagcolor):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.985, title, ha="center", va="top", fontsize=6.5,
            fontweight="bold")
    ax.add_patch(FancyBboxPatch((0.01, 0.015), 0.98, 0.145,
                                boxstyle="round,pad=0.004,rounding_size=0.012",
                                facecolor=tagcolor, edgecolor="none", alpha=0.14))
    ax.text(0.5, 0.088, tag, ha="center", va="center", fontsize=5.4,
            color="#272727")


def main() -> None:
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(W_FULL, 2.6),
                             gridspec_kw={"wspace": 0.16})
    a, b, c = axes

    # (a) sampling generation
    panel(a, "a   Sampling generation\nChronos-T5 (46M / 200M)",
          "scale via tokenizer  |  ~500 samples per forecast\n"
          "probabilistic but slow (~1 s/window CPU)", "#0F4D92")
    squiggle(a, 0.03, 0.31, 0.76)
    a.text(0.17, 0.845, "input 168 h", ha="center", fontsize=5.6)
    arrow(a, 0.33, 0.76, 0.385, 0.76)
    for k in range(8):
        a.add_patch(Rectangle((0.394 + k * 0.028, 0.735), 0.024, 0.05,
                              facecolor="#7FA8D4", edgecolor="white", lw=0.4))
    a.text(0.50, 0.845, "quantized tokens", ha="center", fontsize=5.6)
    arrow(a, 0.50, 0.72, 0.50, 0.63)
    block(a, 0.275, 0.44, 0.45, 0.17, "T5 encoder-decoder", "#0F4D92")
    arrow(a, 0.50, 0.43, 0.50, 0.37)
    fan(a, 0.50, 0.305, 0.78, "#7FA8D4", n=9, spread=0.13)
    a.text(0.50, 0.195, "autoregressive token sampling "
           r"$\to$ empirical quantiles", ha="center", fontsize=5.5)

    # (b) quantile generation
    panel(b, "b   Quantile-head generation\nChronos-Bolt 48M/205M, TimesFM 2.5",
          "internal normalization (affine-invariant)\n"
          "native quantiles in one pass (~0.05 s/window)", "#2B8A94")
    squiggle(b, 0.03, 0.31, 0.76, color="#4D4D4D")
    b.text(0.17, 0.845, "input 168 h", ha="center", fontsize=5.6)
    arrow(b, 0.33, 0.76, 0.385, 0.76)
    for k in range(4):
        b.add_patch(Rectangle((0.394 + k * 0.055, 0.73), 0.05, 0.06,
                              facecolor="#7FC8CE", edgecolor="white", lw=0.4))
    b.text(0.52, 0.845, "patches + norm", ha="center", fontsize=5.6)
    arrow(b, 0.50, 0.72, 0.50, 0.63)
    block(b, 0.245, 0.44, 0.51, 0.17, "transformer backbone", "#2B8A94")
    arrow(b, 0.50, 0.43, 0.50, 0.37)
    for q, lw_, al in [(0.10, 0.6, 0.5), (0.25, 0.8, 0.7), (0.50, 1.3, 1.0),
                       (0.75, 0.8, 0.7), (0.90, 0.6, 0.5)]:
        t = np.linspace(0, 1, 30)
        y0 = 0.305
        y1 = 0.305 + (q - 0.5) * 0.30
        yy = y0 + (y1 - y0) * t + 0.010 * np.sin(t * 7)
        b.plot(0.50 + t * 0.33, yy, color="#2B8A94", lw=lw_, alpha=al)
    b.text(0.50, 0.195, "direct multi-quantile output (9 levels, single pass)",
           ha="center", fontsize=5.5)

    # (c) local supervised
    panel(c, "c   Local supervised models\nUnivarLSTM 0.1M, CNN-LSTM 2.8M",
          "trained on 3 local years (2020-2022)\n"
          "history-only LSTM  |  ERA5-grid CNN-LSTM", C["univarlstm"])
    squiggle(c, 0.05, 0.30, 0.72, color="#4D4D4D")
    c.text(0.17, 0.645, "target history 168 h", ha="center", fontsize=5.4)
    arrow(c, 0.31, 0.72, 0.36, 0.72)
    block(c, 0.37, 0.665, 0.27, 0.115, "2-layer LSTM", C["univarlstm"], fs=5.6)
    arrow(c, 0.65, 0.72, 0.71, 0.72)
    squiggle(c, 0.72, 0.94, 0.72, amp=0.035, color=C["univarlstm"], lw=1.1)
    c.text(0.83, 0.645, "24 h point", ha="center", fontsize=5.4)

    for k in range(3):
        c.add_patch(Rectangle((0.05 + k * 0.022, 0.44 - k * 0.022), 0.16, 0.10,
                              facecolor="#C4A46A", edgecolor="white", lw=0.5,
                              alpha=0.85))
    c.text(0.155, 0.60, "ERA5 grids 11ch", ha="center", fontsize=5.4)
    arrow(c, 0.26, 0.46, 0.335, 0.46)
    block(c, 0.34, 0.40, 0.16, 0.115, "CNN", "#C4A46A", fs=5.6)
    arrow(c, 0.51, 0.46, 0.55, 0.46)
    block(c, 0.555, 0.40, 0.16, 0.115, "LSTM", "#C4A46A", fs=5.6)
    arrow(c, 0.725, 0.46, 0.775, 0.46)
    squiggle(c, 0.78, 0.965, 0.46, amp=0.035, color="#C4A46A", lw=1.1)
    c.text(0.87, 0.545, "24 h point", ha="center", fontsize=5.4)

    save(fig, "Figure_3")


if __name__ == "__main__":
    main()
