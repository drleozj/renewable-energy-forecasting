"""Figure 4 - Elia main benchmark: skill matrix, 4 series x 2 years, all models."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from figstyle import C, LABEL, W_FULL, apply_style, master, save

ROWS = ["seasonal-naive-168h", "climatology", "mstl-autoarima",
        "chronos-small", "chronos-base", "bolt-small", "bolt-base", "timesfm25",
        "univarlstm", "cnn_lstm", "lstm_attn",
        "cnn_lstm_oracle", "lstm_attn_oracle"]
GROUPS = [("Statistical", 3), ("TSFM zero-shot", 5), ("Local DL", 6)]
TASKS = ["solar", "wind", "wind_total", "load"]
TASK_T = {"solar": "Solar", "wind": "Wind offshore", "wind_total": "Wind total",
          "load": "Load"}


def main() -> None:
    apply_style()
    df = master()
    df = df[(df["variant"] == "raw") & (df["ctx"] == 168)]
    M = np.full((len(ROWS), 8), np.nan)
    P = np.full((len(ROWS), 8), np.nan)
    for i, m in enumerate(ROWS):
        for j, (t, y) in enumerate([(t, y) for t in TASKS for y in (2024, 2025)]):
            r = df[(df["model"] == m) & (df["task"] == t) & (df["year"] == y)]
            if len(r):
                M[i, j] = r["skill"].iloc[0]
                P[i, j] = r["dm_p"].iloc[0]

    fig, ax = plt.subplots(figsize=(W_FULL, 3.9))
    norm = TwoSlopeNorm(vmin=-0.45, vcenter=0.0, vmax=0.55)
    im = ax.imshow(M, cmap="RdBu_r", norm=norm, aspect="auto",
                   interpolation="nearest")
    im.cmap.set_bad("#EDEDED")

    for i in range(len(ROWS)):
        for j in range(8):
            if np.isnan(M[i, j]):
                ax.text(j, i, "-", ha="center", va="center", fontsize=6.5,
                        color="#999999")
                continue
            sig = "*" if (not np.isnan(P[i, j])) and P[i, j] < 0.05 \
                and M[i, j] > 0 else ""
            dark = abs(norm(M[i, j]) - 0.5) > 0.30
            ax.text(j, i, f"{M[i, j]:+.2f}{sig}", ha="center", va="center",
                    fontsize=6.3, color="white" if dark else "#222222")

    ax.set_xticks(range(8))
    ax.set_xticklabels([f"{y}" for _ in TASKS for y in (2024, 2025)])
    for k, t in enumerate(TASKS):
        ax.text(2 * k + 0.5, -0.95, TASK_T[t], ha="center", va="bottom",
                fontsize=8, fontweight="bold")
        if k:
            ax.axvline(2 * k - 0.5, color="white", lw=2.4)
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([LABEL[m] for m in ROWS])

    y0 = 0
    for gname, n in GROUPS:
        ax.axhline(y0 - 0.5, color="white", lw=2.4)
        ax.text(-0.245, (y0 + n / 2 - 0.5), gname, transform=ax.get_yaxis_transform(),
                rotation=90, ha="center", va="center", fontsize=7.5,
                fontweight="bold", color="#4D4D4D")
        y0 += n
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    cb = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.012)
    cb.set_label("Skill vs. 24-h persistence", fontsize=7)
    cb.outline.set_visible(False)
    ax.set_title("Day-ahead skill on the Belgian grid (Elia), full-year held-out evaluation",
                 fontsize=8.5, pad=22)
    save(fig, "Figure_4")


if __name__ == "__main__":
    main()
