"""Figure 10 - cross-continental transfer: TSFMs where no local model exists."""
import numpy as np
import matplotlib.pyplot as plt

from figstyle import C, LABEL, W_FULL, apply_style, master, panel_label, save

TSFMS = ["chronos-small", "chronos-base", "bolt-small", "bolt-base", "timesfm25"]


def bar_panel(ax, df, task, years, baselines, title):
    entries = []
    for b in baselines:
        for y in years:
            r = df[(df["model"] == b) & (df["task"] == task) & (df["year"] == y)]
            if len(r):
                entries.append((LABEL[b] + (f" {y}" if len(years) > 1 else ""),
                                r["skill"].iloc[0], "#9E9E9E",
                                r["dm_p"].iloc[0]))
    for m in TSFMS:
        for y in years:
            r = df[(df["model"] == m) & (df["task"] == task) & (df["year"] == y)]
            if len(r):
                entries.append((LABEL[m] + (f" {y}" if len(years) > 1 else ""),
                                r["skill"].iloc[0], C[m], r["dm_p"].iloc[0]))
    labels = [e[0] for e in entries]
    vals = [e[1] for e in entries]
    cols = [e[2] for e in entries]
    ps = [e[3] for e in entries]
    ypos = np.arange(len(entries))[::-1]
    ax.barh(ypos, vals, color=cols, height=0.72, edgecolor="white", lw=0.4)
    for yp, v, p in zip(ypos, vals, ps):
        star = "*" if p < 0.05 and v > 0 else ""
        ax.text(v + (0.006 if v >= 0 else -0.006), yp, f"{v:+.2f}{star}",
                va="center", ha="left" if v >= 0 else "right", fontsize=6.0)
    ax.axvline(0, color="#272727", lw=0.9)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=6.4)
    ax.set_xlabel("Skill vs. 24-h persistence")
    ax.set_title(title, fontsize=7.2)
    return ax


def main() -> None:
    apply_style()
    df = master()
    df = df[(df["variant"] == "raw") & (df["ctx"] == 168)]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W_FULL, 2.9),
                                 gridspec_kw={"wspace": 0.52})
    bar_panel(a1, df, "dkasc_solar", [2025],
              ["climatology", "physics-ghi"],
              "DKASC desert solar (AU), 2025, 365 days")
    a1.set_xlim(-0.30, 0.22)
    a1.text(0.03, 0.30, "zero-shot TSFMs are the only\nmethods above persistence",
            transform=a1.transAxes, fontsize=6.2, va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#EAF2EA",
                      edgecolor=C["pos"], lw=0.7))
    panel_label(a1, "a", x=-0.42)

    bar_panel(a2, df, "aemo_wind", [2024, 2025], ["climatology"],
              "Coopers Gap wind farm (AU), 2024-2025")
    a2.set_xlim(0, 0.30)
    panel_label(a2, "b", x=-0.46)

    st = fig.suptitle("Cross-continental zero-shot transfer to Australia "
                      "(no target-domain training data)", fontsize=8, y=1.01,
                      x=0.5)
    # center the title on the final tight-cropped image, not the raw canvas
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    st.set_x((bb.x0 + bb.width / 2) / fig.get_size_inches()[0])
    save(fig, "Figure_11")


if __name__ == "__main__":
    main()
