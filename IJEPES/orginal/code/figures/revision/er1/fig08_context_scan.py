"""Figure 7 - context-length scan: longer context helps, saturating at 1-2 weeks."""
import matplotlib.pyplot as plt

from figstyle import W_COL, apply_style, master, save

TASK_STYLE = {"solar": ("#E28E2C", "o", "Solar"),
              "wind": ("#2B8A94", "s", "Offshore wind"),
              "load": ("#9A4D8E", "D", "Load")}
CTXS = [24, 72, 168, 336]


def main() -> None:
    apply_style(8)
    df = master()
    df = df[(df["variant"] == "raw") & (df["year"] == 2024)]

    fig, ax = plt.subplots(figsize=(W_COL, 108/25.4))
    fig.subplots_adjust(left=.18,right=.84,bottom=.34,top=.96)
    for task, (color, mk, lab) in TASK_STYLE.items():
        for model, ls in (("timesfm25", "-"), ("bolt-small", "--")):
            sub = df[df["model"] == model]
            vals = [sub[(sub["task"] == task) & (sub["ctx"] == c)]["skill"].iloc[0]
                    for c in CTXS]
            ax.plot(range(len(CTXS)), vals, color=color, marker=mk, ms=4.0,
                    lw=1.5 if ls == "-" else 1.1, ls=ls,
                    label=lab if ls == "-" else None, alpha=1.0 if ls == "-" else 0.75)
            if ls == "-":
                ax.annotate(f"{vals[-1]:+.2f}", (len(CTXS) - 1, vals[-1]),
                            textcoords="offset points", xytext=(5, -2),
                            fontsize=7.0, color=color)
    ax.axhline(0, color="#272727", lw=0.9)
    ax.text(2.4, 0.65, "1–2 week context", ha="center", fontsize=7.0,
            color="#767676")
    ax.set_xticks(range(len(CTXS)))
    ax.set_xticklabels(["24 h\n(1 day)", "72 h\n(3 days)", "168 h\n(1 week)",
                        "336 h\n(2 weeks)"], fontsize=7.0)
    ax.set_xlabel("Input context length")
    ax.set_ylabel("Skill vs. 24-h persistence")
    ax.set_ylim(-0.9, 0.79)
    from matplotlib.lines import Line2D
    h, l = ax.get_legend_handles_labels()
    h += [Line2D([], [], color="#4D4D4D", ls="-", lw=1.5, label="TimesFM 2.5"),
          Line2D([], [], color="#4D4D4D", ls="--", lw=1.1, label="Bolt-small")]
    l += ["TimesFM 2.5", "Bolt-small"]
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(.53,.195), fontsize=7.0, ncol=2,
              columnspacing=0.8, handlelength=1.6)
    fig.text(.53,.025,"Labels at 336 h refer to TimesFM 2.5.",ha="center",fontsize=7.2)
    save(fig, "Figure_8")


if __name__ == "__main__":
    main()
