"""Figure 9 - scale neutrality: ~4x parameters buys ~zero skill within a family."""
import numpy as np
import matplotlib.pyplot as plt

import sys
from pathlib import Path
from figstyle import PREVIEW, C, W_COL, apply_style, master, panel_label, save

sys.path.insert(0,str(Path.home()/".codex/skills/nature-figure/scripts"))
from audit_panel_alignment import require_matplotlib_panel_alignment

TASK_STYLE = {"solar": ("#E28E2C", "o", "Solar"),
              "wind": ("#2B8A94", "s", "Wind offshore"),
              "wind_total": ("#5A9BA6", "^", "Wind total"),
              "load": ("#9A4D8E", "D", "Load")}


def get(df, m, t):
    r = df[(df["model"] == m) & (df["task"] == t)]
    return r["skill"].mean()   # mean over 2024+2025


def main() -> None:
    apply_style(8)
    df = master()
    df = df[(df["variant"] == "raw") & (df["ctx"] == 168)
            & (df["task"].isin(TASK_STYLE))]

    fig, axes = plt.subplots(1, 2, figsize=(W_COL, 100/25.4), sharey=True,
                             gridspec_kw={"left": .19,"right": .98,"bottom": .30,"top": .82,"wspace": .18})
    fams = [("Chronos-T5\nSampling-based", "chronos-small", "chronos-base",
             "46M", "200M"),
            ("Chronos-Bolt\nQuantile-head", "bolt-small", "bolt-base",
             "48M", "205M")]
    for ax, (title, m_small, m_base, p_small, p_base) in zip(axes, fams):
        deltas = []
        for t, (color, mk, lab) in TASK_STYLE.items():
            s0, s1 = get(df, m_small, t), get(df, m_base, t)
            deltas.append(s1 - s0)
            ax.plot([0, 1], [s0, s1], color=color, marker=mk, ms=4,
                    lw=1.4, label=lab)
        ax.set_xlim(-0.35, 1.35)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([p_small, p_base])
        ax.set_xlabel("Parameters")
        ax.set_title(title, fontsize=7.0)
        md = np.mean(deltas)
        ax.text(0.5, 0.035, rf"mean $\Delta$ = {md:+.3f}",
                transform=ax.transAxes, ha="center", fontsize=7.0,
                color="#4D4D4D",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#F2F2F2",
                          edgecolor="none"))
    axes[0].set_ylabel("Skill vs. 24-h persistence\n(mean of 2024 and 2025)")
    axes[0].set_ylim(0, 0.56)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.56,.15),ncol=2,fontsize=7,handlelength=1.4,columnspacing=1)
    panel_label(axes[0], "a", x=-.32, y=1.18)
    panel_label(axes[1], "b", x=-.32, y=1.18)
    require_matplotlib_panel_alignment(fig,json_out=PREVIEW/"Figure_9.alignment.json",tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    save(fig, "Figure_9")


if __name__ == "__main__":
    main()
