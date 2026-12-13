"""Figure 9 - GEFCom2014 probabilistic benchmark: the quantile-head generation gap."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from figstyle import C, W_FULL, apply_style, master_prob, panel_label, save

MODELS = [("gefcom_chronos-small", "chronos-small", "Chronos-small"),
          ("gefcom_chronos-base", "chronos-base", "Chronos-base"),
          ("gefcom_bolt-small", "bolt-small", "Bolt-small"),
          ("gefcom_timesfm25", "timesfm25", "TimesFM 2.5")]
TRACKS = ["wind", "solar", "load", "price"]
TRACK_T = {"wind": "Wind\n(10 zones)", "solar": "Solar\n(3 plants)",
           "load": "Load", "price": "Price"}


def main() -> None:
    apply_style()
    pr = master_prob()

    fig, (ax, axz) = plt.subplots(
        1, 2, figsize=(W_FULL, 2.45), gridspec_kw={"width_ratios": [1.15, 1.0],
                                                   "wspace": 0.52})
    M = np.zeros((len(MODELS), len(TRACKS)))
    for i, (src, _, _) in enumerate(MODELS):
        for j, t in enumerate(TRACKS):
            M[i, j] = pr[(pr["src"] == src) & (pr["track"] == t)]["pinball_skill"].mean()

    norm = TwoSlopeNorm(vmin=-0.2, vcenter=0.0, vmax=0.5)
    im = ax.imshow(M, cmap="RdBu_r", norm=norm, aspect="auto")
    for i in range(len(MODELS)):
        for j in range(len(TRACKS)):
            dark = abs(norm(M[i, j]) - 0.5) > 0.30
            ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center",
                    fontsize=7, color="white" if dark else "#222222")
    ax.set_xticks(range(len(TRACKS)))
    ax.set_xticklabels([TRACK_T[t] for t in TRACKS], fontsize=6.8)
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels([m[2] for m in MODELS])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axhline(1.5, color="white", lw=2.6)
    ax.text(-0.36, 0.75, "sampling\n(T5 tokens)", fontsize=6.4, ha="center",
            va="center", rotation=90, color="#4D4D4D", transform=ax.transAxes)
    ax.text(-0.36, 0.25, "quantile\nhead", fontsize=6.4, ha="center",
            va="center", rotation=90, color="#4D4D4D", transform=ax.transAxes)
    cb = fig.colorbar(im, ax=ax, fraction=0.040, pad=0.02)
    cb.set_label("Pinball skill vs.\nclimatological quantiles", fontsize=6.0,
                 labelpad=2)
    cb.outline.set_visible(False)
    panel_label(ax, "a", x=-0.42)

    # panel b: per-zone paired comparison, wind+solar (the divergent tracks)
    rng = np.random.default_rng(1)
    xpos, group_centers = 0, []
    for t in ("wind", "solar"):
        centers = []
        for src, key, _ in MODELS:
            z = pr[(pr["src"] == src) & (pr["track"] == t)]["pinball_skill"].to_numpy()
            xj = xpos + rng.uniform(-0.09, 0.09, len(z))
            axz.scatter(xj, z, s=8, color=C[key], alpha=0.9, linewidths=0)
            axz.plot([xpos - 0.2, xpos + 0.2], [np.nanmean(z)] * 2,
                     color="#272727", lw=1.1)
            centers.append(xpos)
            xpos += 1
        group_centers.append(np.mean(centers))
        xpos += 0.7
    axz.axhline(0, color="#272727", lw=0.8)
    axz.set_xticks([0, 1, 2, 3, 4.7, 5.7, 6.7, 7.7])
    axz.set_xticklabels(["Chr-S", "Chr-B", "Bolt", "TFM"] * 2, fontsize=6.2)
    for gc, lab in zip(group_centers, ["Wind zones", "Solar plants"]):
        axz.text(gc, 0.985, lab, ha="center", va="top", fontsize=7,
                 fontweight="bold", transform=axz.get_xaxis_transform())
    axz.axvline(3.85, color="#CFCECE", lw=0.7)
    axz.set_ylabel("Pinball skill (per zone)")
    axz.set_ylim(-0.55, 0.50)
    panel_label(axz, "b", x=-0.17)

    st = fig.suptitle("GEFCom2014 probabilistic evaluation: quantile-head TSFMs "
                      "are positive on every track", fontsize=8, y=1.04, x=0.5)
    # center the title on the final tight-cropped image, not the raw canvas
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    st.set_x((bb.x0 + bb.width / 2) / fig.get_size_inches()[0])
    save(fig, "Figure_10")


if __name__ == "__main__":
    main()
