"""Graphical abstract v3: hand-drawn matplotlib recreation of the AI layout.

Globe + data streams -> dark model chip with NN motif -> grid landscape with
forecast band + findings. 2.5:1, no generative AI involved.
"""
import sys
sys.dont_write_bytecode = True
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import (Circle, Ellipse, FancyArrowPatch,
                                FancyBboxPatch, Polygon, Rectangle)
from matplotlib.path import Path as MPath
import matplotlib.patches as mpatches

from figstyle import apply_style, W_FULL, save

TEAL, GREEN, BLUE, PURPLE = "#2B8A94", "#3FA66A", "#0F4D92", "#9A4D8E"
NAVY, DARK, GRAY = "#16324A", "#222C36", "#8A959E"

apply_style()
fig, ax = plt.subplots(figsize=(W_FULL, 95 / 25.4))
fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
ax.set_xlim(0, 10)
ax.set_ylim(-0.3, 4.85)
ax.axis("off")

# ---------------- headers ----------------
for x, lab in ((1.15, "DATA"), (5.05, "MODELS"), (8.30, "FINDINGS")):
    ax.text(x, 3.80, lab, ha="center", va="center", fontsize=9.35,
            fontweight="bold", color=GRAY)

# ---------------- left: globe ----------------
gx, gy, R = 1.05, 2.10, 0.88
ax.add_patch(Circle((gx, gy), R, facecolor="#E8F2FB", edgecolor=BLUE, lw=2.4))
for f in (0.45, 0.85):
    e = Ellipse((gx, gy), 2 * R * f, 2 * R, fill=False, edgecolor="#9CC3E8",
                lw=1.1)
    e.set_clip_path(Circle((gx, gy), R, transform=ax.transData))
    ax.add_patch(e)
for f in (0.5, 0.9):
    e = Ellipse((gx, gy), 2 * R, 2 * R * f, fill=False, edgecolor="#9CC3E8",
                lw=1.1)
    e.set_clip_path(Circle((gx, gy), R, transform=ax.transData))
    ax.add_patch(e)
# abstract continents
blob1 = Polygon([(0.55, 2.45), (0.8, 2.72), (1.1, 2.62), (1.2, 2.38),
                 (0.95, 2.22), (0.65, 2.25)], closed=True,
                facecolor="#BFDDF4", edgecolor="none")
blob2 = Polygon([(1.15, 1.85), (1.5, 1.95), (1.62, 1.7), (1.4, 1.5),
                 (1.15, 1.58)], closed=True, facecolor="#BFDDF4",
                edgecolor="none")
blob3 = Polygon([(0.55, 1.75), (0.82, 1.85), (0.9, 1.6), (0.7, 1.45),
                 (0.5, 1.55)], closed=True, facecolor="#BFDDF4",
                edgecolor="none")
for b in (blob1, blob2, blob3):
    b.set_clip_path(Circle((gx, gy), R, transform=ax.transData))
    ax.add_patch(b)


def pin(x, y, c):
    ax.add_patch(Polygon([(x - 0.055, y + 0.10), (x + 0.055, y + 0.10),
                          (x, y - 0.04)], closed=True, facecolor=c,
                         edgecolor="white", lw=0.8, zorder=6))
    ax.add_patch(Circle((x, y + 0.10), 0.062, facecolor=c, edgecolor="white",
                        lw=0.8, zorder=7))
    ax.add_patch(Circle((x, y + 0.10), 0.024, facecolor="white",
                        edgecolor="none", zorder=8))


pin(0.78, 2.48, "#E2799F")
pin(1.32, 2.30, PURPLE)
pin(0.92, 1.66, TEAL)
pin(1.48, 1.86, "#E28E2C")

ax.text(gx, 1.02, "Belgium + Australia\n6 deterministic series", ha="center", va="center",
        fontsize=7.98, fontweight="bold", color=DARK)
ax.text(gx, 0.57, "Hourly energy series", ha="center", va="center",
        fontsize=7.15, color="#555555")

# left text stack (top)
ax.text(1.90, 3.42, "Elia / AEMO: 2024–2025", ha="left", va="center",
        fontsize=7.98, fontweight="bold", color=DARK)
ax.text(1.90, 3.16, "(730–731 daily windows)", ha="left", va="center",
        fontsize=7, color="#555555")
ax.text(2.23, 0.17, "Multi-region GEFCom: 4 tracks", ha="center", va="center",
        fontsize=7.15, color=DARK)

# ---------------- streams globe -> chip ----------------
def ribbon(y0, y1, color, lw):
    verts = [(1.85, y0), (2.6, y0), (3.0, y1), (3.78, y1)]
    codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4]
    ax.add_patch(mpatches.PathPatch(MPath(verts, codes), fill=False,
                                    edgecolor=color, lw=lw, alpha=0.75,
                                    capstyle="round"))


ribbon(2.50, 2.35, GREEN, 11)
ribbon(2.05, 2.05, TEAL, 11)
ribbon(1.60, 1.75, PURPLE, 11)
ax.text(2.62, 2.72, "day-ahead", ha="center", va="center", fontsize=7,
        style="italic", color=GRAY)

# ---------------- center: model chip ----------------
ax.add_patch(FancyBboxPatch((3.78, 0.95), 2.56, 2.22,
                            boxstyle="round,pad=0.02,rounding_size=0.08",
                            facecolor=NAVY, edgecolor=TEAL, lw=2.2))
# header pill
ax.add_patch(FancyBboxPatch((3.83, 3.30), 2.46, 0.30,
                            boxstyle="round,pad=0.015,rounding_size=0.06",
                            facecolor="#F2F6F9", edgecolor="#C4CFD8", lw=1.0))
ax.text(5.06, 3.45, "5 TSFMs; 2 output mechanisms", ha="center",
        va="center", fontsize=7.43, fontweight="bold", color=DARK)

# circuit traces
for xs, ys in (((3.9, 4.15, 4.15), (2.98, 2.98, 3.10)),
               ((6.2, 5.95, 5.95), (2.98, 2.98, 3.10)),
               ((3.9, 4.1, 4.1), (1.1, 1.1, 1.0)),
               ((6.2, 6.0, 6.0), (1.1, 1.1, 1.0))):
    ax.plot(xs, ys, color="#3E5F7A", lw=1.1)
    ax.add_patch(Circle((xs[-1], ys[-1]), 0.02, facecolor="#7FD1C9",
                        edgecolor="none"))

# neural net motif
layers = [(4.62, 3), (5.06, 4), (5.50, 3)]
nodes = {}
for li, (lx, n) in enumerate(layers):
    ys = np.linspace(2.62 - 0.14 * (n - 1), 2.62 + 0.14 * (n - 1), n)
    nodes[li] = [(lx, y) for y in ys]
for li in range(2):
    for a in nodes[li]:
        for b in nodes[li + 1]:
            ax.plot([a[0], b[0]], [a[1], b[1]], color="#7FD1C9", lw=0.7,
                    alpha=0.55)
for li in nodes:
    for (x, y) in nodes[li]:
        ax.add_patch(Circle((x, y), 0.052,
                            facecolor=["#69D0A8", "#5FBFD8", "#69D0A8"][li],
                            edgecolor="white", lw=0.7, zorder=5))

# symmetric right-angle arrows: NN -> the two generation boxes
for x0, xc in ((4.42, 4.18), (5.70, 5.94)):
    ax.plot([x0, xc, xc], [2.80, 2.80, 2.36], color="#69D0A8", lw=3.2,
            solid_capstyle="butt", solid_joinstyle="miter", zorder=6)
    ax.add_patch(FancyArrowPatch((xc, 2.40), (xc, 2.22),
                                 arrowstyle="-|>", mutation_scale=20,
                                 color="#69D0A8", lw=3.2, zorder=6,
                                 shrinkA=0, shrinkB=0))

# two generation sub-boxes (equal width, centred in the chip)
ax.add_patch(FancyBboxPatch((3.94, 1.22), 1.06, 0.92,
                            boxstyle="round,pad=0.015,rounding_size=0.05",
                            facecolor="#0E2637", edgecolor="#6FA8DC", lw=1.4))
ax.add_patch(FancyBboxPatch((4.28, 1.86), 0.38, 0.22,
                            boxstyle="round,pad=0.01,rounding_size=0.03",
                            facecolor="#0E2637", edgecolor="white", lw=1.2))
ax.text(4.47, 1.97, "T5", ha="center", va="center", fontsize=7,
        fontweight="bold", color="white")
ax.text(4.47, 1.64, "token sampling", ha="center", va="center", fontsize=7,
        fontweight="bold", color="white")
ax.text(4.47, 1.40, "(Chronos-T5)", ha="center", va="center", fontsize=7,
        color="#BFD9EE")

ax.add_patch(FancyBboxPatch((5.12, 1.22), 1.06, 0.92,
                            boxstyle="round,pad=0.015,rounding_size=0.05",
                            facecolor="#0E2637", edgecolor=TEAL, lw=1.4))
qx = np.linspace(5.31, 5.99, 60)
qy = 1.88 + 0.20 * np.exp(-((qx - 5.65) / 0.13) ** 2)
ax.fill_between(qx, 1.88, qy, color=TEAL, alpha=0.75, lw=0)
ax.plot([5.65, 5.65], [1.88, 2.08], color="white", lw=0.9, ls=(0, (2, 2)))
ax.text(5.65, 1.64, "quantile head", ha="center", va="center", fontsize=7,
        fontweight="bold", color="white")
ax.text(5.65, 1.40, "(Chronos-Bolt,\nTimesFM 2.5)", ha="center", va="center",
        fontsize=7, color="#BFE4E0", linespacing=1.35)

# below-chip companion boxes: equal width, flush with the chip's edges
ax.add_patch(FancyBboxPatch((3.785, 0.28), 1.16, 0.48,
                            boxstyle="round,pad=0.015,rounding_size=0.05",
                            facecolor="#0E2637", edgecolor="#69D0A8", lw=1.3))
ax.text(4.365, 0.52, "+ 5 statistical", ha="center", va="center",
        fontsize=7, fontweight="bold", color="white")
ax.add_patch(FancyBboxPatch((5.175, 0.28), 1.16, 0.48,
                            boxstyle="round,pad=0.015,rounding_size=0.05",
                            facecolor="#0E2637", edgecolor="#5FBFD8", lw=1.3))
ax.text(5.755, 0.52, "+ 5 local models\nLSTM: 0.2M", ha="center", va="center",
        fontsize=7, fontweight="bold", color="white", linespacing=1.35)
ax.plot([4.365, 4.365], [0.76, 0.95], color="#3E5F7A", lw=1.3)
ax.plot([5.755, 5.755], [0.76, 0.95], color="#3E5F7A", lw=1.3)

# ---------------- right: landscape + forecast ----------------
ax.add_patch(FancyBboxPatch((6.62, 2.18), 3.26, 1.30,
                            boxstyle="round,pad=0.02,rounding_size=0.07",
                            facecolor="#EAF6EE", edgecolor="#CBE4D2", lw=1.2))
# horizon line
ax.plot([6.70, 9.82], [2.42, 2.42], color="#B9D8C2", lw=1.0)


def pylon(x, s=1.0):
    ax.plot([x - 0.10 * s, x, x + 0.10 * s], [2.42, 3.10 * s / 1.0 if s == 1
            else 2.42 + 0.68 * s, 2.42], color=NAVY, lw=1.6)
    ax.plot([x - 0.10 * s, x + 0.10 * s], [2.62, 2.62], color=NAVY, lw=1.3)
    ax.plot([x - 0.16 * s, x + 0.16 * s], [2.80, 2.80], color=NAVY, lw=1.3)
    ax.plot([x - 0.10 * s, x + 0.10 * s], [2.80, 2.62], color=NAVY, lw=0.8)
    ax.plot([x - 0.10 * s, x + 0.10 * s], [2.62, 2.80], color=NAVY, lw=0.8)


def turbine(x, h=0.55):
    top = 2.42 + h
    ax.plot([x, x], [2.42, top], color=NAVY, lw=1.6)
    for adeg in (90, 210, 330):
        a = np.deg2rad(adeg)
        ax.plot([x, x + 0.16 * np.cos(a)], [top, top + 0.16 * np.sin(a)],
                color=NAVY, lw=1.4)
    ax.add_patch(Circle((x, top), 0.022, facecolor=NAVY, edgecolor="none"))


def panel(x):
    ax.add_patch(Polygon([(x, 2.42), (x + 0.20, 2.42), (x + 0.26, 2.58),
                          (x + 0.06, 2.58)], closed=True, facecolor=NAVY,
                         edgecolor="white", lw=0.5))


pylon(7.00)
pylon(7.45)
turbine(9.28, 0.60)
turbine(9.62, 0.48)
for px in (8.30, 8.56, 8.82):
    panel(px)

# forecast band flowing from chip
bx = np.linspace(6.36, 9.80, 160)
trend = 2.55 + 0.28 * np.sin((bx - 6.4) * 1.9) + 0.10 * (bx - 6.4) / 3.4
band = 0.05 + 0.16 * (bx - 6.36) / 3.44
ax.fill_between(bx, trend - band, trend + band, color=TEAL, alpha=0.22, lw=0)
ax.plot(bx, trend, color=TEAL, lw=2.6)
ax.plot(bx, trend + 0.55 * band * np.sin((bx - 6.36) * 3.1),
        color=NAVY, lw=1.0, alpha=0.45)

# ---------------- findings ----------------
def icon_chip(y, edge, kind):
    ax.add_patch(FancyBboxPatch((6.70, y - 0.16), 0.34, 0.34,
                                boxstyle="round,pad=0.012,rounding_size=0.05",
                                facecolor="#0E2637", edgecolor=edge, lw=1.5))
    cx, cy = 6.87, y + 0.01
    if kind == "up":
        ax.add_patch(Polygon([(cx - 0.07, cy - 0.05), (cx + 0.07, cy - 0.05),
                              (cx, cy + 0.08)], closed=True, facecolor=edge))
    elif kind == "line":
        px = [cx - 0.10, cx - 0.035, cx + 0.03, cx + 0.10]
        py = [cy + 0.055, cy - 0.02, cy + 0.02, cy - 0.075]
        ax.plot(px, py, color=edge, lw=1.9, solid_capstyle="round", zorder=6)
        ax.add_patch(Circle((px[-1], py[-1]), 0.022, facecolor=edge,
                            edgecolor="none", zorder=7))
    else:
        for i, h in enumerate((0.07, 0.12, 0.16)):
            ax.add_patch(Rectangle((cx - 0.085 + i * 0.062, cy - 0.08), 0.045,
                                   h, facecolor=edge, edgecolor="none"))


icon_chip(1.82, GREEN, "up")
ax.text(7.22, 1.90, "Positive point skill", ha="left", va="center",
        fontsize=7.7, fontweight="bold", color=DARK)
ax.text(7.22, 1.66, "6 series; available test years", ha="left", va="center",
        fontsize=7, color="#555555")

icon_chip(1.18, TEAL, "line")
ax.text(7.22, 1.26, "TSO blend at midnight origin:", ha="left", va="center",
        fontsize=7, color="#555555")
ax.text(7.22, 1.02, "9\u201316% lower load RMSE", ha="left", va="center",
        fontsize=7.7, fontweight="bold", color=TEAL)

icon_chip(0.52, PURPLE, "bars")
ax.text(7.22, 0.62, "Quantile-head mechanism:", ha="left", va="center",
        fontsize=7, fontweight="bold", color=PURPLE)
ax.text(7.22, 0.38, "positive pinball skill on all 4 tracks†",
        ha="left", va="center", fontsize=7, color=PURPLE)


# Final title follows G1 D1 exactly. All graphical traces are schematic.
ax.text(5, 4.58, "Zero-shot time series foundation models for day-ahead energy forecasting:",
        ha="center", va="center", fontsize=8.5, fontweight="bold", color=DARK)
ax.text(5, 4.28, "A two-year multi-region benchmark with probabilistic evaluation",
        ha="center", va="center", fontsize=8.5, fontweight="bold", color=DARK)
ax.text(2.8, 2.91, "DKASC: 365 days (2025)", ha="center", fontsize=7, color="#555555")
ax.text(5, -0.19, "† TimesFM load: pretraining exposure. Mechanism differences are associative; TSO origins differ.",
        ha="center", fontsize=7, color="#555555")
save(fig, "graphical-abstract")
