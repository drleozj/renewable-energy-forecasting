"""Recreate the AC4 graphical abstract from tabular benchmark results.

    python make_graphical_abstract_v2.py
    python make_graphical_abstract_v2.py --data-dir data --out-dir reproduced

The standalone mode uses the CSV projections at the end of this file. The
second mode reads the full two CSVs and verifies every projected row before
plotting. Python 3.10+, Matplotlib and NumPy. No network or input artwork.
The composition and Python code were developed with AI assistance (Codex).
All shapes and text are drawn by Matplotlib. No generative image tool is run.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from io import StringIO
import math
from pathlib import Path
from statistics import mean

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, Wedge, Polygon, Rectangle, FancyBboxPatch, PathPatch
from matplotlib.path import Path as MPath
import numpy as np

# Model assignments: frozen revision/submission/main_clean.tex, lines 61–65,
# 565–569 and 589–606. Group membership is independent of the observed scores.
FAMILY = {
    "chronos-small": "Chronos",
    "chronos-base": "Chronos",
    "bolt-small": "Chronos",
    "bolt-base": "Chronos",
    "chronos2": "Chronos",
    "moirai-small": "MOIRAI",
    "moirai-base": "MOIRAI",
    "timesfm25": "TimesFM",
    "tirex": "TiRex",
}
SAMPLING = ("chronos-small", "chronos-base", "moirai-small", "moirai-base")
HEADS = tuple(name for name in FAMILY if name not in SAMPLING)
TRACKS = ("load", "wind", "solar", "price")
BASELINE_HOURS = 24  # main_clean.tex lines 70–72, 1765–1769.
COMPETITION = "GEFCom2014"  # main_clean.tex lines 66–70.


def table(source, name, ledger):
    """Return the exact plotting fields. Ignore unrelated supplementary columns."""
    frozen = list(csv.DictReader(StringIO(ledger.strip())))
    if source is None:
        return frozen
    with (source / name).open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    columns = list(frozen[0])

    def project(items):
        return sorted(tuple(row[key] for key in columns) for row in items)

    if project(rows) != project(frozen):
        raise ValueError(f"{name} differs from the frozen AC4 data. Check the source version.")
    return rows


def results(source=None):
    """Compute the two rings and the leave-load-out comparison from the ledger."""
    point_rows = table(source, "point_summary.csv", POINT_CSV)
    point = {
        (row["model"], row["series"], int(row["year"])): float(row["skill_mean"])
        for row in point_rows
    }
    cells = {(series, year) for _, series, year in point}
    expected = {(model, series, year) for model in FAMILY for series, year in cells}
    if len(point) != len(point_rows) or set(point) != expected:
        raise ValueError("Missing or repeated checkpoint–series–year cell.")
    if not all(math.isfinite(v) for v in point.values()):
        raise ValueError("Non-finite point skill.")
    # Positive RMSE skill means lower RMSE than the 24-hour persistence baseline.
    # Count each checkpoint–series–year only once, regardless of seed count.
    years = sorted({year for _, year in cells})
    counts = (sum(v > 0 for v in point.values()), len(point))

    # Section 4.4, lines 1259–1273. Each record already averages over zones.
    # First average seeds per checkpoint and track. Then pair heads with samplers.
    values = defaultdict(dict)
    exposed = set()
    for row in table(source, "gefcom_track_seed.csv", TRACK_CSV):
        model, track, seed = row["model"], row["track"], row["seed"]
        group = values[model, track]
        if seed in group or row["n_zones"] != row["n_expected_zones"]:
            raise ValueError("Repeated seed or incomplete zone coverage.")
        group[seed] = float(row["pinball_skill"])
        if track == "load" and row["known_load_training_exposure"] == "True":
            exposed.add(model)
    if set(values) != {(m, t) for m in FAMILY for t in TRACKS}:
        raise ValueError("Missing checkpoint or track.")
    if exposed != {"moirai-small", "moirai-base", "timesfm25"}:
        raise ValueError("Check the GEFCom2014 load exposure statement.")
    skill = {k: mean(v.values()) for k, v in values.items()}
    if not all(math.isfinite(x) for x in skill.values()):
        raise ValueError("Non-finite pinball skill.")
    wins = {t: sum(skill[h, t] > skill[s, t] for h in HEADS for s in SAMPLING) for t in TRACKS}
    per_track = len(HEADS) * len(SAMPLING)
    remaining = [t for t in TRACKS if t != "load"]
    return dict(
        point=counts,
        prob=(sum(wins.values()), len(TRACKS) * per_track),
        no_load=(sum(wins[t] for t in remaining), len(remaining) * per_track),
        cells_per_track=per_track,
        wins_by_track=wins,
        remaining=remaining,
        series=len({s for s, y in cells}),
        years=f"{years[0]}–{years[-1]%100:02d}",
        tracks=len(TRACKS),
        checkpoints=len(FAMILY),
        families=len(set(FAMILY.values())),
    )


INK = "#132F48"
BLUE = "#116B9F"
TEAL = "#007D69"
ORANGE = "#BC530F"
MUTED = "#405B6B"
LINE = "#C6D6DF"
WHITE = "#FFFFFF"
PALE = "#EFF5F8"
ICE = "#D8EAF1"
SIZE = (2656 / 520, 1062 / 520)
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "ac4-forecast-benchmark",
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "savefig.bbox": None,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "text.usetex": False,
    "figure.autolayout": False,
    "figure.constrained_layout.use": False,
}


def draw_figure(data):
    """Draw everything on one 1328 × 531 coordinate plane. No raster layers."""
    D = data
    f = plt.figure(figsize=SIZE, dpi=520)
    ax = f.add_axes([0, 0, 1, 1], xlim=(0, 1328), ylim=(0, 531), aspect="equal")
    ax.set_axis_off()
    labels = []

    # Geometry helpers in figure coordinates.
    def tx(x, y, s, pt=7.6, c=INK, b=False, align="center"):
        labels.append(
            ax.text(
                x,
                y,
                s,
                ha=align,
                va="center",
                color=c,
                fontsize=pt,
                fontweight="bold" if b else "normal",
                zorder=15,
            )
        )

    def path(points, c, lw=0.6, z=3):
        ax.plot(*zip(*points), color=c, lw=lw, zorder=z)

    def poly(vertices, fc, ec="none", lw=0.5, z=2):
        ax.add_patch(
            Polygon(
                vertices,
                closed=True,
                facecolor=fc,
                edgecolor=ec,
                joinstyle="round",
                linewidth=lw,
                zorder=z,
            )
        )

    def circle(x, y, r, fc, ec="none", lw=0.5, z=3):
        ax.add_patch(Circle((x, y), r, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z))

    def rect(x, y, w, h, fc, ec="none", lw=0.6, z=2, r=0):
        cls = FancyBboxPatch if r else Rectangle
        kw = {"boxstyle": f"round,pad=0,rounding_size={r}"} if r else {}
        ax.add_patch(cls((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z, **kw))

    def curve(p, c, lw=0.5, z=2, face="none"):
        codes = [MPath.MOVETO] + [MPath.CURVE4] * (len(p) - 1)
        ax.add_patch(
            PathPatch(
                MPath(p, codes), edgecolor=c, facecolor=face, lw=lw, zorder=z, capstyle="round"
            )
        )

    def hill(p, c, z):
        vertices = p + [(380, 215), (32, 215), (32, p[0][1])]
        codes = [MPath.MOVETO] + [MPath.CURVE4] * (len(p) - 1) + [MPath.LINETO] * 3
        ax.add_patch(PathPatch(MPath(vertices, codes), facecolor=c, edgecolor="none", zorder=z))

    def arrow(x, y, end, c=INK, lw=0.78):
        path([(x, y), (end - 9, y)], c, lw, 5)
        poly([(end - 12, y + 6.5), (end + 1, y), (end - 12, y - 6.5)], c, z=6)

    def turbine(x, y, h, rr, angle, colour):
        m = y + h
        poly(
            [(x - h * 0.036, y), (x - h * 0.011, m), (x + h * 0.011, m), (x + h * 0.036, y)],
            WHITE,
            colour,
            0.54,
            5,
        )
        for rot in [angle, angle + 120, angle + 240]:
            t = math.radians(rot)
            u = np.array([math.cos(t), math.sin(t)]) * rr
            v = np.array([-u[1], u[0]])
            a = np.array([x, m])
            pts = [
                a + u * aa + v * bb
                for aa, bb in [
                    (0.02, 0.035),
                    (0.28, 0.09),
                    (0.48, 0.072),
                    (1, -0.03),
                    (0.38, -0.042),
                    (0.12, -0.03),
                ]
            ]
            poly(pts, colour, z=6)
        circle(x, m, rr * 0.105, WHITE, colour, 0.6, 7)
        circle(x, m, rr * 0.054, colour, z=8)

    def pylon(x, y, h):
        for side in [-1, 1]:
            path(
                [
                    (x + side * 23, y),
                    (x + side * 9, y + h * 0.52),
                    (x + side * 6, y + h * 0.82),
                    (x, y + h),
                ],
                INK,
                0.7,
                4,
            )
        for frac, w in [(0.82, 26), (0.60, 34)]:
            top = y + h * frac
            path([(x - w, top), (x + w, top)], INK, 0.7, 4)
            for sign in [-1, 1]:
                path(
                    [(x + sign * 6, top + 9), (x + sign * w, top), (x + sign * w, top - 9)],
                    INK,
                    0.48,
                    4,
                )
                path([(x + sign * w - 2, top - 8.5), (x + sign * w + 2, top - 8.5)], INK, 0.63, 4)
        for t, b, l, u in [(0.82, 0.60, 8, 6), (0.60, 0.34, 14, 8), (0.34, 0.04, 22, 14)]:
            for side in [-1, 1]:
                path([(x + side * l, y + b * h), (x - side * u, y + t * h)], INK, 0.45, 4)
            path([(x - l, y + b * h), (x + l, y + b * h)], INK, 0.45, 4)

    def solar(x, y, w, h, skew):
        for k in [0.16, 0.78]:
            path([(x + w * k, y + 3), (x + w * k, y - 12)], INK, 0.87, 6)
        poly([(x, y), (x + w, y), (x + w + skew, y + h), (x + skew, y + h)], BLUE, INK, 0.66, 8)
        for i in range(1, 6):
            st = x + w * i / 6
            path([(st, y + 1), (st + skew, y + h - 1)], WHITE, 0.35, 9)
        for i in range(1, 3):
            st = x + skew * i / 3
            path([(st + 1, y + h * i / 3), (st + w - 1, y + h * i / 3)], WHITE, 0.35, 9)
        path([(x, y - 1), (x + w, y - 1)], INK, 0.79, 9)

    def landscape():
        # Broad silhouettes are flat fills. No area or sun size encodes data.
        circle(211, 384, 26, "#EF9A42", z=1)
        for ang in range(0, 360, 30):
            t = math.radians(ang)
            path(
                [(211 + r * math.cos(t), 384 + r * math.sin(t)) for r in (34, 41)],
                "#D77623",
                0.59,
                2,
            )
        poly(
            [
                (32, 272),
                (65, 294),
                (100, 283),
                (161, 319),
                (201, 303),
                (259, 329),
                (301, 318),
                (347, 292),
                (380, 281),
                (380, 245),
                (32, 245),
            ],
            "#E4F0F4",
            z=1,
        )
        hill(
            [(32, 260), (90, 309), (151, 254), (204, 275), (271, 300), (319, 297), (380, 261)],
            "#BFDDE5",
            2,
        )
        for xx, w, h in [(230, 16, 32), (250, 20, 53), (274, 16, 40), (353, 15, 35), (370, 10, 29)]:
            rect(xx, 241, w, h, "#80A9BC", z=2)
            for i in range(int(w // 6) - 1):
                for j in range(int(h // 8) - 1):
                    rect(xx + 4 + i * 6, 241 + h - 7 - j * 8, 2.8, 3.6, WHITE, z=3)
        for ht, b in [(358, 353), (327, 322)]:
            curve(
                [(248, ht - 7), (266, ht - 13), (280, b - 1), (302 if ht == 358 else 294, ht)],
                MUTED,
                0.39,
                3,
            )
            curve(
                [(354 if ht == 358 else 362, ht), (363, ht - 4), (371, ht - 5), (380, ht - 6)],
                MUTED,
                0.39,
                3,
            )
        pylon(328, 240, 154)
        turbine(159, 249, 70, 35, 96, BLUE)
        turbine(88, 237, 134, 63, 79, INK)
        hill(
            [(32, 245), (114, 238), (196, 265), (267, 249), (310, 240), (348, 241), (380, 246)],
            "#A8DACE",
            5,
        )
        hill(
            [(32, 232), (110, 217), (235, 230), (297, 237), (326, 241), (349, 238), (380, 228)],
            "#65B4A6",
            5,
        )
        solar(123, 228, 138, 53, 22)
        path([(31, 215), (382, 215)], INK, 0.63, 10)

    def chip_bank(cx, cy):
        # Nine parallel checkpoints in a square array, without architecture encoding.
        for j in [-1, 0, 1]:
            for i in [-1, 0, 1]:
                x = cx + 59 * i
                y = cy + 56 * j
                for d in [-1, 1]:
                    for k in [-9, 0, 9]:
                        path([(x + d * 17, y + k), (x + d * 24, y + k)], BLUE, 0.58, 3)
                rect(x - 18, y - 17, 36, 34, WHITE, BLUE, 0.74, 4, 4)
                rect(x - 11, y - 10, 22, 20, ICE, BLUE, 0.37, 5, 1.2)
                for k in [-5, 0, 5]:
                    path([(x - 6, y + k), (x + 6, y + k)], BLUE, 0.32, 6)

    def audit(x, y):
        rect(x - 47, y - 22, 48, 55, WHITE, MUTED, 0.57, 3, 3)
        rect(x - 37, y - 31, 48, 55, WHITE, INK, 0.62, 4, 3)
        for i in range(4):
            path([(x - 28, y + 14 - i * 10), (x - 3, y + 14 - i * 10)], LINE, 0.93, 5)
        circle(x + 7, y + 4, 23, WHITE, INK, 1.1, 6)
        path([(x + 24, y - 13), (x + 42, y - 31)], INK, 2.35, 6)
        for k in [-9, 0, 9]:
            path([(x - 5, y + 4 + k), (x + 19, y + 4 + k)], ORANGE if k == 0 else LINE, 1.04, 8)

    def ring(x, y, counts, caption, c):
        n, d = counts
        for value, col in [(1, LINE), (n / d, c)]:
            ax.add_patch(
                Wedge(
                    (x, y),
                    75,
                    90 - 360 * value,
                    90,
                    width=10,
                    facecolor=col,
                    edgecolor="none",
                    zorder=4,
                )
            )
        tx(x, y + 12, f"{n}/{d}", 11.8, c, True)
        tx(x, y - 22, caption, 7.5, MUTED)

    # Keep the full title on one line at print size.
    tx(664, 492, "Zero-shot foundation models for day-ahead energy forecasting", 11.45, INK, True)
    path([(33, 455), (1295, 455)], LINE, 0.58)
    landscape()
    tx(207, 170, f"{D['series']} series · {D['years']}", 8.5, INK, True)
    tx(207, 132, f"{D['tracks']} {COMPETITION} tracks", 7.65, MUTED)
    arrow(390, 315, 444, BLUE)
    chip_bank(550, 315)
    tx(550, 170, f"{D['checkpoints']} checkpoints", 8.5, INK, True)
    tx(550, 132, f"{D['families']} families", 7.65, MUTED)
    # One benchmark, two types of comparison.
    path([(651, 315), (681, 315)], INK, 0.78)
    path([(681, 197), (681, 366)], INK, 0.78)
    circle(681, 315, 4.7, INK)
    arrow(681, 366, 718, TEAL)
    arrow(681, 197, 718, BLUE)
    ring(805, 366, D["point"], "cells", TEAL)
    ring(805, 197, D["prob"], "pairs", BLUE)
    tx(907, 388, "Lower mean RMSE", 9.9, TEAL, True, "left")
    tx(907, 342, f"than {BASELINE_HOURS}-h persistence", 8.6, INK, False, "left")
    tx(907, 218, "Quantile heads beat", 9.9, BLUE, True, "left")
    tx(907, 172, "sampling on pinball skill", 8.6, INK, False, "left")
    # The audit is connected to a measured sensitivity result.
    rect(0, 0, 1328, 99, PALE, z=1)
    audit(81, 50)
    tx(152, 68, "Pretraining overlap", 8.4, INK, True, "left")
    tx(152, 32, f"{COMPETITION} load", 7.6, ORANGE, True, "left")
    arrow(450, 50, 508, INK)
    # Three equal rows of 20 pair outcomes: wind, solar, price, sorted within track.
    for j, t in enumerate(D["remaining"]):
        for i in range(D["cells_per_track"]):
            win = i < D["wins_by_track"][t]
            rect(
                536 + 13 * i,
                64 - 20 * j,
                9.5,
                11,
                BLUE if win else WHITE,
                "none" if win else "#829EAD",
                0.36,
                4,
            )
    num, den = D["no_load"]
    tx(825, 69, "Excluding load", 8.0, INK, False, "left")
    tx(825, 31, f"{num}/{den} favor quantile heads", 8.6, BLUE, True, "left")

    # Check text boundaries on the actual rendering backend. Arial was used
    # for the review copy. Fallback fonts can have different character widths.
    f.canvas.draw()
    if labels[0].get_fontproperties().get_name() == "DejaVu Sans":
        # Minimal Python installations may have only Matplotlib's bundled
        # font. Fit its wider glyphs inside the same column and ring margins.
        widths = {664: 1258, 207: 368, 550: 248, 805: 114, 907: 395,
                  152: 285, 825: 475}
        for label in labels:
            limit = widths[label.get_position()[0]] * f.bbox.width / 1328
            ratio = limit / label.get_window_extent().width
            if ratio < 1:
                label.set_fontsize(max(7.3, label.get_fontsize() * ratio))
        f.canvas.draw()
    boxes = []
    for label in labels:
        bounds = label.get_window_extent()
        if not f.bbox.contains(*bounds.min) or not f.bbox.contains(*bounds.max):
            raise RuntimeError("A label is clipped. Use Arial or a metrically compatible font.")
        if any(bounds.overlaps(other) for other in boxes):
            raise RuntimeError("Text overlaps. Use Arial or a metrically compatible font.")
        boxes.append(bounds)
    return f


def export(data, destination):
    """Export the reference PNG, vector PDF, editable SVG and 600 dpi TIFF."""
    destination.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        fig = draw_figure(data)
        try:
            # All figure coordinates, line widths and fonts match AC4 at 520 dpi.
            fig.savefig(destination / "graphical-abstract_preview.png", dpi=520)
            fig.savefig(
                destination / "graphical-abstract.pdf",
                format="pdf",
                metadata={
                    "Title": fig.axes[0].texts[0].get_text(),
                    "Creator": "Python and Matplotlib",
                    "CreationDate": None,
                },
            )
            fig.savefig(
                destination / "graphical-abstract.svg",
                format="svg",
                metadata={"Date": None, "Creator": "Python and Matplotlib"},
            )
            # The TIFF uses three integer multiples of the journal's pixel grid.
            # Scale the physical canvas and all point-sized marks together. This
            # preserves the composition without resizing or reading a saved image.
            width, height = 1328 * 3, 531 * 3
            scale = (width / 600) / SIZE[0]
            # Agg truncates fractional pixels. Round the canvas out by one
            # floating-point step so 1593 / 600 cannot truncate to 1592.
            fig.set_size_inches(
                math.nextafter(width / 600, math.inf), math.nextafter(height / 600, math.inf)
            )
            ax = fig.axes[0]
            for mark in [*ax.patches, *ax.lines]:
                mark.set_linewidth(mark.get_linewidth() * scale)
            for label in ax.texts:
                label.set_fontsize(label.get_fontsize() * scale)
            fig.savefig(
                destination / "graphical-abstract.tiff",
                format="tiff",
                dpi=600,
                pil_kwargs={"compression": "tiff_lzw"},
            )
            font = font_manager.findfont(ax.texts[0].get_fontproperties())
            print(f"Heading font: {Path(font).name}")
        finally:
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Render AC4 from the embedded ledger or the frozen supplementary CSVs."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Optional directory with point_summary.csv and gefcom_track_seed.csv.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Output directory (default: next to this script).",
    )
    args = parser.parse_args()
    data = results(args.data_dir)
    print("Inputs:", args.data_dir or "embedded CSV ledger")
    for metric in ("point", "prob", "no_load"):
        n, total = data[metric]
        print(f"{metric}: {n}/{total}")
    export(data, args.out_dir)
    print("Output:", args.out_dir.resolve())


# Frozen projections of the T21 supplementary data. The original CSVs are
# included in the reproduction bundle. No image data or network access.

# point_summary.csv  SHA-256 4a1c076c3baceaad88fa9816c8b738a896719293a4d0f524172a47b8f7084f4f
POINT_CSV = """\
model,series,year,skill_mean
chronos-small,solar,2024,0.06365913529044628
chronos-base,solar,2024,0.06071702087254789
bolt-small,solar,2024,0.1447933133266216
bolt-base,solar,2024,0.1380561972123583
timesfm25,solar,2024,0.10308709265414873
chronos2,solar,2024,0.07965159414561196
moirai-small,solar,2024,0.01702403870321234
moirai-base,solar,2024,0.013377522974104928
tirex,solar,2024,0.12660659063799673
chronos-small,solar,2025,0.06879143162292686
chronos-base,solar,2025,0.0932234163096077
bolt-small,solar,2025,0.15093403311194786
bolt-base,solar,2025,0.15755528091826665
timesfm25,solar,2025,0.08523314345394128
chronos2,solar,2025,0.0971618463208852
moirai-small,solar,2025,-0.03198864198603957
moirai-base,solar,2025,0.022945762113563827
tirex,solar,2025,0.12078430785944194
chronos-small,wind,2024,0.23010245523493986
chronos-base,wind,2024,0.23579600729707292
bolt-small,wind,2024,0.2508486882824882
bolt-base,wind,2024,0.2451834135133295
timesfm25,wind,2024,0.2651515503664501
chronos2,wind,2024,0.258678677464952
moirai-small,wind,2024,0.2099873904895071
moirai-base,wind,2024,0.22928872050723975
tirex,wind,2024,0.26422105128982487
chronos-small,wind,2025,0.25352579560811483
chronos-base,wind,2025,0.26223827223121654
bolt-small,wind,2025,0.2645068364633546
bolt-base,wind,2025,0.2606517166971254
timesfm25,wind,2025,0.25750500086730665
chronos2,wind,2025,0.27202535144798967
moirai-small,wind,2025,0.2249268618257798
moirai-base,wind,2025,0.2334069496569727
tirex,wind,2025,0.2732408774331542
chronos-small,wind_total,2024,0.2846656837040802
chronos-base,wind_total,2024,0.289140204831977
bolt-small,wind_total,2024,0.2690821718210391
bolt-base,wind_total,2024,0.28428635664072543
timesfm25,wind_total,2024,0.306966202764844
chronos2,wind_total,2024,0.3060539161480783
moirai-small,wind_total,2024,0.23793115208149404
moirai-base,wind_total,2024,0.251423686703644
tirex,wind_total,2024,0.31210171623241645
chronos-small,wind_total,2025,0.28998836768641756
chronos-base,wind_total,2025,0.30275338861542733
bolt-small,wind_total,2025,0.28639250686307416
bolt-base,wind_total,2025,0.2954297061875324
timesfm25,wind_total,2025,0.310785095937833
chronos2,wind_total,2025,0.3293522825526447
moirai-small,wind_total,2025,0.26233022817942925
moirai-base,wind_total,2025,0.2658093240039719
tirex,wind_total,2025,0.32251591543404756
chronos-small,load,2024,0.4417529744855079
chronos-base,load,2024,0.5093908598616965
bolt-small,load,2024,0.5140542463930595
bolt-base,load,2024,0.5268614086704451
timesfm25,load,2024,0.46303089427817123
chronos2,load,2024,0.44387849684700253
moirai-small,load,2024,0.09766097488887608
moirai-base,load,2024,0.26045145747641885
tirex,load,2024,0.5188741560053576
chronos-small,load,2025,0.42632142273209467
chronos-base,load,2025,0.4820696707827958
bolt-small,load,2025,0.46815358071672764
bolt-base,load,2025,0.4788958743304099
timesfm25,load,2025,0.4473380079034758
chronos2,load,2025,0.4155746894371084
moirai-small,load,2025,0.11919445295883171
moirai-base,load,2025,0.2663706058524947
tirex,load,2025,0.4453450235440437
chronos-small,aemo_wind,2024,0.1595659409291473
chronos-base,aemo_wind,2024,0.15903092643377043
bolt-small,aemo_wind,2024,0.2447600560607115
bolt-base,aemo_wind,2024,0.22620747656965368
timesfm25,aemo_wind,2024,0.2447932002198454
chronos2,aemo_wind,2024,0.2280820780361802
moirai-small,aemo_wind,2024,0.14561953502146377
moirai-base,aemo_wind,2024,0.16794881669857453
tirex,aemo_wind,2024,0.221161637135175
chronos-small,aemo_wind,2025,0.1267226939092792
chronos-base,aemo_wind,2025,0.10204827944544348
bolt-small,aemo_wind,2025,0.2301764052692824
bolt-base,aemo_wind,2025,0.21163566598069838
timesfm25,aemo_wind,2025,0.21956408416612117
chronos2,aemo_wind,2025,0.21862063252790032
moirai-small,aemo_wind,2025,0.15047029487935168
moirai-base,aemo_wind,2025,0.15979986032086496
tirex,aemo_wind,2025,0.20541715857976173
chronos-small,dkasc_solar,2025,0.05948587123218183
chronos-base,dkasc_solar,2025,0.049742238703062755
bolt-small,dkasc_solar,2025,0.08566592520199867
bolt-base,dkasc_solar,2025,0.11561963545891973
timesfm25,dkasc_solar,2025,0.0607256018910729
chronos2,dkasc_solar,2025,0.1459456532880925
moirai-small,dkasc_solar,2025,-0.1615854211737476
moirai-base,dkasc_solar,2025,-0.10197939962426213
tirex,dkasc_solar,2025,0.14877650288233923
"""

# gefcom_track_seed.csv  SHA-256 c762dce8f32644cf04be21763862abb8a47ac4553785e4e10643f2985106c304
TRACK_CSV = """\
model,seed,track,n_zones,n_expected_zones,pinball_skill,known_load_training_exposure
chronos-small,42,wind,10,10,-0.08949094041229434,False
chronos-small,42,solar,3,3,-0.14059412016898812,False
chronos-small,42,load,1,1,0.37196587661906166,False
chronos-small,42,price,1,1,0.4801496680703916,False
chronos-small,1,wind,10,10,-0.08988706941524612,False
chronos-small,1,solar,3,3,-0.14465758620444577,False
chronos-small,1,load,1,1,0.36592087676015816,False
chronos-small,1,price,1,1,0.47926974790020116,False
chronos-small,2,wind,10,10,-0.0899614609396157,False
chronos-small,2,solar,3,3,-0.14510650869780073,False
chronos-small,2,load,1,1,0.3647761607879967,False
chronos-small,2,price,1,1,0.4798215809204416,False
chronos-small,3,wind,10,10,-0.08915906279353043,False
chronos-small,3,solar,3,3,-0.14429354476786452,False
chronos-small,3,load,1,1,0.3655221971396697,False
chronos-small,3,price,1,1,0.4866216846934377,False
chronos-small,4,wind,10,10,-0.08833528499763528,False
chronos-small,4,solar,3,3,-0.1440178827469356,False
chronos-small,4,load,1,1,0.3637408537640614,False
chronos-small,4,price,1,1,0.4795482115365609,False
chronos-base,42,wind,10,10,-0.0692151682395564,False
chronos-base,42,solar,3,3,-0.14681900233351908,False
chronos-base,42,load,1,1,0.3636783953295064,False
chronos-base,42,price,1,1,0.42892620265316195,False
chronos-base,1,wind,10,10,-0.06855594331823167,False
chronos-base,1,solar,3,3,-0.1538336744031953,False
chronos-base,1,load,1,1,0.36203364549344463,False
chronos-base,1,price,1,1,0.4260345498288466,False
chronos-base,2,wind,10,10,-0.07047401869261599,False
chronos-base,2,solar,3,3,-0.15660134806452497,False
chronos-base,2,load,1,1,0.36385618243989626,False
chronos-base,2,price,1,1,0.4272245891831522,False
chronos-base,3,wind,10,10,-0.06956572093626198,False
chronos-base,3,solar,3,3,-0.15904887121760536,False
chronos-base,3,load,1,1,0.3589927859712765,False
chronos-base,3,price,1,1,0.4333108807658239,False
chronos-base,4,wind,10,10,-0.0666982546996297,False
chronos-base,4,solar,3,3,-0.1539910411714979,False
chronos-base,4,load,1,1,0.35742918181846706,False
chronos-base,4,price,1,1,0.43359010876270665,False
bolt-small,42,wind,10,10,0.1282005345578921,False
bolt-small,42,solar,3,3,0.17302191700047365,False
bolt-small,42,load,1,1,0.39282582261494436,False
bolt-small,42,price,1,1,0.4271171363705053,False
bolt-base,42,wind,10,10,0.10173580109380882,False
bolt-base,42,solar,3,3,0.1859890324453203,False
bolt-base,42,load,1,1,0.39529059224479746,False
bolt-base,42,price,1,1,0.41628396914572985,False
timesfm25,42,wind,10,10,0.07988870693072263,False
timesfm25,42,solar,3,3,0.08654411527417982,False
timesfm25,42,load,1,1,0.44605499469924736,True
timesfm25,42,price,1,1,0.4029088110012269,False
chronos2,42,wind,10,10,0.11737368009511288,False
chronos2,42,solar,3,3,0.1915524969079344,False
chronos2,42,load,1,1,0.3704854191960183,False
chronos2,42,price,1,1,0.4599867639596352,False
moirai-small,42,wind,10,10,0.03746308955190112,False
moirai-small,42,solar,3,3,0.018925808776817415,False
moirai-small,42,load,1,1,0.32820283143551476,True
moirai-small,42,price,1,1,0.3372073998140436,False
moirai-small,1,wind,10,10,0.03738745726997459,False
moirai-small,1,solar,3,3,0.023530116936958462,False
moirai-small,1,load,1,1,0.3287105821374938,True
moirai-small,1,price,1,1,0.3397484264425863,False
moirai-small,2,wind,10,10,0.03715920187661574,False
moirai-small,2,solar,3,3,0.02034249707551894,False
moirai-small,2,load,1,1,0.3269212346749576,True
moirai-small,2,price,1,1,0.3412689948223908,False
moirai-small,3,wind,10,10,0.036288978958802155,False
moirai-small,3,solar,3,3,0.020435414411671033,False
moirai-small,3,load,1,1,0.3284615297056602,True
moirai-small,3,price,1,1,0.33935500318457,False
moirai-small,4,wind,10,10,0.036373270765545675,False
moirai-small,4,solar,3,3,0.017032953106617454,False
moirai-small,4,load,1,1,0.3282733086386497,True
moirai-small,4,price,1,1,0.3413423798633558,False
moirai-base,42,wind,10,10,0.041830840076567934,False
moirai-base,42,solar,3,3,0.07007027260070187,False
moirai-base,42,load,1,1,0.31919904923362996,True
moirai-base,42,price,1,1,0.3965561100061019,False
moirai-base,1,wind,10,10,0.040905009484139984,False
moirai-base,1,solar,3,3,0.06981359036994865,False
moirai-base,1,load,1,1,0.3213881059822161,True
moirai-base,1,price,1,1,0.3940290951146761,False
moirai-base,2,wind,10,10,0.042300706321832894,False
moirai-base,2,solar,3,3,0.07271096080233493,False
moirai-base,2,load,1,1,0.3194987107619801,True
moirai-base,2,price,1,1,0.39661351655276145,False
moirai-base,3,wind,10,10,0.04192257720190654,False
moirai-base,3,solar,3,3,0.07340193119563616,False
moirai-base,3,load,1,1,0.3191948051336999,True
moirai-base,3,price,1,1,0.3978124962869507,False
moirai-base,4,wind,10,10,0.04259210548989516,False
moirai-base,4,solar,3,3,0.07100625579300168,False
moirai-base,4,load,1,1,0.31945521596581794,True
moirai-base,4,price,1,1,0.39641543812743885,False
tirex,42,wind,10,10,0.10630585245731676,False
tirex,42,solar,3,3,0.20711990494317956,False
tirex,42,load,1,1,0.4330594848612248,False
tirex,42,price,1,1,0.4680357539436578,False
"""

if __name__ == "__main__":
    main()
