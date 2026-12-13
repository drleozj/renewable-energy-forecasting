"""Shared style for all IJEPES manuscript figures (Figure_1..Figure_12).

One design language across the set: consistent model-family colors, Arial 7-8pt,
editable-text vector PDF + 600dpi PNG, elsarticle column widths.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "data" / "results_extended"
ROOT = REPO.parents[2]
OUT = ROOT / "revision/manuscript"
PREVIEW = ROOT / "revision/results/figures/T08_preview"
OUT.mkdir(parents=True, exist_ok=True)
PREVIEW.mkdir(parents=True, exist_ok=True)

# elsarticle geometry (mm -> inch)
W_COL = 90 / 25.4        # single column  ~3.54 in
W_FULL = 180 / 25.4      # T08 requested double-column width

# Model-family palette (colorblind-safe axis: blue/teal/violet/orange/gray)
C = {
    "chronos-small": "#7FA8D4",   # sampling generation - light blue
    "chronos-base":  "#0F4D92",   # sampling generation - dark blue
    "bolt-small":    "#7FC8CE",   # quantile generation - light teal
    "bolt-base":     "#2B8A94",   # quantile generation - dark teal
    "timesfm25":     "#9A4D8E",   # quantile generation - violet
    "univarlstm":    "#E28E2C",   # local DL - orange
    "cnn_lstm":      "#C4A46A",   # covariate DL - tan
    "lstm_attn":     "#A08556",
    "persistence":   "#4D4D4D",
    "mstl-autoarima": "#767676",
    "climatology":   "#9E9E9E",
    "seasonal-naive-168h": "#BDBDBD",
    "physics-ghi":   "#8D6E63",
    "pos": "#2E9E44",
    "neg": "#D24B40",
    "band": "#F2F2F2",
}

LABEL = {
    "chronos-small": "Chronos-small (46M)",
    "chronos-base": "Chronos-base (200M)",
    "bolt-small": "Bolt-small (48M)",
    "bolt-base": "Bolt-base (205M)",
    "timesfm25": "TimesFM 2.5 (200M)",
    "univarlstm": "UnivarLSTM (0.2M)",
    "cnn_lstm": "CNN-LSTM",
    "lstm_attn": "LSTM-Attn",
    "cnn_lstm_oracle": "CNN-LSTM (oracle wx)",
    "lstm_attn_oracle": "LSTM-Attn (oracle wx)",
    "persistence": "Persistence 24h",
    "mstl-autoarima": "MSTL+AutoARIMA",
    "climatology": "Climatology",
    "seasonal-naive-168h": "Seasonal-naive 168h",
    "physics-ghi": "Physics (GHI slope)",
}

TASK_LABEL = {
    "solar": "Solar (BE)", "wind": "Wind offshore (BE)",
    "wind_total": "Wind total (BE)", "load": "Load (BE)",
    "dkasc_solar": "Solar (AU desert)", "aemo_wind": "Wind farm (AU)",
}


def apply_style(font_size: float = 7.5) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": font_size,
        "axes.titlesize": font_size + 0.5,
        "axes.labelsize": font_size,
        "xtick.labelsize": font_size - 0.5,
        "ytick.labelsize": font_size - 0.5,
        "legend.fontsize": font_size - 0.5,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "legend.frameon": False,
        "figure.dpi": 110,
    })


def save(fig, name: str, dpi: int = 600) -> None:
    # Fixed canvas, editable text; each adapted caller owns layout and QA.
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(PREVIEW / f"{name}.svg")
    fig.savefig(PREVIEW / f"{name}.png", dpi=dpi)
    plt.close(fig)
    print(f"saved {name}")


def master() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "master_deterministic.csv")


def master_prob() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "master_probabilistic.csv")


def panel_label(ax, s: str, x: float = -0.08, y: float = 1.04) -> None:
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold",
            ha="left", va="bottom")
