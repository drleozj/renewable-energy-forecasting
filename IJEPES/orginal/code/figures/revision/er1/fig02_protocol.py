"""Figure 2: actual Elia load window and the deterministic evaluation protocol."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from figstyle import C, REPO, PREVIEW, W_FULL, apply_style, save
sys.path.insert(0, str(Path.home() / '.codex/skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment

def main():
    apply_style(8)
    fig, (ax, ap) = plt.subplots(2, 1, figsize=(W_FULL, 115 / 25.4),
                                gridspec_kw={'height_ratios': [1.15, 1]})
    fig.subplots_adjust(left=.09, right=.98, bottom=.08, top=.94, hspace=.48)
    s = pd.read_csv(REPO / 'data/processed/elia_load_hourly.csv', parse_dates=['timestamp_utc'])
    s = s.set_index('timestamp_utc')['value_mw']
    seg = s.loc['2024-03-04':'2024-03-14'] / 1000
    t = np.arange(len(seg))
    pd.DataFrame({'hour': t, 'load_GW': seg.to_numpy()}).to_csv(PREVIEW / 'Figure_2_source.csv', index=False)
    ax.plot(t, seg.to_numpy(), color='#4D4D4D', lw=.8)
    ax.axvspan(0, 168, ymax=.67, color=C['chronos-base'], alpha=.10)
    ax.axvspan(168, 192, ymax=.67, color=C['univarlstm'], alpha=.30)
    ax.axvspan(24, 192, ymin=.74, ymax=.84, color=C['chronos-base'], alpha=.20)
    ax.axvspan(192, 216, ymin=.74, ymax=.84, color=C['univarlstm'], alpha=.45)
    ax.text(30, .79, 'Day d + 1: origin shifted by 24 h', fontsize=7.5,
            transform=ax.get_xaxis_transform(), va='center')
    ax.annotate('', xy=(168, 12.30), xytext=(0, 12.30),
                arrowprops={'arrowstyle': '<->', 'lw': .8, 'color': C['chronos-base']})
    ax.text(84, 12.60, 'TSFM context (168 h)', ha='center', fontsize=8, color=C['chronos-base'])
    ax.annotate('', xy=(192, 12.30), xytext=(168, 12.30),
                arrowprops={'arrowstyle': '<->', 'lw': .8, 'color': C['univarlstm']})
    ax.text(203, 12.60, 'Forecast: 24 h', ha='center', fontsize=8, color='#985600')
    ax.text(12, 8.05, 'Day d', fontsize=7.5)
    ax.set(xlim=(0, len(seg)), ylim=(float(seg.min())-.20, 13.2), ylabel='Load (GW)',
           xlabel='Hours from 4 March 2024, 00:00 UTC (Elia load)')
    ax.set_xticks(np.arange(0, 241, 48)); ax.set_yticks([8, 9, 10, 11])
    ax.text(-.07, 1.04, 'a', transform=ax.transAxes, fontsize=10, fontweight='bold')
    ap.set(xlim=(0, 1), ylim=(0, 1)); ap.axis('off')
    ap.text(-.07, 1.04, 'b', transform=ap.transAxes, fontsize=10, fontweight='bold')
    steps = [
        ('1  Hourly series', 'UTC alignment;\nshort-gap handling', '#4D4D4D'),
        ('2  Rolling windows', '00:00 UTC origins\n24 h target windows', C['chronos-base']),
        ('3  Model inputs', 'TSFMs use 168 h of history\nMSTL uses 1,344 h', C['bolt-base']),
        ('4  Post-processing', 'Clip eligible forecasts\nApply solar night mask', C['timesfm25']),
        ('5  Point scores', 'RMSE, MAE and skill\nvs. raw 24-h persistence', '#985600'),
        ('6  Significance', 'DM test on daily losses\nHLN correction', '#4D4D4D'),
    ]
    for i, (title, body, color) in enumerate(steps):
        # Snake through both rows: 1 -> 2 -> 3 -> 4 -> 5 -> 6.
        col = i if i < 3 else 5-i
        x = .01 + col * .345
        y = .55 if i < 3 else .11
        ap.add_patch(FancyBboxPatch((x, y), .29, .32, boxstyle='round,pad=.004,rounding_size=.012',
                                   facecolor='#FAFAFA', edgecolor=color, lw=.8))
        ap.text(x+.145, y+.245, title, fontsize=8, fontweight='bold', ha='center', va='center')
        ap.text(x+.145, y+.105, body, fontsize=7.5, ha='center', va='center')
        if i < 2:
            start, end = (x+.297,y+.16), (x+.338,y+.16)
        elif i == 2:
            start, end = (x+.145,.542), (x+.145,.438)
        elif i < 5:
            start, end = (x-.007,y+.16), (x-.048,y+.16)
        else:
            continue
        ap.annotate('', xy=end, xytext=start, zorder=4,
                    arrowprops={'arrowstyle': '-|>,head_length=.35,head_width=.18',
                                'mutation_scale': 9, 'color': '#62717E', 'lw': .9,
                                'shrinkA': 0, 'shrinkB': 0})
    fig.text(.535, .025, 'Test windows: Elia 730 (2024–2025) · AEMO 731 (2024–2025) · DKASC 365 (2025)',
             ha='center', fontsize=8)
    require_matplotlib_panel_alignment(fig, json_out=PREVIEW/'Figure_2.alignment.json',
                                      tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    save(fig, 'Figure_2')
if __name__ == '__main__':
    main()

