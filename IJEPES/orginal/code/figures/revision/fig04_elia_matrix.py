"""Figure 4: archived single-run Elia skill matrix (not multi-seed inference)."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from figstyle import LABEL, PREVIEW, W_FULL, apply_style, master, save
sys.path.insert(0, str(Path.home() / '.codex/skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment

ROWS = ['seasonal-naive-168h', 'climatology', 'mstl-autoarima',
        'chronos-small', 'chronos-base', 'bolt-small', 'bolt-base', 'timesfm25',
        'univarlstm', 'cnn_lstm', 'lstm_attn', 'cnn_lstm_oracle', 'lstm_attn_oracle']
GROUPS = [('Statistical', 3), ('TSFM zero-shot', 5), ('Local DL', 5)]
TASKS = ['solar', 'wind', 'wind_total', 'load']
TITLES = ['Solar', 'Offshore wind', 'Total wind', 'Load']
def main():
    apply_style(8)
    df = master()
    df = df[(df.variant == 'raw') & (df.ctx == 168)]
    cells = []
    M = np.full((13, 8), np.nan)
    P = np.full_like(M, np.nan)
    for i, model in enumerate(ROWS):
        for j, (task, year) in enumerate([(t, y) for t in TASKS for y in (2024, 2025)]):
            sub = df[(df.model == model) & (df.task == task) & (df.year == year)]
            assert len(sub) <= 1
            if len(sub):
                M[i, j], P[i, j] = sub.iloc[0][['skill', 'dm_p']]
            cells.append({'model': model, 'task': task, 'year': year,
                          'skill': M[i,j], 'dm_p': P[i,j],
                          'star': bool(P[i,j] < .05 and M[i,j] > 0)})
    pd.DataFrame(cells).to_csv(PREVIEW/'Figure_4_source.csv', index=False)
    fig, ax = plt.subplots(figsize=(W_FULL, 120/25.4))
    fig.subplots_adjust(left=.30, right=.895, bottom=.12, top=.86)
    norm = TwoSlopeNorm(vmin=-.70, vcenter=0, vmax=.55)
    cmap = plt.get_cmap('RdBu_r').copy(); cmap.set_bad('#EDEDED')
    im = ax.pcolormesh(np.arange(9)-.5, np.arange(14)-.5, M, cmap=cmap, norm=norm,
                       shading='flat', rasterized=False)
    ax.set_ylim(12.5, -.5)
    for i in range(13):
        for j in range(8):
            v = M[i,j]
            text = '–' if np.isnan(v) else f'{v:+.2f}' + ('*' if P[i,j] < .05 and v > 0 else '')
            dark = np.isfinite(v) and abs(norm(v)-.5) > .30
            ax.text(j, i, text, ha='center', va='center', fontsize=7.5,
                    color='white' if dark else '#222222')
    ax.set_xticks(range(8), [str(y) for t in TASKS for y in (2024, 2025)])
    ax.set_yticks(range(13), [LABEL[m].replace('TimesFM 2.5 (200M)', 'TimesFM 2.5') for m in ROWS])
    ax.tick_params(length=0, labelsize=7.5)
    for k, title in enumerate(TITLES):
        ax.text(2*k+.5, -.90, title, ha='center', va='bottom', fontsize=8, fontweight='bold')
        if k: ax.axvline(2*k-.5, color='white', lw=2)
    y0 = 0
    for name, n in GROUPS:
        if y0: ax.axhline(y0-.5, color='white', lw=2)
        yc = .86 - ((y0+n/2)/13)*(.86-.12)
        fig.text(.035, yc, name, rotation=90, ha='center', va='center', fontsize=8, fontweight='bold')
        y0 += n
    assert y0 == len(ROWS)
    for spine in ax.spines.values(): spine.set_visible(False)
    cax = fig.add_axes([.915, .12, .018, .74])
    cb = fig.colorbar(im, cax=cax); cb.outline.set_visible(False)
    cb.set_ticks([-.6, -.3, 0, .3, .5])
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor('face')
    cb.set_label('Skill vs. 24-h persistence', fontsize=8)
    fig.text(.5, .965, 'Elia: archived single-run benchmark', ha='center', fontsize=10, fontweight='bold')
    fig.text(.5, .04, 'T5: archived seed 42 · * unadjusted DM p < 0.05 and positive skill · Gray: unavailable',
             ha='center', fontsize=7.5)
    require_matplotlib_panel_alignment(fig, axes=[ax], json_out=PREVIEW/'Figure_4.alignment.json',
                                      tolerance_pt=1.5, strict=True)
    (PREVIEW/'Figure_4.metadata.json').write_text(json.dumps({
        'protocol':'Archived seed42 point matrix retained; not five-seed significance',
        'star':'Unadjusted HLN DM p<.05 versus persistence and skill>0',
        'rows':13,'group_counts':dict(GROUPS),'colorbar_excluded':'scale, not an inferential panel'
    }, indent=2), encoding='utf-8')
    save(fig, 'Figure_4')
if __name__ == '__main__': main()

