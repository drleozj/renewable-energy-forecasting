"""Figure 3: schematic of output mechanisms; no numerical/causal speed claim."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from figstyle import C, PREVIEW, W_FULL, apply_style, save
sys.path.insert(0, str(Path.home() / '.codex/skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment

def block(ax, y, text, color, height=.12):
    ax.add_patch(FancyBboxPatch((.07, y-height/2), .86, height,
                               boxstyle='round,pad=.005,rounding_size=.01',
                               edgecolor=color, facecolor=color+'18', lw=.8))
    ax.text(.5, y, text, fontsize=7.2, ha='center', va='center')
def arrow(ax, y0, y1):
    # The original 4.9 pt gap was consumed by annotate's default 2 pt
    # shrink at each end. Use the expanded gap and explicit endpoint control.
    ax.annotate('', xy=(.5, y1), xytext=(.5, y0),
                arrowprops={'arrowstyle': '-|>,head_length=.35,head_width=.18',
                            'mutation_scale': 9, 'lw': .9, 'color': '#62717E',
                            'shrinkA': 0, 'shrinkB': 0}, zorder=4)
def main():
    apply_style(8)
    fig, axes = plt.subplots(1, 4, figsize=(W_FULL, 115/25.4))
    fig.subplots_adjust(left=.025, right=.985, top=.96, bottom=.10, wspace=.10)
    spec = [
        ('a', 'Token sampling', 'Chronos-T5 small / base', C['chronos-base'],
         ['Target history (168 h)', 'Scale and tokenize', 'T5 encoder–decoder',
          'Autoregressive sampling', 'Empirical quantiles']),
        ('b', 'Quantile-head', 'Bolt / TimesFM 2.5\nChronos-2 / TiRex', C['bolt-base'],
         ['Target history (168 h)', 'Patch and scale', 'Transformer backbone\nor xLSTM (TiRex)',
          'Direct quantile outputs', 'Forecast quantiles']),
        ('c', 'Mixture + sampling', 'MOIRAI 1.1-R small / base', C['moirai-base'],
         ['Target history (168 h)', 'Patch and normalize', 'Transformer encoder',
          'Parametric mixture\n→ sampled trajectories', 'Empirical quantiles']),
        ('d', 'Local supervised', 'Separate input paths', '#A16616', []),
    ]
    for ax, (letter, title, subtitle, color, labels) in zip(axes, spec):
        ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
        ax.text(.02, .995, letter, fontsize=9, fontweight='bold', va='top')
        ax.text(.5, .955, title, fontsize=8, fontweight='bold', ha='center', va='top')
        ax.text(.5, .915, subtitle, fontsize=7, ha='center', va='top')
        ys = [.79, .61, .43, .25, .07]
        if letter=='d':
            block(ax,.79,'168 h of target history',color)
            block(ax,.61,'UnivarLSTM',color)
            arrow(ax,.723,.677)
            ax.plot([.07,.93],[.52,.52],lw=.65,ls=':',color='#8996A3')
            block(ax,.43,'24 h of ERA5 grids\nNo target history','#39667E')
            block(ax,.25,'CNN-LSTM or\nLSTM-Attn','#39667E')
            arrow(ax,.363,.317)
            ax.text(.5,.07,'Each model predicts\n24 hourly values',ha='center',va='center',fontsize=7.4,color='#27323C')
            continue
        for y, label in zip(ys, labels):
            block(ax, y, label, color)
        for y0, y1 in zip(ys[:-1], ys[1:]):
            arrow(ax, y0-.067, y1+.067)
    fig.text(.5, .045, 'Output mechanisms, architectures and training data vary together.',
             ha='center', fontsize=8)
    require_matplotlib_panel_alignment(fig, json_out=PREVIEW/'Figure_3.alignment.json',
                                      tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    save(fig, 'Figure_3')
if __name__ == '__main__':
    main()

