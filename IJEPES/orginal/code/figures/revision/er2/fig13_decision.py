"""Compiled Fig. 15: benchmark-scoped aid adapted from original.

G1 D5/D6/D9: mean crossings are not universal significance thresholds.
Single schematic canvas: axis-panel alignment is not applicable.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from figstyle import C, W_FULL, apply_style, save


def rbox(ax,x,y,w,h,text,face,tc='#27323C',fs=7.4,weight='normal',edge='#D5DADF'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,
        boxstyle='round,pad=0.004,rounding_size=0.012',
        facecolor=face,edgecolor=edge,lw=.85))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs,
            color=tc,fontweight=weight,linespacing=1.45)


def arrow(ax,x0,y0,x1,y1):
    ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),
        arrowstyle='-|>,head_length=.35,head_width=.18',shrinkA=0,shrinkB=0,
        mutation_scale=9,color='#62717E',lw=.9,zorder=4))


def main():
    apply_style(7.5)
    fig,ax=plt.subplots(figsize=(W_FULL,145/25.4))
    fig.subplots_adjust(left=0,right=1,bottom=0,top=1)
    ax.set(xlim=(0,1),ylim=(0,1)); ax.axis('off')
    rbox(ax,.10,.904,.80,.081,'Is an operator forecast available for the 00:00 UTC origin (0–24 h)?\nCheck model weight licences before commercial use.', '#263747',
         tc='white',fs=8.2,weight='bold',edge='#263747')
    arrow(ax,.5,.900,.5,.868)
    rbox(ax,.10,.785,.80,.075,
         'Use it as the reference when available (Section 4.1).\nOtherwise, compare against persistence and MSTL+AutoARIMA.',
         '#F2F5F7',fs=8)
    ax.text(.5,.739,'Compare candidates on held-out days at the intended issue time',
            ha='center',fontsize=7.8,color='#4D5963')
    # A horizontal branch bar gives every node a clear vertical arrowhead,
    # rather than a shallow diagonal head touching the rounded-box border.
    ax.plot([.18,.82],[.716,.716],color='#62717E',lw=.9)
    for center in (.18,.50,.82):
        arrow(ax,center,.716,center,.675)
    rbox(ax,.03,.560,.30,.105,'Elia wind (Section 4.6)\n3 months–3 years of training\n+ one full validation year (2023)',
         '#FFF3E4',fs=7.3,weight='bold',edge=C['univarlstm'])
    rbox(ax,.35,.560,.30,.105,'Elia load or solar (Section 4.6)\nSame local training ranges\nand full 2023 validation year',
         '#F0F3F5',fs=7.3,weight='bold',edge='#767676')
    rbox(ax,.67,.560,.30,.105,'Site transfer (Section 4.5)\nEvaluate zero-shot transfer\nDKASC: data-scarce solar transfer',
         '#F3EBF4',fs=7.3,weight='bold',edge=C['timesfm25'])
    for center in (.18,.50,.82):
        arrow(ax,center,.552,center,.518)
    rbox(ax,.03,.240,.30,.270,
         'UnivarLSTM (0.2M)\nFirst mean crossover: 3–12 months\nagainst the best of nine TSFMs.\n\nTotal wind 2025: 12 months,\n4/5 seeds better, 0/5 significant.\n\nDescriptive, test-year-selected reference.',
         '#FFFBF5',fs=7.1,edge=C['univarlstm'])
    rbox(ax,.35,.240,.30,.270,
         'No mean crossover within\n3 training years in this benchmark.\n\nCompare TSFMs and local baselines\non a held-out target period.\n\nWeather information and task\ncharacteristics remain relevant.',
         '#FAFBFC',fs=7.1,edge='#767676')
    rbox(ax,.67,.240,.30,.270,
         'DKASC solar in 2025\n7 of 9 TSFMs beat persistence.\nNone of the four non-TSFM baselines\nbeats persistence.\n\nAEMO wind in 2024 and 2025\nMSTL skill is +0.211 and +0.178.\nAll five heads score higher.',
         '#FBF8FC',fs=7.1,edge=C['timesfm25'])
    rbox(ax,.03,.084,.59,.125,
         'Probabilistic forecasts (Section 4.4)\nHeads lead by mean pinball skill in 72/80 pairs and 16/16 outside Chronos.\nTimesFM and MOIRAI have known load exposure.\nExcluding load gives 52/60 head advantages.',
         '#EEF7F6',fs=7.2,edge=C['bolt-base'])
    rbox(ax,.64,.084,.33,.125,
         'Price (Section 4.4)\nAll eight exceptions occur here.\nCompare quantile heads with both\nsampling families. T5 small leads (+0.481).',
         '#F3F6FB',fs=7.2,edge=C['chronos-base'])
    ax.text(.5,.035,'Check for positive skill against the relevant baseline on held-out days (Section 5.1).',ha='center',fontsize=7.4,color='#56616B')
    save(fig,'Figure_13')


if __name__=='__main__':
    main()
