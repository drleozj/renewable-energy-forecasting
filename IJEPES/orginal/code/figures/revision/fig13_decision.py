"""T08 Figure 13: benchmark-scoped aid adapted from original.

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
    rbox(ax,.25,.906,.50,.065,'Day-ahead energy forecasting', '#263747',
         tc='white',fs=9,weight='bold',edge='#263747')
    arrow(ax,.5,.900,.5,.868)
    rbox(ax,.10,.785,.80,.075,
         'Operational day-ahead forecast available?\nUse it as a reference and evaluate challengers against it.',
         '#F2F5F7',fs=8)
    ax.text(.5,.739,'Choose the evidence relevant to your task and available local history',
            ha='center',fontsize=7.8,color='#4D5963')
    # A horizontal branch bar gives every node a clear vertical arrowhead,
    # rather than a shallow diagonal head touching the rounded-box border.
    ax.plot([.18,.82],[.716,.716],color='#62717E',lw=.9)
    for center in (.18,.50,.82):
        arrow(ax,center,.716,center,.675)
    rbox(ax,.03,.560,.30,.105,'Elia wind with local history\n3 months–3 years of training\n+ one full validation year (2023)',
         '#FFF3E4',fs=7.3,weight='bold',edge=C['univarlstm'])
    rbox(ax,.35,.560,.30,.105,'Elia load or solar\nSame local training ranges\nand full 2023 validation year',
         '#F0F3F5',fs=7.3,weight='bold',edge='#767676')
    rbox(ax,.67,.560,.30,.105,'Little local training data\nEvaluate zero-shot transfer\nDKASC: data-scarce solar transfer',
         '#F3EBF4',fs=7.3,weight='bold',edge=C['timesfm25'])
    for center in (.18,.50,.82):
        arrow(ax,center,.552,center,.518)
    rbox(ax,.03,.240,.30,.270,
         'UnivarLSTM (0.2M)\nMean crossover at 3–6 months\nagainst the best TSFM.\n\nAt 3 years: better in all 5 seeds.\nDM significant in 5/5 seeds, except\ntotal wind 2025: 3/5.\nEarly crossovers are not all significant.',
         '#FFFBF5',fs=7.1,edge=C['univarlstm'])
    rbox(ax,.35,.240,.30,.270,
         'No mean crossover within\n3 training years in this benchmark.\n\nCompare TSFMs and local baselines\non a held-out target period.\n\nWeather information and task\ncharacteristics remain relevant.',
         '#FAFBFC',fs=7.1,edge='#767676')
    rbox(ax,.67,.240,.30,.270,
         'DKASC (2025): tested TSFMs\nachieve modest positive point skill\nrelative to 24-h persistence.\n\nFor wind / load / price, compare\nquantile-head TSFMs on the target.\n\nNo guarantee for a new site.',
         '#FBF8FC',fs=7.1,edge=C['timesfm25'])
    rbox(ax,.03,.092,.94,.108,
         'Probabilistic forecasts: quantile-head models have positive mean pinball skill on all four GEFCom tracks.\n'
         'Chronos-T5 remains negative on wind and solar across five seeds; this is an association, not a causal effect.\n'
         'TimesFM 2.5 load has pretraining exposure; interpret it separately.',
         '#EEF7F6',fs=7.2,edge=C['bolt-base'])
    ax.text(.5,.037,'Benchmark-scoped; see Section 5.3 for limitations',ha='center',fontsize=7.4,color='#56616B')
    save(fig,'Figure_13')


if __name__=='__main__':
    main()
