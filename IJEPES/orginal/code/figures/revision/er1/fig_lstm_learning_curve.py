"""T15 adaptation: unchanged 200 local runs, best-of-nine reference lines."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from figstyle import *

def main():
    apply_style(8);df=pd.read_csv(ROOT/'revision/results/lstm_learning_curve.csv');ref=frame('e4_reference_scores');cross=frame('e4_crossings');rows=[]
    assert len(df)==200 and df.train_months.gt(0).all()
    fig,axes=plt.subplots(4,2,sharey="row",figsize=(W_FULL,200/25.4),gridspec_kw={'left':.11,'right':.98,'top':.90,'bottom':.17,'hspace':.85,'wspace':.28})
    for row,s in enumerate(['wind','wind_total','load','solar']):
        limits=[]
        for col,y in enumerate([2024,2025]):
            ax=axes[row,col];d=df[(df.series==s)&(df.year==y)];r=ref[(ref.series==s)&(ref.year==y)&(ref.model==ref.best_nine_mean)].iloc[0];c=cross[(cross.series==s)&(cross.year==y)].iloc[0]
            g=d.groupby('train_months').skill.agg(['mean','std','count']).sort_index();assert g.index.tolist()==[3,6,12,24,36] and g['count'].eq(5).all()
            ax.errorbar(g.index,g['mean'],yerr=g['std'],color=C['univarlstm'],marker='o',ms=3.8,capsize=2,lw=1.2)
            ax.axhline(r.reference_skill,color=C[r.model],ls='--',lw=1.3)
            first={'3m':3,'6m':6,'1y':12,'2y':24,'3y':36}.get(c.nine_model_crossing)
            if first:ax.axvline(first,color='#9E9E9E',ls=':',lw=.8)
            title=f'{TASK_LABEL[s]}, {y}\nBest of nine: {LABEL[r.model]}'
            ax.set_title(title,fontsize=7.7,pad=8)
            ax.set_xscale('log');ax.set_xlim(2.6,42);ax.set_xticks([3,6,12,24,36],['3','6','12','24','36']);ax.minorticks_off();ax.grid(axis='y',color='#E8E8E8',lw=.5);ax.set_axisbelow(True);panel_label(ax,'abcdefgh'[row*2+col])
            if col==0:ax.set_ylabel('Skill vs. persistence')
            if row==3:ax.set_xlabel('Local training months (log scale)')
            limits.extend((g['mean']-g['std']).tolist()+(g['mean']+g['std']).tolist()+[r.reference_skill])
            for months,v in g.iterrows():rows.append(dict(panel='curve',series=s,year=y,months=months,mean=v['mean'],sd=v['std'],n_seeds=5))
            rows.append(dict(panel='reference',series=s,year=y,model=r.model,mean=r.reference_skill,first_mean_crossing_months=first))
        lo=min(limits);hi=max(limits);pad=max((hi-lo)*.15,.008)
        for ax in axes[row]:ax.set_ylim(lo-pad,hi+pad)
    fig.legend(handles=[Line2D([],[],color=C['univarlstm'],marker='o',label='UnivarLSTM: five-seed mean ± SD'),Line2D([],[],color='#555555',ls='--',label='Best nine-model mean reference')],loc='upper center',bbox_to_anchor=(.55,.985),ncol=2,fontsize=7.5)
    fig.text(.55,.100,'The first wind crossover occurs at 3–12 months. Load and solar show none by 36 months.',ha='center',fontsize=7.3)
    fig.text(.55,.070,'Total wind 2025 at 12 months: 4/5 seeds better, 0/5 DM significant (p < 0.05).',ha='center',fontsize=7.3)
    fig.text(.55,.040,'All runs also use a full validation year (2023). References selected by test-year performance.',ha='center',fontsize=7.3)
    fig.text(.55,.015,'The crossing denotes the first tested schedule with higher mean skill.',ha='center',fontsize=7.3)
    source('Figure_15',pd.DataFrame(rows));save(fig,'Figure_15',axes=axes.ravel(),metadata={'local_seed_cells':200,'curve_points':40,'reference_lines':8,'changed_references':3})
if __name__=='__main__':main()
